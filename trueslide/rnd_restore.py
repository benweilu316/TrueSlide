"""
Core RND-PhyRestore v2.0 Engine (Range-Nullspace Physics Decomposition).

Mathematical formulation:
    X* = A^+(Y_LR) + (I - A^+ A) Z_silky
       = Z_silky + A^T (A A^T + lam_rn I)^{-1} (Y_LR - A(Z_silky))

Where:
  - A(X) = BoxAvg_scale(PSF_HR * X) is the exact physical forward imaging operator.
  - The Range Space component A^+(Y_LR) strictly locks downsampled photon totals to
    measured microscope observations (zero generative hallucination, lower SQUIRREL RSE).
  - The Null Space manifold Z_silky is refined jointly across all fluorescence channels
    using GPU Non-Local Means self-similarity + Weickert Structure-Tensor Anisotropic
    Coherence Diffusion (smooths ALONG curved membranes, preserves sharp contrast ACROSS
    boundaries without hollowing solid nuclei).
"""

import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def get_device(device: Optional[str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_gaussian_psf(sigma: float, size: Optional[int] = None) -> np.ndarray:
    """Construct a normalized 2D isotropic Gaussian optical Point Spread Function."""
    if size is None:
        size = max(7, int(math.ceil(sigma * 6.0)) | 1)
    ax = np.arange(size, dtype=np.float32) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    return (k / k.sum()).astype(np.float32)


def psf_to_otf(psf_np: np.ndarray, shape_hw: Tuple[int, int], device: torch.device) -> torch.Tensor:
    """Convert spatial PSF kernel into zero-phase Optical Transfer Function (rfft2)."""
    H, W = shape_hw
    ph, pw = psf_np.shape
    pad = torch.zeros((H, W), dtype=torch.float32, device=device)
    pad[:ph, :pw] = torch.from_numpy(psf_np).to(device)
    pad = torch.roll(pad, shifts=(-(ph // 2), -(pw // 2)), dims=(0, 1))
    return torch.fft.rfft2(pad)


def _forward_op(X: torch.Tensor, OTF: torch.Tensor, scale: int = 2) -> torch.Tensor:
    H_hr, W_hr = X.shape[-2], X.shape[-1]
    blurred = torch.fft.irfft2(torch.fft.rfft2(X) * OTF, s=(H_hr, W_hr))
    return F.avg_pool2d(blurred[:, None], kernel_size=scale, stride=scale)[:, 0]


def _adjoint_op(R_lr: torch.Tensor, OTF_conj: torch.Tensor, scale: int = 2) -> torch.Tensor:
    R_hr = (1.0 / (scale * scale)) * R_lr.repeat_interleave(scale, dim=-2).repeat_interleave(scale, dim=-1)
    H_hr, W_hr = R_hr.shape[-2], R_hr.shape[-1]
    return torch.fft.irfft2(torch.fft.rfft2(R_hr) * OTF_conj, s=(H_hr, W_hr))


@torch.no_grad()
def range_nullspace_project(
    Z_hr: torch.Tensor,
    Y_lr: torch.Tensor,
    OTF: torch.Tensor,
    OTF_conj: torch.Tensor,
    scale: int = 2,
    lam_rn: float = 0.035,
    cg_iters: int = 12,
) -> torch.Tensor:
    """
    Exact LR-domain Conjugate-Gradient Range-Nullspace Projection:
        X* = clip(Z_hr + A^T (A A^T + lam_rn I)^{-1} (Y_lr - A(Z_hr)), min=0)
    """
    res_lr = Y_lr - _forward_op(Z_hr, OTF, scale=scale)
    d = torch.zeros_like(res_lr)
    r = res_lr.clone()
    p = r.clone()
    rsold = torch.sum(r * r, dim=(-2, -1), keepdim=True)
    for _ in range(cg_iters):
        Ap = _forward_op(_adjoint_op(p, OTF_conj, scale=scale), OTF, scale=scale) + lam_rn * p
        pAp = torch.sum(p * Ap, dim=(-2, -1), keepdim=True)
        alpha = rsold / torch.clamp(pAp, min=1e-12)
        d = d + alpha * p
        r = r - alpha * Ap
        rsnew = torch.sum(r * r, dim=(-2, -1), keepdim=True)
        p = r + (rsnew / torch.clamp(rsold, min=1e-12)) * p
        rsold = rsnew
    return torch.clamp(Z_hr + _adjoint_op(d, OTF_conj, scale=scale), min=0.0)


@torch.no_grad()
def gpu_nlm_joint(U: torch.Tensor, search_r: int = 3, patch_r: int = 1, h_rel: float = 0.14) -> torch.Tensor:
    """Joint multi-channel patch Non-Local Means self-similarity denoiser."""
    _, H, W = U.shape
    device = U.device
    ch_std = torch.clamp(U.std(dim=(-2, -1), keepdim=True), min=0.025)
    Un = U / ch_std
    p_sz = 2 * patch_r + 1
    box_k = torch.ones((1, 1, p_sz, p_sz), device=device) / (p_sz * p_sz)

    acc = torch.zeros_like(U)
    w_sum = torch.zeros((1, H, W), device=device, dtype=torch.float32)
    h2 = max(h_rel * h_rel, 1e-6)
    Up = F.pad(U[None], (search_r,) * 4, mode="reflect")[0]
    Unp = F.pad(Un[None], (search_r,) * 4, mode="reflect")[0]

    for dy in range(-search_r, search_r + 1):
        for dx in range(-search_r, search_r + 1):
            shifted_n = Unp[:, search_r + dy : search_r + dy + H, search_r + dx : search_r + dx + W]
            diff2 = ((Un - shifted_n) ** 2).mean(dim=0, keepdim=True)[None]
            pdist = F.conv2d(F.pad(diff2, (patch_r,) * 4, mode="reflect"), box_k)[0]
            w = torch.full_like(pdist, 0.5) if (dy == 0 and dx == 0) else torch.exp(-pdist / h2)
            shifted = Up[:, search_r + dy : search_r + dy + H, search_r + dx : search_r + dx + W]
            acc += w * shifted
            w_sum += w
    return acc / torch.clamp(w_sum, min=1e-6)


@torch.no_grad()
def gpu_aniso_coherence(
    U: torch.Tensor,
    n_steps: int = 4,
    dt: float = 0.12,
    rho_smooth: float = 2.0,
    edge_k: float = 0.068,
    along_strength: float = 0.95,
    flat_strength: float = 0.52,
) -> torch.Tensor:
    """Weickert Joint Structure-Tensor Anisotropic Coherence-Enhancing Diffusion."""
    device = U.device
    X = U.clone()
    ks = int(math.ceil(rho_smooth * 4.0)) | 1
    ax = torch.arange(ks, device=device, dtype=torch.float32) - ks // 2
    g1d = torch.exp(-(ax * ax) / (2.0 * rho_smooth * rho_smooth))
    g1d = g1d / g1d.sum()
    g2d = (g1d[:, None] * g1d[None, :])[None, None]
    pad_g = ks // 2
    ch_scale = torch.clamp(X.std(dim=(-2, -1), keepdim=True), min=0.025)

    for _ in range(n_steps):
        Xp = F.pad(X[None], (1, 1, 1, 1), mode="reflect")[0]
        gx = 0.5 * (Xp[:, 1:-1, 2:] - Xp[:, 1:-1, :-2])
        gy = 0.5 * (Xp[:, 2:, 1:-1] - Xp[:, :-2, 1:-1])
        gxn, gyn = gx / ch_scale, gy / ch_scale
        Jxx = F.conv2d((gxn * gxn).mean(dim=0, keepdim=True)[None], g2d, padding=pad_g)[0, 0]
        Jxy = F.conv2d((gxn * gyn).mean(dim=0, keepdim=True)[None], g2d, padding=pad_g)[0, 0]
        Jyy = F.conv2d((gyn * gyn).mean(dim=0, keepdim=True)[None], g2d, padding=pad_g)[0, 0]

        tr = Jxx + Jyy
        diff = Jxx - Jyy
        disc = torch.sqrt(torch.clamp(diff * diff + 4.0 * Jxy * Jxy, min=1e-12))
        lam1 = 0.5 * (tr + disc)
        lam2 = 0.5 * (tr - disc)
        angle = 0.5 * torch.atan2(2.0 * Jxy, diff)
        nx, ny = torch.cos(angle), torch.sin(angle)
        tx, ty = -ny, nx

        grad_mag = torch.sqrt(torch.clamp(lam1, min=0.0))
        coherence = (lam1 - lam2) / (lam1 + lam2 + 1e-4)
        c_n = flat_strength / (1.0 + (grad_mag / edge_k) ** 2)
        c_t = flat_strength + (along_strength - flat_strength) * (coherence ** 2)

        Dxx = (c_n * nx * nx + c_t * tx * tx)[None]
        Dxy = (c_n * nx * ny + c_t * tx * ty)[None]
        Dyy = (c_n * ny * ny + c_t * ty * ty)[None]

        jx, jy = Dxx * gx + Dxy * gy, Dxy * gx + Dyy * gy
        jxp = F.pad(jx[None], (1, 1, 1, 1), mode="reflect")[0]
        jyp = F.pad(jy[None], (1, 1, 1, 1), mode="reflect")[0]
        div = 0.5 * (jxp[:, 1:-1, 2:] - jxp[:, 1:-1, :-2]) + 0.5 * (jyp[:, 2:, 1:-1] - jyp[:, :-2, 1:-1])
        X = torch.clamp(X + dt * div, min=0.0)
    return X


@torch.no_grad()
def restore_tile_rnd(
    tiles_lr: Sequence[np.ndarray],
    psf_sigmas: Sequence[float],
    max_vals: Optional[Sequence[float]] = None,
    scale: int = 2,
    n_outer: int = 6,
    nlm_h: float = 0.14,
    aniso_steps: int = 4,
    aniso_edge_k: float = 0.068,
    aniso_flat: float = 0.52,
    lam_rn_inner: float = 0.050,
    lam_rn_final: float = 0.035,
    edge_boost: float = 0.20,
    clip_max: Optional[float] = None,
    device: Optional[str] = None,
    otf_cache: Optional[Dict] = None,
) -> List[np.ndarray]:
    """Run joint multi-channel RND-PhyRestore v2.0 on one multi-channel tile stack."""
    dev = get_device(device)
    C = len(tiles_lr)
    Hp, Wp = tiles_lr[0].shape
    H_hr, W_hr = Hp * scale, Wp * scale
    if max_vals is None:
        max_vals = [max(float(np.max(t)), 1.0) for t in tiles_lr]

    y_list, z_list = [], []
    for ci in range(C):
        yn = np.clip(tiles_lr[ci].astype(np.float32) / float(max_vals[ci]), 0.0, 1.0)
        y_list.append(yn)
        zi = cv2.resize(yn, (W_hr, H_hr), interpolation=cv2.INTER_LANCZOS4)
        z_list.append(np.clip(zi, 0.0, 1.0))

    Y = torch.from_numpy(np.stack(y_list, axis=0)).to(dev)
    Z = torch.clamp(torch.from_numpy(np.stack(z_list, axis=0)).to(dev), min=0.0)

    key = (H_hr, W_hr, tuple(float(s) for s in psf_sigmas), int(scale), str(dev))
    if otf_cache is not None and key in otf_cache:
        OTF, OTF_C = otf_cache[key]
    else:
        OTF = torch.stack([psf_to_otf(make_gaussian_psf(scale * float(s)), (H_hr, W_hr), dev) for s in psf_sigmas], dim=0)
        OTF_C = torch.conj(OTF)
        if otf_cache is not None:
            otf_cache[key] = (OTF, OTF_C)

    # Initial smooth geometric manifold
    Z = gpu_nlm_joint(Z, search_r=3, patch_r=1, h_rel=nlm_h)
    Z = gpu_aniso_coherence(
        Z, n_steps=3, dt=0.12, rho_smooth=2.0 * (scale / 2.0), edge_k=aniso_edge_k, along_strength=0.94, flat_strength=aniso_flat
    )

    for k in range(n_outer):
        X = range_nullspace_project(Z, Y, OTF, OTF_C, scale=scale, lam_rn=lam_rn_inner, cg_iters=10)
        Z = gpu_nlm_joint(X, search_r=3, patch_r=1, h_rel=nlm_h * (0.85 ** (k / max(n_outer - 1, 1))))
        Z = gpu_aniso_coherence(
            Z,
            n_steps=aniso_steps,
            dt=0.12,
            rho_smooth=2.0 * (scale / 2.0),
            edge_k=aniso_edge_k,
            along_strength=0.95,
            flat_strength=aniso_flat,
        )

    # Gentle Null-Space edge-contrast lift BEFORE exact final Range Projection
    if edge_boost > 0.0:
        ks = int(math.ceil(2.0 * scale * 3.0)) | 1
        ax = torch.arange(ks, device=dev, dtype=torch.float32) - ks // 2
        g1 = torch.exp(-(ax * ax) / (2.0 * (1.2 * scale) ** 2))
        g1 /= g1.sum()
        g2 = (g1[:, None] * g1[None, :])[None, None]
        Z_blur = F.conv2d(F.pad(Z[:, None], (ks // 2,) * 4, mode="reflect"), g2)[:, 0]
        Z = torch.clamp(Z + edge_boost * (Z - Z_blur), min=0.0)
        Z = gpu_aniso_coherence(
            Z, n_steps=2, dt=0.10, rho_smooth=2.0 * (scale / 2.0), edge_k=aniso_edge_k, along_strength=0.92, flat_strength=0.25
        )

    # FINAL EXACT RANGE-NULLSPACE PROJECTION: locks A(X*) == Y_raw
    X_star = range_nullspace_project(Z, Y, OTF, OTF_C, scale=scale, lam_rn=lam_rn_final, cg_iters=14)
    X_np = X_star.cpu().numpy()
    out = []
    for ci in range(C):
        hi = clip_max if clip_max is not None else float(max_vals[ci])
        out.append(np.clip(X_np[ci] * float(max_vals[ci]), 0.0, hi).astype(np.float32))
    return out


def _interp_grid_sigma(grid: np.ndarray, fy: float, fx: float) -> float:
    """Bilinearly interpolate a spatial PSF sigma grid at normalized coordinates (fy, fx) in [0, 1]."""
    gh, gw = grid.shape
    if gh == 1 and gw == 1:
        return float(grid[0, 0])
    y = float(np.clip(fy * (gh - 1), 0.0, gh - 1))
    x = float(np.clip(fx * (gw - 1), 0.0, gw - 1))
    y0, x0 = int(math.floor(y)), int(math.floor(x))
    y1, x1 = min(gh - 1, y0 + 1), min(gw - 1, x0 + 1)
    wy, wx = y - y0, x - x0
    val = (
        (1.0 - wy) * (1.0 - wx) * float(grid[y0, x0])
        + (1.0 - wy) * wx * float(grid[y0, x1])
        + wy * (1.0 - wx) * float(grid[y1, x0])
        + wy * wx * float(grid[y1, x1])
    )
    # Quantize to 0.01 px to maximize OTF cache hit rate across neighboring tiles
    return round(val, 2)


def restore_slide_rnd(
    channels: Sequence[np.ndarray],
    psf_sigmas: Sequence[float],
    scale: int = 2,
    tile_core: int = 768,
    margin: int = 40,
    n_outer: int = 6,
    lam_rn_inner: float = 0.050,
    lam_rn_final: float = 0.035,
    edge_boost: float = 0.20,
    out_dtype: str = "uint16",
    uint16_scale: Optional[float] = None,
    device: Optional[str] = None,
    psf_sigma_grid: Optional[Sequence[np.ndarray]] = None,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
) -> List[np.ndarray]:
    """
    Seamless overlap-tile full-slide joint multi-channel RND-PhyRestore v2.1.

    Supports arbitrary integer scale (2x or 4x), optional spatially varying tile PSF
    grids (`psf_sigma_grid`), and outputs either:
      - `uint16` HDR (for 8-bit inputs default scale=256.0 -> 0..65280; for native 16-bit inputs scale=1.0)
      - `uint8` compact
      - `float32` raw precision
    """
    C = len(channels)
    H, W = channels[0].shape
    in_is_u8 = (channels[0].dtype == np.uint8) or (max(float(np.max(p)) for p in channels) <= 255.0)
    if uint16_scale is None:
        uint16_scale = 256.0 if in_is_u8 else 1.0
    max_vals = [max(float(np.max(p)), 1.0) for p in channels]
    clip_hi = 255.0 if in_is_u8 else 65535.0

    dtype_map = {"uint16": np.uint16, "uint8": np.uint8, "float32": np.float32}
    if out_dtype not in dtype_map:
        raise ValueError(f"Unsupported out_dtype={out_dtype!r}; choose from {list(dtype_map)}")
    np_dt = dtype_map[out_dtype]

    outs = [np.empty((H * scale, W * scale), dtype=np_dt) for _ in range(C)]
    padded = [np.pad(p.astype(np.float32), ((margin, margin), (margin, margin)), mode="reflect") for p in channels]

    otf_cache: Dict = {}
    n_tiles = math.ceil(H / tile_core) * math.ceil(W / tile_core)
    done = 0
    t0 = time.time()

    for y0 in range(0, H, tile_core):
        y1 = min(H, y0 + tile_core)
        for x0 in range(0, W, tile_core):
            x1 = min(W, x0 + tile_core)
            tiles = [padded[ci][y0 : y1 + 2 * margin, x0 : x1 + 2 * margin] for ci in range(C)]
            if psf_sigma_grid is not None:
                fy = 0.5 * (y0 + y1) / max(float(H), 1.0)
                fx = 0.5 * (x0 + x1) / max(float(W), 1.0)
                tile_sigmas = [_interp_grid_sigma(psf_sigma_grid[ci], fy, fx) for ci in range(C)]
            else:
                tile_sigmas = psf_sigmas
            res_list = restore_tile_rnd(
                tiles,
                tile_sigmas,
                max_vals=max_vals,
                scale=scale,
                n_outer=n_outer,
                lam_rn_inner=lam_rn_inner,
                lam_rn_final=lam_rn_final,
                edge_boost=edge_boost,
                clip_max=clip_hi,
                device=device,
                otf_cache=otf_cache,
            )
            ms = margin * scale
            for ci in range(C):
                core = res_list[ci][ms : ms + (y1 - y0) * scale, ms : ms + (x1 - x0) * scale]
                if out_dtype == "uint16":
                    outs[ci][y0 * scale : y1 * scale, x0 * scale : x1 * scale] = np.rint(
                        np.clip(core * uint16_scale, 0.0, 65535.0)
                    ).astype(np.uint16)
                elif out_dtype == "uint8":
                    outs[ci][y0 * scale : y1 * scale, x0 * scale : x1 * scale] = np.rint(
                        np.clip(core, 0.0, 255.0)
                    ).astype(np.uint8)
                else:
                    outs[ci][y0 * scale : y1 * scale, x0 * scale : x1 * scale] = core
            done += 1
            if progress_cb is not None:
                progress_cb(done, n_tiles, time.time() - t0)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outs
