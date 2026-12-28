"""Joint multi-channel RND restoration with regularized data consistency.

For A = Gaussian blur followed by block averaging, we approximate

    X = clip(Z + A.T @ (A @ A.T + lambda I)^(-1) @ (Y - A @ Z), min=0).

Z combines joint nonlocal means and structure-tensor diffusion. Regularization,
a finite CG solve and clipping all permit residuals. Neither exact photon
conservation nor recovery of unresolved structures is guaranteed.
"""

import errno
import math
import os
import shutil
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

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
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("PSF sigma must be finite and positive")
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
    if ph > H or pw > W:
        raise ValueError("PSF exceeds tile size; use a larger margin or a smaller sigma")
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
    Regularized LR-domain conjugate-gradient correction:
        X* = clip(Z_hr + A^T (A A^T + lam_rn I)^{-1} (Y_lr - A(Z_hr)), min=0)
    """
    if not math.isfinite(lam_rn) or lam_rn < 0:
        raise ValueError("lam_rn must be finite and nonnegative")
    if not isinstance(cg_iters, (int, np.integer)) or cg_iters < 1:
        raise ValueError("cg_iters must be a positive integer")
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


def _validate_inputs(
    images: Sequence[np.ndarray], sigmas: Sequence[float], scale: int, n_outer: int,
    lam_inner: float, lam_final: float, edge_boost: float,
) -> None:
    if not len(images) or len(images) != len(sigmas):
        raise ValueError("Supply one PSF sigma per input channel and at least one channel")
    if not isinstance(scale, (int, np.integer)) or scale not in (2, 4):
        raise ValueError("scale must be 2 or 4")
    if not isinstance(n_outer, (int, np.integer)) or n_outer < 0:
        raise ValueError("n_outer must be a nonnegative integer")
    if not all(math.isfinite(v) and v >= 0 for v in (lam_inner, lam_final, edge_boost)):
        raise ValueError("Regularization and edge boost must be finite and nonnegative")
    if not all(math.isfinite(v) and v > 0 for v in sigmas):
        raise ValueError("PSF sigmas must be finite and positive")
    for img in images:
        if not isinstance(img, np.ndarray) or img.ndim != 2 or not img.size:
            raise ValueError("Each channel must be a nonempty 2D array")
        if img.shape != images[0].shape or img.dtype != images[0].dtype:
            raise ValueError("Input channels must share one shape and dtype")
        if img.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
            raise ValueError("Supported input dtypes: uint8, uint16, float32, float64")


def _channel_maximum(img: np.ndarray) -> float:
    value = float(np.max(img))
    if img.dtype.kind == "f" and (not math.isfinite(value) or value > np.finfo(np.float32).max
                                  or float(np.min(img)) < 0):
        raise ValueError("Float input must have finite nonnegative values in float32 range")
    return max(value, 1.0)


def _tile_with_margin(
    img: np.ndarray, y0: int, y1: int, x0: int, x1: int, margin: int,
) -> np.ndarray:
    """Read only the local halo. Reflect at the image boundary, not the tile seam."""
    h, w = img.shape
    ya, yb = y0 - margin, y1 + margin
    xa, xb = x0 - margin, x1 + margin
    crop = img[max(0, ya):min(h, yb), max(0, xa):min(w, xb)]
    if ya >= 0 and xa >= 0 and yb <= h and xb <= w:
        return crop
    pad = ((max(0, -ya), max(0, yb - h)), (max(0, -xa), max(0, xb - w)))
    return np.pad(crop, pad, mode="reflect")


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
    """Restore a tile. The optional cache is dedicated to one most recent OTF stack."""
    _validate_inputs(tiles_lr, psf_sigmas, scale, n_outer, lam_rn_inner, lam_rn_final, edge_boost)
    if clip_max is not None and (not math.isfinite(clip_max) or clip_max <= 0):
        raise ValueError("clip_max must be finite and positive")
    dev = get_device(device)
    C = len(tiles_lr)
    Hp, Wp = tiles_lr[0].shape
    H_hr, W_hr = Hp * scale, Wp * scale
    if min(Hp, Wp) < 3 or any((max(7, math.ceil(scale * s * 6) | 1)) > min(H_hr, W_hr)
                                  for s in psf_sigmas):
        raise ValueError("Tile too small for PSF or smoothing; increase margin")
    if max_vals is None:
        max_vals = [_channel_maximum(t) for t in tiles_lr]
    elif len(max_vals) != C or not all(math.isfinite(v) and v > 0 for v in max_vals):
        raise ValueError("max_vals needs one positive finite value per channel")

    y_list, z_list = [], []
    for ci in range(C):
        yn = np.clip(tiles_lr[ci].astype(np.float32, copy=False) / float(max_vals[ci]), 0.0, 1.0)
        y_list.append(yn)
        zi = cv2.resize(yn, (W_hr, H_hr), interpolation=cv2.INTER_LANCZOS4)
        z_list.append(np.clip(zi, 0.0, 1.0))

    Y = torch.from_numpy(np.stack(y_list, axis=0)).to(dev)
    Z = torch.clamp(torch.from_numpy(np.stack(z_list, axis=0)).to(dev), min=0.0)

    key = (H_hr, W_hr, tuple(float(s) for s in psf_sigmas), int(scale), str(dev))
    if otf_cache is not None and key in otf_cache:
        OTF, OTF_C = otf_cache[key]
    else:
        # A spatially varying slide may otherwise retain a different full FFT stack
        # for every tile. Evict before allocating the next stack, including on GPU.
        if otf_cache is not None:
            otf_cache.clear()
        OTF = torch.empty((C, H_hr, W_hr // 2 + 1), device=dev, dtype=torch.complex64)
        for ci, sigma in enumerate(psf_sigmas):
            OTF[ci] = psf_to_otf(make_gaussian_psf(scale * float(sigma)), (H_hr, W_hr), dev)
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

    # Edge contrast lift before the final regularized correction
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

    # Reduce forward residuals before clipping and output quantization.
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
    # Calibration reports one estimate per cell, at its centre.
    y = float(np.clip(fy * gh - 0.5, 0.0, gh - 1))
    x = float(np.clip(fx * gw - 0.5, 0.0, gw - 1))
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


def _reserve_output_files(directory, count, plane_bytes, rollback):
    """Create private files exclusively and reserve space before any tile is computed."""
    if not os.fspath(directory):
        raise ValueError("output_dir must be a nonempty directory path")
    root = Path(directory).absolute()
    root.mkdir(parents=True, exist_ok=True)
    total = plane_bytes * count
    free = shutil.disk_usage(root).free
    if free < total:
        raise OSError(errno.ENOSPC, f"Restoration outputs require {total} bytes, only {free} free", str(root))

    paths = []
    for idx in range(count):
        with tempfile.NamedTemporaryFile(
            dir=root, prefix=f"trueslide-{idx:03d}-", suffix=".raw", delete=False
        ) as handle:
            path = Path(handle.name)
            rollback.callback(path.unlink, missing_ok=True)
            paths.append(path)
            # Avoid late SIGBUS on filesystems that support real block reservation.
            # Other filesystems still receive the free-space check and file sizing.
            if hasattr(os, "posix_fallocate"):
                try:
                    os.posix_fallocate(handle.fileno(), 0, plane_bytes)
                    continue
                except OSError as exc:
                    if exc.errno not in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL):
                        raise
            handle.truncate(plane_bytes)
    return paths


def _map_planes(paths, shape, dtype, offset, cleanup):
    planes = []
    for path in paths:
        plane = np.memmap(path, dtype=dtype, mode="r+", shape=shape, offset=offset)
        cleanup.callback(plane._mmap.close)
        planes.append(plane)
    return planes


def close_restoration_maps(outputs: Sequence[np.ndarray]) -> None:
    """Release disk-backed outputs after the last consumer; ordinary arrays are ignored.

    Call only on the original list returned by restore_slide_rnd, after all views have
    been released. The files stay on disk for the caller or TemporaryDirectory to own.
    """
    active = [p for p in outputs if isinstance(p, np.memmap) and not p._mmap.closed]
    with ExitStack() as to_close:
        # Register every close first, so even an I/O error cannot leak later maps.
        for plane in active:
            to_close.callback(plane._mmap.close)
        for plane in active:
            plane.flush()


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
    output_dir: Optional[Union[str, os.PathLike]] = None,
) -> List[np.ndarray]:
    """
    Overlap-tile joint restoration of same-dtype fluorescence channels.

    Supports integer scale (2x or 4x), optional spatially varying tile PSF
    grids (`psf_sigma_grid`), and outputs either:
      - `uint16` HDR (for 8-bit inputs default scale=256.0 -> 0..65280; for native 16-bit inputs scale=1.0)
      - `uint8` compact (native uint16 divided by 256, then rounded and clipped)
      - `float32` raw units
    Floating inputs use their raw units. No image extrema are used to infer bit depth.

    output_dir=None keeps normal arrays in RAM. Otherwise each returned array is
    an np.memmap backed by a new raw C-order file under output_dir. Only one
    horizontal strip is mapped while writing. Inputs and per-tile solver buffers
    still use RAM. File paths are in plane.filename. Use close_restoration_maps
    after consuming the outputs and before deleting their directory. The caller
    owns successful files. Failed calls remove only their own newly created files.
    """
    _validate_inputs(channels, psf_sigmas, scale, n_outer, lam_rn_inner, lam_rn_final, edge_boost)
    if not isinstance(tile_core, (int, np.integer)) or tile_core < 1:
        raise ValueError("tile_core must be a positive integer")
    if not isinstance(margin, (int, np.integer)) or margin < 0:
        raise ValueError("margin must be a nonnegative integer")
    tile_core, margin, scale = int(tile_core), int(margin), int(scale)
    C = len(channels)
    H, W = channels[0].shape
    if psf_sigma_grid is not None:
        if len(psf_sigma_grid) != C:
            raise ValueError("Supply one sigma grid per channel")
        for grid in psf_sigma_grid:
            if (not isinstance(grid, np.ndarray) or grid.ndim != 2 or not grid.size
                    or not np.isfinite(grid).all() or np.any(grid <= 0)):
                raise ValueError("Each sigma grid must be 2D, nonempty, finite and positive")
    in_dtype = channels[0].dtype
    if uint16_scale is None:
        uint16_scale = 256.0 if in_dtype == np.uint8 else 1.0
    elif not math.isfinite(uint16_scale) or uint16_scale <= 0:
        raise ValueError("uint16_scale must be finite and positive")
    uint8_scale = 1.0 / 256.0 if in_dtype == np.uint16 else 1.0
    max_vals = [_channel_maximum(p) for p in channels]
    clip_hi = float(np.iinfo(in_dtype).max) if in_dtype.kind == "u" else None

    dtype_map = {"uint16": np.uint16, "uint8": np.uint8, "float32": np.float32}
    if not isinstance(out_dtype, str) or out_dtype not in dtype_map:
        raise ValueError(f"Unsupported out_dtype={out_dtype!r}; choose from {list(dtype_map)}")
    np_dt = dtype_map[out_dtype]

    output_shape = (H * scale, W * scale)
    row_bytes = output_shape[1] * np.dtype(np_dt).itemsize

    otf_cache: Dict = {}
    n_tiles = math.ceil(H / tile_core) * math.ceil(W / tile_core)
    done = 0
    t0 = time.time()

    with ExitStack() as rollback:
        if output_dir is None:
            outs = [np.empty(output_shape, dtype=np_dt) for _ in range(C)]
            paths = []
        else:
            paths = _reserve_output_files(output_dir, C, row_bytes * output_shape[0], rollback)
        for y0 in range(0, H, tile_core):
            y1 = min(H, y0 + tile_core)
            with ExitStack() as band_cleanup:
                if paths:
                    band = _map_planes(
                        paths, ((y1 - y0) * scale, W * scale), np_dt, y0 * scale * row_bytes,
                        band_cleanup,
                    )
                else:
                    band = [plane[y0 * scale : y1 * scale] for plane in outs]
                for x0 in range(0, W, tile_core):
                    x1 = min(W, x0 + tile_core)
                    tiles = [_tile_with_margin(img, y0, y1, x0, x1, margin) for img in channels]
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
                            band[ci][:, x0 * scale : x1 * scale] = np.rint(
                                np.clip(core * uint16_scale, 0.0, 65535.0)
                            ).astype(np.uint16)
                        elif out_dtype == "uint8":
                            band[ci][:, x0 * scale : x1 * scale] = np.rint(
                                np.clip(core * uint8_scale, 0.0, 255.0)
                            ).astype(np.uint8)
                        else:
                            band[ci][:, x0 * scale : x1 * scale] = core
                    del core, res_list, tiles
                    done += 1
                    if progress_cb is not None:
                        progress_cb(done, n_tiles, time.time() - t0)
                if paths:
                    for plane in band:
                        plane.flush()
        if paths:
            outs = _map_planes(paths, output_shape, np_dt, 0, rollback)
        rollback.pop_all()  # Ownership of completed files passes to the caller.
        return outs
