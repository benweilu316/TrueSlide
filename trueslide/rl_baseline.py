"""
Sub-pixel 2x RL-TV-Hessian Deconvolution Baseline (v1.0 engine).
Kept for reproducible ablation benchmarks against RND-PhyRestore v2.0.
"""

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .rnd_restore import get_device, make_gaussian_psf, psf_to_otf


def _tv_div(u: torch.Tensor, eps: float = 2e-3) -> torch.Tensor:
    ux = torch.diff(u, dim=1, append=u[:, -1:])
    uy = torch.diff(u, dim=0, append=u[-1:, :])
    norm = torch.sqrt(ux * ux + uy * uy + eps * eps)
    div_x = torch.diff(ux / norm, dim=1, prepend=(ux / norm)[:, :1])
    div_y = torch.diff(uy / norm, dim=0, prepend=(uy / norm)[:1, :])
    return div_x + div_y


def _hessian_reg(u: torch.Tensor, eps: float = 2e-3) -> torch.Tensor:
    """2nd-order Hessian continuity regularizer preventing nuclear hollowing."""
    u_pad = F.pad(u[None, None], (1, 1, 1, 1), mode="reflect")[0, 0]
    uxx = u_pad[1:-1, 2:] - 2.0 * u_pad[1:-1, 1:-1] + u_pad[1:-1, :-2]
    uyy = u_pad[2:, 1:-1] - 2.0 * u_pad[1:-1, 1:-1] + u_pad[:-2, 1:-1]
    uxy = 0.25 * (u_pad[2:, 2:] - u_pad[2:, :-2] - u_pad[:-2, 2:] + u_pad[:-2, :-2])
    hnorm = torch.sqrt(uxx * uxx + uyy * uyy + 2.0 * uxy * uxy + eps * eps)
    p_xx = F.pad((uxx / hnorm)[None, None], (1, 1, 1, 1), mode="reflect")[0, 0]
    p_yy = F.pad((uyy / hnorm)[None, None], (1, 1, 1, 1), mode="reflect")[0, 0]
    p_xy = F.pad((uxy / hnorm)[None, None], (1, 1, 1, 1), mode="reflect")[0, 0]
    dxx = p_xx[1:-1, 2:] - 2.0 * p_xx[1:-1, 1:-1] + p_xx[1:-1, :-2]
    dyy = p_yy[2:, 1:-1] - 2.0 * p_yy[1:-1, 1:-1] + p_yy[:-2, 1:-1]
    dxy = 0.25 * (p_xy[2:, 2:] - p_xy[2:, :-2] - p_xy[:-2, 2:] + p_xy[:-2, :-2])
    return dxx + dyy + 2.0 * dxy


@torch.no_grad()
def _rl_tile_2x(
    tile_lr: np.ndarray,
    sigma_lr: float = 0.80,
    n_iter: int = 10,
    lam_tv: float = 0.003,
    lam_hess: float = 0.002,
    mx_global: float = 255.0,
    device: Optional[str] = None,
) -> np.ndarray:
    dev = get_device(device)
    H, W = tile_lr.shape
    H2, W2 = H * 2, W * 2
    y_np = np.clip(tile_lr.astype(np.float32) / mx_global, 0.0, 1.0)
    x_init = np.clip(cv2.resize(y_np, (W2, H2), interpolation=cv2.INTER_LANCZOS4), 1e-4, 1.0)
    y_t = torch.from_numpy(y_np).to(dev)
    x = torch.from_numpy(x_init).to(dev)

    psf_hr = make_gaussian_psf(max(0.6, 2.0 * sigma_lr))
    otf_hr = psf_to_otf(psf_hr, (H2, W2), dev)
    otf_hr_conj = torch.conj(otf_hr)

    for _ in range(n_iter):
        blurred_hr = torch.fft.irfft2(torch.fft.rfft2(x) * otf_hr, s=(H2, W2))
        pred_lr = F.avg_pool2d(blurred_hr[None, None], kernel_size=2, stride=2)[0, 0]
        ratio_lr = y_t / torch.clamp(pred_lr, min=1e-6)
        ratio_hr = ratio_lr.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
        bp_hr = torch.fft.irfft2(torch.fft.rfft2(ratio_hr) * otf_hr_conj, s=(H2, W2))
        reg = torch.zeros_like(x)
        if lam_tv > 0:
            reg = reg - lam_tv * _tv_div(x, eps=2e-3)
        if lam_hess > 0:
            reg = reg + lam_hess * _hessian_reg(x, eps=2e-3)
        denom = torch.clamp(1.0 + reg, min=0.5, max=2.0)
        x = torch.clamp(x * bp_hr / denom, min=0.0)

    return np.clip((x * mx_global).cpu().numpy(), 0.0, mx_global).astype(np.float32)


def restore_channel_rl_tv_hessian(
    img_lr: np.ndarray,
    sigma_lr: float = 0.80,
    n_iter: int = 10,
    lam_tv: float = 0.003,
    lam_hess: float = 0.002,
    tile_core: int = 1024,
    margin: int = 48,
    device: Optional[str] = None,
) -> np.ndarray:
    """Seamless overlap-tile Sub-pixel 2x RL-TV-Hessian reconstruction (float32)."""
    img_f = np.asarray(img_lr, dtype=np.float32)
    H, W = img_f.shape
    mx_global = max(float(img_f.max()), 1.0)
    out_2x = np.empty((H * 2, W * 2), dtype=np.float32)
    padded = np.pad(img_f, ((margin, margin), (margin, margin)), mode="reflect")
    for y0 in range(0, H, tile_core):
        y1 = min(H, y0 + tile_core)
        for x0 in range(0, W, tile_core):
            x1 = min(W, x0 + tile_core)
            tile = padded[y0 : y1 + 2 * margin, x0 : x1 + 2 * margin]
            res2 = _rl_tile_2x(
                tile,
                sigma_lr=sigma_lr,
                n_iter=n_iter,
                lam_tv=lam_tv,
                lam_hess=lam_hess,
                mx_global=mx_global,
                device=device,
            )
            m2 = margin * 2
            out_2x[y0 * 2 : y1 * 2, x0 * 2 : x1 * 2] = res2[m2 : m2 + (y1 - y0) * 2, m2 : m2 + (x1 - x0) * 2]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_2x
