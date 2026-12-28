"""Physical consistency checks for matched fluorescence images.

A PASS is limited to the measured quantities and thresholds. It cannot
certify the authenticity of information absent from the raw acquisition.
"""

import datetime
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, label, find_objects

from .audit import single_cell_fidelity_audit
from .psf_calib import calibrate_channel_psf
from .rnd_restore import (
    _adjoint_op,
    _forward_op,
    get_device,
    make_gaussian_psf,
    psf_to_otf,
)


DEFAULT_VERIFY_THRESHOLDS = {
    # 1. Global SQUIRREL & Flux
    "rsp_pass": 0.985,
    "rsp_fail": 0.960,
    "nrmse_rse_pass_pct": 4.2,
    "nrmse_rse_fail_pct": 8.0,
    "flux_pass_pct": 2.5,
    "flux_fail_pct": 8.0,
    "affine_alpha_pass": (0.88, 1.12),
    "affine_alpha_fail": (0.75, 1.30),
    # 2. Local Cell-Scale Forgery Hotspot (catches even 1-2 sparse fake/erased cells!)
    "local_blob_rel_warn_pct": 11.5,
    "local_blob_rel_fail_pct": 16.0,
    "local_blob_z_warn": 6.5,
    "local_blob_z_fail": 8.0,
    "local_min_rsp_warn": 0.94,
    "local_min_rsp_fail": 0.89,
    # 3. Orthogonal Nullspace & Incoherent Sub-Pixel Hallucination Gate
    #    - `nullspace_ratio`: total (I - A^+A) AC energy (thin legitimate membranes reach ~0.25-0.34)
    #    - `incoherent_hf_ratio`: unexplainable sub-pixel checkerboard / AI pseudo-texture energy
    "nullspace_ratio_warn": 0.42,
    "nullspace_ratio_fail": 0.50,
    "incoherent_hf_warn": 0.14,
    "incoherent_hf_fail": 0.22,
    "sharpness_gain_warn": 5.5,
    "sharpness_gain_fail": 8.5,
    # 4. Single-Cell Nuclear Fidelity
    "single_cell_r_warn": 0.985,
    "single_cell_r_fail": 0.960,
    "hollow_delta_warn_pct": 9.5,
    "hollow_delta_fail_pct": 16.0,
    "centroid_shift_warn_px": 0.75,
    "centroid_shift_fail_px": 1.35,
}


def _thresholds(options):
    """Normalize scalar types for strict JSON reports and reject invalid limits."""
    result = DEFAULT_VERIFY_THRESHOLDS.copy()
    for key, value in (options or {}).items():
        if isinstance(result.get(key), tuple):
            lo, hi = map(float, value)
            if not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError(f"Invalid threshold bounds for {key}")
            result[key] = (lo, hi)
        else:
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite threshold for {key}")
            result[key] = value
    return result


def _gradient_energy(pixels, core):
    gx = cv2.Sobel(pixels, cv2.CV_32F, 1, 0, ksize=3)[core]
    gy = cv2.Sobel(pixels, cv2.CV_32F, 0, 1, ksize=3)[core]
    return float(np.sum(gx * gx + gy * gy, dtype=np.float64))


def _sharpness_gain(raw, candidate, scale, divisor, tile_hr=1024):
    """Global Tenengrad with bounded buffers and exact integer resize phase.

    A five-native-pixel halo covers the Lanczos4 support and the Sobel
    stencil. External borders still use the full image's boundary rules.
    """
    h, w = raw.shape
    step = max(1, tile_hr // scale)
    energy = baseline = 0.0
    for y in range(0, h, step):
        for x in range(0, w, step):
            ya, xa = max(y-5, 0), max(x-5, 0)
            yb, xb = min(y+step+5, h), min(x+step+5, w)
            region = np.s_[ya*scale:yb*scale, xa*scale:xb*scale]
            core = np.s_[(y-ya)*scale:(min(y+step,h)-ya)*scale,
                         (x-xa)*scale:(min(x+step,w)-xa)*scale]
            small = np.asarray(raw[ya:yb, xa:xb], dtype=np.float32)
            ref = (cv2.resize(small, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
                   if scale > 1 else small)
            baseline += _gradient_energy(ref, core)
            del ref
            energy += _gradient_energy(_normalized(candidate[region], divisor), core)
    return energy / max(baseline, 1e-6 * candidate.size)


def _normalized(image, divisor):
    values = np.asarray(image, dtype=np.float32)
    return values if divisor == 1.0 else values / divisor


def _infer_intensity_scale(raw_lr: np.ndarray, cand_hr: np.ndarray, intensity_scale: Optional[float] = None) -> float:
    """Infer bit-depth scaling divisor (e.g., 256.0 for uint8 -> TrueSlide uint16 HDR)."""
    if intensity_scale is not None:
        if not np.isfinite(intensity_scale) or intensity_scale <= 0:
            raise ValueError("intensity_scale must be positive and finite")
        return float(intensity_scale)
    if raw_lr.dtype == np.uint8 and cand_hr.dtype == np.uint16:
        return 256.0
    if raw_lr.dtype == np.uint16 and cand_hr.dtype == np.uint8:
        return 1.0 / 256.0
    return 1.0


def _infer_spatial_scale(raw_lr: np.ndarray, cand_hr: np.ndarray, scale: Optional[int] = None) -> int:
    H, W = raw_lr.shape
    Hc, Wc = cand_hr.shape
    if scale is not None:
        if scale not in (1, 2, 4):
            raise ValueError('scale must be 1, 2, or 4')
        s = int(scale)
        if Hc != H * s or Wc != W * s:
            raise ValueError(f"Shape mismatch for scale={s}: raw=({H},{W}) vs candidate=({Hc},{Wc})")
        return s
    if Hc % H == 0 and Wc % W == 0 and (Hc // H) == (Wc // W) and (Hc // H) in (1, 2, 4):
        return int(Hc // H)
    raise ValueError(
        f"Cannot infer integer spatial scale (1, 2, or 4) from raw=({H},{W}) and candidate=({Hc},{Wc})"
    )


@torch.no_grad()
def compute_nullspace_decomposition(
    raw_lr: np.ndarray,
    cand_hr: np.ndarray,
    psf_sigma_lr: float,
    scale: int = 2,
    lam_rn: Optional[float] = None,
    cg_iters: int = 16,
    device: Optional[str] = None,
) -> Dict:
    """
    Regularized range and residual decomposition of a candidate image X_cand:
        X_range_self = A^+ A(X_cand)         (observable component of candidate)
        X_null       = X_cand - X_range_self (unobservable high-frequency nullspace component)
        X_null_hf    = X_null - G_0.9(X_null)(incoherent sub-pixel oscillation / AI texture)
        X_range_viol = A^+(Y_LR - A(X_cand)) (physics violation against raw measurement)

    Computes pixel-wise `physics_lock_map`, `nullspace_uncertainty_map`, and
    `range_violation_map`, plus scalar `nullspace_energy_ratio` and
    `incoherent_null_hf_ratio`.
    """
    # Detector averages over scale**2 samples. A A* has DC gain 1/scale**2.
    # Keep regularization relative to that gain fixed across 2x and 4x.
    if scale not in (1,2,4) or cand_hr.shape != tuple(d*scale for d in raw_lr.shape):
        raise ValueError("Invalid sampling grid")
    if lam_rn is None:
        lam_rn = 0.1 / scale**2
    if not math.isfinite(lam_rn) or lam_rn < 0:
        raise ValueError("Regularization must be finite and nonnegative")
    dev = get_device(device)
    H, W = raw_lr.shape
    H_hr, W_hr = H * scale, W * scale
    norm_s = max(float(np.max(raw_lr)), 1.0)

    if scale == 1:
        # On the native sampling grid the forward comparison is identity.
        # Blurring an already observed image a second time confounds its own
        # high frequencies with invented sub-pixel information.
        x_range_np = np.asarray(cand_hr, dtype=np.float32)
        ax_np = x_range_np
        x_null_np = np.zeros_like(x_range_np)
        x_viol_np = np.subtract(raw_lr, x_range_np, dtype=np.float32)
    else:
        Y_t = torch.from_numpy((raw_lr.astype(np.float32) / norm_s)[None]).to(dev)
        X_t = torch.from_numpy((cand_hr.astype(np.float32) / norm_s)[None]).to(dev)

        psf_hr = make_gaussian_psf(max(0.25, scale * float(psf_sigma_lr)))
        OTF = psf_to_otf(psf_hr, (H_hr, W_hr), dev)[None]
        OTF_C = torch.conj(OTF)

        AX_t = _forward_op(X_t, OTF, scale=scale)
        # The circular PSF and aligned, non-overlapping detector bins make
        # A A* translation invariant on the LR lattice. One impulse therefore
        # gives the exact LR convolution kernel. Reuse it for both CG solves
        # instead of repeating two HR FFT convolutions at every iteration.
        unit = torch.zeros_like(AX_t)
        unit[..., 0, 0] = 1.0
        kernel = _forward_op(_adjoint_op(unit, OTF_C, scale=scale), OTF, scale=scale)
        transfer = torch.fft.rfft2(kernel)
        residual = torch.cat([AX_t, Y_t - AX_t], dim=0)
        direction = residual.clone()
        solution = torch.zeros_like(direction)
        rr = torch.sum(residual.square(), dim=(-2, -1), keepdim=True)
        for _ in range(cg_iters):
            applied = torch.fft.irfft2(torch.fft.rfft2(direction) * transfer, s=(H, W))
            applied.add_(direction, alpha=lam_rn)
            denom = torch.sum(direction * applied, dim=(-2, -1), keepdim=True)
            alpha = rr / denom.clamp_min(1e-12)
            solution.add_(alpha * direction)
            residual.sub_(alpha * applied)
            prev_rr = rr
            rr = torch.sum(residual.square(), dim=(-2, -1), keepdim=True)
            direction = residual + (rr / prev_rr.clamp_min(1e-12)) * direction
        X_range_self = _adjoint_op(solution[:1], OTF_C, scale=scale)
        X_null = X_t - X_range_self
        X_range_viol = _adjoint_op(solution[1:], OTF_C, scale=scale)
        del unit, kernel, transfer, residual, direction, solution, X_t, OTF, OTF_C

        ax_np = (AX_t[0].cpu().numpy()) * norm_s
        x_range_np = (X_range_self[0].cpu().numpy()) * norm_s
        x_null_np = (X_null[0].cpu().numpy()) * norm_s
        x_viol_np = (X_range_viol[0].cpu().numpy()) * norm_s

        del X_range_self, X_null, X_range_viol

    # Separate incoherent sub-pixel oscillations (checkerboard / GAN pseudo-texture / ringing)
    # from smooth coherent biological contour refinement
    x_null_hf = x_null_np - gaussian_filter(x_null_np, sigma=0.95)

    # Local energy maps
    loc_sig = float(max(1.5, 1.5 * scale))
    e_range = gaussian_filter(x_range_np * x_range_np, sigma=loc_sig)
    e_null = gaussian_filter(x_null_np * x_null_np, sigma=loc_sig)
    e_viol = gaussian_filter(x_viol_np * x_viol_np, sigma=loc_sig)
    floor_e = (0.04 * norm_s) ** 2
    physics_lock_map = np.clip((e_range + floor_e) / (e_range + e_null + e_viol + floor_e), 0.0, 1.0).astype(np.float32)
    nullspace_uncertainty_map = (np.sqrt(np.maximum(e_null, 0.0)) / norm_s).astype(np.float32)
    range_violation_map = (np.abs(x_viol_np) / norm_s).astype(np.float32)

    del e_range, e_null, e_viol, x_viol_np
    pad = _score_rim(H, W, scale)
    sl = (slice(pad, H_hr - pad), slice(pad, W_hr - pad)) if pad > 0 else (slice(None), slice(None))
    xr_c = x_range_np[sl]
    xn_c = x_null_np[sl]
    xhf_c = x_null_hf[sl]

    xr_ac = xr_c - float(np.mean(xr_c))
    xn_ac = xn_c - float(np.mean(xn_c))
    ac_tot = max(math.sqrt(np.mean(xr_ac * xr_ac) + np.mean(xn_ac * xn_ac)), 1e-6)
    null_energy_ratio = float(math.sqrt(np.mean(xn_ac * xn_ac)) / ac_tot)
    incoherent_hf_ratio = float(
        math.sqrt(np.mean(xhf_c * xhf_c)) / max(float(np.std(xr_c)), 0.05 * norm_s, 1.0)
    )
    mean_lock = float(np.mean(physics_lock_map[sl]))
    p05_lock = float(np.percentile(physics_lock_map[sl], 5.0))
    null_p99_rel = float(np.percentile(nullspace_uncertainty_map[sl], 99.0))

    return {
        "forward_proj_lr": ax_np.astype(np.float32),
        "physics_lock_map": physics_lock_map,
        "nullspace_uncertainty_map": nullspace_uncertainty_map,
        "range_violation_map": range_violation_map,
        "nullspace_energy_ratio": round(null_energy_ratio, 5),
        "incoherent_null_hf_ratio": round(incoherent_hf_ratio, 5),
        "physics_lock_mean": round(mean_lock, 5),
        "physics_lock_p05": round(p05_lock, 5),
        "nullspace_p99_rel": round(null_p99_rel, 5),
    }


def _tile_starts(length: int, window: int) -> List[int]:
    """Distribute overlapping windows uniformly, including the far edge."""
    if length <= window:
        return [0]
    n = math.ceil((length - window) / (window * 0.75))
    return np.rint(np.linspace(0, length - window, n + 1)).astype(int).tolist()


def _score_rim(height, width, scale):
    return min(8 * scale, height * scale // 10, width * scale // 10)


def _covered_length(starts, size, scale, pad):
    """Union of the scored (rim-excluded) half-open intervals, in HR pixels."""
    covered = end = 0
    for start in starts:
        left = start * scale + pad
        right = (start + size) * scale - pad
        covered += max(0, right - max(end, left))
        end = max(end, right)
    return covered


def _scan_tiles(raw, candidate, sigma, scale, device, thresholds, divisor=1.0, hotspot=None):
    """Retain only the most concerning window's maps, plus small per-tile records."""
    height, width = raw.shape
    wh, ww = (height, width) if max(height, width) <= 1024 else (min(512, height), min(512, width))
    rows, cols = _tile_starts(height, wh), _tile_starts(width, ww)
    pad = _score_rim(wh, ww, scale)
    effective = (_covered_length(rows, wh, scale, pad)
                 * _covered_length(cols, ww, scale, pad))
    tiles, selected, score = [], None, (-1, -1.)
    hotspot_roi, best_margin = None, -1
    for y in rows:
        for x in cols:
            roi = [x, y, ww, wh]
            part = compute_nullspace_decomposition(
                raw[y:y+wh, x:x+ww],
                _normalized(candidate[y*scale:(y+wh)*scale, x*scale:(x+ww)*scale], divisor),
                sigma, scale=scale, device=device)
            hf = part["incoherent_null_hf_ratio"]
            ratio = part["nullspace_energy_ratio"]
            if not np.isfinite([hf, ratio, part["physics_lock_mean"]]).all():
                raise ValueError("Non-finite verification result")
            rect = [x*scale+pad, y*scale+pad, ww*scale-2*pad, wh*scale-2*pad]
            tiles.append(dict(roi=roi, score_roi_hr=rect, hf=hf, null_ratio=ratio, lock_mean=part["physics_lock_mean"]))
            margin = -1
            if hotspot is not None:
                px, py = hotspot
                margin = min(px-x, x+ww-1-px, py-y, y+wh-1-py)
                if margin > best_margin:
                    best_margin, hotspot_roi = margin, roi
            rank = max(hf / max(thresholds["incoherent_hf_fail"], 1e-12),
                       ratio / max(thresholds["nullspace_ratio_fail"], 1e-12))
            # Keep the strongest failing HF/ratio window. Otherwise show
            # the residual peak with the greatest context around it.
            key = (2, rank) if rank > 1 else ((1, margin) if margin >= 0 else (0, rank))
            if key > score:
                selected, score, selected_roi = part, key, roi
            del part
    return selected, selected_roi, {
        "image_shape_yx": [height, width],
        "grid_yx": [len(rows), len(cols)],
        "n_windows": len(tiles),
        "window_footprint_fraction": 1.0,
        "effective_coverage_fraction": effective / candidate.size,
        "effective_pixels_hr": effective,
        "total_pixels_hr": int(candidate.size),
        "hotspot_roi": hotspot_roi,
        "note": "Overlapping windows cover the input. Scalar scores exclude a rim in each window.",
        "display_roi": selected_roi,
        "max_hf_roi": max(tiles, key=lambda t:t["hf"])["roi"],
        "max_null_ratio_roi": max(tiles, key=lambda t:t["null_ratio"])["roi"],
        "windows": tiles,
    }


def _interpolation_controls(raw, scan, scale, sigma, device, thresholds):
    """Evaluate the same high-frequency gates on a reference interpolation.

    A fail remains actionable if any failing window exceeds its matched
    interpolation. Otherwise that metric is inconclusive (WARN), never PASS.
    Other checks remain independent. Avoid computing controls for unflagged tiles.
    """
    excess = {"hf": False, "null_ratio": False}
    limits = {"hf": thresholds["incoherent_hf_fail"],
              "null_ratio": thresholds["nullspace_ratio_fail"]}
    for row in scan["windows"]:
        if scale == 1 or not any(row[k] > v for k, v in limits.items()):
            continue
        x, y, w, h = row["roi"]
        # Copy a halo so interpolation at interior tile edges has full support.
        x0, y0 = max(x-4,0), max(y-4,0)
        data = np.asarray(raw[y0:y+h+4,x0:x+w+4], dtype=np.float32)
        up = cv2.resize(data,None,fx=scale,fy=scale,interpolation=cv2.INTER_LANCZOS4)
        np.maximum(up,0,out=up)
        reference = compute_nullspace_decomposition(
            raw[y:y+h,x:x+w], up[(y-y0)*scale:(y-y0+h)*scale,(x-x0)*scale:(x-x0+w)*scale],
            sigma,scale=scale,device=device)
        control = {"hf":reference["incoherent_null_hf_ratio"],
                   "null_ratio":reference["nullspace_energy_ratio"]}
        row["lanczos_control"] = control
        for k,limit in limits.items():
            if row[k] > limit and row[k] > control[k]:
                excess[k] = True
        del reference, up
    return excess


def _check_image(arr, name):
    if arr.ndim != 2 or min(arr.shape) < 16:
        raise ValueError(f"{name} must be a 2-D image at least 16 pixels per side")
    if arr.dtype.kind not in "iuf" or (arr.dtype.kind != "u" and np.min(arr) < 0) or (
            arr.dtype.kind == "f" and any(not np.isfinite(arr[i:i+256]).all()
                                           for i in range(0, arr.shape[0], 256))):
        raise ValueError(f"{name} must have finite, nonnegative intensities")


def verify_channel_restoration(
    raw_lr: np.ndarray,
    cand_hr: np.ndarray,
    psf_sigma_lr: Optional[float] = None,
    scale: Optional[int] = None,
    intensity_scale: Optional[float] = None,
    thresholds: Optional[Dict] = None,
    device: Optional[str] = None,
    return_maps: bool = True,
) -> Tuple[Dict, Dict]:
    """
    Check physical consistency for a single channel.

    Returns:
        (metrics_and_verdict_dict, spatial_maps_dict)
    """
    thr = _thresholds(thresholds)

    _check_image(raw_lr, "raw")
    _check_image(cand_hr, "candidate")
    if psf_sigma_lr is not None and (not np.isfinite(psf_sigma_lr) or psf_sigma_lr <= 0):
        raise ValueError("PSF sigma must be positive and finite")
    s = _infer_spatial_scale(raw_lr, cand_hr, scale=scale)
    i_div = _infer_intensity_scale(raw_lr, cand_hr, intensity_scale=intensity_scale)

    H, W = raw_lr.shape

    psf_diag = None
    if psf_sigma_lr is None:
        psf_diag = calibrate_channel_psf(raw_lr, scale=max(s, 2))
        sigma_use = float(psf_diag["sigma_applied"])
    else:
        sigma_use = float(psf_sigma_lr)

    # 1. Global photon flux conservation
    flux_o = float(raw_lr.mean(dtype=np.float64))
    flux_c = float(cand_hr.mean(dtype=np.float64)) / i_div
    flux_err_pct = (flux_c - flux_o) / max(flux_o, 1e-6) * 100.0

    bg_p10, fg_p995 = np.percentile(raw_lr, [10.0, 99.5]).tolist()
    dyn_range = max(fg_p995 - bg_p10, float(np.std(raw_lr, dtype=np.float64)) * 4.0, 1.0)

    # 2. SQUIRREL Resolution-Scaled Pearson (RSP) & Error (RSE)
    ds = cand_hr.reshape(H, s, W, s).mean(axis=(1, 3), dtype=np.float64)
    ds /= i_div
    pad = min(10, H // 12, W // 12)
    sl_lr = (slice(pad, H - pad), slice(pad, W - pad)) if pad > 0 else (slice(None), slice(None))
    rc = raw_lr[sl_lr]

    best_rsp, best_alpha, best_beta, best_sig = -np.inf, 1.0, 0.0, 0.0
    sig_grid = sorted(set([0.0, 0.25, 0.45, 0.65, 0.80, 0.95, 1.15, round(sigma_use, 3)]))
    mean_raw = float(rc.mean(dtype=np.float64))
    rr = 0.0
    work = np.empty_like(ds)
    for sig in sig_grid:
        pc = (gaussian_filter(ds, sigma=sig, output=work) if sig > 0 else ds)[sl_lr]
        mean_fit = float(pc.mean())
        # Center in strips to avoid two temporary whole-slide products.
        pp, pr = 0., 0.
        for y in range(0, rc.shape[0], 256):
            dp = pc[y:y+256] - mean_fit
            pp += float(np.einsum("ij,ij->", dp, dp))
            dr = np.subtract(rc[y:y+256], mean_raw, dtype=np.float64)
            if sig == 0:
                rr += float(np.einsum("ij,ij->", dr, dr))
            pr += float(np.einsum("ij,ij->", dp, dr))
        rsp = pr / (math.sqrt(pp * rr) + 1e-12)
        if rsp > best_rsp:
            best_rsp, best_sig = rsp, sig
            best_alpha = pr / (pp + 1e-12)
            best_beta = mean_raw - best_alpha * mean_fit
    del pc, dp, dr
    pc_best = (gaussian_filter(ds, sigma=best_sig, output=work) if best_sig > 0 else ds)[sl_lr]
    del ds, work
    best_signed_err = np.empty(rc.shape, dtype=np.float32)
    sum_error = 0.
    for y in range(0, rc.shape[0], 256):
        signed = best_alpha * pc_best[y:y+256] + best_beta - rc[y:y+256]
        sum_error += float(np.einsum("ij,ij->", signed, signed))
        best_signed_err[y:y+256] = signed
    del signed
    best_rse = math.sqrt(sum_error / rc.size)
    nrmse_rse_pct = best_rse / dyn_range * 100.0

    # 3. Local Cell-Scale Hallucination Hotspot Detector
    e_blob = gaussian_filter(best_signed_err, sigma=1.8)
    med_b = float(np.median(e_blob))
    mad_b = float(np.median(np.abs(e_blob - med_b))) / 0.67448975
    sigma_b = max(mad_b, 0.015 * dyn_range, 0.8)
    blob_zmap = e_blob - med_b
    blob_zmap /= sigma_b

    abs_blob = np.abs(e_blob)
    max_blob_abs = float(np.max(abs_blob))
    local_blob_max_rel_pct = max_blob_abs / dyn_range * 100.0
    local_blob_max_z = float(np.max(np.abs(blob_zmap)))

    hot_mask = (np.abs(blob_zmap) >= thr["local_blob_z_warn"]) & (
        (abs_blob / dyn_range * 100.0) >= thr["local_blob_rel_warn_pct"]
    )
    del abs_blob
    lbl, _ = label(hot_mask)
    anomalies = []
    for k, bbox in enumerate(find_objects(lbl), 1):
        if bbox is None:
            continue
        ys_a, xs_a = np.nonzero(lbl[bbox] == k)
        area = int(ys_a.size)
        if area < 4:
            continue
        ys_a += bbox[0].start
        xs_a += bbox[1].start
        peak_i = int(np.argmax(np.abs(e_blob[ys_a, xs_a])))
        py, px = int(ys_a[peak_i]) + pad, int(xs_a[peak_i]) + pad
        signed_peak = float(e_blob[ys_a[peak_i], xs_a[peak_i]])
        anomalies.append(
            {
                "type": "fabricated_excess" if signed_peak > 0 else "erased_signal",
                "x_lr": px,
                "y_lr": py,
                "area_lr_px": area,
                "peak_rel_pct": round(abs(signed_peak) / dyn_range * 100.0, 2),
                "peak_z": round(float(abs(blob_zmap[ys_a[peak_i], xs_a[peak_i]])), 2),
            }
        )
    anomalies.sort(key=lambda d: d["peak_rel_pct"], reverse=True)
    hotspot_frac_pct = float(hot_mask.mean() * 100.0)

    # 4. Sliding-window worst local RSP across active foreground windows
    win_sz = min(64, max(24, min(rc.shape) // 4))
    step_w = max(16, win_sz // 2)
    del e_blob, lbl, hot_mask
    min_local_rsp, min_roi = math.inf, None
    rc_std_floor = max(0.08 * dyn_range, 4.0)
    for wy in range(0, rc.shape[0] - win_sz + 1, step_w):
        for wx in range(0, rc.shape[1] - win_sz + 1, step_w):
            rw = np.asarray(rc[wy : wy + win_sz, wx : wx + win_sz], dtype=np.float64)
            pw = pc_best[wy : wy + win_sz, wx : wx + win_sz]
            if float(rw.std()) < rc_std_floor and float(pw.std()) < rc_std_floor:
                continue
            drw, dpw = rw - rw.mean(), pw - pw.mean()
            den = math.sqrt((drw * drw).sum() * (dpw * dpw).sum()) + 1e-12
            local_rsp = float((drw * dpw).sum() / den)
            if local_rsp < min_local_rsp:
                min_local_rsp, min_roi = local_rsp, [wx+pad, wy+pad, win_sz, win_sz]
    if min_roi is None:
        min_local_rsp = best_rsp
    del pc_best
    if win_sz <= min(rc.shape):
        del pw
    if not return_maps:
        del best_signed_err, blob_zmap

    sharp_gain = _sharpness_gain(raw_lr, cand_hr, s, i_div)
    hotspot = None
    if anomalies:
        hotspot = (anomalies[0]["x_lr"], anomalies[0]["y_lr"])
    ns_res, ns_roi, ns_scan = _scan_tiles(raw_lr, cand_hr, sigma_use, s, device, thr, i_div, hotspot)
    ns_ratio = max(t["null_ratio"] for t in ns_scan["windows"])
    inc_hf = max(t["hf"] for t in ns_scan["windows"])

    ns_scan["regularization"] = None if s == 1 else 0.1 / s**2
    ns_scan["sampling_model"] = "identity" if s == 1 else "blur_and_bin"
    excess = _interpolation_controls(raw_lr, ns_scan, s, sigma_use, device, thr)
    ns_scan["failed_above_control"] = excess

    # 6. Objective Rule-Based Verdict (PASS / WARN / HALLUCINATION_FAIL)
    fail_reasons: List[str] = []
    warn_reasons: List[str] = []

    if best_rsp < thr["rsp_fail"]:
        fail_reasons.append(f"SQUIRREL RSP={best_rsp:.4f} < {thr['rsp_fail']}")
    elif best_rsp < thr["rsp_pass"]:
        warn_reasons.append(f"SQUIRREL RSP={best_rsp:.4f} < {thr['rsp_pass']}")

    if nrmse_rse_pct > thr["nrmse_rse_fail_pct"]:
        fail_reasons.append(f"Normalized RSE={nrmse_rse_pct:.2f}% > {thr['nrmse_rse_fail_pct']}%")
    elif nrmse_rse_pct > thr["nrmse_rse_pass_pct"]:
        warn_reasons.append(f"Normalized RSE={nrmse_rse_pct:.2f}% > {thr['nrmse_rse_pass_pct']}%")

    if abs(flux_err_pct) > thr["flux_fail_pct"]:
        fail_reasons.append(f"Photon flux drift={flux_err_pct:+.2f}% exceeds +/-{thr['flux_fail_pct']}%")
    elif abs(flux_err_pct) > thr["flux_pass_pct"]:
        warn_reasons.append(f"Photon flux drift={flux_err_pct:+.2f}% exceeds +/-{thr['flux_pass_pct']}%")

    a_lo_f, a_hi_f = thr["affine_alpha_fail"]
    a_lo_p, a_hi_p = thr["affine_alpha_pass"]
    if best_alpha < a_lo_f or best_alpha > a_hi_f:
        fail_reasons.append(f"Non-physical intensity gain alpha={best_alpha:.3f} outside [{a_lo_f}, {a_hi_f}]")
    elif best_alpha < a_lo_p or best_alpha > a_hi_p:
        warn_reasons.append(f"Intensity gain alpha={best_alpha:.3f} outside [{a_lo_p}, {a_hi_p}]")

    if local_blob_max_rel_pct >= thr["local_blob_rel_fail_pct"] and local_blob_max_z >= thr["local_blob_z_fail"] and len(anomalies) > 0:
        top = anomalies[0]
        fail_reasons.append(
            f"Local {top['type']} hotspot at ({top['x_lr']},{top['y_lr']}): "
            f"{local_blob_max_rel_pct:.1f}% dyn_range (Z={local_blob_max_z:.1f}, {len(anomalies)} blob(s))"
        )
    elif local_blob_max_rel_pct >= thr["local_blob_rel_warn_pct"] and local_blob_max_z >= thr["local_blob_z_warn"] and len(anomalies) > 0:
        warn_reasons.append(
            f"Localized residual hotspot: {local_blob_max_rel_pct:.1f}% dyn_range (Z={local_blob_max_z:.1f})"
        )

    if min_local_rsp < thr["local_min_rsp_fail"]:
        fail_reasons.append(f"Worst local window RSP={min_local_rsp:.4f} < {thr['local_min_rsp_fail']}")
    elif min_local_rsp < thr["local_min_rsp_warn"]:
        warn_reasons.append(f"Worst local window RSP={min_local_rsp:.4f} < {thr['local_min_rsp_warn']}")

    if ns_ratio > thr["nullspace_ratio_fail"]:
        if excess["null_ratio"]:
            fail_reasons.append(f"Nullspace ratio={ns_ratio:.3f} > {thr['nullspace_ratio_fail']} and above local reference")
        else:
            warn_reasons.append("Nullspace limit exceeded but matched interpolation is at least as high")
    elif ns_ratio > thr["nullspace_ratio_warn"]:
        warn_reasons.append(f"Elevated total nullspace ratio={ns_ratio:.3f} > {thr['nullspace_ratio_warn']}")

    if inc_hf > thr["incoherent_hf_fail"]:
        if excess["hf"]:
            fail_reasons.append(f"Incoherent sub-pixel HF={inc_hf:.3f} > {thr['incoherent_hf_fail']} and above local reference")
        else:
            warn_reasons.append("High-frequency limit exceeded but matched interpolation is at least as high")
    elif inc_hf > thr["incoherent_hf_warn"]:
        warn_reasons.append(f"Elevated incoherent sub-pixel HF={inc_hf:.3f} > {thr['incoherent_hf_warn']}")

    if sharp_gain > thr["sharpness_gain_fail"]:
        fail_reasons.append(f"Extreme over-sharpening gain={sharp_gain:.2f}x > {thr['sharpness_gain_fail']}x")
    elif sharp_gain > thr["sharpness_gain_warn"]:
        warn_reasons.append(f"High sharpening gain={sharp_gain:.2f}x > {thr['sharpness_gain_warn']}x")

    if raw_lr.min() == raw_lr.max() and cand_hr.min() == cand_hr.max() == raw_lr[0,0] * i_div:
        fail_reasons.clear()
        warn_reasons = ["Constant reference and candidate: structural fidelity is not evaluable"]
    if fail_reasons:
        verdict = "HALLUCINATION_FAIL"
    elif warn_reasons:
        verdict = "WARN"
    else:
        verdict = "PASS"

    metrics = {
        "verdict": verdict,
        "spatial_scale": s,
        "intensity_scale_divisor": i_div,
        "psf_sigma_used": round(sigma_use, 4),
        "psf_auto_calibrated": psf_diag is not None,
        "squirrel_rsp": round(best_rsp, 5),
        "squirrel_rse": round(best_rse, 3),
        "squirrel_nrmse_pct": round(nrmse_rse_pct, 3),
        "squirrel_opt_sigma": round(best_sig, 3),
        "affine_gain_alpha": round(best_alpha, 4),
        "flux_err_pct": round(flux_err_pct, 4),
        "local_min_rsp": round(min_local_rsp, 5),
        "local_min_rsp_roi": min_roi,
        "local_blob_max_rel_pct": round(local_blob_max_rel_pct, 3),
        "local_blob_max_z": round(local_blob_max_z, 2),
        "n_anomaly_blobs": len(anomalies),
        "hotspot_area_pct": round(hotspot_frac_pct, 4),
        "top_anomalies": anomalies[:10],
        "nullspace_energy_ratio": ns_ratio,
        "incoherent_null_hf_ratio": inc_hf,
        "physics_lock_mean": ns_res["physics_lock_mean"],
        "physics_lock_p05": ns_res["physics_lock_p05"],
        "nullspace_p99_rel": ns_res["nullspace_p99_rel"],
        "nullspace_eval_roi": ns_roi,
        "nullspace_scan": ns_scan,
        "residual_border_lr": pad,
        "lock_and_uncertainty_scope": "display_roi",
        "hf_and_null_ratio_scope": "maximum_over_windows",
        "sharpness_gain_vs_lanczos": round(sharp_gain, 3),
        "fail_reasons": fail_reasons,
        "warn_reasons": warn_reasons,
    }
    if psf_diag is not None:
        metrics["psf_calibration"] = {
            "method": psf_diag["method"],
            "confidence": psf_diag["confidence"],
            "warnings": psf_diag["warnings"],
            "sigma_raw": psf_diag["sigma_raw"],
            "snr_eff": float(psf_diag["snr"]["snr_eff"]),
        }

    maps = {}
    if return_maps:
        maps = {
            "signed_residual_lr": best_signed_err,
            "local_blob_zmap_lr": blob_zmap,
            "physics_lock_map_hr": ns_res["physics_lock_map"],
            "nullspace_uncertainty_map_hr": ns_res["nullspace_uncertainty_map"],
            "range_violation_map_hr": ns_res["range_violation_map"],
        }
    return metrics, maps


def verify_slide_restoration(
    raw_channels: Sequence[np.ndarray],
    cand_channels: Sequence[np.ndarray],
    ch_names: Optional[Sequence[str]] = None,
    psf_sigmas: Optional[Sequence[Optional[float]]] = None,
    dapi_idx: Optional[int] = 0,
    scale: Optional[int] = None,
    intensity_scale: Optional[float] = None,
    phys_um_px: float = 0.5,
    thresholds: Optional[Dict] = None,
    device: Optional[str] = None,
    out_json_path: Optional[str] = None,
    out_heatmap_path: Optional[str] = None,
    calibration_source: str = "api",
) -> Tuple[Dict, Dict]:
    """
    Verify an entire multi-channel slide (or single channel) against raw microscope observations.
    """
    C = len(raw_channels)
    if C == 0 or not np.isfinite(phys_um_px) or phys_um_px <= 0:
        raise ValueError("Expected nonempty channels and positive finite pixel size")
    if dapi_idx is not None and not 0 <= dapi_idx < C:
        raise ValueError("Invalid DAPI index")
    if psf_sigmas is not None and len(psf_sigmas) != C:
        raise ValueError("Expected one PSF sigma per channel")
    if ch_names is not None and (len(ch_names) != C or len(set(ch_names)) != C):
        raise ValueError("Channel names must be unique, one per channel")
    for group in (raw_channels, cand_channels):
        if any(v.dtype != group[0].dtype or v.shape != group[0].shape for v in group):
            raise ValueError("Mixed channel shapes or dtypes in one image")
    if len(cand_channels) != C:
        raise ValueError(f"Channel count mismatch: raw={C} vs candidate={len(cand_channels)}")
    if ch_names is None:
        ch_names = [f"Channel_{i}" for i in range(C)]

    thr = _thresholds(thresholds)

    _check_image(raw_channels[0], "raw")
    _check_image(cand_channels[0], "candidate")
    s = _infer_spatial_scale(raw_channels[0], cand_channels[0], scale=scale)
    i_div = _infer_intensity_scale(raw_channels[0], cand_channels[0], intensity_scale=intensity_scale)

    per_ch = {}
    first_maps = {}
    display_ci = dapi_idx if dapi_idx is not None else 0
    display_rank = (-1, False)
    severity = {"PASS": 0, "WARN": 1, "HALLUCINATION_FAIL": 2}
    overall_fails: List[str] = []
    overall_warns: List[str] = []

    for ci in range(C):
        sig_i = psf_sigmas[ci] if (psf_sigmas is not None and ci < len(psf_sigmas)) else None
        m_i, maps_i = verify_channel_restoration(
            raw_channels[ci],
            cand_channels[ci],
            psf_sigma_lr=sig_i,
            scale=s,
            intensity_scale=i_div,
            thresholds=thr,
            device=device,
            return_maps=(display_rank[0] < 2 or ci == dapi_idx),
        )
        per_ch[ch_names[ci]] = m_i
        rank = (severity[m_i["verdict"]], ci == dapi_idx)
        if maps_i and rank > display_rank:
            display_rank, display_ci, first_maps = rank, ci, maps_i
        del maps_i
        for r in m_i["fail_reasons"]:
            overall_fails.append(f"[{ch_names[ci]}] {r}")
        for r in m_i["warn_reasons"]:
            overall_warns.append(f"[{ch_names[ci]}] {r}")

    cell_audit = {"skipped": True, "reason": "disabled" if dapi_idx is None else "image below 64 px"}
    if dapi_idx is not None and 0 <= dapi_idx < C and min(raw_channels[dapi_idx].shape) >= 64:
        try:
            H, W = raw_channels[dapi_idx].shape
            sz = min(H, W) if max(H, W) <= 1024 else min(H, W, 512)
            rx0, ry0 = (W - sz) // 2, (H - sz) // 2
            rois = [("center",rx0,ry0,sz)]
            # Avoid a second full-resolution copy of every candidate channel.
            orig_roi = [p[ry0:ry0+sz, rx0:rx0+sz] for p in raw_channels]
            cand_norm = [c[ry0*s:(ry0+sz)*s, rx0*s:(rx0+sz)*s].astype(np.float32) / i_div
                         for c in cand_channels]
            cell_audit = single_cell_fidelity_audit(
                orig_roi, cand_norm, ch_names, dapi_idx=dapi_idx, scale=s, phys_um_px=phys_um_px)
            cell_audit["roi_lr"] = [rx0,ry0,sz,sz]
            cell_audit["area_fraction"] = sz**2 / (H*W)
            cell_audit["skipped"] = cell_audit["n_cells_evaluated"] < 8
            if cell_audit["skipped"]:
                cell_audit["reason"] = "fewer than eight evaluable nuclei"
            # Also compute whole-cell (nucleus + 2-px membrane ring) forward-projected per-cell
            # Pearson r for all channels so pure-membrane markers (zero signal inside nucleus)
            # are audited fairly without penalizing legitimate deblurring out of nuclear interiors.
            if cell_audit.get("n_cells_evaluated", 0) >= 8:
                from scipy.ndimage import distance_transform_edt
                from skimage.feature import peak_local_max
                from skimage.filters import threshold_otsu
                from skimage.segmentation import watershed

                _, rx0, ry0, sz0 = rois[0]
                d_o0 = raw_channels[dapi_idx][ry0 : ry0 + sz0, rx0 : rx0 + sz0].astype(np.float32)
                thr_d = threshold_otsu(d_o0)
                mask_d = d_o0 > max(thr_d, float(np.percentile(d_o0, 68)))
                dist_d = distance_transform_edt(mask_d)
                coords_d = peak_local_max(gaussian_filter(dist_d, 1.0), min_distance=5, labels=mask_d)
                mk_d = np.zeros_like(mask_d, dtype=np.int32)
                for idx_c, (rr, cc) in enumerate(coords_d, 1):
                    mk_d[rr, cc] = idx_c
                lbl_d = watershed(-dist_d, mk_d, mask=mask_d)
                ker5 = np.ones((5, 5), np.uint8)

                wc_o = {ci: [] for ci in range(C)}
                wc_r = {ci: [] for ci in range(C)}
                o_sub = [raw_channels[ci][ry0 : ry0 + sz0, rx0 : rx0 + sz0].astype(np.float32) for ci in range(C)]
                r_sub_proj = []
                for ci in range(C):
                    c_hr = cand_norm[ci]
                    c_ds = c_hr.reshape(sz0, s, sz0, s).mean(axis=(1, 3)) if s > 1 else c_hr
                    sig_opt = float(per_ch[ch_names[ci]].get("squirrel_opt_sigma", 0.0))
                    r_sub_proj.append(gaussian_filter(c_ds, sigma=sig_opt) if sig_opt > 0 else c_ds)

                for k_id, bbox in enumerate(find_objects(lbl_d), 1):
                    if bbox is None:
                        continue
                    ys_m, xs_m = np.nonzero(lbl_d[bbox] == k_id)
                    if ys_m.size < 20:
                        continue
                    ys_m += bbox[0].start
                    xs_m += bbox[1].start
                    y0b, y1b = max(0, int(ys_m.min()) - 2), min(sz0, int(ys_m.max()) + 3)
                    x0b, x1b = max(0, int(xs_m.min()) - 2), min(sz0, int(xs_m.max()) + 3)
                    m_wc = cv2.dilate((lbl_d[y0b:y1b, x0b:x1b] == k_id).astype(np.uint8), ker5) > 0
                    for ci in range(C):
                        wc_o[ci].append(float(o_sub[ci][y0b:y1b, x0b:x1b][m_wc].mean()))
                        wc_r[ci].append(float(r_sub_proj[ci][y0b:y1b, x0b:x1b][m_wc].mean()))

                wc_r_map = {}
                for ci in range(C):
                    vo, vr = np.array(wc_o[ci]), np.array(wc_r[ci])
                    wc_r_map[ch_names[ci]] = (
                        round(float(np.corrcoef(vo, vr)[0, 1]), 5) if len(vo) > 5 and min(vo.std(), vr.std()) > 1e-6 else None
                    )
                cell_audit["whole_cell_forward_pearson_r"] = wc_r_map

                dapi_nuc_r = cell_audit["single_cell_marker_pearson_r"].get(ch_names[dapi_idx])
                correlations = [v for v in [dapi_nuc_r, *wc_r_map.values()] if v is not None]
                eff_min_r = min(correlations) if correlations else None
                o, r = cell_audit["orig_hollow_pct"], cell_audit["rest_hollow_pct"]
                hollow_delta = None if o is None or r is None else r-o
                c_shift = cell_audit["median_centroid_shift_px"]
                if c_shift is None or dapi_nuc_r is None or len(correlations) < C+1:
                    overall_warns.append("[SingleCell] Missing centroid matches or uninformative marker signal")

                if eff_min_r is not None and eff_min_r < thr["single_cell_r_fail"]:
                    overall_fails.append(f"[SingleCell] Min cell Pearson r={eff_min_r:.4f} < {thr['single_cell_r_fail']}")
                elif eff_min_r is not None and eff_min_r < thr["single_cell_r_warn"]:
                    overall_warns.append(f"[SingleCell] Min cell Pearson r={eff_min_r:.4f} < {thr['single_cell_r_warn']}")

                if hollow_delta is not None and hollow_delta > thr["hollow_delta_fail_pct"]:
                    overall_fails.append(f"[SingleCell] Nuclear hollowing jumped +{hollow_delta:.1f}% > {thr['hollow_delta_fail_pct']}%")
                elif hollow_delta is not None and hollow_delta > thr["hollow_delta_warn_pct"]:
                    overall_warns.append(f"[SingleCell] Nuclear hollowing rose +{hollow_delta:.1f}% > {thr['hollow_delta_warn_pct']}%")

                if c_shift is not None and c_shift > thr["centroid_shift_fail_px"]:
                    overall_fails.append(f"[SingleCell] Nuclear centroid drift={c_shift:.2f} px > {thr['centroid_shift_fail_px']} px")
                elif c_shift is not None and c_shift > thr["centroid_shift_warn_px"]:
                    overall_warns.append(f"[SingleCell] Nuclear centroid drift={c_shift:.2f} px > {thr['centroid_shift_warn_px']} px")
        except Exception as exc:
            cell_audit = {"skipped": True, "reason": str(exc)}

    if dapi_idx is not None and cell_audit.get("skipped"):
        overall_warns.append("[SingleCell] " + cell_audit["reason"])
    if overall_fails:
        overall_verdict = "HALLUCINATION_FAIL"
    elif overall_warns:
        overall_verdict = "WARN"
    else:
        overall_verdict = "PASS"

    report = {
        "schema_version": "TrueSlide-VerifyReport-v2.3",
        "calibration_source": calibration_source,
        "input_um_per_px": float(phys_um_px),
        "thresholds": thr,
        "display_channel": ch_names[display_ci],
        "display_channel_index": int(display_ci),
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "overall_verdict": overall_verdict,
        "summary": {
            "n_channels": C,
            "n_pass": sum(1 for v in per_ch.values() if v["verdict"] == "PASS"),
            "n_warn": sum(1 for v in per_ch.values() if v["verdict"] == "WARN"),
            "n_fail": sum(1 for v in per_ch.values() if v["verdict"] == "HALLUCINATION_FAIL"),
            "mean_squirrel_rsp": round(float(np.mean([v["squirrel_rsp"] for v in per_ch.values()])), 5),
            "mean_squirrel_nrmse_pct": round(float(np.mean([v["squirrel_nrmse_pct"] for v in per_ch.values()])), 3),
            "max_local_blob_rel_pct": round(float(np.max([v["local_blob_max_rel_pct"] for v in per_ch.values()])), 3),
            "mean_physics_lock": round(float(np.mean([v["physics_lock_mean"] for v in per_ch.values()])), 5),
            "mean_nullspace_ratio": round(float(np.mean([v["nullspace_energy_ratio"] for v in per_ch.values()])), 5),
            "max_incoherent_hf_ratio": round(float(np.max([v["incoherent_null_hf_ratio"] for v in per_ch.values()])), 5),
        },
        "fail_reasons": overall_fails,
        "warn_reasons": overall_warns,
        "per_channel": per_ch,
        "single_cell_audit": cell_audit,
    }

    if out_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)

    if out_heatmap_path and first_maps:
        ref_ci = display_ci
        render_verify_diagnostic_figure(
            raw_channels[ref_ci],
            cand_channels[ref_ci],
            per_ch[ch_names[ref_ci]],
            first_maps,
            out_heatmap_path,
            channel_name=ch_names[ref_ci],
            intensity_divisor=i_div,
            overall_verdict=overall_verdict,
            phys_um_px=None if calibration_source == "assumed" else phys_um_px,
        )

    return report, first_maps


def render_verify_diagnostic_figure(
    raw_lr: np.ndarray,
    cand_hr_norm: np.ndarray,
    ch_metrics: Dict,
    maps: Dict,
    out_png_path: str,
    channel_name: str = "Channel_0",
    overall_verdict: str = "PASS",
    phys_um_px: Optional[float] = None,
    intensity_divisor: float = 1.0,
) -> str:
    """Display the same selected raw-image window in all four diagnostic panels."""
    from .figures import diagnostic_panels, draw_panels
    panels = diagnostic_panels(raw_lr, cand_hr_norm, ch_metrics, maps, phys_um_px,
                               intensity_divisor=intensity_divisor, mark=True)
    i = ch_metrics["nullspace_eval_roi"]
    location = f"   |   x = {i[0]}, y = {i[1]} px" if i[2:] != list(raw_lr.shape[::-1]) else ""
    draw_panels([panels], out_png_path, heading=f"{channel_name}   /   {overall_verdict}{location}")
    return out_png_path
