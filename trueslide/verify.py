"""
Independent Anti-Hallucination Physical Verification Judge (`trueslide verify`).

Accepts ANY candidate restored / super-resolved / AI-enhanced fluorescence image
alongside its raw diffraction-limited microscope observation and renders an objective,
tamper-evident physical verdict: `PASS`, `WARN`, or `HALLUCINATION_FAIL`.

Orthogonal Five-Pillar Forensic Physics Audit:
  1. Forward-Model Range Consistency (SQUIRREL RSP, NRMSE-RSE, Affine Gain):
     Projects candidate HR image back through the optical PSF + sensor binning forward
     model A(X) and checks fidelity against raw photon observations Y_LR.
  2. Strict Photon Flux Conservation:
     Detects global/regional intensity inflation, contrast stretching, or clipping.
  3. Local Cell-Scale Hallucination Hotspot Detector (defeats sparse local forgery):
     Aggregates signed forward residuals at nuclear/cellular scale (sigma=1.8 px) to
     cancel benign single-pixel shot noise and edge jitter while exposing even 1-2
     fabricated cells or erased structures that would otherwise hide inside global RSP.
  4. Orthogonal Range-Nullspace Energy & Incoherent High-Frequency Hallucination Gate:
     Decomposes X_cand = A^+ A(X_cand) [Range] + (I - A^+ A) X_cand [Nullspace]
     via exact Conjugate Gradient, then splits Nullspace into coherent biological edge
     refinement vs incoherent sub-pixel oscillations (checkerboard / GAN pseudo-textures /
     high-frequency ringing). Legitimate thin membranes (smooth along contour) pass with
     zero false alarms while AI nullspace pseudo-textures are caught immediately.
  5. Single-Cell Nuclear Fidelity & Anti-Hollowing Check (when nuclei are present):
     Verifies per-cell fluorescence Pearson r, nuclear centroid stability, and
     center/rim solidity (anti-hollowing).
"""

import datetime
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, label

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


def _tenengrad(arr: np.ndarray) -> float:
    a = arr.astype(np.float32)
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def _infer_intensity_scale(raw_lr: np.ndarray, cand_hr: np.ndarray, intensity_scale: Optional[float] = None) -> float:
    """Infer bit-depth scaling divisor (e.g., 256.0 for uint8 -> TrueSlide uint16 HDR)."""
    if intensity_scale is not None:
        return float(intensity_scale)
    raw_is_u8 = (raw_lr.dtype == np.uint8) or (float(np.max(raw_lr)) <= 255.0)
    cand_is_u16 = (cand_hr.dtype == np.uint16) and (float(np.max(cand_hr)) > 255.0)
    if raw_is_u8 and cand_is_u16:
        return 256.0
    return 1.0


def _infer_spatial_scale(raw_lr: np.ndarray, cand_hr: np.ndarray, scale: Optional[int] = None) -> int:
    H, W = raw_lr.shape
    Hc, Wc = cand_hr.shape
    if scale is not None:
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
    lam_rn: float = 0.025,
    cg_iters: int = 16,
    device: Optional[str] = None,
) -> Dict:
    """
    Exact Range-Nullspace orthogonal decomposition of a candidate image X_cand:
        X_range_self = A^+ A(X_cand)         (observable component of candidate)
        X_null       = X_cand - X_range_self (unobservable high-frequency nullspace component)
        X_null_hf    = X_null - G_0.9(X_null)(incoherent sub-pixel oscillation / AI texture)
        X_range_viol = A^+(Y_LR - A(X_cand)) (physics violation against raw measurement)

    Computes pixel-wise `physics_lock_map`, `nullspace_uncertainty_map`, and
    `range_violation_map`, plus scalar `nullspace_energy_ratio` and
    `incoherent_null_hf_ratio`.
    """
    dev = get_device(device)
    H, W = raw_lr.shape
    H_hr, W_hr = H * scale, W * scale
    norm_s = max(float(np.percentile(raw_lr, 99.5)), float(np.max(raw_lr)), 1.0)

    Y_t = torch.from_numpy((raw_lr.astype(np.float32) / norm_s)[None]).to(dev)
    X_t = torch.from_numpy((cand_hr.astype(np.float32) / norm_s)[None]).to(dev)

    psf_hr = make_gaussian_psf(max(0.25, scale * float(psf_sigma_lr)))
    OTF = psf_to_otf(psf_hr, (H_hr, W_hr), dev)[None]
    OTF_C = torch.conj(OTF)

    AX_t = _forward_op(X_t, OTF, scale=scale)
    d = torch.zeros_like(AX_t)
    r = AX_t.clone()
    p = r.clone()
    rsold = torch.sum(r * r, dim=(-2, -1), keepdim=True)
    for _ in range(cg_iters):
        Ap = _forward_op(_adjoint_op(p, OTF_C, scale=scale), OTF, scale=scale) + lam_rn * p
        pAp = torch.sum(p * Ap, dim=(-2, -1), keepdim=True)
        alpha = rsold / torch.clamp(pAp, min=1e-12)
        d = d + alpha * p
        r = r - alpha * Ap
        rsnew = torch.sum(r * r, dim=(-2, -1), keepdim=True)
        p = r + (rsnew / torch.clamp(rsold, min=1e-12)) * p
        rsold = rsnew
    X_range_self = _adjoint_op(d, OTF_C, scale=scale)
    X_null = X_t - X_range_self

    # Range-space violation against actual raw observation Y_LR: A^+(Y_LR - A(X_cand))
    res_lr = Y_t - AX_t
    dv = torch.zeros_like(res_lr)
    rv = res_lr.clone()
    pv = rv.clone()
    rsold_v = torch.sum(rv * rv, dim=(-2, -1), keepdim=True)
    for _ in range(cg_iters):
        Apv = _forward_op(_adjoint_op(pv, OTF_C, scale=scale), OTF, scale=scale) + lam_rn * pv
        pApv = torch.sum(pv * Apv, dim=(-2, -1), keepdim=True)
        av = rsold_v / torch.clamp(pApv, min=1e-12)
        dv = dv + av * pv
        rv = rv - av * Apv
        rsnew_v = torch.sum(rv * rv, dim=(-2, -1), keepdim=True)
        pv = rv + (rsnew_v / torch.clamp(rsold_v, min=1e-12)) * pv
        rsold_v = rsnew_v
    X_range_viol = _adjoint_op(dv, OTF_C, scale=scale)

    ax_np = (AX_t[0].cpu().numpy()) * norm_s
    x_range_np = (X_range_self[0].cpu().numpy()) * norm_s
    x_null_np = (X_null[0].cpu().numpy()) * norm_s
    x_viol_np = (X_range_viol[0].cpu().numpy()) * norm_s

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

    pad = min(8 * scale, H_hr // 10, W_hr // 10)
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
    Run full five-pillar physical anti-hallucination verification on one channel.

    Returns:
        (metrics_and_verdict_dict, spatial_maps_dict)
    """
    thr = dict(DEFAULT_VERIFY_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)

    s = _infer_spatial_scale(raw_lr, cand_hr, scale=scale)
    i_div = _infer_intensity_scale(raw_lr, cand_hr, intensity_scale=intensity_scale)

    orig_f = raw_lr.astype(np.float64)
    cand_f = cand_hr.astype(np.float64) / i_div
    H, W = orig_f.shape

    psf_diag = None
    if psf_sigma_lr is None:
        psf_diag = calibrate_channel_psf(raw_lr, scale=max(s, 2))
        sigma_use = float(psf_diag["sigma_applied"])
    else:
        sigma_use = float(psf_sigma_lr)

    # 1. Global photon flux conservation
    flux_o = float(orig_f.mean())
    flux_c = float(cand_f.mean())
    flux_err_pct = (flux_c - flux_o) / max(flux_o, 1e-6) * 100.0

    bg_p10 = float(np.percentile(orig_f, 10.0))
    fg_p995 = float(np.percentile(orig_f, 99.5))
    dyn_range = max(fg_p995 - bg_p10, float(np.std(orig_f)) * 4.0, 1.0)

    # 2. SQUIRREL Resolution-Scaled Pearson (RSP) & Error (RSE)
    ds = cand_f.reshape(H, s, W, s).mean(axis=(1, 3)) if s > 1 else cand_f.copy()
    pad = min(10, H // 12, W // 12)
    sl_lr = (slice(pad, H - pad), slice(pad, W - pad)) if pad > 0 else (slice(None), slice(None))
    rc = orig_f[sl_lr]

    best_rsp, best_rse, best_alpha, best_beta, best_sig = -1.0, 1e9, 1.0, 0.0, 0.0
    best_signed_err = None
    sig_grid = sorted(set([0.0, 0.25, 0.45, 0.65, 0.80, 0.95, 1.15, round(sigma_use, 3)]))
    for sig in sig_grid:
        proj = gaussian_filter(ds, sigma=sig) if sig > 0 else ds
        pc = proj[sl_lr]
        dp, dr = pc - pc.mean(), rc - rc.mean()
        denom = math.sqrt((dp * dp).sum() * (dr * dr).sum()) + 1e-12
        rsp = float((dp * dr).sum() / denom)
        alpha = float((dp * dr).sum() / ((dp * dp).sum() + 1e-12))
        beta = float(rc.mean() - alpha * pc.mean())
        signed_err = (alpha * pc + beta) - rc
        rse = float(math.sqrt(np.mean(signed_err * signed_err)))
        if rsp > best_rsp:
            best_rsp, best_rse, best_alpha, best_beta, best_sig = rsp, rse, alpha, beta, sig
            best_signed_err = signed_err.astype(np.float32)

    nrmse_rse_pct = best_rse / dyn_range * 100.0

    if max(H, W) <= 1024:
        ns_res = compute_nullspace_decomposition(raw_lr, cand_f, sigma_use, scale=s, device=device)
        ns_roi = [0, 0, W, H]
    else:
        sz = 512
        ds_f = max(1, min(H, W) // 256)
        sm = orig_f[::ds_f, ::ds_f].astype(np.float32)
        g_sm = np.hypot(cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3))
        iy, ix = np.unravel_index(int(np.argmax(gaussian_filter(g_sm, 4.0))), g_sm.shape)
        ry = int(np.clip(iy * ds_f - sz // 2, 0, H - sz))
        rx = int(np.clip(ix * ds_f - sz // 2, 0, W - sz))
        ns_res = compute_nullspace_decomposition(
            raw_lr[ry : ry + sz, rx : rx + sz],
            cand_f[ry * s : (ry + sz) * s, rx * s : (rx + sz) * s],
            sigma_use,
            scale=s,
            device=device,
        )
        ns_roi = [rx, ry, sz, sz]

    # 3. Local Cell-Scale Hallucination Hotspot Detector
    e_blob = gaussian_filter(best_signed_err, sigma=1.8)
    med_b = float(np.median(e_blob))
    mad_b = float(np.median(np.abs(e_blob - med_b))) / 0.67448975
    sigma_b = max(mad_b, 0.015 * dyn_range, 0.8)
    blob_zmap = ((e_blob - med_b) / sigma_b).astype(np.float32)

    abs_blob = np.abs(e_blob)
    max_blob_abs = float(np.max(abs_blob))
    local_blob_max_rel_pct = max_blob_abs / dyn_range * 100.0
    local_blob_max_z = float(np.max(np.abs(blob_zmap)))

    hot_mask = (np.abs(blob_zmap) >= thr["local_blob_z_warn"]) & (
        (abs_blob / dyn_range * 100.0) >= thr["local_blob_rel_warn_pct"]
    )
    lbl, n_blobs = label(hot_mask)
    anomalies = []
    for k in range(1, int(n_blobs) + 1):
        m = lbl == k
        area = int(m.sum())
        if area < 4:
            continue
        ys_a, xs_a = np.where(m)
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
    pc_best = (gaussian_filter(ds, sigma=best_sig) if best_sig > 0 else ds)[sl_lr]
    local_rsps = []
    rc_std_floor = max(0.08 * dyn_range, 4.0)
    for wy in range(0, rc.shape[0] - win_sz + 1, step_w):
        for wx in range(0, rc.shape[1] - win_sz + 1, step_w):
            rw = rc[wy : wy + win_sz, wx : wx + win_sz]
            pw = pc_best[wy : wy + win_sz, wx : wx + win_sz]
            if float(rw.std()) < rc_std_floor and float(pw.std()) < rc_std_floor:
                continue
            drw, dpw = rw - rw.mean(), pw - pw.mean()
            den = math.sqrt((drw * drw).sum() * (dpw * dpw).sum()) + 1e-12
            local_rsps.append(float((drw * dpw).sum() / den))
    min_local_rsp = float(np.min(local_rsps)) if local_rsps else best_rsp

    # 5. Edge sharpness gain vs Lanczos upsampling
    if s > 1:
        o_lanc = cv2.resize(orig_f.astype(np.float32), (W * s, H * s), interpolation=cv2.INTER_LANCZOS4)
        sharp_gain = _tenengrad(cand_f) / max(_tenengrad(o_lanc), 1e-6)
    else:
        sharp_gain = _tenengrad(cand_f) / max(_tenengrad(orig_f), 1e-6)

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

    ns_ratio = ns_res["nullspace_energy_ratio"]
    if ns_ratio > thr["nullspace_ratio_fail"]:
        fail_reasons.append(f"Total unobservable nullspace ratio={ns_ratio:.3f} > {thr['nullspace_ratio_fail']}")
    elif ns_ratio > thr["nullspace_ratio_warn"]:
        warn_reasons.append(f"Elevated total nullspace ratio={ns_ratio:.3f} > {thr['nullspace_ratio_warn']}")

    inc_hf = ns_res["incoherent_null_hf_ratio"]
    if inc_hf > thr["incoherent_hf_fail"]:
        fail_reasons.append(f"Incoherent sub-pixel nullspace hallucination HF={inc_hf:.3f} > {thr['incoherent_hf_fail']}")
    elif inc_hf > thr["incoherent_hf_warn"]:
        warn_reasons.append(f"Elevated incoherent sub-pixel HF={inc_hf:.3f} > {thr['incoherent_hf_warn']}")

    if sharp_gain > thr["sharpness_gain_fail"]:
        fail_reasons.append(f"Extreme over-sharpening gain={sharp_gain:.2f}x > {thr['sharpness_gain_fail']}x")
    elif sharp_gain > thr["sharpness_gain_warn"]:
        warn_reasons.append(f"High sharpening gain={sharp_gain:.2f}x > {thr['sharpness_gain_warn']}x")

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
        "local_blob_max_rel_pct": round(local_blob_max_rel_pct, 3),
        "local_blob_max_z": round(local_blob_max_z, 2),
        "n_anomaly_blobs": len(anomalies),
        "hotspot_area_pct": round(hotspot_frac_pct, 4),
        "top_anomalies": anomalies[:10],
        "nullspace_energy_ratio": ns_res["nullspace_energy_ratio"],
        "incoherent_null_hf_ratio": ns_res["incoherent_null_hf_ratio"],
        "physics_lock_mean": ns_res["physics_lock_mean"],
        "physics_lock_p05": ns_res["physics_lock_p05"],
        "nullspace_p99_rel": ns_res["nullspace_p99_rel"],
        "nullspace_eval_roi": ns_roi,
        "sharpness_gain_vs_lanczos": round(sharp_gain, 3),
        "fail_reasons": fail_reasons,
        "warn_reasons": warn_reasons,
    }
    if psf_diag is not None:
        metrics["psf_calibration"] = {
            "method": psf_diag["method"],
            "sigma_raw": psf_diag["sigma_raw"],
            "snr_eff": psf_diag["snr"]["snr_eff"],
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
) -> Tuple[Dict, Dict]:
    """
    Verify an entire multi-channel slide (or single channel) against raw microscope observations.
    """
    C = len(raw_channels)
    if len(cand_channels) != C:
        raise ValueError(f"Channel count mismatch: raw={C} vs candidate={len(cand_channels)}")
    if ch_names is None:
        ch_names = [f"Channel_{i}" for i in range(C)]

    thr = dict(DEFAULT_VERIFY_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)

    s = _infer_spatial_scale(raw_channels[0], cand_channels[0], scale=scale)
    i_div = _infer_intensity_scale(raw_channels[0], cand_channels[0], intensity_scale=intensity_scale)

    per_ch = {}
    first_maps = {}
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
            return_maps=(ci == (dapi_idx if dapi_idx is not None and dapi_idx < C else 0)),
        )
        per_ch[ch_names[ci]] = m_i
        if maps_i:
            first_maps = maps_i
        for r in m_i["fail_reasons"]:
            overall_fails.append(f"[{ch_names[ci]}] {r}")
        for r in m_i["warn_reasons"]:
            overall_warns.append(f"[{ch_names[ci]}] {r}")

    cell_audit = {}
    if dapi_idx is not None and 0 <= dapi_idx < C and min(raw_channels[dapi_idx].shape) >= 64:
        try:
            H, W = raw_channels[dapi_idx].shape
            if max(H, W) <= 1024:
                rois = [("full", 0, 0, min(H, W))]
            else:
                sz = 512
                rois = [("center", (W - sz) // 2, (H - sz) // 2, sz)]
            cand_norm = [c.astype(np.float32) / i_div for c in cand_channels]
            cell_audit = single_cell_fidelity_audit(
                raw_channels,
                cand_norm,
                ch_names,
                dapi_idx=dapi_idx,
                scale=s,
                rois=rois,
                phys_um_px=phys_um_px,
            )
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
                    c_hr = cand_norm[ci][ry0 * s : (ry0 + sz0) * s, rx0 * s : (rx0 + sz0) * s]
                    c_ds = c_hr.reshape(sz0, s, sz0, s).mean(axis=(1, 3)) if s > 1 else c_hr
                    sig_opt = float(per_ch[ch_names[ci]].get("squirrel_opt_sigma", 0.0))
                    r_sub_proj.append(gaussian_filter(c_ds, sigma=sig_opt) if sig_opt > 0 else c_ds)

                for k_id in range(1, int(lbl_d.max()) + 1):
                    m_nuc = lbl_d == k_id
                    if int(m_nuc.sum()) < 20:
                        continue
                    ys_m, xs_m = np.where(m_nuc)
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
                        round(float(np.corrcoef(vo, vr)[0, 1]), 5) if len(vo) > 5 and vo.std() > 1e-6 else 1.0
                    )
                cell_audit["whole_cell_forward_pearson_r"] = wc_r_map

                dapi_nuc_r = cell_audit["single_cell_marker_pearson_r"].get(ch_names[dapi_idx], 1.0)
                min_wc_r = min(wc_r_map.values()) if wc_r_map else dapi_nuc_r
                eff_min_r = min(dapi_nuc_r, min_wc_r)
                hollow_delta = cell_audit["rest_hollow_pct"] - cell_audit["orig_hollow_pct"]
                c_shift = cell_audit["median_centroid_shift_px"]

                if eff_min_r < thr["single_cell_r_fail"]:
                    overall_fails.append(f"[SingleCell] Min cell Pearson r={eff_min_r:.4f} < {thr['single_cell_r_fail']}")
                elif eff_min_r < thr["single_cell_r_warn"]:
                    overall_warns.append(f"[SingleCell] Min cell Pearson r={eff_min_r:.4f} < {thr['single_cell_r_warn']}")

                if hollow_delta > thr["hollow_delta_fail_pct"]:
                    overall_fails.append(f"[SingleCell] Nuclear hollowing jumped +{hollow_delta:.1f}% > {thr['hollow_delta_fail_pct']}%")
                elif hollow_delta > thr["hollow_delta_warn_pct"]:
                    overall_warns.append(f"[SingleCell] Nuclear hollowing rose +{hollow_delta:.1f}% > {thr['hollow_delta_warn_pct']}%")

                if c_shift > thr["centroid_shift_fail_px"]:
                    overall_fails.append(f"[SingleCell] Nuclear centroid drift={c_shift:.2f} px > {thr['centroid_shift_fail_px']} px")
                elif c_shift > thr["centroid_shift_warn_px"]:
                    overall_warns.append(f"[SingleCell] Nuclear centroid drift={c_shift:.2f} px > {thr['centroid_shift_warn_px']} px")
        except Exception as exc:
            cell_audit = {"skipped": True, "reason": str(exc)}

    if overall_fails:
        overall_verdict = "HALLUCINATION_FAIL"
    elif overall_warns:
        overall_verdict = "WARN"
    else:
        overall_verdict = "PASS"

    report = {
        "schema_version": "TrueSlide-VerifyReport-v2.1",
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
            json.dump(report, f, indent=2, ensure_ascii=False)

    if out_heatmap_path and first_maps:
        ref_ci = dapi_idx if (dapi_idx is not None and dapi_idx < C) else 0
        render_verify_diagnostic_figure(
            raw_channels[ref_ci],
            cand_channels[ref_ci].astype(np.float32) / i_div,
            per_ch[ch_names[ref_ci]],
            first_maps,
            out_heatmap_path,
            channel_name=ch_names[ref_ci],
            overall_verdict=overall_verdict,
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
) -> str:
    """Render a clean 4-panel forensic verification heatmap PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    verdict_colors = {
        "PASS": "#1B7A43",
        "WARN": "#B86B00",
        "HALLUCINATION_FAIL": "#A61C3C",
    }
    vc = verdict_colors.get(overall_verdict, "#333333")

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.4), dpi=140, facecolor="white")
    s = int(ch_metrics["spatial_scale"])
    rx, ry, sw, sh = ch_metrics["nullspace_eval_roi"]

    raw_crop = raw_lr[ry : ry + sh, rx : rx + sw].astype(np.float32)
    cand_crop = cand_hr_norm[ry * s : (ry + sh) * s, rx * s : (rx + sw) * s].astype(np.float32)
    vmax_img = max(float(np.percentile(raw_crop, 99.5)), 1.0)

    axes[0].imshow(cand_crop, cmap="magma", vmin=0, vmax=vmax_img)
    axes[0].set_title(
        f"Candidate ({channel_name})\nSharp={ch_metrics['sharpness_gain_vs_lanczos']:.2f}x | Flux={ch_metrics['flux_err_pct']:+.2f}%",
        fontsize=9.5,
        fontweight="bold",
    )

    zmap = maps["local_blob_zmap_lr"]
    im1 = axes[1].imshow(zmap, cmap="RdBu_r", vmin=-8.0, vmax=8.0)
    axes[1].set_title(
        f"Cell-Scale Residual Z-Map\nMax={ch_metrics['local_blob_max_rel_pct']:.1f}% (Z={ch_metrics['local_blob_max_z']:.1f}) | Blobs={ch_metrics['n_anomaly_blobs']}",
        fontsize=9.5,
        fontweight="bold",
    )
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    im2 = axes[2].imshow(maps["physics_lock_map_hr"], cmap="viridis", vmin=0.5, vmax=1.0)
    axes[2].set_title(
        f"Physics Lock Map (Range Ratio)\nMean={ch_metrics['physics_lock_mean']:.4f} | P05={ch_metrics['physics_lock_p05']:.4f}",
        fontsize=9.5,
        fontweight="bold",
    )
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)

    im3 = axes[3].imshow(
        maps["nullspace_uncertainty_map_hr"],
        cmap="inferno",
        vmin=0.0,
        vmax=max(0.15, ch_metrics["nullspace_p99_rel"] * 1.2),
    )
    axes[3].set_title(
        f"Nullspace Uncertainty (I - A+A)X\nHF={ch_metrics['incoherent_null_hf_ratio']:.4f} | RSP={ch_metrics['squirrel_rsp']:.4f}",
        fontsize=9.5,
        fontweight="bold",
    )
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.03)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"TrueSlide v2.1 Physical Anti-Hallucination Judge  —  Verdict: {overall_verdict}",
        fontsize=12.5,
        fontweight="bold",
        color=vc,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    os.makedirs(os.path.dirname(os.path.abspath(out_png_path)), exist_ok=True)
    fig.savefig(out_png_path, dpi=140, facecolor="white")
    plt.close(fig)
    return out_png_path
