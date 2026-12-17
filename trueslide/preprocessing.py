"""
Physics-Based Preprocessing for Multi-Round mIF Whole-Slide Images:
  1. Automatic scanner rotation angle & periodic tile pitch detection
  2. BaSiC-inspired periodic flat-field checkerboard shading removal
  3. Variance-stabilizing Anscombe + Symlet-4 BayesShrink wavelet shot-noise removal
  4. Conservative lower-envelope autofluorescence (AF) visual unmixing
"""

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pywt
from scipy.ndimage import binary_erosion, gaussian_filter


def detect_scanner_tile_geometry(
    valid_mask: np.ndarray,
    shading_proxy: np.ndarray,
    tissue_mask: np.ndarray,
    min_tile_px: float = 600.0,
    max_tile_px: float = 2800.0,
) -> Tuple[float, float, float]:
    """Detect scanner frame rotation angle (deg) and periodic tile pitch (tile_w, tile_h)."""
    H, W = valid_mask.shape
    x_start, x_end = int(W * 0.2), int(W * 0.85)
    step = max(20, (x_end - x_start) // 50)
    top_ys = [(xp, int(np.where(valid_mask[:, xp])[0][0])) for xp in range(x_start, x_end, step) if np.any(valid_mask[:, xp])]
    if len(top_ys) >= 4:
        slope, _ = np.polyfit([a[0] for a in top_ys], [a[1] for a in top_ys], 1)
        angle_deg = float(math.degrees(math.atan(slope)))
    else:
        angle_deg = 0.0

    ds = 4
    s4 = cv2.resize(shading_proxy.astype(np.float32), (W // ds, H // ds), interpolation=cv2.INTER_AREA)
    v4 = cv2.resize(valid_mask.astype(np.float32), (W // ds, H // ds), interpolation=cv2.INTER_NEAREST) > 0.5
    t4 = cv2.resize(tissue_mask.astype(np.float32), (W // ds, H // ds), interpolation=cv2.INTER_NEAREST) > 0.5
    M4 = cv2.getRotationMatrix2D((s4.shape[1] / 2.0, s4.shape[0] / 2.0), angle_deg, 1.0)
    rot_p = cv2.warpAffine(s4, M4, (s4.shape[1], s4.shape[0]), flags=cv2.INTER_LINEAR)
    rot_v = cv2.warpAffine(v4.astype(np.float32), M4, (s4.shape[1], s4.shape[0]), flags=cv2.INTER_NEAREST) > 0.5
    rot_t = cv2.warpAffine(t4.astype(np.float32), M4, (s4.shape[1], s4.shape[0]), flags=cv2.INTER_NEAREST) > 0.5

    bg4 = rot_v & (~rot_t)
    ys_b, xs_b = np.where(rot_v)
    y0b, y1b = int(np.percentile(ys_b, 5)), int(np.percentile(ys_b, 95))
    x0b, x1b = int(np.percentile(xs_b, 5)), int(np.percentile(xs_b, 95))
    px_prof = np.nanmedian(np.where(bg4[y0b:y1b, x0b:x1b], rot_p[y0b:y1b, x0b:x1b], np.nan), axis=0)
    py_prof = np.nanmedian(np.where(bg4[y0b:y1b, x0b:x1b], rot_p[y0b:y1b, x0b:x1b], np.nan), axis=1)

    def _dom_period(vec: np.ndarray, step_px: float) -> float:
        idx = np.arange(len(vec))
        good = np.isfinite(vec)
        if good.sum() < 16:
            return 1024.0
        vf = np.interp(idx, idx[good], vec[good])
        v0 = vf - np.polyval(np.polyfit(idx, vf, 2), idx)
        sp = np.abs(np.fft.rfft(v0))
        fr = np.fft.rfftfreq(len(v0)) / step_px
        mk = (fr >= 1.0 / max_tile_px) & (fr <= 1.0 / min_tile_px)
        if not np.any(mk):
            return 1024.0
        return float(1.0 / fr[mk][np.argmax(sp[mk])])

    return angle_deg, _dom_period(px_prof, float(ds)), _dom_period(py_prof, float(ds))


def flatfield_correct_channel(
    img: np.ndarray,
    valid_mask: np.ndarray,
    angle_deg: float,
    tile_w: float,
    tile_h: float,
    border_erode_px: int = 16,
) -> Tuple[np.ndarray, Dict]:
    """
    BaSiC-inspired full-resolution periodic tile shading & macro background removal.
    Strictly preserves cellular foreground peaks above background.
    """
    H, W = img.shape
    max_val = 255.0 if (img.dtype == np.uint8 or float(np.max(img)) <= 255.0) else 65535.0
    val_clean = binary_erosion(valid_mask, iterations=border_erode_px) if border_erode_px > 0 else valid_mask.copy()

    scale = 2 if min(H, W) >= 1024 else 1
    img_s = cv2.resize(img.astype(np.float32), (W // scale, H // scale), interpolation=cv2.INTER_AREA)
    val_s = cv2.resize(val_clean.astype(np.float32), (W // scale, H // scale), interpolation=cv2.INTER_NEAREST) > 0.5
    Hs, Ws = img_s.shape
    M = cv2.getRotationMatrix2D((Ws / 2.0, Hs / 2.0), angle_deg, 1.0)
    M_inv = cv2.getRotationMatrix2D((Ws / 2.0, Hs / 2.0), -angle_deg, 1.0)

    rot_img = cv2.warpAffine(img_s, M, (Ws, Hs), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rot_val = cv2.warpAffine(val_s.astype(np.float32), M, (Ws, Hs), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.5

    tw = max(32, int(round(tile_w / scale)))
    th = max(32, int(round(tile_h / scale)))
    valid_vals = rot_img[rot_val]
    clip_hi = float(np.percentile(valid_vals, 82)) if len(valid_vals) > 0 else max_val
    bg_proxy = np.where(rot_val, np.minimum(rot_img, clip_hi), np.nan)

    ys_v, xs_v = np.where(rot_val)
    if len(ys_v) == 0:
        return img.astype(np.float32), {"n_tiles": 0, "reduction_pct": 0.0}
    y0_b, y1_b = int(ys_v.min()) + 4, int(ys_v.max()) - 4
    x0_b, x1_b = int(xs_v.min()) + 4, int(xs_v.max()) - 4
    tiles = []
    for yy in range(y0_b, y1_b - th + 1, th):
        for xx in range(x0_b, x1_b - tw + 1, tw):
            blk = bg_proxy[yy : yy + th, xx : xx + tw]
            if np.isfinite(blk).mean() > 0.80:
                tiles.append(blk)

    if len(tiles) < 4:
        return img.astype(np.float32), {"n_tiles": len(tiles), "reduction_pct": 0.0}

    tile_med = np.nanmedian(np.stack(tiles, axis=0), axis=0)
    tile_med = np.where(np.isfinite(tile_med), tile_med, float(np.nanmedian(tile_med)))
    tile_smooth = gaussian_filter(tile_med, sigma=min(10.0, max(2.0, min(tw, th) / 25.0)))
    med_tile = float(np.median(tile_smooth))

    shading_rot = np.full((Hs, Ws), med_tile, dtype=np.float32)
    for yy in range(y0_b - th, Hs + th, th):
        for xx in range(x0_b - tw, Ws + tw, tw):
            sy0, sy1 = max(0, yy), min(Hs, yy + th)
            sx0, sx1 = max(0, xx), min(Ws, xx + tw)
            if sy1 > sy0 and sx1 > sx0:
                ty0, tx0 = sy0 - yy, sx0 - xx
                shading_rot[sy0:sy1, sx0:sx1] = tile_smooth[ty0 : ty0 + (sy1 - sy0), tx0 : tx0 + (sx1 - sx0)]

    res_rot = np.where(rot_val, rot_img - shading_rot + med_tile, np.nan)
    med_r = float(np.nanmedian(res_rot))
    macro_bg = gaussian_filter(np.where(np.isfinite(res_rot), np.minimum(res_rot, clip_hi), med_r), sigma=min(100.0, min(Hs, Ws) / 6.0))
    total_bg_rot = (shading_rot - med_tile) + (macro_bg - med_r)
    bg_field_s = cv2.warpAffine(total_bg_rot, M_inv, (Ws, Hs), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    sig_eval = min(15.0, min(Hs, Ws) / 20.0)
    b_before = float(np.std(gaussian_filter(np.where(val_s, np.minimum(img_s, clip_hi), med_r), sigma=sig_eval)[val_s]))
    corr_s = np.where(val_s, np.clip(img_s - bg_field_s, 0.0, max_val), 0.0)
    b_after = float(np.std(gaussian_filter(np.where(val_s, np.minimum(corr_s, clip_hi), med_r), sigma=sig_eval)[val_s]))

    bg_full = cv2.resize(bg_field_s, (W, H), interpolation=cv2.INTER_LINEAR)
    out = np.where(val_clean, np.clip(img.astype(np.float32) - bg_full, 0.0, max_val), 0.0).astype(np.float32)
    stats = {
        "n_tiles": len(tiles),
        "bg_grid_std_before": round(b_before, 4),
        "bg_grid_std_after": round(b_after, 4),
        "reduction_pct": round((1.0 - b_after / max(b_before, 1e-6)) * 100.0, 1),
    }
    return out, stats


def anscombe_wavelet_denoise(
    img_f32: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    wavelet: str = "sym4",
    level: int = 3,
    strength: float = 1.0,
) -> np.ndarray:
    """
    Zero-hallucination Variance-Stabilizing Anscombe Transform + Symlet BayesShrink.
    Stabilizes Poisson photon shot noise before analytic wavelet thresholding.
    """
    x = np.maximum(img_f32.astype(np.float32), 0.0)
    max_val = 255.0 if float(np.max(x)) <= 255.0 else 65535.0
    z = 2.0 * np.sqrt(x + 3.0 / 8.0)
    if valid_mask is not None and valid_mask.any():
        med = float(np.median(z[valid_mask]))
        z_work = np.where(valid_mask, z, med)
    else:
        z_work = z

    coeffs = pywt.wavedec2(z_work, wavelet=wavelet, level=level, mode="symmetric")
    cA = coeffs[0]
    cD1 = coeffs[-1][2]
    sigma = float(np.median(np.abs(cD1 - np.median(cD1))) / 0.6745) * strength

    new_coeffs = [cA]
    for cH, cV, cD in coeffs[1:]:
        sub_out = []
        for sub in (cH, cV, cD):
            var_y = float(np.mean(sub * sub))
            sig_x = math.sqrt(max(var_y - sigma * sigma, 0.0))
            thr = (sigma * sigma / sig_x) if sig_x > 1e-6 else float(np.max(np.abs(sub)))
            sub_out.append(pywt.threshold(sub, value=thr, mode="soft"))
        new_coeffs.append(tuple(sub_out))

    z_den = pywt.waverec2(new_coeffs, wavelet=wavelet, mode="symmetric")[: x.shape[0], : x.shape[1]]
    z_den = np.maximum(z_den, 1e-3)
    x_den = np.clip((z_den / 2.0) ** 2 - 3.0 / 8.0, 0.0, max_val).astype(np.float32)
    if valid_mask is not None:
        x_den = np.where(valid_mask, x_den, 0.0)
    return x_den


def lower_envelope_af_unmix(
    signal_ch: np.ndarray,
    af_ch: np.ndarray,
    safety_factor: float = 0.90,
    bg_percentile: float = 10.0,
) -> Tuple[np.ndarray, Dict]:
    """
    Conservative physical lower-envelope autofluorescence subtraction (for visualization
    and crosstalk inspection; keep quantitative archives unsubtracted by default).
    """
    s = signal_ch.astype(np.float32)
    af = af_ch.astype(np.float32)
    af_base = float(np.percentile(af, bg_percentile))
    af_ex = np.maximum(af - af_base, 0.0)
    hi_mask = af_ex > float(np.percentile(af_ex, 80))
    if hi_mask.sum() > 100:
        ratio = s[hi_mask] / np.maximum(af_ex[hi_mask], 1.0)
        alpha_est = float(np.percentile(ratio, 10))
        corr_r = float(np.corrcoef(s.ravel(), af.ravel())[0, 1])
    else:
        alpha_est = 0.0
        corr_r = 0.0
    alpha_use = min(alpha_est, 1.0) * safety_factor
    unmixed = np.maximum(s - alpha_use * af_ex, 0.0).astype(np.float32)
    return unmixed, {
        "signal_af_pearson_r": round(corr_r, 4),
        "alpha_lower_envelope_p10": round(alpha_est, 4),
        "alpha_applied": round(alpha_use, 4),
    }
