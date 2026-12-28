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


def _check_image(image: np.ndarray, name: str) -> None:
    if (not isinstance(image, np.ndarray) or image.ndim != 2 or not image.size
            or image.dtype.kind not in "uif"):
        raise ValueError(f"{name} must be a nonempty numeric 2D image")
    lo, hi = float(image.min()), float(image.max())
    if not math.isfinite(lo) or not math.isfinite(hi) or lo < 0 or hi > np.finfo(np.float32).max:
        raise ValueError(f"{name} requires finite, nonnegative intensities in float32 range")


def _mask(mask: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    if not isinstance(mask, np.ndarray) or mask.shape != shape or mask.dtype.kind not in "buif":
        raise ValueError("Mask must match the image shape")
    if mask.dtype.kind == "f" and not np.isfinite(mask).all():
        raise ValueError("Mask values must be finite")
    return mask.astype(bool, copy=False)


def _upper_limit(image: np.ndarray) -> float:
    # A dim channel may gain intensity during correction. Its peak does not
    # determine the detector range. Floating-point input has no known bit depth.
    return float(np.iinfo(image.dtype).max if image.dtype.kind in "iu" else np.finfo(np.float32).max)


def detect_scanner_tile_geometry(
    valid_mask: np.ndarray,
    shading_proxy: np.ndarray,
    tissue_mask: np.ndarray,
    min_tile_px: float = 600.0,
    max_tile_px: float = 2800.0,
) -> Tuple[float, float, float]:
    """Estimate grid angle and pitches, raising ValueError for unsupported profiles.

    The top edge of the valid scan defines the angle. An observed spectral
    peak is a candidate pitch and does not establish an instrumental cause.
    """
    _check_image(shading_proxy, "shading_proxy")
    valid_mask = _mask(valid_mask, shading_proxy.shape)
    tissue_mask = _mask(tissue_mask, shading_proxy.shape)
    if not (math.isfinite(min_tile_px) and math.isfinite(max_tile_px) and 2 <= min_tile_px < max_tile_px):
        raise ValueError("Require finite pitches with 2 <= min_tile_px < max_tile_px")
    if not valid_mask.any():
        raise ValueError("No valid pixels to estimate scanner geometry")
    if shading_proxy.min() == shading_proxy.max():
        raise ValueError("No shading contrast to estimate scanner geometry")
    H, W = valid_mask.shape
    if min(H, W) < 2 * min_tile_px:
        raise ValueError("Pitch estimation needs at least two complete periods per axis")
    x_start, x_end = int(W * 0.2), int(W * 0.85)
    step = max(20, (x_end - x_start) // 50)
    top_ys = [(xp, int(np.where(valid_mask[:, xp])[0][0])) for xp in range(x_start, x_end, step) if np.any(valid_mask[:, xp])]
    if len(top_ys) >= 4:
        slope, _ = np.polyfit([a[0] for a in top_ys], [a[1] for a in top_ys], 1)
        angle_deg = float(math.degrees(math.atan(slope)))
    else:
        angle_deg = 0.0

    ds = max(1, min(4, int(min_tile_px / 4)))
    s4 = cv2.resize(shading_proxy.astype(np.float32), (W // ds, H // ds), interpolation=cv2.INTER_AREA)
    v4 = cv2.resize(valid_mask.astype(np.float32), (W // ds, H // ds), interpolation=cv2.INTER_NEAREST) > 0.5
    t4 = cv2.resize(tissue_mask.astype(np.float32), (W // ds, H // ds), interpolation=cv2.INTER_NEAREST) > 0.5
    M4 = cv2.getRotationMatrix2D((s4.shape[1] / 2.0, s4.shape[0] / 2.0), angle_deg, 1.0)
    rot_p = cv2.warpAffine(s4, M4, (s4.shape[1], s4.shape[0]), flags=cv2.INTER_LINEAR)
    rot_v = cv2.warpAffine(v4.astype(np.float32), M4, (s4.shape[1], s4.shape[0]), flags=cv2.INTER_NEAREST) > 0.5
    rot_t = cv2.warpAffine(t4.astype(np.float32), M4, (s4.shape[1], s4.shape[0]), flags=cv2.INTER_NEAREST) > 0.5

    bg4 = rot_v & (~rot_t)
    if not bg4.any():
        raise ValueError("No background pixels to estimate scanner geometry")
    ys_b, xs_b = np.where(rot_v)
    y0b, y1b = np.percentile(ys_b, [5, 95]).astype(int)
    x0b, x1b = np.percentile(xs_b, [5, 95]).astype(int)
    region = np.s_[y0b:y1b + 1, x0b:x1b + 1]
    background = np.ma.array(rot_p[region], mask=~bg4[region])

    def _dom_period(axis: int, step_px: float) -> float:
        vec = np.ma.median(background, axis=axis).filled(np.nan)
        idx = np.arange(len(vec))
        good = np.isfinite(vec)
        if good.sum() < 16:
            raise ValueError("Too little background along one scanner axis")
        vf = np.interp(idx, idx[good], vec[good])
        v0 = vf - np.polyval(np.polyfit(idx, vf, 2), idx)
        if v0.std() <= np.finfo(np.float32).eps * max(1.0, abs(vf).max()):
            raise ValueError("No periodic contrast along one scanner axis")
        # Windowing limits spectral leakage. Padding samples the peak more
        # finely without implying higher physical resolution.
        n_fft = 16 * len(v0)
        sp = np.abs(np.fft.rfft(v0 * np.hanning(len(v0)), n=n_fft))
        fr = np.fft.rfftfreq(n_fft, d=step_px)
        mk = (fr >= max(1.0 / max_tile_px, 2.0 / (len(v0) * step_px))) & (fr <= 1.0 / min_tile_px)
        if not np.any(mk):
            raise ValueError("No resolvable scanner periods inside requested range")
        return float(1.0 / fr[mk][np.argmax(sp[mk])])

    return angle_deg, _dom_period(0, W / s4.shape[1]), _dom_period(1, H / s4.shape[0])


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
    Pixels excluded by border erosion retain their input intensity. A skipped
    correction returns a float32 copy and no estimate of shading reduction.
    """
    _check_image(img, "img")
    valid_mask = _mask(valid_mask, img.shape)
    if not math.isfinite(angle_deg) or not all(math.isfinite(v) and v >= 2 for v in (tile_w, tile_h)):
        raise ValueError("Require a finite rotation angle and tile pitches of at least two pixels")
    if not isinstance(border_erode_px, (int, np.integer)) or border_erode_px < 0:
        raise ValueError("border_erode_px must be a nonnegative integer")

    def _skip(status: str, n_tiles: int = 0) -> Tuple[np.ndarray, Dict]:
        return img.astype(np.float32), {"status": status, "n_tiles": n_tiles, "reduction_pct": None}

    H, W = img.shape
    max_val = _upper_limit(img)
    val_clean = binary_erosion(valid_mask, iterations=border_erode_px) if border_erode_px > 0 else valid_mask.copy()

    if not val_clean.any():
        return _skip("no_valid_interior")
    scale = 2 if min(H, W) >= 1024 and min(tile_w, tile_h) >= 4 else 1
    img_s = cv2.resize(img.astype(np.float32), (W // scale, H // scale), interpolation=cv2.INTER_AREA)
    val_s = cv2.resize(val_clean.astype(np.float32), (W // scale, H // scale), interpolation=cv2.INTER_NEAREST) > 0.5
    Hs, Ws = img_s.shape
    M = cv2.getRotationMatrix2D((Ws / 2.0, Hs / 2.0), angle_deg, 1.0)
    M_inv = cv2.getRotationMatrix2D((Ws / 2.0, Hs / 2.0), -angle_deg, 1.0)

    rot_img = cv2.warpAffine(img_s, M, (Ws, Hs), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rot_val = cv2.warpAffine(val_s.astype(np.float32), M, (Ws, Hs), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.5

    tw = int(round(tile_w / scale))
    th = int(round(tile_h / scale))
    valid_vals = rot_img[rot_val]
    if not valid_vals.size:
        return _skip("no_valid_interior")
    if valid_vals.min() == valid_vals.max():
        return _skip("constant_input")
    clip_hi = float(np.percentile(valid_vals, 82))
    bg_proxy = np.where(rot_val, np.minimum(rot_img, clip_hi), np.nan)

    ys_v, xs_v = np.where(rot_val)
    y0_b, y1_b = int(ys_v.min()) + 4, int(ys_v.max()) - 4
    x0_b, x1_b = int(xs_v.min()) + 4, int(xs_v.max()) - 4
    tiles = []
    for yy in range(y0_b, y1_b - th + 1, th):
        for xx in range(x0_b, x1_b - tw + 1, tw):
            blk = bg_proxy[yy : yy + th, xx : xx + tw]
            if np.isfinite(blk).mean() > 0.80:
                tiles.append(blk)

    if len(tiles) < 4:
        return _skip("insufficient_tiles", len(tiles))

    tile_med = np.ma.median(np.ma.masked_invalid(np.stack(tiles, axis=0)), axis=0)
    tile_med = tile_med.filled(float(np.ma.median(tile_med)))
    tile_smooth = gaussian_filter(tile_med, sigma=min(10.0, max(0.5, min(tw, th) / 25.0)), mode="wrap")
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
    out = np.where(val_clean, np.clip(img.astype(np.float32) - bg_full, 0.0, max_val), img).astype(np.float32)
    stats = {
        "status": "corrected",
        "n_tiles": len(tiles),
        "bg_grid_std_before": round(b_before, 4),
        "bg_grid_std_after": round(b_after, 4),
        "reduction_pct": round((1.0 - b_after / b_before) * 100.0, 1) if b_before > 1e-6 else None,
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
    Variance-stabilizing Anscombe Transform + Symlet BayesShrink.
    Stabilizes Poisson photon shot noise before analytic wavelet thresholding.
    """
    _check_image(img_f32, "img_f32")
    if not isinstance(level, (int, np.integer)) or level < 1:
        raise ValueError("level must be a positive integer")
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("strength must be finite and nonnegative")
    x = img_f32.astype(np.float32)
    max_val = _upper_limit(img_f32)
    if valid_mask is not None:
        valid_mask = _mask(valid_mask, x.shape)
        x[~valid_mask] = 0.0
    level = min(level, pywt.dwtn_max_level(x.shape, wavelet))
    if not strength or not level or x.max() == x.min():
        return x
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

    if sigma == 0:
        return x
    new_coeffs = [cA]
    for cH, cV, cD in coeffs[1:]:
        sub_out = []
        for sub in (cH, cV, cD):
            var_y = float(np.mean(sub * sub))
            sig_x = math.sqrt(max(var_y - sigma * sigma, 0.0))
            thr = (sigma * sigma / sig_x) if sig_x > 1e-6 else float(np.max(np.abs(sub)))
            sub_out.append(pywt.threshold(sub, value=thr, mode="soft") if thr > 0 else sub)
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
    _check_image(signal_ch, "signal_ch")
    _check_image(af_ch, "af_ch")
    if signal_ch.shape != af_ch.shape:
        raise ValueError("Signal and autofluorescence images must have matching shapes")
    if not 0 <= safety_factor <= 1 or not 0 <= bg_percentile <= 100:
        raise ValueError("Require safety_factor in [0,1] and bg_percentile in [0,100]")
    s = signal_ch.astype(np.float32)
    af = af_ch.astype(np.float32)
    af_base = float(np.percentile(af, bg_percentile))
    af_ex = np.maximum(af - af_base, 0.0)
    hi_mask = af_ex > float(np.percentile(af_ex, 80))
    if hi_mask.sum() > 100:
        ratio = s[hi_mask] / np.maximum(af_ex[hi_mask], 1.0)
        alpha_est = float(np.percentile(ratio, 10))
    else:
        alpha_est = None
    corr_r = (float(np.corrcoef(s.ravel(), af.ravel())[0, 1])
              if s.max() > s.min() and af.max() > af.min() else None)
    alpha_use = min(alpha_est, 1.0) * safety_factor if alpha_est is not None else 0.0
    unmixed = np.maximum(s - alpha_use * af_ex, 0.0).astype(np.float32)
    return unmixed, {
        "n_high_af_pixels": int(hi_mask.sum()),
        "signal_af_pearson_r": round(corr_r, 4) if corr_r is not None else None,
        "alpha_lower_envelope_p10": round(alpha_est, 4) if alpha_est is not None else None,
        "alpha_applied": round(alpha_use, 4),
    }
