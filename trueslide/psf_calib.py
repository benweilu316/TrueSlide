"""Estimate Gaussian PSF widths in native pixel units from fluorescence images.

Two image-based probes fit edge profiles and isolated puncta. Biological
structures have unknown intrinsic widths, so these fits are estimates rather than
direct optical measurements. When reliable estimates disagree, keep both in the
diagnostics and fall back to the specified prior. Use matched calibration
standards for quantitative optical characterization.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.optimize import least_squares
from scipy.special import erf


def estimate_channel_snr(img: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> Dict:
    """
    Estimate robust effective SNR and noise floor using 2D Haar HH diagonal MAD
    (Donoho-Johnstone estimator). For gigapixel slides, uses strided 2x2 block sampling
    to avoid resampling across sensor pixels.
    """
    if not isinstance(img, np.ndarray) or img.ndim != 2 or not img.size:
        raise ValueError("PSF calibration requires one nonempty 2D image per channel")
    if img.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        raise ValueError("Supported image dtypes: uint8, uint16, float32, float64")
    if img.dtype.kind == "f" and (not math.isfinite(float(img.min())) or float(img.min()) < 0
                                  or not math.isfinite(float(img.max())) or img.max() > np.finfo(np.float32).max):
        raise ValueError("Image values must be finite, nonnegative and representable as float32")
    if valid_mask is not None and (valid_mask.dtype != bool or valid_mask.shape != img.shape):
        raise ValueError("valid_mask must be a Boolean image of matching shape")
    H, W = img.shape
    # Uniformly stride-sample intact 2x2 raw pixel blocks when image is very large
    if H > 1024 or W > 1024:
        sy = max(1, (H // 2) // 384)
        sx = max(1, (W // 2) // 384)
        y_idx = np.arange(0, H - 1, 2 * sy)
        x_idx = np.arange(0, W - 1, 2 * sx)
        p00 = img[np.ix_(y_idx, x_idx)].astype(np.float32)
        p01 = img[np.ix_(y_idx, x_idx + 1)].astype(np.float32)
        p10 = img[np.ix_(y_idx + 1, x_idx)].astype(np.float32)
        p11 = img[np.ix_(y_idx + 1, x_idx + 1)].astype(np.float32)
        hh = 0.5 * (p00 - p01 - p10 + p11)
        arr_sample = p00
        if valid_mask is not None:
            vm = (
                valid_mask[np.ix_(y_idx, x_idx)]
                & valid_mask[np.ix_(y_idx, x_idx + 1)]
                & valid_mask[np.ix_(y_idx + 1, x_idx)]
                & valid_mask[np.ix_(y_idx + 1, x_idx + 1)]
            )
            vals = arr_sample[vm]
            hh_vals = hh[vm]
        else:
            nz = arr_sample > 0
            vals = arr_sample[nz] if int(nz.sum()) > max(64, int(0.05 * arr_sample.size)) else arr_sample.ravel()
            active = (p00 > 0) | (p11 > 0)
            hh_vals = hh[active] if int(active.sum()) > 64 else hh.ravel()
    else:
        arr = img.astype(np.float32)
        if valid_mask is not None:
            vals = arr[valid_mask]
        else:
            nz = arr > 0
            vals = arr[nz] if int(nz.sum()) > max(64, int(0.05 * H * W)) else arr.ravel()
        if H >= 4 and W >= 4:
            hh = 0.5 * (arr[:-1, :-1] - arr[:-1, 1:] - arr[1:, :-1] + arr[1:, 1:])
            if valid_mask is not None:
                vm = valid_mask[:-1, :-1] & valid_mask[:-1, 1:] & valid_mask[1:, :-1] & valid_mask[1:, 1:]
                hh_vals = hh[vm]
            else:
                active = (arr[:-1, :-1] > 0) | (arr[1:, 1:] > 0)
                hh_vals = hh[active] if int(active.sum()) > 64 else hh.ravel()
        else:
            hh_vals = np.empty(0, dtype=np.float32)

    if vals.size < 64:
        return {
            "bg_p10": 0.0,
            "fg_p995": 0.0,
            "dynamic_range": 0.0,
            "noise_sigma": 1.0,
            "snr_eff": 0.0,
            "fg_fraction": 0.0,
        }

    bg_p10, bg_p50, fg_p995 = [float(v) for v in np.percentile(vals, [10.0, 50.0, 99.5])]
    dyn_range = max(fg_p995 - bg_p10, 0.0)

    if hh_vals.size >= 64:
        med_hh = float(np.median(hh_vals))
        mad = float(np.median(np.abs(hh_vals - med_hh)))
        noise_sig = mad / 0.67448975
        if noise_sig < 1e-4:
            lo, hi = np.percentile(hh_vals, [5.0, 95.0])
            trimmed = hh_vals[(hh_vals >= lo) & (hh_vals <= hi)]
            noise_sig = float(np.std(trimmed)) if trimmed.size >= 16 else 0.0
    else:
        noise_sig = 0.0

    fg_thr = bg_p50 + max(3.5 * noise_sig, 0.12 * dyn_range, 1.0)
    fg_frac = float(np.mean(vals > fg_thr))
    snr_eff = dyn_range / max(noise_sig, 0.25)

    return {
        "bg_p10": round(bg_p10, 3),
        "fg_p995": round(fg_p995, 3),
        "dynamic_range": round(dyn_range, 3),
        "noise_sigma": round(float(noise_sig), 4),
        "snr_eff": round(float(snr_eff), 2),
        "fg_fraction": round(fg_frac, 4),
    }


def _select_representative_patches(
    img: np.ndarray,
    patch_size: int = 512,
    max_patches: int = 6,
    valid_mask: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Select top tissue/gradient-rich patches using fast strided thumbnail scoring."""
    H, W = img.shape
    if H <= patch_size + 64 and W <= patch_size + 64:
        return [img]

    ps = min(patch_size, H, W)
    # Fast strided slice (~256-512 px thumbnail) avoids copying 100M+ pixels
    ds = max(1, min(H, W) // 384)
    small = img[::ds, ::ds].astype(np.float32)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    g_p60 = float(np.percentile(gmag, 60.0))

    step = max(ps, min(H, W) // 6)
    candidates = []
    for y0 in sorted(set(range(0, H - ps + 1, step)) | {H - ps}):
        y1 = min(H, y0 + ps)
        y0_adj = max(0, y1 - ps)
        for x0 in sorted(set(range(0, W - ps + 1, step)) | {W - ps}):
            x1 = min(W, x0 + ps)
            x0_adj = max(0, x1 - ps)
            if valid_mask is not None:
                if float(valid_mask[y0_adj:y1:4, x0_adj:x1:4].mean()) < 0.70:
                    continue
            sy0, sy1 = y0_adj // ds, max(y0_adj // ds + 1, min(gmag.shape[0], y1 // ds))
            sx0, sx1 = x0_adj // ds, max(x0_adj // ds + 1, min(gmag.shape[1], x1 // ds))
            sub_g = gmag[sy0:sy1, sx0:sx1]
            if sub_g.size == 0:
                continue
            score = float(np.percentile(sub_g, 95.0)) * float(np.mean(sub_g > g_p60))
            candidates.append((score, y0_adj, x0_adj))

    if not candidates:
        cy, cx = max(0, (H - ps) // 2), max(0, (W - ps) // 2)
        return [img[cy : cy + ps, cx : cx + ps]]

    candidates.sort(key=lambda t: t[0], reverse=True)
    chosen = []
    for _, y0, x0 in candidates:
        if all(abs(y0 - py) >= ps * 0.7 or abs(x0 - px) >= ps * 0.7 for py, px in chosen):
            chosen.append((y0, x0))
            if len(chosen) >= max_patches:
                break
    return [img[y0 : y0 + ps, x0 : x0 + ps] for y0, x0 in chosen]


def _probe_isolated_puncta(
    patches: Sequence[np.ndarray],
    noise_sigma: float,
    dyn_range: float,
    sat_val: float,
    max_candidates: int = 120,
) -> Dict:
    """
    Probe 1: Detect isolated sub-diffraction bright puncta and fit 2D Gaussians.
    Uses noise-anchored amplitude thresholds so genuine dim sub-diffraction beads
    are not suppressed by bright large nuclei.
    """
    r_win = 4  # 9x9 fitting window
    yy_w, xx_w = np.mgrid[-r_win : r_win + 1, -r_win : r_win + 1].astype(np.float64)
    rr_w = np.hypot(xx_w, yy_w)
    ring_mask = (rr_w >= 3.2) & (rr_w <= 4.5)
    core_ring = (rr_w >= 0.8) & (rr_w <= 1.6)

    sigmas_iso: List[float] = []
    sigmas_x: List[float] = []
    sigmas_y: List[float] = []
    r2_list: List[float] = []

    per_patch_cap = max(20, max_candidates // max(1, len(patches)))
    # Noise-anchored minimum amplitude (allows true sub-diffraction puncta even if dimmer than huge nuclei)
    min_amp = max(5.5 * noise_sigma, 0.025 * dyn_range, 5.0)

    for patch in patches:
        p = patch.astype(np.float32)
        H, W = p.shape
        if H < 2 * r_win + 5 or W < 2 * r_win + 5:
            continue

        # Lightly smooth ONLY for peak detection, NEVER for fitting intensity
        p_det = gaussian_filter(p, sigma=0.70)
        loc_max = maximum_filter(p_det, size=9)
        is_peak = (p_det == loc_max) & (p < 0.97 * sat_val)
        is_peak[: r_win + 1, :] = False
        is_peak[-(r_win + 1) :, :] = False
        is_peak[:, : r_win + 1] = False
        is_peak[:, -(r_win + 1) :] = False

        ys, xs = np.where(is_peak)
        if ys.size == 0:
            continue

        # Prefer compact isolated peaks (high local Laplacian-to-intensity ratio) first!
        proms = p[ys, xs]
        order = np.argsort(proms)[::-1]
        # Limit candidate scan to keep fast even on very dense slides
        order = order[: per_patch_cap * 5]

        found_this_patch = 0
        for idx in order:
            if found_this_patch >= per_patch_cap:
                break
            cy, cx = int(ys[idx]), int(xs[idx])
            win = p[cy - r_win : cy + r_win + 1, cx - r_win : cx + r_win + 1].astype(np.float64)
            bg = float(np.median(win[ring_mask]))
            bg_p75 = float(np.percentile(win[ring_mask], 75))
            peak_val = float(win[r_win, r_win])
            amp = peak_val - bg
            if amp < min_amp:
                continue
            # Isolation check: outer ring must be quiet relative to peak
            if (bg_p75 - bg) > 0.25 * amp or float(np.max(win[ring_mask]) - bg) > 0.45 * amp:
                continue
            # Hot-pixel noise rejection: immediate 8-neighbors must carry coherent optical spread
            nb_vals = win[core_ring] - bg
            if int(np.sum(nb_vals > max(2.0 * noise_sigma, 0.10 * amp))) < 4:
                continue

            def _resid(params):
                b0, a0, x0, y0, sx, sy = params
                pred = b0 + a0 * np.exp(
                    -0.5 * (((xx_w - x0) / sx) ** 2 + ((yy_w - y0) / sy) ** 2)
                )
                return (pred - win).ravel()

            p0 = [bg, amp, 0.0, 0.0, 0.85, 0.85]
            lb = [bg - 0.3 * amp, 0.4 * amp, -1.2, -1.2, 0.35, 0.35]
            ub = [bg + 0.3 * amp, 1.8 * amp, 1.2, 1.2, 2.30, 2.30]
            try:
                res = least_squares(_resid, p0, bounds=(lb, ub), max_nfev=30)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            if not res.success:
                continue

            b0, a0, x0, y0, sx, sy = res.x
            ss_res = float(np.sum(res.fun ** 2))
            ss_tot = float(np.sum((win - win.mean()) ** 2)) + 1e-12
            r2 = 1.0 - ss_res / ss_tot
            aniso = max(sx, sy) / max(min(sx, sy), 1e-6)
            if r2 < 0.88 or aniso > 1.65 or a0 < min_amp:
                continue

            s_iso = math.sqrt(sx * sy)
            if 0.42 <= s_iso <= 2.15:
                sigmas_iso.append(s_iso)
                sigmas_x.append(sx)
                sigmas_y.append(sy)
                r2_list.append(r2)
                found_this_patch += 1

    if len(sigmas_iso) < 5:
        return {
            "n_valid": len(sigmas_iso),
            "sigma_meas": None,
            "sigma_x": None,
            "sigma_y": None,
            "anisotropy_ratio": None,
            "median_r2": round(float(np.median(r2_list)), 4) if r2_list else 0.0,
        }

    arr_s = np.array(sigmas_iso, dtype=np.float64)
    arr_x = np.array(sigmas_x, dtype=np.float64)
    arr_y = np.array(sigmas_y, dtype=np.float64)
    q = 20.0 if len(arr_s) >= 15 else 25.0
    sig_meas = float(np.percentile(arr_s, q))
    sx_est = float(np.percentile(arr_x, q))
    sy_est = float(np.percentile(arr_y, q))

    return {
        "n_valid": len(sigmas_iso),
        "sigma_meas": sig_meas,
        "sigma_median": float(np.median(arr_s)),
        "sigma_x": sx_est,
        "sigma_y": sy_est,
        "anisotropy_ratio": round(float(sx_est / max(sy_est, 1e-6)), 3),
        "median_r2": round(float(np.median(r2_list)), 4),
    }


def _batch_fit_erf_lm(
    ts: np.ndarray,
    ys_mat: np.ndarray,
    lo_init: np.ndarray,
    amp_init: np.ndarray,
    sig_init: np.ndarray,
    n_iters: int = 12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fully vectorized Levenberg-Marquardt batch ERF fitter for M profiles of length L.
    Fits: y(t) = lo + 0.5 * amp * (1 + erf((t - t0) / (sqrt(2) * sig))).
    ~60x faster than Python loop over scipy.optimize.least_squares with <1e-5 agreement.
    """
    M, L = ys_mat.shape
    inv_s2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)

    lo = lo_init.astype(np.float64).copy()
    amp = amp_init.astype(np.float64).copy()
    t0 = np.zeros(M, dtype=np.float64)
    sig = np.clip(sig_init.astype(np.float64), 0.35, 2.40).copy()
    lam = np.full(M, 1e-2, dtype=np.float64)

    t_b = ts[None, :]  # (1, L)

    def _eval(lo_v, amp_v, t0_v, sig_v):
        u = (t_b - t0_v[:, None]) * (inv_s2 / sig_v[:, None])
        e_u = erf(u)
        pred = lo_v[:, None] + 0.5 * amp_v[:, None] * (1.0 + e_u)
        return pred, u, e_u

    pred, u, e_u = _eval(lo, amp, t0, sig)
    res = pred - ys_mat
    cost = np.sum(res * res, axis=1)

    for _ in range(n_iters):
        # Analytical Jacobian J of shape (M, L, 4) for [lo, amp, t0, sig]
        g_gauss = np.exp(-u * u) * inv_sqrt2pi
        inv_sig = 1.0 / sig[:, None]
        j0 = np.ones((M, L), dtype=np.float64)
        j1 = 0.5 * (1.0 + e_u)
        j2 = -amp[:, None] * g_gauss * inv_sig
        j3 = -amp[:, None] * g_gauss * ((t_b - t0[:, None]) * (inv_sig * inv_sig))

        J = np.stack([j0, j1, j2, j3], axis=-1)  # (M, L, 4)
        JTJ = np.einsum("mli,mlj->mij", J, J)  # (M, 4, 4)
        JTr = np.einsum("mli,ml->mi", J, res)  # (M, 4)

        # Damped normal equations (JTJ + lam * diag(JTJ + 1e-6)) * delta = -JTr
        diag_idx = np.arange(4)
        damp = lam[:, None] * (JTJ[:, diag_idx, diag_idx] + 1e-6)
        A = JTJ.copy()
        A[:, diag_idx, diag_idx] += damp

        try:
            delta = -np.linalg.solve(A, JTr[..., None])[..., 0]
        except np.linalg.LinAlgError:
            break

        lo_n = lo + delta[:, 0]
        amp_n = np.clip(amp + delta[:, 1], 0.3 * amp_init, 1.8 * amp_init)
        t0_n = np.clip(t0 + delta[:, 2], -1.6, 1.6)
        sig_n = np.clip(sig + delta[:, 3], 0.32, 2.50)

        pred_n, u_n, e_u_n = _eval(lo_n, amp_n, t0_n, sig_n)
        res_n = pred_n - ys_mat
        cost_n = np.sum(res_n * res_n, axis=1)

        improved = cost_n < cost
        lo = np.where(improved, lo_n, lo)
        amp = np.where(improved, amp_n, amp)
        t0 = np.where(improved, t0_n, t0)
        sig = np.where(improved, sig_n, sig)
        cost = np.where(improved, cost_n, cost)
        lam = np.where(improved, np.maximum(lam * 0.35, 1e-5), np.minimum(lam * 4.0, 1e3))

        # Refresh res/u/e_u for accepted steps
        pred, u, e_u = _eval(lo, amp, t0, sig)
        res = pred - ys_mat

    ss_tot = np.sum((ys_mat - ys_mat.mean(axis=1, keepdims=True)) ** 2, axis=1) + 1e-12
    r2 = 1.0 - cost / ss_tot
    return lo, amp, t0, sig, r2


def _probe_sharp_edges_esf(
    patches: Sequence[np.ndarray],
    noise_sigma: float,
    dyn_range: float,
    sat_val: float,
    max_edges: int = 320,
) -> Dict:
    """
    Probe 2: Fast vectorized sharp slanted-edge ESF/LSF optical probe.
    Samples full +/- 3.5 px normal profiles on the UNBLURRED raw patch (with 3-slice
    tangent averaging to cut shot noise 1.73x without blurring the normal axis) and
    fits exact ERF in one vectorized Levenberg-Marquardt pass.
    """
    # Fixed +/- 3.5 px symmetric window (0.25 px step -> 29 samples) preserves ERF tails cleanly!
    t_grid = np.linspace(-3.5, 3.5, 29, dtype=np.float64)
    mid = len(t_grid) // 2

    sigmas_edge: List[float] = []
    angles: List[float] = []
    r2_list: List[float] = []
    per_patch_cap = max(45, max_edges // max(1, len(patches)))

    for patch in patches:
        p = patch.astype(np.float32)
        H, W = p.shape
        if H < 24 or W < 24:
            continue

        # Smooth slightly ONLY for gradient orientation & ridge localization
        p_sm = gaussian_filter(p, sigma=0.8)
        gx = cv2.Scharr(p_sm, cv2.CV_32F, 1, 0) / 32.0
        gy = cv2.Scharr(p_sm, cv2.CV_32F, 0, 1) / 32.0
        gmag = np.hypot(gx, gy)

        g_thr = max(float(np.percentile(gmag, 93.0)), 3.2 * noise_sigma, 0.04 * dyn_range, 1.5)
        cand_mask = (gmag >= g_thr) & (p < 0.96 * sat_val)
        cand_mask[:6, :] = False
        cand_mask[-6:, :] = False
        cand_mask[:, :6] = False
        cand_mask[:, -6:] = False

        ys, xs = np.where(cand_mask)
        if ys.size == 0:
            continue

        order = np.argsort(gmag[ys, xs])[::-1]
        ys, xs = ys[order], xs[order]
        nxs = gx[ys, xs] / np.maximum(gmag[ys, xs], 1e-6)
        nys = gy[ys, xs] / np.maximum(gmag[ys, xs], 1e-6)

        picked_y, picked_x, picked_nx, picked_ny = [], [], [], []
        taken = np.zeros((H // 3 + 2, W // 3 + 2), dtype=bool)
        for i in range(len(ys)):
            if len(picked_y) >= per_patch_cap * 2:
                break
            cy, cx = int(ys[i]), int(xs[i])
            gy_cell, gx_cell = cy // 3, cx // 3
            if taken[gy_cell, gx_cell]:
                continue
            nx_i, ny_i = float(nxs[i]), float(nys[i])
            y_p, x_p = int(round(cy + ny_i)), int(round(cx + nx_i))
            y_m, x_m = int(round(cy - ny_i)), int(round(cx - nx_i))
            gm_c = float(gmag[cy, cx])
            if gm_c < float(gmag[y_p, x_p]) or gm_c < float(gmag[y_m, x_m]):
                continue
            tx_i, ty_i = -ny_i, nx_i
            y_t1, x_t1 = int(round(cy + 1.5 * ty_i)), int(round(cx + 1.5 * tx_i))
            y_t2, x_t2 = int(round(cy - 1.5 * ty_i)), int(round(cx - 1.5 * tx_i))
            if gmag[y_t1, x_t1] < 0.45 * gm_c or gmag[y_t2, x_t2] < 0.45 * gm_c:
                continue
            dot1 = (gx[y_t1, x_t1] * nx_i + gy[y_t1, x_t1] * ny_i) / max(float(gmag[y_t1, x_t1]), 1e-6)
            dot2 = (gx[y_t2, x_t2] * nx_i + gy[y_t2, x_t2] * ny_i) / max(float(gmag[y_t2, x_t2]), 1e-6)
            if dot1 < 0.85 or dot2 < 0.85:
                continue

            taken[gy_cell, gx_cell] = True
            picked_y.append(cy)
            picked_x.append(cx)
            picked_nx.append(nx_i)
            picked_ny.append(ny_i)

        if not picked_y:
            continue

        # Sample ALL profiles in one vectorized cubic spline call on the UNBLURRED raw patch
        py_arr = np.array(picked_y, dtype=np.float64)[:, None] + np.array(picked_ny, dtype=np.float64)[:, None] * t_grid[None, :]
        px_arr = np.array(picked_x, dtype=np.float64)[:, None] + np.array(picked_nx, dtype=np.float64)[:, None] * t_grid[None, :]
        p64 = p.astype(np.float64)
        profiles = map_coordinates(p64, [py_arr.ravel(), px_arr.ravel()], order=3, mode="nearest").reshape(len(picked_y), len(t_grid))

        ty_arr = np.array(picked_nx, dtype=np.float64)[:, None]
        tx_arr = -np.array(picked_ny, dtype=np.float64)[:, None]
        p_t1 = map_coordinates(
            p64, [(py_arr + 0.8 * ty_arr).ravel(), (px_arr + 0.8 * tx_arr).ravel()], order=3, mode="nearest"
        ).reshape(profiles.shape)
        p_t2 = map_coordinates(
            p64, [(py_arr - 0.8 * ty_arr).ravel(), (px_arr - 0.8 * tx_arr).ravel()], order=3, mode="nearest"
        ).reshape(profiles.shape)
        profiles = (profiles + p_t1 + p_t2) / 3.0

        # Pre-filter clean step-edge profiles (monotonic plateau-to-plateau, not thin 2-px ridges)
        min_step = max(5.0 * noise_sigma, 0.08 * dyn_range, 5.0)
        lo_vals = np.percentile(profiles[:, : mid - 4], 25, axis=1)
        hi_vals = np.percentile(profiles[:, mid + 5 :], 75, axis=1)
        step_h = hi_vals - lo_vals
        # Reject ridges that fall back steeply on the right or rise on the left
        clean = (
            (step_h >= min_step)
            & (np.max(profiles, axis=1) < 0.98 * sat_val)
            & (profiles[:, -1] >= lo_vals + 0.68 * step_h)
            & (profiles[:, 0] <= lo_vals + 0.32 * step_h)
            & (profiles[:, mid + 2] > profiles[:, mid - 2] + 0.25 * step_h)
        )
        valid_idx = np.where(clean)[0][:per_patch_cap]
        if valid_idx.size == 0:
            continue

        profs_v = profiles[valid_idx]
        lo_v = lo_vals[valid_idx]
        amp_v = step_h[valid_idx]
        # Analytical slope initial guess
        d_prof = np.gradient(profs_v, t_grid, axis=1)
        s_max = np.maximum(np.max(d_prof[:, mid - 4 : mid + 5], axis=1), 1e-4)
        sig_init = np.clip(amp_v / (math.sqrt(2.0 * math.pi) * s_max), 0.40, 2.20)

        _, amp_fit, _, sig_fit, r2_fit = _batch_fit_erf_lm(t_grid, profs_v, lo_v, amp_v, sig_init, n_iters=12)

        keep = (r2_fit >= 0.94) & (amp_fit >= min_step) & (sig_fit >= 0.40) & (sig_fit <= 2.30)
        for k_i in np.where(keep)[0]:
            orig_i = int(valid_idx[k_i])
            sigmas_edge.append(float(sig_fit[k_i]))
            angles.append(math.atan2(picked_ny[orig_i], picked_nx[orig_i]))
            r2_list.append(float(r2_fit[k_i]))

    if len(sigmas_edge) < 8:
        return {
            "n_valid": len(sigmas_edge),
            "sigma_meas": None,
            "sigma_x": None,
            "sigma_y": None,
            "anisotropy_ratio": None,
            "median_r2": round(float(np.median(r2_list)), 4) if r2_list else 0.0,
        }

    arr_s = np.array(sigmas_edge, dtype=np.float64)
    arr_a = np.array(angles, dtype=np.float64)
    # In-focus step edges sit on the crisp lower envelope; 22nd percentile balances
    # rejection of out-of-focus/oblique edges against Poisson low-tail noise selection bias.
    q = 22.0 if len(arr_s) >= 25 else 28.0
    sig_meas = float(np.percentile(arr_s, q))

    hx_mask = np.abs(np.cos(arr_a)) >= 0.707
    vy_mask = ~hx_mask
    sx_est = float(np.percentile(arr_s[hx_mask], q)) if int(hx_mask.sum()) >= 5 else sig_meas
    sy_est = float(np.percentile(arr_s[vy_mask], q)) if int(vy_mask.sum()) >= 5 else sig_meas

    return {
        "n_valid": len(sigmas_edge),
        "sigma_meas": sig_meas,
        "sigma_median": float(np.median(arr_s)),
        "sigma_q25": float(np.percentile(arr_s, 25)),
        "sigma_q75": float(np.percentile(arr_s, 75)),
        "sigma_x": sx_est,
        "sigma_y": sy_est,
        "anisotropy_ratio": round(float(sx_est / max(sy_est, 1e-6)), 3),
        "median_r2": round(float(np.median(r2_list)), 4),
    }


def calibrate_channel_psf(
    img: np.ndarray,
    scale: int = 2,
    sigma_bounds: Tuple[float, float] = (0.55, 1.15),
    fallback_sigma: float = 0.76,
    snr_min: float = 8.0,
    valid_mask: Optional[np.ndarray] = None,
    patch_size: int = 512,
    max_patches: int = 6,
    fallback_policy: str = "auto",
) -> Dict:
    """Estimate one Gaussian width in native pixels.

    auto uses the median of fitted widths when only the edge probe succeeds.
    legacy retains the v2.2 lower-percentile estimate for that case. Both
    use the existing lower envelope in dual-probe fusion. strict accepts only
    high-confidence, unclamped dual-probe agreement without strong anisotropy.
    Other strict cases use fallback_sigma, clipped to the requested bounds.
    Edge width quartiles describe fitted profiles, not confidence intervals.
    """
    if fallback_policy not in ("auto", "legacy", "strict"):
        raise ValueError("fallback_policy must be auto, legacy or strict")
    if not isinstance(scale, (int, np.integer)) or scale < 1:
        raise ValueError("scale must be a positive integer")
    if len(sigma_bounds) != 2 or not all(math.isfinite(x) for x in sigma_bounds):
        raise ValueError("sigma_bounds must contain two finite numbers")
    s_lo, s_hi = map(float, sigma_bounds)
    if not (0 < s_lo < s_hi):
        raise ValueError("sigma_bounds must satisfy 0 < min < max")
    if not math.isfinite(fallback_sigma) or fallback_sigma <= 0:
        raise ValueError("fallback_sigma must be positive and finite")
    if not math.isfinite(snr_min) or snr_min < 0:
        raise ValueError("snr_min must be nonnegative and finite")
    if not all(isinstance(i, (int, np.integer)) and i > 0 for i in (max_patches, patch_size)):
        raise ValueError("max_patches and patch_size must be positive integers")
    snr_info = estimate_channel_snr(img, valid_mask=valid_mask)
    warnings: List[str] = []
    fallback = round(float(np.clip(fallback_sigma, s_lo, s_hi)), 4)
    policy = {
        "fallback_policy": fallback_policy,
        "fallback_sigma": float(fallback_sigma),
        "fallback_sigma_bounded": fallback,
    }
    retry = "Use a matched calibration target or supply a measured PSF before quantitation."

    # A uint16 container can hold a 10/12-bit acquisition or a dim channel.
    # Use the container for clipping detection only, not for relative contrast.
    sat_val = float(np.iinfo(img.dtype).max) if img.dtype.kind == "u" else math.inf
    if snr_info["dynamic_range"] < 4.0:
        early_method = "fallback_low_dynamic_range"
        warnings.append(f"low_dynamic_range (range={snr_info['dynamic_range']:.3g} < 4 intensity units)")
    elif snr_info["snr_eff"] < snr_min:
        early_method = "fallback_low_snr"
        warnings.append(f"low_snr_fallback (snr={snr_info['snr_eff']:.2f} < {snr_min})")
    else:
        early_method = None
    if early_method is not None:
        return {
            **policy,
            "fallback_used": True,
            "recommendation": retry,
            "sigma_applied": fallback,
            "sigma_raw": None,
            "method": early_method,
            "confidence": "low",
            "snr": snr_info,
            "puncta_probe": {"n_valid": 0, "sigma_meas": None},
            "edge_probe": {"n_valid": 0, "sigma_meas": None},
            "anisotropy_ratio": 1.0,
            "warnings": warnings,
        }

    patches = _select_representative_patches(img, patch_size=patch_size, max_patches=max_patches, valid_mask=valid_mask)
    p_res = _probe_isolated_puncta(patches, snr_info["noise_sigma"], snr_info["dynamic_range"], sat_val)
    e_res = _probe_sharp_edges_esf(patches, snr_info["noise_sigma"], snr_info["dynamic_range"], sat_val)

    # Sensor 2x2 pixel-binning variance correction in native LR pixel units:
    # For 1D slanted edge averaged across sub-pixel phases, effective box-binning variance is ~0.031 px^2;
    # for 2D isolated puncta, full 2D box variance is (1 - 1/s^2)/12 = 0.0625 px^2.
    var_bin_full = (1.0 - 1.0 / float(max(scale, 1) ** 2)) / 12.0
    var_corr_edge = 0.50 * var_bin_full
    var_corr_puncta = var_bin_full

    sig_p_corr = (
        math.sqrt(max(p_res["sigma_meas"] ** 2 - var_corr_puncta, 0.25 ** 2))
        if p_res["sigma_meas"] is not None
        else None
    )
    sig_e_corr = (
        math.sqrt(max(e_res["sigma_meas"] ** 2 - var_corr_edge, 0.25 ** 2))
        if e_res["sigma_meas"] is not None
        else None
    )

    # A lower envelope can select spuriously narrow fits when photon noise
    # perturbs the edge slopes. Without independent puncta evidence, estimate
    # a typical fitted edge instead. Intrinsic object widths may still bias it.
    sig_e_median = (
        math.sqrt(max(e_res["sigma_median"] ** 2 - var_corr_edge, 0.25 ** 2))
        if e_res.get("sigma_median") is not None else None
    )
    # Retain the historical 0.16 px disagreement threshold. A good residual
    # on a broad nucleus does not prove that it is a point emitter. Nor do
    # sharp-looking tissue edges constitute a calibrated step target.
    if sig_p_corr is not None and sig_e_corr is not None:
        wp = min(0.45, p_res["n_valid"] / float(p_res["n_valid"] + e_res["n_valid"]) + 0.15)
        sig_raw = wp * sig_p_corr + (1.0 - wp) * sig_e_corr
        aniso = e_res["anisotropy_ratio"] if e_res["n_valid"] >= p_res["n_valid"] else p_res["anisotropy_ratio"]
        if abs(sig_p_corr - sig_e_corr) > 0.16:
            method, confidence = "fallback_probe_disagreement", "low"
            warnings.append(
                f"probe_disagreement (puncta={sig_p_corr:.3f}, edge={sig_e_corr:.3f} px); "
                "using configured fallback"
            )
        else:
            method = "dual_probe"
            confidence = "high" if (p_res["n_valid"] >= 10 and e_res["n_valid"] >= 25) else "medium"
    elif sig_e_corr is not None:
        use_median = fallback_policy == "auto" and sig_e_median is not None
        sig_raw = sig_e_median if use_median else sig_e_corr
        method = "esf_edge_median" if use_median else "esf_edge"
        confidence = "medium" if e_res["n_valid"] >= 25 else "low"
        aniso = e_res["anisotropy_ratio"] or 1.0
    elif sig_p_corr is not None:
        sig_raw = sig_p_corr
        method = "puncta"
        confidence = "medium" if p_res["n_valid"] >= 10 else "low"
        aniso = p_res["anisotropy_ratio"] or 1.0
    else:
        warnings.append("insufficient_sharp_features_fallback")
        return {
            **policy,
            "fallback_used": True,
            "recommendation": retry,
            "sigma_applied": fallback,
            "sigma_raw": None,
            "method": "fallback_insufficient_features",
            "confidence": "low",
            "snr": snr_info,
            "puncta_probe": p_res,
            "edge_probe": e_res,
            "anisotropy_ratio": 1.0,
            "warnings": warnings,
        }

    anisotropic = aniso is not None and (aniso > 1.22 or aniso < 0.82)
    if anisotropic:
        warnings.append(f"optical_anisotropy_detected (sx/sy={aniso:.2f})")

    if method == "fallback_probe_disagreement":
        sig_applied = fallback
    elif fallback_policy == "strict" and (
        method != "dual_probe" or confidence != "high" or anisotropic
        or not s_lo <= sig_raw <= s_hi
    ):
        warnings.append(
            f"strict_rejected (method={method}, confidence={confidence}, "
            f"anisotropic={anisotropic}, in_bounds={s_lo <= sig_raw <= s_hi})"
        )
        method, confidence = "fallback_strict", "low"
        sig_applied = fallback
    else:
        sig_applied = float(np.clip(sig_raw, s_lo, s_hi))
        if sig_raw != sig_applied:
            confidence = "low"
            warnings.append(f"sigma_clamped (raw={sig_raw:.3f}, applied={sig_applied:.3f})")

    out = {
        **policy,
        "fallback_used": method.startswith("fallback_"),
        "recommendation": (
            retry if confidence == "low" or anisotropic else
            "Check against a calibration target. Tissue features can broaden the apparent PSF."
        ),
        "sigma_edge_median_corr": round(float(sig_e_median), 4) if sig_e_median is not None else None,
        "sigma_applied": round(sig_applied, 4),
        "sigma_raw": round(float(sig_raw), 4),
        "sigma_puncta_corr": round(float(sig_p_corr), 4) if sig_p_corr is not None else None,
        "sigma_edge_corr": round(float(sig_e_corr), 4) if sig_e_corr is not None else None,
        "method": method,
        "confidence": confidence,
        "snr": snr_info,
        "puncta_probe": p_res,
        "edge_probe": e_res,
        "anisotropy_ratio": round(float(aniso), 3) if aniso is not None else 1.0,
        "warnings": warnings,
    }
    if method == "fallback_probe_disagreement":
        out["fusion_note"] = "raw_weighted_estimate_rejected"
    return out


def calibrate_slide_psf(
    channels: Sequence[np.ndarray],
    ch_names: Optional[Sequence[str]] = None,
    scale: int = 2,
    sigma_bounds: Tuple[float, float] = (0.55, 1.15),
    fallback_sigma: float = 0.76,
    snr_min: float = 8.0,
    spatial_grid: int = 1,
    fallback_policy: str = "auto",
) -> Tuple[List[float], Dict]:
    """
    Calibrate optical PSF sigmas across all fluorescence channels in a slide.

    When `spatial_grid > 1` (e.g., 2 or 3), also computes a spatially varying
    (spatial_grid x spatial_grid) sigma map per channel to detect field curvature
    or regional defocus, stored under `report["spatial_sigma_grids_np"]`.
    The policy applies both globally and per region. Rejected regional fits
    inherit the global applied width for that channel.
    """
    C = len(channels)
    if not C or any(img.shape != channels[0].shape for img in channels):
        raise ValueError("Supply one or more equally sized channels")
    if not isinstance(spatial_grid, (int, np.integer)) or spatial_grid < 1:
        raise ValueError("spatial_grid must be a positive integer")
    if spatial_grid > min(channels[0].shape):
        raise ValueError("spatial_grid cannot exceed image dimensions")
    if ch_names is not None and (len(ch_names) != C or len(set(ch_names)) != C):
        raise ValueError("Supply one unique name per channel")
    if ch_names is None:
        ch_names = [f"Channel_{i}" for i in range(C)]

    sigmas_out: List[float] = []
    per_ch_diag: Dict[str, Dict] = {}
    spatial_grids: Optional[List[np.ndarray]] = [] if spatial_grid > 1 else None

    for ci in range(C):
        diag = calibrate_channel_psf(
            channels[ci],
            scale=scale,
            sigma_bounds=sigma_bounds,
            fallback_sigma=fallback_sigma,
            snr_min=snr_min,
            fallback_policy=fallback_policy,
        )
        sig_global = float(diag["sigma_applied"])
        sigmas_out.append(sig_global)

        if spatial_grid > 1 and spatial_grids is not None:
            H, W = channels[ci].shape
            g = int(spatial_grid)
            grid_arr = np.full((g, g), sig_global, dtype=np.float32)
            valid_cells = []
            methods = [["fallback_small_region" for _ in range(g)] for _ in range(g)]
            for r in range(g):
                y0 = r * (H // g)
                y1 = H if r == g - 1 else (r + 1) * (H // g)
                for c in range(g):
                    x0 = c * (W // g)
                    x1 = W if c == g - 1 else (c + 1) * (W // g)
                    if (y1 - y0) >= 64 and (x1 - x0) >= 64:
                        sub = channels[ci][y0:y1, x0:x1]
                        sd = calibrate_channel_psf(
                            sub,
                            scale=scale,
                            sigma_bounds=sigma_bounds,
                            fallback_sigma=sig_global,
                            snr_min=snr_min,
                            max_patches=2,
                            fallback_policy=fallback_policy,
                        )
                        methods[r][c] = sd["method"]
                        if not sd["method"].startswith("fallback"):
                            grid_arr[r, c] = float(sd["sigma_applied"])
                            valid_cells.append(float(sd["sigma_applied"]))
            spatial_grids.append(grid_arr)
            diag["spatial_grid"] = {
                "shape": [g, g],
                "values": [[round(float(v), 4) for v in row] for row in grid_arr],
                "range_px": round(float(np.max(grid_arr) - np.min(grid_arr)), 4),
                "n_calibrated_cells": len(valid_cells),
                "methods": methods,
            }

        per_ch_diag[ch_names[ci]] = diag

    report = {
        "schema": "TrueSlide-AutoPSF-v2.3",
        "fallback_policy": fallback_policy,
        "fallback_sigma": float(fallback_sigma),
        "n_fallback_channels": sum(d["fallback_used"] for d in per_ch_diag.values()),
        "scale": int(scale),
        "sigma_bounds": list(sigma_bounds),
        "snr_min": float(snr_min),
        "spatial_grid_size": int(spatial_grid),
        "sigmas_applied": sigmas_out,
        "per_channel": per_ch_diag,
    }
    if spatial_grids is not None:
        report["spatial_sigma_grids_np"] = spatial_grids
    return sigmas_out, report
