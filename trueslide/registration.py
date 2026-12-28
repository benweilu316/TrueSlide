"""
Two-Stage DAPI-Anchored Multi-Round Registration & Merge Engine:
  - Stage 1: Global rigid alignment (rotation + translation) via multi-angle CLAHE ECC
  - Stage 2: Dense multi-scale CLAHE spatial NCC with sub-pixel parabolic refinement,
             spatial outlier rejection, and diffeomorphic Thin-Plate Spline (TPS) field
  - Reject TPS fields outside the numerical Jacobian bound (0.85 <= det(J) <= 1.15)
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter


def prepare_dapi_preview(img: np.ndarray) -> np.ndarray:
    """Return a diagnostic 8-bit DAPI plane. Never rescale quantitative channels."""
    if img.ndim != 2 or not img.size or img.dtype not in (np.uint8, np.uint16):
        raise ValueError("DAPI must be a nonempty uint8 or uint16 YX plane")
    if img.dtype == np.uint8:
        if img.min() == img.max():
            raise ValueError("DAPI has no contrast, cannot estimate alignment")
        return np.ascontiguousarray(img)
    # Subsample a maximum of approximately 2M pixels for the display range.
    step = max(1, int(math.ceil(math.sqrt(img.size / 2_000_000))))
    lo, hi = np.percentile(img[::step, ::step], (1, 99.9))
    if hi <= lo:
        lo, hi = float(img.min()), float(img.max())
    if hi <= lo:
        raise ValueError("DAPI has no contrast, cannot estimate alignment")
    preview = np.empty(img.shape, dtype=np.uint8)
    for start in range(0, img.shape[0], 512):
        rows = slice(start, start + 512)
        arr = (img[rows].astype(np.float32) - float(lo)) * (255.0 / float(hi - lo))
        preview[rows] = np.rint(np.clip(arr, 0, 255)).astype(np.uint8)
    return preview


def estimate_global_rigid_dapi(
    ref_dapi_u8: np.ndarray,
    mov_dapi_u8: np.ndarray,
    downsample: int = 8,
    search_angles: Tuple[float, ...] = (0.0, -2.5, 2.5, -5.0, 5.0),
) -> Tuple[np.ndarray, float]:
    """Stage 1: Global Euclidean (rotation + translation) alignment via multi-angle CLAHE ECC."""
    if ref_dapi_u8.shape != mov_dapi_u8.shape:
        raise ValueError("DAPI reference and moving image shapes must match")
    ref_dapi_u8 = prepare_dapi_preview(ref_dapi_u8)
    mov_dapi_u8 = prepare_dapi_preview(mov_dapi_u8)
    H, W = ref_dapi_u8.shape
    ds = max(1, min(downsample, min(H, W) // 128))
    Hs, Ws = H // ds, W // ds
    r_s = cv2.resize(ref_dapi_u8, (Ws, Hs), interpolation=cv2.INTER_AREA)
    m_s = cv2.resize(mov_dapi_u8, (Ws, Hs), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16))
    rf = gaussian_filter(clahe.apply(r_s).astype(np.float32), 2.0)
    mf = gaussian_filter(clahe.apply(m_s).astype(np.float32), 2.0)

    best_cc = -1.0
    best_warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-5)
    for ang in search_angles:
        M_init = cv2.getRotationMatrix2D((Ws / 2.0, Hs / 2.0), ang, 1.0).astype(np.float32)
        try:
            cc, warp = cv2.findTransformECC(rf, mf, M_init, cv2.MOTION_EUCLIDEAN, criteria)
            if np.isfinite(cc) and np.isfinite(warp).all() and cc > best_cc:
                best_cc = cc
                best_warp = warp.copy()
        except cv2.error:
            continue  # Try the remaining initial angles, then explicitly reject failure.

    if best_cc <= 0.0:
        raise ValueError("Rigid DAPI alignment failed: no valid positive ECC solution")
    warp_full = best_warp.copy()
    warp_full[0, 2] *= W / Ws
    warp_full[1, 2] *= H / Hs
    return warp_full, float(best_cc)


def fit_dapi_smooth_tps_field(
    ref_dapi_u8: np.ndarray,
    mov_dapi_u8: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    step: int = 768,
    patch: int = 1024,
    search_pad: int = 48,
    min_ncc: float = 0.15,
    smoothing: float = 1.5e6,
    phys_um_px: float = 0.5,
) -> Tuple[Optional[RBFInterpolator], Optional[Tuple[np.ndarray, np.ndarray]], Dict]:
    """
    Stage 2: Dense CLAHE spatial NCC with sub-pixel refinement -> local median outlier
    rejection -> diffeomorphic Thin-Plate Spline field + Jacobian determinant audit.
    """
    H, W = ref_dapi_u8.shape
    if min(H, W) < patch + 2 * search_pad:
        return None, None, {"n_anchors_raw": 0, "n_anchors_clean": 0, "status": "INSUFFICIENT_FOV"}
    if valid_mask is None:
        valid_mask = np.ones((H, W), dtype=bool)
    tissue_mask = ref_dapi_u8 > 15

    grid_n = max(4, min(32, min(H, W) // 32))
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(grid_n, grid_n))
    f0 = clahe.apply(ref_dapi_u8).astype(np.float32)
    f7 = clahe.apply(mov_dapi_u8).astype(np.float32)
    sig_hi = min(40.0, max(12.0, patch / 6.0))
    b0 = gaussian_filter(f0, 2.0) - gaussian_filter(f0, sig_hi)
    b7 = gaussian_filter(f7, 2.0) - gaussian_filter(f7, sig_hi)

    anchors = []
    for y0 in range(search_pad, H - patch - search_pad + 1, step):
        for x0 in range(search_pad, W - patch - search_pad + 1, step):
            if (ref_dapi_u8[y0 : y0 + patch, x0 : x0 + patch] > 18).mean() < 0.10:
                continue
            if valid_mask[y0 - search_pad : y0 + patch + search_pad, x0 - search_pad : x0 + patch + search_pad].mean() < 0.85:
                continue
            t0 = b0[y0 : y0 + patch, x0 : x0 + patch]
            s7 = b7[y0 - search_pad : y0 + patch + search_pad, x0 - search_pad : x0 + patch + search_pad]
            res = cv2.matchTemplate(s7, t0, cv2.TM_CCOEFF_NORMED)
            r_raw = float(res[search_pad, search_pad])
            _, r_max, _, max_loc = cv2.minMaxLoc(res)
            mx_x, mx_y = max_loc[0], max_loc[1]
            sub_x, sub_y = float(mx_x), float(mx_y)
            if 1 <= mx_x < res.shape[1] - 1:
                dx_d = res[mx_y, mx_x - 1] - 2.0 * res[mx_y, mx_x] + res[mx_y, mx_x + 1]
                if abs(dx_d) > 1e-6:
                    sub_x += 0.5 * (res[mx_y, mx_x - 1] - res[mx_y, mx_x + 1]) / dx_d
            if 1 <= mx_y < res.shape[0] - 1:
                dy_d = res[mx_y - 1, mx_x] - 2.0 * res[mx_y, mx_x] + res[mx_y + 1, mx_x]
                if abs(dy_d) > 1e-6:
                    sub_y += 0.5 * (res[mx_y - 1, mx_x] - res[mx_y + 1, mx_x]) / dy_d
            sx = sub_x - search_pad
            sy = sub_y - search_pad
            if r_max >= min_ncc and abs(sx) <= search_pad - 3 and abs(sy) <= search_pad - 3:
                anchors.append(
                    {
                        "cy": y0 + patch // 2,
                        "cx": x0 + patch // 2,
                        "sx": float(sx),
                        "sy": float(sy),
                        "r_raw": float(r_raw),
                        "r_after": float(r_max),
                    }
                )

    if len(anchors) < 4:
        return None, None, {"n_anchors_raw": len(anchors), "n_anchors_clean": 0, "status": "INSUFFICIENT_ANCHORS"}

    pts_xy = np.array([[p["cy"], p["cx"]] for p in anchors], dtype=np.float64)
    vals_s = np.array([[p["sy"], p["sx"]] for p in anchors], dtype=np.float64)
    keep = np.ones(len(anchors), dtype=bool)
    for k in range(len(anchors)):
        dists = np.hypot(pts_xy[:, 0] - pts_xy[k, 0], pts_xy[:, 1] - pts_xy[k, 1])
        nbrs = np.argsort(dists)[1 : min(7, len(anchors))]
        if len(nbrs) >= 3:
            med = np.median(vals_s[nbrs], axis=0)
            if np.hypot(vals_s[k, 0] - med[0], vals_s[k, 1] - med[1]) > 14.0:
                keep[k] = False
    pts_clean = pts_xy[keep]
    vals_clean = vals_s[keep]
    if len(pts_clean) < 4 or np.linalg.matrix_rank(pts_clean - pts_clean.mean(axis=0)) < 2:
        return None, None, {"n_anchors_raw": len(anchors), "n_anchors_clean": len(pts_clean),
                            "status": "INSUFFICIENT_ANCHOR_GEOMETRY"}
    rbf = RBFInterpolator(pts_clean, vals_clean, kernel="thin_plate_spline", smoothing=smoothing)

    step_c = max(8, min(32, min(H, W) // 16))
    gy_c = np.linspace(0, H - 1, (H + step_c - 1) // step_c + 1)
    gx_c = np.linspace(0, W - 1, (W + step_c - 1) // step_c + 1)
    GY, GX = np.meshgrid(gy_c, gx_c, indexing="ij")
    disp_c = rbf(np.column_stack([GY.ravel(), GX.ravel()])).reshape(GY.shape[0], GY.shape[1], 2).astype(np.float32)

    dsy_dy = np.gradient(disp_c[..., 0], float(gy_c[1] - gy_c[0]), axis=0)
    dsy_dx = np.gradient(disp_c[..., 0], float(gx_c[1] - gx_c[0]), axis=1)
    dsx_dy = np.gradient(disp_c[..., 1], float(gy_c[1] - gy_c[0]), axis=0)
    dsx_dx = np.gradient(disp_c[..., 1], float(gx_c[1] - gx_c[0]), axis=1)
    jac = (1.0 + dsy_dy) * (1.0 + dsx_dx) - dsy_dx * dsx_dy
    t_sub = cv2.resize(tissue_mask.astype(np.float32), (jac.shape[1], jac.shape[0]), interpolation=cv2.INTER_NEAREST) > 0.5
    jac_t = jac[t_sub] if t_sub.any() else jac.ravel()

    d_norms = np.hypot(vals_clean[:, 0], vals_clean[:, 1])
    audit = {
        "n_anchors_raw": len(anchors),
        "n_anchors_clean": int(keep.sum()),
        "shift_median_px": round(float(np.median(d_norms)), 3),
        "shift_p95_px": round(float(np.percentile(d_norms, 95)), 3),
        "shift_max_px": round(float(np.max(d_norms)), 3),
        "shift_median_um": round(float(np.median(d_norms) * phys_um_px), 3),
        "median_ncc_raw": round(float(np.median([p["r_raw"] for p in anchors])), 4),
        "median_ncc_after": round(float(np.median([p["r_after"] for p in anchors])), 4),
        "jacobian_min": round(float(jac_t.min()), 4),
        "jacobian_max": round(float(jac_t.max()), 4),
        "diffeomorphic_pass": bool(jac_t.min() >= 0.85 and jac_t.max() <= 1.15),
    }
    return rbf, (disp_c, jac), audit


def _dense_offsets(disp_c, shape):
    h, w = shape
    dy = cv2.resize(disp_c[..., 0], (w, h), interpolation=cv2.INTER_CUBIC)
    dx = cv2.resize(disp_c[..., 1], (w, h), interpolation=cv2.INTER_CUBIC)
    return dy, dx


def _dense_jacobian_range(dy, dx):
    """Audit the actual interpolated displacements, with a one-row derivative halo."""
    h = dy.shape[0]
    low, high = math.inf, -math.inf
    for start in range(0, h, 256):
        stop = min(start + 256, h)
        y0, y1 = max(0, start - 1), min(h, stop + 1)
        yy, yx = np.gradient(dy[y0:y1])
        xy, xx = np.gradient(dx[y0:y1])
        jac = ((1 + yy) * (1 + xx) - yx * xy)[start-y0:stop-y0]
        if not np.isfinite(jac).all():
            raise ValueError("Non-finite TPS Jacobian")
        low, high = min(low, float(jac.min())), max(high, float(jac.max()))
    return low, high


def _remap_coords(dy, dx):
    h, w = dy.shape
    dx += np.arange(w, dtype=np.float32)[None, :]
    dy += np.arange(h, dtype=np.float32)[:, None]
    return dx, dy


def apply_coarse_tps_warp(img_f32: np.ndarray, disp_c: np.ndarray, *, max_value=None) -> np.ndarray:
    """Apply a TPS field. Set max_value when a float plane has a specific native range."""
    coords = _remap_coords(*_dense_offsets(disp_c, img_f32.shape))
    if max_value is None:
        max_value = 255.0 if img_f32.dtype == np.uint8 else 65535.0
    warped = cv2.remap(img_f32.astype(np.float32, copy=False), *coords, interpolation=cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return np.clip(warped, 0.0, max_value)


def _checked_tps(ref, rigid, **kwargs):
    """Use exactly the same coarse and dense gate for real and simulated rounds."""
    _, tps_out, audit = fit_dapi_smooth_tps_field(ref, rigid, **kwargs)
    coords = None
    tps_status = audit.get("status", "REJECTED_JACOBIAN")
    if tps_out is not None and audit.get("diffeomorphic_pass", False):
        if max(ref.shape) >= 32767:  # OpenCV's remap coordinate limit
            tps_status = "UNSUPPORTED_REMAP_SIZE"
        else:
            dy, dx = _dense_offsets(tps_out[0], ref.shape)
            low, high = _dense_jacobian_range(dy, dx)
            audit.update(dense_jacobian_min=low, dense_jacobian_max=high)
            if low >= 0.85 and high <= 1.15:
                coords = _remap_coords(dy, dx)
                tps_status = "APPLIED"
            else:
                tps_status = "REJECTED_DENSE_JACOBIAN"
    audit.update(tps_status=tps_status, tps_applied=coords is not None,
                 diffeomorphic_pass=coords is not None,
                 status="TPS_APPLIED" if coords is not None else "RIGID_ONLY")
    return coords, audit


def _apply_rigid(img, warp, interpolation=cv2.INTER_CUBIC):
    return cv2.warpAffine(img, warp, (img.shape[1], img.shape[0]),
                          flags=interpolation | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def align_rounds(
    ref_pages: Sequence[np.ndarray],
    mov_pages: Sequence[np.ndarray],
    ref_dapi_idx: int = 0,
    mov_dapi_idx: int = 0,
    phys_um_px: float = 0.5,
) -> Tuple[List[np.ndarray], Dict]:
    """Fit the transform on previews, then warp moving planes at their native depth."""
    if not (0 <= ref_dapi_idx < len(ref_pages) and 0 <= mov_dapi_idx < len(mov_pages)):
        raise ValueError("DAPI channel index out of bounds")
    if not math.isfinite(phys_um_px) or phys_um_px <= 0:
        raise ValueError("Physical pixel size must be finite and positive")
    dtype, shape = ref_pages[0].dtype, ref_pages[0].shape
    if dtype not in (np.uint8, np.uint16) or any(
        p.dtype != dtype or p.shape != shape for pages in (ref_pages, mov_pages) for p in pages
    ):
        raise ValueError("Both rounds must share the same shape and uint8 or uint16 dtype")
    ref = prepare_dapi_preview(ref_pages[ref_dapi_idx])
    mov = prepare_dapi_preview(mov_pages[mov_dapi_idx])
    warp, cc = estimate_global_rigid_dapi(ref, mov)
    if not np.isfinite(cc) or cc <= 0 or not np.isfinite(warp).all():
        raise ValueError("Rigid DAPI alignment failed: invalid warp or ECC")
    rigid = _apply_rigid(mov, warp)
    if rigid.min() == rigid.max():
        raise ValueError("Rigid DAPI alignment produced no usable overlap")
    valid = _apply_rigid(np.ones(shape, dtype=np.uint8), warp, cv2.INTER_NEAREST) > 0
    coords, audit = _checked_tps(ref, rigid, valid_mask=valid, phys_um_px=phys_um_px)
    audit.update(cc=float(cc), rigid_matrix=warp.tolist(), overlap_fraction=float(valid.mean()))
    del valid, ref, mov, rigid

    aligned = []
    limit = np.iinfo(dtype).max
    for plane in mov_pages:
        img = _apply_rigid(plane.astype(np.float32), warp)
        if coords is not None:
            img = cv2.remap(img, *coords, interpolation=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        np.clip(img, 0, limit, out=img)
        aligned.append(np.rint(img, out=img).astype(dtype))
    return aligned, audit


def run_registration_positive_control(
    ref_dapi_u8: np.ndarray,
    rot_deg: float = 2.1,
    shift_xy: Tuple[float, float] = (14.0, -10.0),
    wave_amp: float = 4.5,
    defocus_sigma: float = 1.0,
    seed: int = 42,
) -> Dict:
    """
    Self-contained Positive Control: inject known rigid + elastic distortion + defocus,
    then verify the 2-stage DAPI registration engine recovers sub-pixel TRE (< 1.0 px).
    """
    ref_dapi_u8 = prepare_dapi_preview(ref_dapi_u8)
    H, W = ref_dapi_u8.shape
    if min(H, W) < 72:
        raise ValueError("Positive control requires a DAPI plane of at least 72 x 72 pixels")
    M_rot = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), rot_deg, 1.0).astype(np.float32)
    M_rot[0, 2] += shift_xy[0]
    M_rot[1, 2] += shift_xy[1]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    src_x = M_rot[0, 0] * xx + M_rot[0, 1] * yy + M_rot[0, 2] + wave_amp * np.sin(2.0 * math.pi * yy / H)
    src_y = M_rot[1, 0] * xx + M_rot[1, 1] * yy + M_rot[1, 2] + wave_amp * 0.85 * np.cos(2.0 * math.pi * xx / W)

    mov_raw = cv2.remap(ref_dapi_u8.astype(np.float32), src_x, src_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rng = np.random.default_rng(seed)
    mov_sim = np.clip(gaussian_filter(mov_raw, defocus_sigma) + rng.normal(0, 1.8, mov_raw.shape), 0, 255).astype(np.uint8)

    pad = max(32, min(H, W) // 10)
    r_before = float(np.corrcoef(ref_dapi_u8[pad:-pad, pad:-pad].ravel(), mov_sim[pad:-pad, pad:-pad].ravel())[0, 1])
    gt_err_before = float(np.median(np.hypot(src_x[pad:-pad, pad:-pad] - xx[pad:-pad, pad:-pad], src_y[pad:-pad, pad:-pad] - yy[pad:-pad, pad:-pad])))

    warp_rigid, _ = estimate_global_rigid_dapi(ref_dapi_u8, mov_sim, downsample=max(1, min(H, W) // 256))
    mov_s1 = cv2.warpAffine(mov_sim, warp_rigid, (W, H), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    fov_s1 = cv2.warpAffine(np.ones((H, W), dtype=np.float32), warp_rigid, (W, H), flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.5
    r_s1 = float(np.corrcoef(ref_dapi_u8[pad:-pad, pad:-pad].ravel(), mov_s1[pad:-pad, pad:-pad].ravel())[0, 1])

    patch_sz = max(48, min(256, min(H, W) // 4))
    step_sz = max(24, patch_sz // 2)
    spad = max(12, min(24, patch_sz // 3))
    coords, audit_s2 = _checked_tps(
        ref_dapi_u8, mov_s1, valid_mask=fov_s1, step=step_sz, patch=patch_sz, search_pad=spad, min_ncc=0.25, smoothing=1e2
    )
    mov_s2 = mov_s1.astype(np.float32)
    if coords is not None:
        mov_s2 = np.clip(cv2.remap(mov_s2, *coords, interpolation=cv2.INTER_CUBIC), 0, 255)
    r_s2 = float(np.corrcoef(ref_dapi_u8[pad:-pad, pad:-pad].ravel(), mov_s2[pad:-pad, pad:-pad].ravel())[0, 1])

    tres = []
    win = max(64, min(160, min(H, W) // 5))
    for ty in range(pad, H - pad - win + 1, max(win, (H - 2 * pad - win) // 3)):
        for tx in range(pad, W - pad - win + 1, max(win, (W - 2 * pad - win) // 3)):
            a = ref_dapi_u8[ty : ty + win, tx : tx + win].astype(np.float32)
            b = mov_s2[ty - 12 : ty + win + 12, tx - 12 : tx + win + 12].astype(np.float32)
            if a.std() == 0 or b.std() == 0:
                continue
            res = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)
            _, peak, _, loc = cv2.minMaxLoc(res)
            if not np.isfinite(peak) or peak <= 0:
                continue
            mx_x, mx_y = loc[0], loc[1]
            sx, sy = float(mx_x - 12), float(mx_y - 12)
            if 1 <= mx_x < res.shape[1] - 1:
                dx_d = res[mx_y, mx_x - 1] - 2.0 * res[mx_y, mx_x] + res[mx_y, mx_x + 1]
                if abs(dx_d) > 1e-6:
                    sx += 0.5 * (res[mx_y, mx_x - 1] - res[mx_y, mx_x + 1]) / dx_d
            if 1 <= mx_y < res.shape[0] - 1:
                dy_d = res[mx_y - 1, mx_x] - 2.0 * res[mx_y, mx_x] + res[mx_y + 1, mx_x]
                if abs(dy_d) > 1e-6:
                    sy += 0.5 * (res[mx_y - 1, mx_x] - res[mx_y + 1, mx_x]) / dy_d
            tres.append(math.hypot(sx, sy))

    med_tre = float(np.median(tres)) if tres else None
    return {
        "gt_median_error_before_px": round(gt_err_before, 2),
        "corr_before": round(r_before, 4),
        "corr_after_stage1_rigid": round(r_s1, 4),
        "corr_after_stage2_tps": round(r_s2, 4),
        "residual_tre_median_px": round(med_tre, 3) if med_tre is not None else None,
        "n_tre_windows": len(tres),
        "tps_status": audit_s2["tps_status"],
        "tps_applied": audit_s2["tps_applied"],
        "jacobian_range": [audit_s2.get("jacobian_min"), audit_s2.get("jacobian_max")],
        "pass": bool(med_tre is not None and med_tre < 1.0 and r_s2 > 0.92),
        "mov_sim": mov_sim,
        "mov_aligned": np.rint(np.clip(mov_s2, 0, 255)).astype(np.uint8),
    }
