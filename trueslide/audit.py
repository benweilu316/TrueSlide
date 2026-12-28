"""Restoration checks for intensity, forward projection, nuclei and marker fidelity."""

import datetime
import json
import math
from typing import Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed


_ROI = Union[Tuple[str, int, int, int], Tuple[str, int, int, int, int]]


def _regions(shape, scale, rois):
    """Convert raw-grid ROIs into corresponding native and restored slices."""
    height, width = shape
    if not isinstance(scale, (int, np.integer)) or scale < 1:
        raise ValueError("scale must be a positive integer")
    regions = [("full", 0, 0, width, height)] if rois is None else list(rois)
    if not regions:
        raise ValueError("At least one ROI is required")
    for roi in regions:
        if len(roi) not in (4, 5):
            raise ValueError("An ROI is (name, x, y, side) or (name, x, y, width, height)")
        _, x, y, w = roi[:4]
        h = roi[-1]
        if not all(isinstance(v, (int, np.integer)) for v in (x, y, w, h)):
            raise ValueError("ROI geometry must use integer pixels")
        if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
            raise ValueError(f"ROI {roi!r} lies outside the native image")
        yield np.s_[y:y+h, x:x+w], np.s_[y*scale:(y+h)*scale, x*scale:(x+w)*scale]


def _check_pair(native, restored, shape, scale):
    if (native.ndim != 2 or not native.size or native.shape != shape
            or restored.shape != tuple(side * scale for side in shape)):
        raise ValueError("Image shapes do not match the native shape and scale")


def _downsample(crop, shape, scale, dtype):
    h, w = shape
    if scale == 1:
        return np.asarray(crop, dtype=dtype)
    return crop.reshape(h, scale, w, scale).mean(axis=(1, 3), dtype=dtype)


def _tenengrad(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=np.float32)
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def audit_channel_restoration(
    orig_lr: np.ndarray,
    rest_hr: np.ndarray,
    scale: int = 2,
    rois: Optional[Sequence[_ROI]] = None,
    sigmas_search: Sequence[float] = (0.0, 0.35, 0.55, 0.75, 0.90, 1.10),
) -> Tuple[Dict, Optional[np.ndarray]]:
    """Measure whole-field flux and per-ROI SQUIRREL-like and sharpness metrics.

    Supply both arrays in the same intensity units. If no ROI is supplied the
    full rectangular field is used. The first error map excludes its fitting
    border. A constant region cannot contribute a Pearson coefficient.
    """
    _check_pair(orig_lr, rest_hr, orig_lr.shape, scale)
    if not len(sigmas_search) or any(not np.isfinite(x) or x < 0 for x in sigmas_search):
        raise ValueError("sigmas_search must contain finite nonnegative values")
    flux_o = float(orig_lr.mean(dtype=np.float64))
    flux_r = float(rest_hr.mean(dtype=np.float64))
    if not np.isfinite(flux_o) or not np.isfinite(flux_r):
        raise ValueError("Image values must be finite")
    flux_err = (flux_r - flux_o) / flux_o * 100.0 if flux_o else None
    rsps, rses, sharp_gains = [], [], []
    err_map_first = None
    for idx, (roi, roi_hr) in enumerate(_regions(orig_lr.shape, scale, rois)):
        o = np.asarray(orig_lr[roi], dtype=np.float64)
        r_hr = rest_hr[roi_hr]
        h, w = o.shape
        ds = _downsample(r_hr, o.shape, scale, np.float64)
        pad = min(10, min(h, w) // 10)
        inside = np.s_[pad:h-pad, pad:w-pad]
        rc = o[inside]
        dr = rc - rc.mean()
        rr = float((dr * dr).sum())
        best_rsp, best_rse, best_em = -math.inf, None, None
        for sig in sigmas_search:
            proj = gaussian_filter(ds, sigma=sig) if sig > 0 else ds
            pc = proj[inside]
            dp = pc - pc.mean()
            pp = float((dp * dp).sum())
            if not pp or not rr:
                continue
            cross = float((dp * dr).sum())
            rsp = max(-1.0, min(1.0, cross / math.sqrt(pp * rr)))
            if rsp > best_rsp:
                em = np.abs(dr - (cross / pp) * dp)
                best_rse = math.sqrt(np.mean(em * em))
                best_rsp = rsp
                if idx == 0:
                    best_em = em.astype(np.float32)

        o_lanczos = cv2.resize(o.astype(np.float32), (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
        base_sharpness = _tenengrad(o_lanczos)
        if base_sharpness > 1e-6:
            sharp_gains.append(_tenengrad(r_hr) / base_sharpness)
        if best_rse is not None:
            rsps.append(best_rsp)
            rses.append(best_rse)
        if idx == 0:
            err_map_first = best_em

    return {
        "flux_err_pct": round(flux_err, 4) if flux_err is not None else None,
        "orig_mean_intensity": flux_o,
        "rest_mean_intensity": flux_r,
        "n_rois": idx + 1,
        "n_squirrel_rois": len(rsps),
        "n_sharpness_rois": len(sharp_gains),
        "squirrel_rsp_mean": round(float(np.mean(rsps)), 5) if rsps else None,
        "squirrel_rsp_min": round(float(np.min(rsps)), 5) if rsps else None,
        "squirrel_rse_mean": round(float(np.mean(rses)), 3) if rses else None,
        "sharpness_gain_vs_lanczos": round(float(np.mean(sharp_gains)), 3) if sharp_gains else None,
    }, err_map_first


def _segment_nuclei(img):
    if not np.isfinite(img).all():
        raise ValueError("DAPI values must be finite")
    mask = img > max(threshold_otsu(img), float(np.percentile(img, 68)))
    if not mask.any():
        return np.zeros(img.shape, dtype=np.int32)
    dist = distance_transform_edt(mask)
    coords = peak_local_max(gaussian_filter(dist, 1.0), min_distance=5, labels=mask)
    mk = np.zeros_like(mask, dtype=np.int32)
    mk[tuple(coords.T)] = np.arange(1, len(coords) + 1, dtype=np.int32)
    return watershed(-dist, mk, mask=mask)


def _objects(labels):
    """Visit each qualifying nucleus only within its bounding box."""
    for label, box in enumerate(find_objects(labels), 1):
        if box is None:
            continue
        mask = labels[box] == label
        ys, xs = np.nonzero(mask)
        if len(ys) < 20:
            continue
        center = (box[0].start + float(ys.mean()), box[1].start + float(xs.mean()))
        yield center, box, mask


def _nucleus_ratios(mask, raw, restored):
    # A background halo recovers distances to the nearest exterior pixel,
    # including for rectangular components occupying the entire bounding box.
    d = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    dm = float(d.max())
    if dm < 3.0:
        return None
    core = d >= 0.65 * dm
    rim = (d >= 0.20 * dm) & (d < 0.55 * dm)
    if core.sum() < 4 or rim.sum() < 8:
        return None
    a, b = float(raw[rim].mean()), float(restored[rim].mean())
    if a <= 0 or b <= 0:
        return None
    return float(raw[core].mean()) / a, float(restored[core].mean()) / b


def _marker_correlation(a, b):
    if len(a) <= 5 or np.std(a) <= 1e-6 or np.std(b) <= 1e-6:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 5)


def single_cell_fidelity_audit(
    orig_channels: Sequence[np.ndarray],
    rest_channels: Sequence[np.ndarray],
    ch_names: Sequence[str],
    dapi_idx: int = 0,
    scale: int = 2,
    rois: Optional[Sequence[_ROI]] = None,
    phys_um_px: float = 0.5,
    intensity_divisor: float = 1.,
) -> Dict:
    """Compare per-nucleus marker means, matched centroid shifts and hollowing.

    Marker means use the native nuclear masks for both images. Shifts use
    mutual nearest-neighbor matches closer than four native pixels. Hollowing
    uses only nuclei whose center and rim are measurable in both images.
    Each ROI is evaluated independently, so use non-overlapping ROIs.
    """
    if not np.isfinite(intensity_divisor) or intensity_divisor <= 0:
        raise ValueError("Invalid restoration intensity divisor")
    count = len(orig_channels)
    if not count or len(rest_channels) != count or len(ch_names) != count:
        raise ValueError("Expected equally many original and restored images and names")
    if len(set(ch_names)) != count:
        raise ValueError("Channel names must be unique")
    if not (0 <= dapi_idx < count) or not np.isfinite(phys_um_px) or phys_um_px <= 0:
        raise ValueError("Invalid DAPI index or pixel size")
    shape = orig_channels[0].shape
    for a, b in zip(orig_channels, rest_channels):
        _check_pair(a, b, shape, scale)

    all_o, all_r = [[] for _ in ch_names], [[] for _ in ch_names]
    shifts, cr_o, cr_r = [], [], []
    n_orig, n_rest, rest_eligible = 0, 0, 0
    for roi, roi_hr in _regions(shape, scale, rois):
        d_o = np.asarray(orig_channels[dapi_idx][roi], dtype=np.float32)
        d_ds = _downsample(rest_channels[dapi_idx][roi_hr], d_o.shape, scale, np.float32)
        if intensity_divisor != 1.:
            d_ds = d_ds / intensity_divisor
        lo, lr = _segment_nuclei(d_o), _segment_nuclei(d_ds)
        n_orig += int(lo.max())
        n_rest += int(lr.max())
        cents_o = []
        for center, box, mask in _objects(lo):
            cents_o.append(center)
            ratios = _nucleus_ratios(mask, d_o[box], d_ds[box])
            if ratios is not None:
                cr_o.append(ratios[0])
                cr_r.append(ratios[1])
            # Downsample only the nucleus bounding box for non-DAPI markers.
            hr_box = tuple(slice(a.start * scale, a.stop * scale) for a in box)
            for c in range(count):
                raw = orig_channels[c][roi][box]
                restored = (d_ds[box] if c == dapi_idx else
                            _downsample(rest_channels[c][roi_hr][hr_box], raw.shape, scale, np.float32) / intensity_divisor)
                all_o[c].append(float(raw[mask].mean(dtype=np.float64)))
                all_r[c].append(float(restored[mask].mean(dtype=np.float64)))
        cents_r = [center for center, _, _ in _objects(lr)]
        rest_eligible += len(cents_r)
        if cents_o and cents_r:
            dist, targets = cKDTree(cents_r).query(cents_o)
            _, sources = cKDTree(cents_o).query(cents_r)
            paired = (dist < 4.0) & (sources[targets] == np.arange(len(cents_o)))
            shifts.extend(dist[paired].tolist())

    marker_r = {}
    for c, name in enumerate(ch_names):
        if not np.isfinite(all_o[c]).all() or not np.isfinite(all_r[c]).all():
            raise ValueError(f"Nonfinite marker measurements in {name}")
        marker_r[name] = _marker_correlation(all_o[c], all_r[c])
    med_shift = float(np.median(shifts)) if shifts else None
    return {
        "n_cells_evaluated": len(all_o[dapi_idx]),
        "n_rest_cells_evaluated": rest_eligible,
        "n_centroid_matches": len(shifts),
        "n_center_rim_pairs": len(cr_o),
        "orig_nuclei_total": n_orig,
        "rest_nuclei_total": n_rest,
        "median_centroid_shift_px": round(med_shift, 3) if shifts else None,
        "median_centroid_shift_um": round(med_shift * phys_um_px, 3) if shifts else None,
        "orig_center_rim_median": round(float(np.median(cr_o)), 4) if cr_o else None,
        "rest_center_rim_median": round(float(np.median(cr_r)), 4) if cr_r else None,
        "orig_hollow_pct": round(float((np.asarray(cr_o) < 0.92).mean() * 100.0), 2) if cr_o else None,
        "rest_hollow_pct": round(float((np.asarray(cr_r) < 0.92).mean() * 100.0), 2) if cr_r else None,
        "single_cell_marker_pearson_r": marker_r,
    }


def build_evidence_bundle(
    out_json_path: str,
    per_channel_audit: Dict,
    single_cell_audit: Optional[Dict] = None,
    registration_audit: Optional[Dict] = None,
    deliverables: Optional[Dict] = None,
    extra: Optional[Dict] = None,
) -> Dict:
    """Write the measured channel, cell and registration diagnostics to JSON."""
    bundle = {
        "schema_version": "TrueSlide-EvidenceBundle-v2.3",
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "per_channel_audit": per_channel_audit,
        "single_cell_audit": single_cell_audit or {},
        "registration_audit": registration_audit or {},
        "deliverables": deliverables or {},
    }
    if extra:
        bundle.update(extra)
    serialized = json.dumps(bundle, indent=2, ensure_ascii=False, allow_nan=False)
    with open(out_json_path, "w", encoding="utf-8") as f:
        f.write(serialized)
    return bundle
