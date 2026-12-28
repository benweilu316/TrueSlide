"""Watershed nuclei, ring marker calls and distance to a segmented tumor nest."""

import csv
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    binary_opening,
    distance_transform_edt,
    find_objects,
    gaussian_filter,
)
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import find_boundaries, watershed


_CELL_COLUMNS = (
    "cell_id", "centroid_x_px", "centroid_y_px", "area_um2", "in_tumor_compartment",
    "dist_to_tumor_um", "tumor_marker_mean", "immune_marker_mean", "phenotype",
    "tumor_positive", "immune_positive",
)


def _marker_cutoffs(image, percentile):
    # A tied percentile at background intensity must not label background.
    # Retain saturated positives when the requested percentile is the maximum.
    floor, threshold = np.percentile(image, [0, percentile])
    return float(floor), float(threshold)


def analyze_tumor_immune_spatial(
    dapi: np.ndarray,
    tumor_marker: np.ndarray,
    immune_marker: np.ndarray,
    phys_um_px: float = 0.2487,
    min_cell_area_um2: float = 4.3,
    immune_pct_thr: float = 92.0,
    tumor_pct_thr: float = 68.0,
    out_csv_path: Optional[str] = None,
    immune_threshold: Optional[float] = None,
    tumor_threshold: Optional[float] = None,
) -> Tuple[Dict, Dict]:
    """Segment nuclei and call markers from a perinuclear ring.

    Percentile-based phenotypes are exploratory. Each separate marker flag is
    independent of compartment. For compatibility an immune-positive cell has
    priority in the single phenotype label. Distance is zero within a nest and
    undefined if no nest was found. Missing CSV fields are empty.
    """
    if not np.isfinite(phys_um_px) or phys_um_px <= 0:
        raise ValueError("phys_um_px must be positive and finite")
    if not np.isfinite(min_cell_area_um2) or min_cell_area_um2 < 0:
        raise ValueError("min_cell_area_um2 must be nonnegative and finite")
    for cutoff in (immune_threshold, tumor_threshold):
        if cutoff is not None and (not np.isfinite(cutoff) or cutoff < 0):
            raise ValueError("Absolute thresholds must be finite and nonnegative")
    if not (0 <= immune_pct_thr <= 100 and 0 <= tumor_pct_thr <= 100):
        raise ValueError("Marker percentiles must be in [0, 100]")
    for arr in (dapi, tumor_marker, immune_marker):
        if arr.ndim != 2 or not arr.size or arr.shape != dapi.shape or not np.isfinite(arr).all():
            raise ValueError("Expected nonempty, finite, equally sized 2D images")
    d_f, t_f, i_f = (np.asarray(a, dtype=np.float32) for a in (dapi, tumor_marker, immune_marker))

    sm_t = gaussian_filter(t_f, sigma=max(2.0, 2.0 / phys_um_px))
    t_thr = max(threshold_otsu(sm_t), float(np.percentile(sm_t, 52)))
    tumor_mask = binary_opening(binary_fill_holes(binary_closing(sm_t > t_thr, iterations=5)), iterations=3)
    del sm_t
    tumor_border = find_boundaries(tumor_mask, mode="thick")
    has_nest = bool(tumor_mask.any())
    dist_to_tumor_px = distance_transform_edt(~tumor_mask) if has_nest else None

    d_sm = gaussian_filter(d_f, sigma=max(0.8, 0.30 / phys_um_px))
    n_thr = max(threshold_otsu(d_sm), float(np.percentile(d_sm, 62)))
    nuc_mask = binary_opening(binary_fill_holes(d_sm > n_thr), iterations=1)
    del d_sm
    dist_n = distance_transform_edt(nuc_mask)
    min_dist_px = max(4, int(round(2.2 / phys_um_px)))
    coords = peak_local_max(gaussian_filter(dist_n, 1.5), min_distance=min_dist_px, labels=nuc_mask)
    markers = np.zeros_like(nuc_mask, dtype=np.int32)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1, dtype=np.int32)
    nuc_labels = watershed(-dist_n, markers, mask=nuc_mask)
    del markers, dist_n, nuc_mask

    min_area_px = max(12, int(round(min_cell_area_um2 / (phys_um_px ** 2))))
    ring_k = max(3, int(round(2.0 / phys_um_px)) | 1)
    ker = np.ones((ring_k, ring_k), np.uint8)
    i_floor, i_pos_thr = _marker_cutoffs(i_f, immune_pct_thr)
    t_floor, t_pos_thr = _marker_cutoffs(t_f, tumor_pct_thr)

    # Thresholds are in the units of the actual image, never silently rescaled.
    # An absolute cutoff affects marker status, never the anatomical compartment.
    if immune_threshold is not None:
        i_floor, i_pos_thr = 0., float(immune_threshold)
    if tumor_threshold is not None:
        t_floor, t_pos_thr = 0., float(tumor_threshold)
    cells: List[Dict] = []
    str_dists = []
    pad = ring_k // 2 + 1
    for k, box in enumerate(find_objects(nuc_labels), 1):
        if box is None:
            continue
        ys, xs = np.nonzero(nuc_labels[box] == k)
        area = int(ys.size)
        if area < min_area_px:
            continue
        ys += box[0].start
        xs += box[1].start
        cy, cx = int(round(ys.mean())), int(round(xs.mean()))
        in_tumor = bool(tumor_mask[cy, cx]) if has_nest else None
        region = tuple(slice(max(0, axis.start - pad), min(size, axis.stop + pad))
                       for axis, size in zip(box, d_f.shape))
        sub_m = nuc_labels[region] == k
        ring = (cv2.dilate(sub_m.astype(np.uint8), ker) > 0) & (~sub_m)
        sample = ring if ring.any() else sub_m
        m_imm = float(i_f[region][sample].mean(dtype=np.float64))
        m_tum = float(t_f[region][sample].mean(dtype=np.float64))
        d_um = float(dist_to_tumor_px[cy, cx] * phys_um_px) if has_nest else None

        immune_positive = m_imm > max(0.0, i_floor) and m_imm >= i_pos_thr
        tumor_positive = m_tum > max(0.0, t_floor) and m_tum >= t_pos_thr
        if immune_positive:
            ptype = "Immune+"
            if in_tumor is False:
                str_dists.append(d_um)
        elif tumor_positive:
            ptype = "Tumor+"
        else:
            ptype = "Stroma" if in_tumor is False else "Unclassified"
        cells.append({
            "cell_id": k,
            "centroid_x_px": cx,
            "centroid_y_px": cy,
            "area_um2": round(area * (phys_um_px ** 2), 2),
            "in_tumor_compartment": in_tumor,
            "dist_to_tumor_um": round(d_um, 2) if d_um is not None else None,
            "tumor_marker_mean": round(m_tum, 2),
            "immune_marker_mean": round(m_imm, 2),
            "phenotype": ptype,
            "tumor_positive": tumor_positive,
            "immune_positive": immune_positive,
        })

    if out_csv_path:
        with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_CELL_COLUMNS)
            writer.writeheader()
            writer.writerows(cells)

    n_tot = len(cells)
    n_tum_comp = sum(1 for c in cells if c["in_tumor_compartment"])
    n_imm = sum(c["immune_positive"] for c in cells)
    n_imm_in = sum(1 for c in cells if c["immune_positive"] and c["in_tumor_compartment"])
    summary = {
        "phys_um_px": round(float(phys_um_px), 5),
        "tumor_compartment_area_pct": round(float(tumor_mask.mean() * 100.0), 1),
        "tumor_compartment_detected": has_nest,
        "total_cells_segmented": n_tot,
        "cells_inside_tumor_nest": n_tum_comp if has_nest else None,
        "cells_in_stroma": n_tot - n_tum_comp if has_nest else None,
        "immune_pos_total": n_imm,
        "tumor_pos_total": sum(c["tumor_positive"] for c in cells),
        "immune_infiltrating_tumor": n_imm_in if has_nest else None,
        "immune_in_stroma": n_imm - n_imm_in if has_nest else None,
        "stromal_immune_distance_n": len(str_dists),
        "stromal_immune_distance_status": ("no_tumor_mask" if not has_nest else
                                           "ok" if str_dists else "no_stromal_immune_cells"),
        "stromal_immune_median_dist_to_tumor_um": round(float(np.median(str_dists)), 2) if str_dists else None,
        "immune_threshold_source": "absolute" if immune_threshold is not None else "percentile",
        "tumor_threshold_source": "absolute" if tumor_threshold is not None else "percentile",
        "immune_marker_threshold": i_pos_thr,
        "tumor_marker_threshold": t_pos_thr,
    }
    return summary, {
        "tumor_mask": tumor_mask,
        "tumor_border": tumor_border,
        "nuc_labels": nuc_labels,
        "cells": cells,
    }
