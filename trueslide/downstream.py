"""
Open-Source Spatial Analysis Prototype ("Beyond HALO"):
  1. Automatic Tumor-Nest vs Stroma compartment segmentation
  2. Single-cell nuclear + cytoplasm ring segmentation (watershed prototype;
     pluggable with InstanSeg / Cellpose on GPU for production whole-slide cohorts)
  3. Immune infiltration spatial distance profiling (in-nest vs stroma & Euclidean um)
"""

import csv
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    binary_opening,
    distance_transform_edt,
    gaussian_filter,
)
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import find_boundaries, watershed


def analyze_tumor_immune_spatial(
    dapi: np.ndarray,
    tumor_marker: np.ndarray,
    immune_marker: np.ndarray,
    phys_um_px: float = 0.2487,
    min_cell_area_um2: float = 4.3,
    immune_pct_thr: float = 92.0,
    tumor_pct_thr: float = 68.0,
    out_csv_path: Optional[str] = None,
) -> Tuple[Dict, Dict]:
    """
    Run automated tumor-compartment delineation, single-cell nuclear segmentation,
    phenotype calling, and Euclidean distance-to-tumor-margin calculation.

    Returns:
        (summary_stats, arrays_dict) where arrays_dict contains `tumor_mask`,
        `tumor_border`, `nuc_labels`, and `cells` list.
    """
    d_f = dapi.astype(np.float32)
    t_f = tumor_marker.astype(np.float32)
    i_f = immune_marker.astype(np.float32)

    # 1. Tumor-Nest Compartment Mask
    sm_t = gaussian_filter(t_f, sigma=max(2.0, 2.0 / phys_um_px))
    t_thr = max(threshold_otsu(sm_t), float(np.percentile(sm_t, 52)))
    tumor_mask = binary_opening(binary_fill_holes(binary_closing(sm_t > t_thr, iterations=5)), iterations=3)
    tumor_border = find_boundaries(tumor_mask, mode="thick")
    dist_to_tumor_px = distance_transform_edt(~tumor_mask)

    # 2. Single-Cell Nuclear Segmentation
    d_sm = gaussian_filter(d_f, sigma=max(0.8, 0.30 / phys_um_px))
    n_thr = max(threshold_otsu(d_sm), float(np.percentile(d_sm, 62)))
    nuc_mask = binary_opening(binary_fill_holes(d_sm > n_thr), iterations=1)
    dist_n = distance_transform_edt(nuc_mask)
    min_dist_px = max(4, int(round(2.2 / phys_um_px)))
    coords = peak_local_max(gaussian_filter(dist_n, 1.5), min_distance=min_dist_px, labels=nuc_mask)
    markers = np.zeros_like(nuc_mask, dtype=np.int32)
    for idx_m, (r, c) in enumerate(coords, 1):
        markers[r, c] = idx_m
    nuc_labels = watershed(-dist_n, markers, mask=nuc_mask)

    # 3. Single-cell cytoplasm ring phenotype & spatial distance
    min_area_px = max(12, int(round(min_cell_area_um2 / (phys_um_px ** 2))))
    ring_k = max(3, int(round(2.0 / phys_um_px)) | 1)
    ker = np.ones((ring_k, ring_k), np.uint8)
    i_pos_thr = float(np.percentile(i_f, immune_pct_thr))
    t_pos_thr = float(np.percentile(t_f, tumor_pct_thr))

    cells: List[Dict] = []
    for k in range(1, int(nuc_labels.max()) + 1):
        m = nuc_labels == k
        area = int(m.sum())
        if area < min_area_px:
            continue
        ys, xs = np.where(m)
        cy, cx = int(round(ys.mean())), int(round(xs.mean()))
        in_tumor = bool(tumor_mask[cy, cx])

        pad = ring_k // 2 + 1
        y0b, y1b = max(0, ys.min() - pad), min(d_f.shape[0], ys.max() + pad + 1)
        x0b, x1b = max(0, xs.min() - pad), min(d_f.shape[1], xs.max() + pad + 1)
        sub_m = nuc_labels[y0b:y1b, x0b:x1b] == k
        ring = (cv2.dilate(sub_m.astype(np.uint8), ker) > 0) & (~sub_m)

        m_imm = float(i_f[y0b:y1b, x0b:x1b][ring].mean()) if ring.any() else float(i_f[ys, xs].mean())
        m_tum = float(t_f[y0b:y1b, x0b:x1b][ring].mean()) if ring.any() else float(t_f[ys, xs].mean())
        d_um = float(dist_to_tumor_px[cy, cx] * phys_um_px)

        if m_imm >= i_pos_thr:
            ptype = "Immune+"
        elif in_tumor or m_tum >= t_pos_thr:
            ptype = "Tumor+"
        else:
            ptype = "Stroma"

        cells.append(
            {
                "cell_id": k,
                "centroid_x_px": cx,
                "centroid_y_px": cy,
                "area_um2": round(area * (phys_um_px ** 2), 2),
                "in_tumor_compartment": in_tumor,
                "dist_to_tumor_um": round(d_um, 2),
                "tumor_marker_mean": round(m_tum, 2),
                "immune_marker_mean": round(m_imm, 2),
                "phenotype": ptype,
            }
        )

    if out_csv_path is not None and cells:
        with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(cells[0].keys()))
            writer.writeheader()
            writer.writerows(cells)

    n_tot = len(cells)
    n_tum_comp = sum(1 for c in cells if c["in_tumor_compartment"])
    n_imm = sum(1 for c in cells if c["phenotype"] == "Immune+")
    n_imm_in = sum(1 for c in cells if c["phenotype"] == "Immune+" and c["in_tumor_compartment"])
    n_imm_str = n_imm - n_imm_in
    str_dists = [c["dist_to_tumor_um"] for c in cells if c["phenotype"] == "Immune+" and not c["in_tumor_compartment"]]
    med_dist = round(float(np.median(str_dists)), 2) if str_dists else 0.0

    summary = {
        "phys_um_px": round(float(phys_um_px), 5),
        "tumor_compartment_area_pct": round(float(tumor_mask.mean() * 100.0), 1),
        "total_cells_segmented": n_tot,
        "cells_inside_tumor_nest": n_tum_comp,
        "cells_in_stroma": n_tot - n_tum_comp,
        "immune_pos_total": n_imm,
        "immune_infiltrating_tumor": n_imm_in,
        "immune_in_stroma": n_imm_str,
        "stromal_immune_median_dist_to_tumor_um": med_dist,
    }
    return summary, {
        "tumor_mask": tumor_mask,
        "tumor_border": tumor_border,
        "nuc_labels": nuc_labels,
        "cells": cells,
    }
