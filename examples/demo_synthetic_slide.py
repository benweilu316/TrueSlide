#!/usr/bin/env python3
"""
Zero-Privacy End-to-End Synthetic mIF Showcase for TrueSlide v2.1.

Synthesizes a physically realistic 4-channel multiplex immunofluorescence (mIF)
tissue phantom (DAPI nuclei + Tumor epithelial nest + Stromal membrane + Immune
infiltrating cells), degrades it through an optical microscope forward model
(Airy/Gaussian PSF + 2x sensor pixel binning + Poisson photon shot noise), and runs:
  1. Zero-Config Auto-PSF Calibration (`calibrate_slide_psf`) + TrueSlide RND-v2.1 (2x HDR)
  2. Two-Stage DAPI Registration Positive Control (rigid + elastic wave + defocus)
  3. Automated Tumor-Nest Delineation + Single-Cell Segmentation + Immune Distance Map
  4. Independent Anti-Hallucination Physical Judge (`trueslide verify`):
     Clean Physical Restoration (PASS) vs Stealth 2-Fake-Cell Forgery (HALLUCINATION_FAIL)

Generates `assets/trueslide_synthetic_showcase.png` and `assets/trueslide_verify_showcase.png`
using 100% synthetic data (zero real patient slides).
"""

import math
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.segmentation import find_boundaries

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trueslide import (
    analyze_tumor_immune_spatial,
    audit_channel_restoration,
    calibrate_slide_psf,
    render_soft_composite,
    restore_tile_rnd,
    run_registration_positive_control,
    verify_channel_restoration,
)


def make_synthetic_mif_phantom(hr_size: int = 512, seed: int = 2026):
    """Create a realistic high-res ground-truth 4-ch mIF tissue phantom & blurred 1x observation."""
    rng = np.random.default_rng(seed)
    H, W = hr_size, hr_size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Bilobed organic tumor nest mask
    n1 = ((xx - 0.36 * W) / (0.24 * W)) ** 2 + ((yy - 0.44 * H) / (0.28 * H)) ** 2
    n2 = ((xx - 0.65 * W) / (0.20 * W)) ** 2 + ((yy - 0.62 * H) / (0.22 * H)) ** 2
    wobble = 0.14 * np.sin(xx * 0.045) * np.cos(yy * 0.045)
    tumor_gt = (np.minimum(n1, n2) + wobble) < 1.0

    dapi_gt = np.zeros((H, W), dtype=np.float32)
    mem_gt = np.zeros((H, W), dtype=np.float32)
    tum_gt = np.zeros((H, W), dtype=np.float32)
    imm_gt = np.zeros((H, W), dtype=np.float32)

    # Populate ~180 solid nuclei with subtle chromatin texture (no overlapping centers)
    centers = []
    for _ in range(900):
        if len(centers) >= 180:
            break
        cy = float(rng.uniform(22, H - 22))
        cx = float(rng.uniform(22, W - 22))
        if all((cy - y0) ** 2 + (cx - x0) ** 2 >= 21.0 ** 2 for y0, x0 in centers):
            centers.append((cy, cx))

    for cy, cx in centers:
        rx = float(rng.uniform(7.0, 10.5))
        ry = float(rng.uniform(6.0, 9.5))
        ang = float(rng.uniform(0, math.pi))
        y0, y1 = max(0, int(cy - 18)), min(H, int(cy + 19))
        x0, x1 = max(0, int(cx - 18)), min(W, int(cx + 19))
        dy = yy[y0:y1, x0:x1] - cy
        dx = xx[y0:y1, x0:x1] - cx
        u = dx * math.cos(ang) + dy * math.sin(ang)
        v = -dx * math.sin(ang) + dy * math.cos(ang)
        r2 = (u / rx) ** 2 + (v / ry) ** 2

        nuc_amp = float(rng.uniform(90, 235))
        nuc = nuc_amp * np.clip(1.0 - 0.72 * r2, 0.0, 1.0) * (r2 < 1.0)
        for _ in range(2):
            nx = cx + rng.uniform(-rx * 0.4, rx * 0.4)
            ny = cy + rng.uniform(-ry * 0.4, ry * 0.4)
            nuc += 45.0 * np.exp(-((xx[y0:y1, x0:x1] - nx) ** 2 + (yy[y0:y1, x0:x1] - ny) ** 2) / 4.5) * (r2 < 0.85)
        dapi_gt[y0:y1, x0:x1] = np.maximum(dapi_gt[y0:y1, x0:x1], nuc)

        in_t = bool(tumor_gt[int(cy), int(cx)])
        ring = np.exp(-((np.sqrt(np.maximum(r2, 1e-4)) - 1.18) ** 2) / 0.06)
        if in_t:
            tum_gt[y0:y1, x0:x1] = np.maximum(tum_gt[y0:y1, x0:x1], float(rng.uniform(140, 220)) * ring)
            mem_gt[y0:y1, x0:x1] = np.maximum(mem_gt[y0:y1, x0:x1], float(rng.uniform(95, 165)) * ring)
        else:
            if rng.random() < 0.24:
                imm_gt[y0:y1, x0:x1] = np.maximum(imm_gt[y0:y1, x0:x1], float(rng.uniform(170, 235)) * ring)
            else:
                mem_gt[y0:y1, x0:x1] = np.maximum(mem_gt[y0:y1, x0:x1], float(rng.uniform(35, 80)) * ring)

    tum_gt = np.clip(tum_gt + gaussian_filter(tumor_gt.astype(np.float32) * 58.0, 3.5), 0, 255)
    gt_list = [np.clip(c, 0, 255).astype(np.float32) for c in [dapi_gt, mem_gt, tum_gt, imm_gt]]

    sigmas_lr = [0.74, 0.80, 0.85, 0.78]
    lr_list = []
    for ch, sig in zip(gt_list, sigmas_lr):
        bl = gaussian_filter(ch, sigma=2.0 * sig)
        binned = 0.25 * (bl[0::2, 0::2] + bl[0::2, 1::2] + bl[1::2, 0::2] + bl[1::2, 1::2])
        noisy = rng.poisson(np.maximum(binned + 6.0, 0.5) * 2.0) / 2.0
        lr_list.append(np.rint(np.clip(noisy, 0, 255)).astype(np.uint8))

    return gt_list, lr_list, sigmas_lr


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
    os.makedirs(out_dir, exist_ok=True)
    out_png = os.path.join(out_dir, "trueslide_synthetic_showcase.png")
    out_ver_png = os.path.join(out_dir, "trueslide_verify_showcase.png")

    print("[Demo] Synthesizing zero-privacy 4-channel mIF tissue phantom...", flush=True)
    gt_hr, lr_1x, sigmas = make_synthetic_mif_phantom(hr_size=512, seed=2026)

    print("[Demo] Running Zero-Config Auto-PSF Calibration...", flush=True)
    auto_sigmas, psf_rep = calibrate_slide_psf(lr_1x, ch_names=["DAPI", "Membrane", "Tumor", "Immune"], scale=2)
    print(f"[Demo] Auto-PSF sigmas: {[round(s, 3) for s in auto_sigmas]}", flush=True)

    print("[Demo] Running TrueSlide RND-PhyRestore v2.1 (2x)...", flush=True)
    res_2x = restore_tile_rnd(
        lr_1x, sigmas, max_vals=[255.0] * 4, scale=2, n_outer=5, lam_rn_final=0.035, edge_boost=0.20, clip_max=255.0
    )
    st_dapi, _ = audit_channel_restoration(lr_1x[0], res_2x[0], scale=2)
    print(f"[Demo] RND-v2.1 DAPI Audit: {st_dapi}", flush=True)

    print("[Demo] Running Two-Stage DAPI Registration Positive Control...", flush=True)
    reg_pc = run_registration_positive_control(lr_1x[0], rot_deg=2.2, shift_xy=(12.0, -9.0), wave_amp=3.5)
    print(
        f"[Demo] DAPI-Merge Positive Control: {reg_pc['gt_median_error_before_px']} px -> "
        f"{reg_pc['residual_tre_median_px']} px (r: {reg_pc['corr_before']} -> {reg_pc['corr_after_stage2_tps']})",
        flush=True,
    )

    print("[Demo] Running Open-Source Downstream Tumor + Single-Cell Spatial Analysis...", flush=True)
    sp_stats, sp_arr = analyze_tumor_immune_spatial(res_2x[0], res_2x[2], res_2x[3], phys_um_px=0.25)
    print(f"[Demo] Downstream Spatial Stats: {sp_stats}", flush=True)

    # Render clean 4-panel synthetic showcase figure (zero real patient data!)
    pal = [(0.16, 0.44, 1.0), (1.0, 0.56, 0.06), (1.0, 0.16, 0.16), (0.12, 0.92, 0.30)]
    rgb_raw = np.repeat(np.repeat(render_soft_composite(lr_1x, lr_1x, pal), 2, axis=0), 2, axis=1)
    rgb_v2 = render_soft_composite(res_2x, lr_1x, pal)

    def _ov_rg(ref_u8, mov_u8):
        im = np.zeros((ref_u8.shape[0], ref_u8.shape[1], 3), dtype=np.uint8)
        im[..., 1] = ref_u8
        im[..., 0] = mov_u8
        im[..., 2] = mov_u8
        return im

    ov_aligned = _ov_rg(lr_1x[0], reg_pc["mov_aligned"])
    seg_vis = rgb_v2.copy()
    seg_vis[find_boundaries(sp_arr["nuc_labels"], mode="inner")] = [245, 245, 245]
    tb = cv2.dilate(sp_arr["tumor_border"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    seg_vis[tb] = [0, 235, 255]

    fig, axes = plt.subplots(1, 4, figsize=(19.5, 5.4), dpi=140, facecolor="#0b0e14")
    panels = [
        (rgb_raw[96:352, 96:352], "1. Raw 1x Synthetic Slide\n0.50 um/px (PSF Blur + Noise)"),
        (
            rgb_v2[96:352, 96:352],
            f"2. TrueSlide RND-v2.1 (2x HDR)\nRSP={st_dapi['squirrel_rsp_mean']:.4f} | Sharp={st_dapi['sharpness_gain_vs_lanczos']:.2f}x",
        ),
        (
            ov_aligned[32:224, 32:224],
            f"3. DAPI-Merge Positive Control\n{reg_pc['gt_median_error_before_px']} px -> {reg_pc['residual_tre_median_px']} px TRE",
        ),
        (
            seg_vis,
            f"4. Open-Source Spatial Analysis\n{sp_stats['total_cells_segmented']} Cells | Tumor {sp_stats['tumor_compartment_area_pct']}%",
        ),
    ]
    for ax, (im, ttl) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(ttl, color="white", fontsize=10.5, fontweight="bold", pad=10)
        ax.axis("off")

    fig.subplots_adjust(left=0.012, right=0.988, top=0.84, bottom=0.02, wspace=0.04)
    fig.savefig(out_png, dpi=140, facecolor="#0b0e14")
    plt.close(fig)
    print(f"[Demo] Saved zero-privacy showcase figure -> {out_png}")

    # Render TrueSlide v2.1 Physical Anti-Hallucination Judge side-by-side showcase (100% synthetic!)
    print("[Demo] Running TrueSlide v2.1 Anti-Hallucination Verify Judge (Clean vs 2-Fake-Cell Forgery)...", flush=True)
    m_clean, maps_clean = verify_channel_restoration(lr_1x[0], res_2x[0], psf_sigma_lr=sigmas[0], scale=2)

    forged = res_2x[0].copy()
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    for fy, fx in [(105, 118), (395, 412)]:
        r2 = ((yy - fy) ** 2 + (xx - fx) ** 2) / (10.5 ** 2)
        forged = np.clip(forged + 155.0 * np.exp(-1.4 * r2) * (r2 < 2.2), 0, 255)
    m_fake, maps_fake = verify_channel_restoration(lr_1x[0], forged, psf_sigma_lr=sigmas[0], scale=2)
    print(f"[Demo] Verify Clean -> {m_clean['verdict']} (MaxBlob={m_clean['local_blob_max_rel_pct']:.1f}%, Lock={m_clean['physics_lock_mean']:.4f})")
    print(f"[Demo] Verify Forged -> {m_fake['verdict']} (MaxBlob={m_fake['local_blob_max_rel_pct']:.1f}%, Blobs={m_fake['n_anomaly_blobs']})")

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6), dpi=140, facecolor="white")
    vmax_d = max(float(np.percentile(lr_1x[0], 99.5)), 1.0)

    rows = [
        ("Authentic TrueSlide RND-v2.1", res_2x[0], m_clean, maps_clean, "#1B7A43"),
        ("Stealth Forgery (+2 Fabricated Cells)", forged, m_fake, maps_fake, "#A61C3C"),
    ]
    z_pad = (lr_1x[0].shape[0] - maps_fake["local_blob_zmap_lr"].shape[0]) // 2
    for r_idx, (row_lbl, cand_im, met, mp, col) in enumerate(rows):
        axes[r_idx, 0].imshow(cand_im, cmap="magma", vmin=0, vmax=vmax_d)
        axes[r_idx, 0].set_title(
            f"{row_lbl}\nVerdict: {met['verdict']} | Global RSP={met['squirrel_rsp']:.4f}",
            fontsize=9.8,
            fontweight="bold",
            color=col,
        )
        im_z = axes[r_idx, 1].imshow(mp["local_blob_zmap_lr"], cmap="RdBu_r", vmin=-8, vmax=8)
        axes[r_idx, 1].set_title(
            f"Cell-Scale Residual Z-Map\nMax={met['local_blob_max_rel_pct']:.1f}% (Z={met['local_blob_max_z']:.1f}) | Blobs={met['n_anomaly_blobs']}",
            fontsize=9.5,
            fontweight="bold",
        )
        plt.colorbar(im_z, ax=axes[r_idx, 1], fraction=0.046, pad=0.03)

        im_l = axes[r_idx, 2].imshow(mp["physics_lock_map_hr"], cmap="viridis", vmin=0.55, vmax=1.0)
        axes[r_idx, 2].set_title(
            f"Physics Lock Map (Range Ratio)\nMean Lock={met['physics_lock_mean']:.4f} | IncHF={met['incoherent_null_hf_ratio']:.4f}",
            fontsize=9.5,
            fontweight="bold",
        )
        plt.colorbar(im_l, ax=axes[r_idx, 2], fraction=0.046, pad=0.03)

        if r_idx == 1:
            for anom in met["top_anomalies"][:2]:
                circ = plt.Circle((anom["x_lr"] * 2, anom["y_lr"] * 2), 20, edgecolor="#00F5D4", facecolor="none", lw=2.0, ls="--")
                axes[r_idx, 0].add_patch(circ)
                circ2 = plt.Circle((anom["x_lr"] - z_pad, anom["y_lr"] - z_pad), 11, edgecolor="#111111", facecolor="none", lw=1.8, ls="--")
                axes[r_idx, 1].add_patch(circ2)

        for c_idx in range(3):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(
        "TrueSlide v2.1 Independent Anti-Hallucination Physical Judge (trueslide verify · 100% Synthetic Demo)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_ver_png, dpi=140, facecolor="white")
    plt.close(fig)
    print(f"[Demo] Saved zero-privacy verify showcase figure -> {out_ver_png}")


if __name__ == "__main__":
    main()
