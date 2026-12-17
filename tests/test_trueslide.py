"""Automated end-to-end verification tests for TrueSlide v2.1 (zero external data required)."""

import math
import os
import tempfile
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

from examples.demo_synthetic_slide import make_synthetic_mif_phantom
from trueslide import (
    analyze_tumor_immune_spatial,
    anscombe_wavelet_denoise,
    audit_channel_restoration,
    calibrate_channel_psf,
    calibrate_slide_psf,
    read_ome_channels,
    restore_channel_rl_tv_hessian,
    restore_slide_rnd,
    run_registration_positive_control,
    single_cell_fidelity_audit,
    verify_channel_restoration,
    verify_slide_restoration,
    write_pyramidal_ome_tiff,
)
from trueslide.cli import main as cli_main


class TestTrueSlideEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt_hr, cls.lr_1x, cls.sigmas = make_synthetic_mif_phantom(hr_size=256, seed=123)

    def test_01_rnd_restore_pareto_and_flux_conservation(self):
        rest_u16 = restore_slide_rnd(
            self.lr_1x,
            self.sigmas,
            scale=2,
            tile_core=128,
            margin=16,
            n_outer=4,
            lam_rn_final=0.035,
            edge_boost=0.20,
            out_dtype="uint16",
        )
        self.assertEqual(len(rest_u16), 4)
        self.assertEqual(rest_u16[0].dtype, np.uint16)
        self.assertEqual(rest_u16[0].shape, (256, 256))

        dapi_f = rest_u16[0].astype(np.float32) / 256.0
        st, em = audit_channel_restoration(self.lr_1x[0], dapi_f, scale=2)
        self.assertGreater(st["squirrel_rsp_mean"], 0.990)
        self.assertLess(abs(st["flux_err_pct"]), 1.0)
        self.assertGreater(st["sharpness_gain_vs_lanczos"], 1.3)
        self.assertIsNotNone(em)

        cell_st = single_cell_fidelity_audit(
            self.lr_1x,
            [r.astype(np.float32) / 256.0 for r in rest_u16],
            ["DAPI", "Membrane", "Tumor", "Immune"],
            dapi_idx=0,
            scale=2,
        )
        self.assertGreater(cell_st["n_cells_evaluated"], 15)
        self.assertGreater(cell_st["single_cell_marker_pearson_r"]["DAPI"], 0.990)

    def test_02_rl_baseline_and_wavelet_denoise(self):
        rl_out = restore_channel_rl_tv_hessian(self.lr_1x[0], sigma_lr=0.74, n_iter=6, tile_core=128, margin=16)
        self.assertEqual(rl_out.shape, (256, 256))
        den = anscombe_wavelet_denoise(self.lr_1x[0].astype(np.float32))
        self.assertEqual(den.shape, self.lr_1x[0].shape)
        self.assertGreater(float(np.corrcoef(self.lr_1x[0].ravel(), den.ravel())[0, 1]), 0.98)

    def test_03_dapi_registration_positive_control(self):
        gt_big, lr_big, _ = make_synthetic_mif_phantom(hr_size=512, seed=77)
        pc = run_registration_positive_control(lr_big[0], rot_deg=2.0, shift_xy=(10.0, -8.0), wave_amp=3.0)
        self.assertTrue(pc["pass"], f"Registration failed positive control: {pc}")
        self.assertLess(pc["residual_tre_median_px"], 1.0)

    def test_04_pyramidal_ome_tiff_16bit_roundtrip(self):
        rest_u16 = [np.rint(c.astype(np.float32) * 256.0).astype(np.uint16) for c in self.gt_hr]
        with tempfile.TemporaryDirectory() as td:
            out_p = os.path.join(td, "test_slide.ome.tif")
            info = write_pyramidal_ome_tiff(
                out_p, rest_u16, ["DAPI", "Membrane", "Tumor", "Immune"], phys_um_px=0.25, n_pyr_levels=3, tile_size=128
            )
            self.assertEqual(info["dtype"], "uint16")
            self.assertEqual(info["n_pyramid_levels"], 3)
            pages, names = read_ome_channels(out_p)
            self.assertEqual(len(pages), 4)
            self.assertEqual(names, ["DAPI", "Membrane", "Tumor", "Immune"])
            self.assertTrue(np.array_equal(pages[0], rest_u16[0]))

    def test_05_downstream_tumor_immune_spatial(self):
        summary, arrays = analyze_tumor_immune_spatial(self.gt_hr[0], self.gt_hr[2], self.gt_hr[3], phys_um_px=0.25)
        self.assertGreater(summary["total_cells_segmented"], 20)
        self.assertGreater(summary["tumor_compartment_area_pct"], 5.0)
        self.assertEqual(arrays["tumor_mask"].shape, self.gt_hr[0].shape)

    def test_06_auto_psf_accuracy_spatial_grid_and_low_snr_fallback(self):
        rng = np.random.default_rng(2026)
        # Optical calibration chart: sharp disks (ESF probe) + isolated 2x2 sub-diffraction beads (puncta probe)
        chart_hr = np.zeros((512, 512), dtype=np.float32)
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
        for r_i in range(4):
            for c_i in range(4):
                cy, cx = 64 + r_i * 115, 64 + c_i * 115
                chart_hr[((yy - cy) ** 2 + (xx - cx) ** 2) <= 24.0 ** 2] = 195.0
        for _ in range(36):
            py, px = int(rng.integers(24, 488)), int(rng.integers(24, 488))
            if np.max(chart_hr[py - 12 : py + 13, px - 12 : px + 13]) == 0:
                chart_hr[py : py + 2, px : px + 2] = 245.0

        # Verify sub-0.08 px accuracy across realistic optical sigma range
        for true_sig in (0.62, 0.78, 0.98):
            bl = gaussian_filter(chart_hr, sigma=2.0 * true_sig)
            binned = 0.25 * (bl[0::2, 0::2] + bl[0::2, 1::2] + bl[1::2, 0::2] + bl[1::2, 1::2])
            noisy = np.rint(np.clip(rng.poisson(np.maximum(binned + 5.0, 0.5) * 2.5) / 2.5, 0, 255)).astype(np.uint8)
            diag = calibrate_channel_psf(noisy, scale=2)
            self.assertLess(
                abs(diag["sigma_applied"] - true_sig),
                0.08,
                f"Auto-PSF error exceeded 0.08 px for true={true_sig}: {diag}",
            )

        # Verify pure low-SNR noisy channel safely falls back instead of diverging
        noise_ch = np.rint(np.clip(rng.normal(12.0, 4.5, size=(256, 256)), 0, 255)).astype(np.uint8)
        diag_noise = calibrate_channel_psf(noise_ch, scale=2)
        self.assertEqual(diag_noise["method"], "fallback_low_snr")
        self.assertEqual(diag_noise["sigma_applied"], 0.76)

        # Verify spatial_grid=2 integrates cleanly into restore_slide_rnd
        sigmas_auto, rep = calibrate_slide_psf(self.lr_1x[:2], ch_names=["DAPI", "Membrane"], scale=2, spatial_grid=2)
        grids = rep["spatial_sigma_grids_np"]
        self.assertEqual(len(grids), 2)
        self.assertEqual(grids[0].shape, (2, 2))
        rest_grid = restore_slide_rnd(
            self.lr_1x[:2],
            sigmas_auto,
            scale=2,
            tile_core=128,
            margin=16,
            n_outer=3,
            psf_sigma_grid=grids,
            out_dtype="uint16",
        )
        self.assertEqual(rest_grid[0].shape, (256, 256))

    def test_07_verify_judge_negative_and_positive_forgery_controls(self):
        # Negative control: authentic TrueSlide RND-v2 restoration MUST PASS with 0 false alarms
        rest_u16 = restore_slide_rnd(
            self.lr_1x,
            self.sigmas,
            scale=2,
            tile_core=128,
            margin=16,
            n_outer=4,
            lam_rn_final=0.035,
            edge_boost=0.20,
            out_dtype="uint16",
        )
        rep_clean, maps_clean = verify_slide_restoration(
            self.lr_1x,
            rest_u16,
            ch_names=["DAPI", "Membrane", "Tumor", "Immune"],
            dapi_idx=0,
            scale=2,
        )
        self.assertEqual(rep_clean["overall_verdict"], "PASS", f"Clean restoration falsely flagged: {rep_clean}")
        self.assertIn("physics_lock_map_hr", maps_clean)
        self.assertGreater(rep_clean["summary"]["mean_physics_lock"], 0.90)

        dapi_lr = self.lr_1x[0]
        dapi_hr = rest_u16[0].astype(np.float32) / 256.0
        H_hr, W_hr = dapi_hr.shape
        yy, xx = np.mgrid[0:H_hr, 0:W_hr].astype(np.float32)

        # Positive control A: Stealth injection of 1 fabricated cell (invisible to naive global flux!)
        forged_cell = dapi_hr.copy()
        r2 = ((yy - 44.0) ** 2 + (xx - 44.0) ** 2) / (9.0 ** 2)
        forged_cell = np.clip(forged_cell + 150.0 * np.exp(-1.4 * r2) * (r2 < 2.2), 0, 255)
        m_cell, _ = verify_channel_restoration(dapi_lr, forged_cell, scale=2)
        self.assertEqual(m_cell["verdict"], "HALLUCINATION_FAIL", f"Missed fake cell injection: {m_cell}")
        self.assertGreaterEqual(m_cell["n_anomaly_blobs"], 1)

        # Positive control B: Nullspace AI pseudo-texture (zero-mean within every 2x2 block -> tricks naive downsampling!)
        fg_w = np.clip(dapi_hr / 80.0, 0.0, 1.0)
        hf_raw = np.sin(xx * math.pi * 0.85) * np.cos(yy * math.pi * 0.85)
        hf_2x2 = hf_raw.reshape(H_hr // 2, 2, W_hr // 2, 2)
        hf_null = (hf_2x2 - hf_2x2.mean(axis=(1, 3), keepdims=True)).reshape(H_hr, W_hr)
        forged_null = np.clip(dapi_hr + 55.0 * fg_w * hf_null, 0, 255).astype(np.float32)
        m_null, _ = verify_channel_restoration(dapi_lr, forged_null, scale=2)
        self.assertEqual(m_null["verdict"], "HALLUCINATION_FAIL", f"Missed nullspace AI pseudo-texture: {m_null}")
        self.assertGreater(m_null["incoherent_null_hf_ratio"], 0.22)

        # Positive control C: Non-physical brightness / gamma tampering
        forged_bright = np.clip(dapi_hr * 1.35 + 15.0, 0, 255).astype(np.float32)
        m_bright, _ = verify_channel_restoration(dapi_lr, forged_bright, scale=2)
        self.assertEqual(m_bright["verdict"], "HALLUCINATION_FAIL", f"Missed brightness tampering: {m_bright}")

    def test_08_cli_restore_autopsf_and_verify_strict_exit(self):
        with tempfile.TemporaryDirectory() as td:
            raw_p = os.path.join(td, "raw.ome.tif")
            rest_p = os.path.join(td, "rest_2x.ome.tif")
            fake_p = os.path.join(td, "fake_2x.ome.tif")
            aud_p = os.path.join(td, "audit.json")
            ver_p = os.path.join(td, "verify.json")
            map_p = os.path.join(td, "verify_map.png")

            write_pyramidal_ome_tiff(raw_p, self.lr_1x[:2], ["DAPI", "Membrane"], phys_um_px=0.5, n_pyr_levels=2, tile_size=64)

            cli_main([
                "restore",
                "-i", raw_p,
                "-o", rest_p,
                "--auto-psf",
                "--scale", "2",
                "--dtype", "uint16",
                "--tile-size", "128",
                "--margin", "16",
                "--outer-iters", "3",
                "--pyramid-levels", "2",
                "--audit-json", aud_p,
            ])
            self.assertTrue(os.path.exists(rest_p))
            self.assertTrue(os.path.exists(aud_p))

            cli_main([
                "verify",
                "--raw", raw_p,
                "--candidate", rest_p,
                "--out-json", ver_p,
                "--out-map", map_p,
                "--strict-exit",
            ])
            self.assertTrue(os.path.exists(ver_p))
            self.assertTrue(os.path.exists(map_p))

            # Inject a bright fabricated cell into the restored slide and confirm --strict-exit exits with code 2
            rest_pages, rest_names = read_ome_channels(rest_p)
            forged_pages = [p.copy() for p in rest_pages]
            yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
            r2 = ((yy - 40.0) ** 2 + (xx - 40.0) ** 2) / (9.0 ** 2)
            forged_pages[0] = np.clip(
                forged_pages[0].astype(np.float32) + 42000.0 * np.exp(-1.3 * r2) * (r2 < 2.2), 0, 65535
            ).astype(np.uint16)
            write_pyramidal_ome_tiff(fake_p, forged_pages, rest_names, phys_um_px=0.25, n_pyr_levels=2, tile_size=128)

            with self.assertRaises(SystemExit) as cm:
                cli_main(["verify", "--raw", raw_p, "--candidate", fake_p, "--strict-exit"])
            self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
