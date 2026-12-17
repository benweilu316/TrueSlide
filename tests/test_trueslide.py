"""Automated end-to-end verification tests for TrueSlide (zero external data required)."""

import os
import tempfile
import unittest

import numpy as np

from examples.demo_synthetic_slide import make_synthetic_mif_phantom
from trueslide import (
    analyze_tumor_immune_spatial,
    anscombe_wavelet_denoise,
    audit_channel_restoration,
    read_ome_channels,
    restore_channel_rl_tv_hessian,
    restore_slide_rnd,
    run_registration_positive_control,
    single_cell_fidelity_audit,
    write_pyramidal_ome_tiff,
)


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


if __name__ == "__main__":
    unittest.main()
