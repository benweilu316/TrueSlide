"""Regression checks for native intensity units, tiled reconstruction and PSF reliability."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

from trueslide.psf_calib import calibrate_channel_psf, calibrate_slide_psf
from trueslide.rnd_restore import (
    _interp_grid_sigma,
    _tile_with_margin,
    restore_slide_rnd,
    restore_tile_rnd,
)


class TestIntensityEncoding(unittest.TestCase):
    def restore(self, arrays, **kwargs):
        return restore_slide_rnd(arrays, [.76] * len(arrays), margin=8, n_outer=0, device="cpu", **kwargs)

    def test_native_dim_single_and_joint(self):
        dim = np.full((20, 24), 100, np.uint16)
        bright = np.full_like(dim, 1000)
        single = self.restore([dim])[0]
        joint = self.restore([bright, dim])[1]
        self.assertEqual(single.dtype, np.uint16)
        np.testing.assert_array_equal(single, 100)
        np.testing.assert_array_equal(joint, single)
        np.testing.assert_array_equal(self.restore([dim.astype(np.uint8)])[0], 25600)
        np.testing.assert_array_equal(self.restore([dim.astype(np.float32)])[0], 100)
        np.testing.assert_array_equal(self.restore([dim], uint16_scale=8)[0], 800)

    def test_compact_uses_fixed_conversion(self):
        level = np.full((20, 24), 32768, np.uint16)
        peak = np.full_like(level, 65535)
        out, sat = self.restore([level, peak], out_dtype="uint8")
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out, 128)
        np.testing.assert_array_equal(sat, 255)

    def test_invalid_inputs(self):
        x = np.ones((20, 24), np.uint16)
        for images, sigmas, kwargs in [
            ([], [], {}), ([x], [], {}), ([x], [0], {}), ([x], [np.nan], {}),
            ([x, x[:-1]], [.7, .8], {}), ([x, x.astype("uint8")], [.7, .8], {}),
            ([np.full(x.shape, np.nan)], [.7], {}), ([x], [.7], {"scale": 3}),
            ([x], [.7], {"margin": -1}), ([x], [.7], {"tile_core": 0}),
            ([x], [.7], {"uint16_scale": 0}), ([x], [.7], {"lam_rn_final": np.inf}),
            ([x], [.7], {"psf_sigma_grid": [np.zeros((2, 2))]}),
        ]:
            with self.subTest(sigmas=sigmas, kwargs=kwargs), self.assertRaises(ValueError):
                restore_slide_rnd(images, sigmas, device="cpu", **kwargs)


class TestTiling(unittest.TestCase):
    def test_halo_matches_full_frame_padding(self):
        image = np.arange(29 * 31, dtype=np.uint16).reshape(29, 31)
        for halo in (0, 4, 20, 40):
            expected = np.pad(image, halo, mode="reflect")
            for y in range(0, 29, 7):
                for x in range(0, 31, 8):
                    y1, x1 = min(y + 7, 29), min(x + 8, 31)
                    result = _tile_with_margin(image, y, y1, x, x1, halo)
                    np.testing.assert_array_equal(result, expected[y:y1 + 2 * halo, x:x1 + 2 * halo])
        self.assertTrue(np.shares_memory(image, _tile_with_margin(image, 4, 20, 4, 20, 3)))

    def test_grid_samples_are_at_cell_centres(self):
        grid = np.array([[.6, 1.0], [.8, 1.1]], dtype=np.float32)
        self.assertEqual(_interp_grid_sigma(grid, .25, .25), .6)
        self.assertEqual(_interp_grid_sigma(grid, .25, .75), 1.0)
        self.assertEqual(_interp_grid_sigma(grid, .5, .25), .7)
        self.assertEqual(_interp_grid_sigma(grid, 1., 1.), 1.1)

    def test_cache_reuse_and_eviction(self):
        image = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
        cache = {}
        for sigma in (.65, .72, .84, .72):
            kwargs = dict(otf_cache=cache, n_outer=0, device="cpu")
            out = restore_tile_rnd([image], [sigma], **kwargs)
            self.assertEqual(len(cache), 1)
            saved = next(iter(cache.values()))
            same = restore_tile_rnd([image], [sigma], **kwargs)
            self.assertIs(next(iter(cache.values())), saved)
            np.testing.assert_array_equal(out, same)

    def test_small_remainder_with_spatial_psf(self):
        grid = np.array([[.7, .75], [.80, .85]], dtype=np.float32)
        image = np.full((17, 19), 78, np.uint16)
        out = restore_slide_rnd([image], [.76], tile_core=16, margin=6, n_outer=0,
                                psf_sigma_grid=[grid], scale=4, device="cpu")
        self.assertEqual(out[0].shape, (68, 76))
        np.testing.assert_array_equal(out[0], 78)


class TestPSFReliability(unittest.TestCase):
    def test_high_snr_dim_container(self):
        y, x = np.indices((128, 128))
        chart = ((x % 32 < 16) & (y % 32 < 16)).astype(float)
        original = np.rint(gaussian_filter(chart * 175 + 10, .85)).astype(np.uint8)
        wide = original.astype(np.uint16) * 2
        self.assertGreater(wide.max(), 255)
        a, b = [calibrate_channel_psf(v) for v in (original, wide)]
        self.assertGreater(b["snr"]["snr_eff"], 8.)
        self.assertFalse(b["method"].startswith("fallback"))
        self.assertAlmostEqual(a["sigma_applied"], b["sigma_applied"], places=3)

    def test_disagreement_retains_probes_and_uses_custom_prior(self):
        edge = dict(n_valid=100, sigma_meas=.9, anisotropy_ratio=1.)
        spots = dict(n_valid=25, sigma_meas=1.8, anisotropy_ratio=1.)
        image = np.tile(np.arange(128, dtype=np.uint8), (128, 1))
        with patch("trueslide.psf_calib._probe_isolated_puncta", return_value=spots), \
                patch("trueslide.psf_calib._probe_sharp_edges_esf", return_value=edge):
            diag = calibrate_channel_psf(image, fallback_sigma=.82)
        self.assertEqual(diag["method"], "fallback_probe_disagreement")
        self.assertEqual(diag["sigma_applied"], .82)
        self.assertEqual(diag["confidence"], "low")
        self.assertEqual(diag["puncta_probe"], spots)
        self.assertEqual(diag["edge_probe"], edge)
        self.assertTrue(diag["warnings"])

    def test_blank_and_invalid(self):
        x = np.zeros((128, 128), np.uint16)
        sigmas, report = calibrate_slide_psf([x], spatial_grid=2)
        diag = report["per_channel"]["Channel_0"]
        self.assertEqual(sigmas, [.76])
        self.assertEqual(diag["method"], "fallback_low_dynamic_range")
        self.assertEqual(diag["spatial_grid"]["n_calibrated_cells"], 0)
        self.assertEqual(diag["spatial_grid"]["methods"][0][0], diag["method"])
        for kwargs in ({"sigma_bounds": (1., .5)}, {"snr_min": np.nan}, {"fallback_sigma": -1.}):
            with self.assertRaises(ValueError):
                calibrate_channel_psf(x, **kwargs)
        with self.assertRaises(ValueError):
            calibrate_slide_psf([x, x], ch_names=["DAPI", "DAPI"])


if __name__ == "__main__":
    unittest.main()
