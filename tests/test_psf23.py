"""Visible decisions for single probes, dual-probe agreement and calibration priors."""

import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

from trueslide.psf_calib import calibrate_channel_psf, calibrate_slide_psf


class TestCalibrationPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y, x = np.indices((160, 160))
        chart = (((x % 32) - 16) ** 2 + ((y % 32) - 16) ** 2 < 9 ** 2)
        cls.image = np.rint(gaussian_filter(chart * 165.0 + 10, 1.05)).astype(np.uint8)

    def test_edge_only_estimator_and_policy(self):
        auto = calibrate_channel_psf(self.image)
        legacy = calibrate_channel_psf(self.image, fallback_policy="legacy")
        strict = calibrate_channel_psf(self.image, fallback_policy="strict", fallback_sigma=.89)
        self.assertEqual(auto["method"], "esf_edge_median")
        self.assertEqual(legacy["method"], "esf_edge")
        self.assertEqual(auto["edge_probe"], legacy["edge_probe"])
        self.assertEqual(legacy["sigma_raw"], legacy["sigma_edge_corr"])
        self.assertEqual(auto["sigma_raw"], auto["sigma_edge_median_corr"])
        self.assertGreaterEqual(auto["sigma_raw"], legacy["sigma_raw"])
        probe = auto["edge_probe"]
        self.assertLessEqual(probe["sigma_q25"], probe["sigma_median"])
        self.assertLessEqual(probe["sigma_median"], probe["sigma_q75"])
        self.assertEqual(strict["sigma_applied"], .89)
        self.assertEqual(strict["method"], "fallback_strict")
        self.assertTrue(strict["fallback_used"])
        self.assertTrue(strict["recommendation"])
        for diag in (strict, auto, legacy):
            json.dumps(diag, allow_nan=False)

    def test_strict_dual_probe_requirements(self):
        edge = dict(n_valid=100, sigma_meas=.89, sigma_median=.90, anisotropy_ratio=1.)
        spots = dict(n_valid=20, sigma_meas=.91, anisotropy_ratio=1.)
        def fit(**kwargs):
            with patch("trueslide.psf_calib._probe_isolated_puncta", return_value=spots), \
                    patch("trueslide.psf_calib._probe_sharp_edges_esf", return_value=edge):
                return calibrate_channel_psf(self.image, fallback_policy="strict", **kwargs)
        good = fit()
        self.assertEqual(good["method"], "dual_probe")
        self.assertFalse(good["fallback_used"])
        self.assertEqual(good["confidence"], "high")
        clamped = fit(sigma_bounds=(.55, .80), fallback_sigma=.81)
        self.assertTrue(clamped["fallback_used"])
        self.assertEqual(clamped["sigma_applied"], .80)
        edge["anisotropy_ratio"] = 1.35
        self.assertTrue(fit()["fallback_used"])
        edge["anisotropy_ratio"] = 1.
        spots["n_valid"] = 7
        self.assertTrue(fit()["fallback_used"])
        spots["sigma_meas"] = 1.7
        self.assertEqual(fit()["method"], "fallback_probe_disagreement")

    def test_grid_and_missing_signal(self):
        sigmas, report = calibrate_slide_psf(
            [self.image, np.zeros_like(self.image)],
            spatial_grid=2, fallback_policy="strict", fallback_sigma=.92,
        )
        self.assertEqual(sigmas, [.92, .92])
        self.assertEqual(report["n_fallback_channels"], 2)
        self.assertEqual(report["fallback_policy"], "strict")
        grids = report.pop("spatial_sigma_grids_np")
        np.testing.assert_allclose(grids, .92)
        for channel in report["per_channel"].values():
            self.assertEqual(channel["spatial_grid"]["n_calibrated_cells"], 0)
            self.assertTrue(channel["fallback_used"])
        json.dumps(report, allow_nan=False)

    def test_invalid_policy_is_not_silently_accepted(self):
        with self.assertRaisesRegex(ValueError, "fallback_policy"):
            calibrate_slide_psf([self.image], fallback_policy="unknown")


if __name__ == "__main__":
    unittest.main()
