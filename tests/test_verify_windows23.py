"""Regression checks for bounded-memory verification and coordinate reporting."""
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from trueslide.figures import diagnostic_panels
from trueslide.rnd_restore import _adjoint_op, _forward_op, make_gaussian_psf, psf_to_otf
from trueslide.verify import (
    _sharpness_gain, _scan_tiles, _score_rim, DEFAULT_VERIFY_THRESHOLDS,
    verify_channel_restoration, verify_slide_restoration
)


def _image(h=96, w=112):
    y, x = np.indices((h, w))
    return (100 + 45*np.sin(x/6.) + 22*np.sin(y/5.)).astype(np.uint8)


class TestVerifyWindows23(unittest.TestCase):
    def test_lr_circulant_exact_for_detector(self):
        """Guard the acceleration if PSF padding or binning changes later."""
        generator = torch.Generator().manual_seed(562)
        h, w = 29, 38
        for s in (1, 2, 4):
            otf = psf_to_otf(make_gaussian_psf(0.76*s), (h*s, w*s), torch.device("cpu"))[None]
            def apply(x):
                return _forward_op(_adjoint_op(x, otf.conj(), scale=s), otf, scale=s)
            unit = torch.zeros((1, h, w))
            unit[0, 0, 0] = 1
            rhs = torch.randn((2, h, w), generator=generator)
            fast = torch.fft.irfft2(torch.fft.rfft2(rhs)*torch.fft.rfft2(apply(unit)), s=(h, w))
            torch.testing.assert_close(apply(rhs), fast, atol=1e-6, rtol=1e-5)

    def test_seamless_sharpness(self):
        def energy(im):
            f = im.astype(np.float32)
            gx = cv2.Sobel(f, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(f, cv2.CV_32F, 0, 1)
            return np.mean(gx*gx + gy*gy, dtype=np.float64)
        raw = _image(167, 139)
        for s in (1, 2, 4):
            candidate = np.repeat(np.repeat(raw, s, axis=0), s, axis=1).astype(np.uint16)*256
            reference = cv2.resize(raw.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
            expected = energy(candidate/256.)/energy(reference)
            got = _sharpness_gain(raw, candidate, s, 256., tile_hr=76)
            self.assertAlmostEqual(got, expected, places=6)

    def test_actual_coverage_and_distinct_maxima(self):
        raw = _image(25, 1113)
        cand = np.repeat(np.repeat(raw, 2, axis=0), 2, axis=1)
        fake = [dict(incoherent_null_hf_ratio=hf, nullspace_energy_ratio=ratio, physics_lock_mean=0.95)
                for hf, ratio in [(0.11, 0.45), (0.12, 0.2), (0.25, 0.12)]]
        with patch("trueslide.verify.compute_nullspace_decomposition", side_effect=fake):
            _, _, scan = _scan_tiles(raw, cand, .76, 2, "cpu", DEFAULT_VERIFY_THRESHOLDS)
        scored = np.zeros_like(cand, dtype=bool)
        for window in scan["windows"]:
            x, y, w, h = window["score_roi_hr"]
            scored[y:y+h, x:x+w] = True
        self.assertEqual(_score_rim(*raw.shape, 2), 5)
        self.assertEqual(scan["effective_pixels_hr"], scored.sum())
        self.assertEqual(scan["effective_coverage_fraction"], scored.mean())
        self.assertEqual(scan["max_null_ratio_roi"][0], 0)
        self.assertEqual(scan["max_hf_roi"][0], 601)
        self.assertEqual(scan["display_roi"], scan["max_hf_roi"])

    def test_fail_channel_selected_even_when_dapi_passes(self):
        raw = _image()
        clean = raw.astype(np.uint16)*256
        shifted = clean.copy()
        shifted[48:60, 70:82] += 20000
        with patch("trueslide.figures.draw_panels") as draw:
            report, maps = verify_slide_restoration(
                [raw, raw], [clean, shifted], ch_names=["DAPI", "Marker"],
                psf_sigmas=[.76, .76], device="cpu", out_heatmap_path="mock.png")
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["schema_version"], "TrueSlide-VerifyReport-v2.3")
        self.assertEqual(report["per_channel"]["DAPI"]["verdict"], "PASS")
        self.assertEqual(report["display_channel_index"], 1)
        self.assertEqual(report["display_channel"], "Marker")
        self.assertIn("Marker", draw.call_args.kwargs["heading"])
        met = report["per_channel"]["Marker"]
        self.assertEqual(met["verdict"], "HALLUCINATION_FAIL")
        reference = diagnostic_panels(raw, shifted.astype(np.float32)/256, met, maps, mark=True)
        np.testing.assert_array_equal(reference[0]["rgb"], draw.call_args.args[0][0][0]["rgb"])
        self.assertTrue(reference[0]["rings"])
        self.assertGreater(np.max(maps["local_blob_zmap_lr"]), 8)

    def test_hotspot_window_contains_reported_peak(self):
        raw = _image(64, 1053)
        candidate = raw.copy()
        candidate[35:45, 1004:1016] += 84
        met, _ = verify_channel_restoration(raw, candidate, psf_sigma_lr=.76, device="cpu")
        point = met["top_anomalies"][0]
        self.assertTrue(1004 <= point["x_lr"] < 1016 and 35 <= point["y_lr"] < 45)
        x, y, w, h = met["nullspace_scan"]["hotspot_roi"]
        self.assertTrue(x <= point["x_lr"] < x+w and y <= point["y_lr"] < y+h)
        self.assertEqual([x, y, w, h], met["nullspace_eval_roi"])
        self.assertIsNotNone(met["local_min_rsp_roi"])

    def test_invalid_limit_rejected(self):
        im = _image()
        with self.assertRaises(ValueError):
            verify_channel_restoration(im, im, thresholds={"rsp_fail": np.nan})

    def test_high_numbered_dapi_tie_and_strict_json(self):
        raw = _image()
        report, _ = verify_slide_restoration([raw, raw], [raw, raw], ch_names=["A", "B"],
                                             dapi_idx=1, psf_sigmas=[.76, .76], device="cpu",
                                             thresholds={"rsp_fail": np.float32(.8)})
        self.assertEqual(report["display_channel"], "B")
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
