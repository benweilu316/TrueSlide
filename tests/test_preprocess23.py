"""Synthetic reference checks for scanner, shading, shot noise and AF handling."""
import json
import unittest

import numpy as np

from trueslide.preprocessing import (
    anscombe_wavelet_denoise,
    detect_scanner_tile_geometry,
    flatfield_correct_channel,
    lower_envelope_af_unmix,
)


class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.indices((256, 320), dtype=float)
        self.valid = np.ones(self.x.shape, dtype=bool)
        self.blank = np.zeros(self.x.shape, dtype=np.uint16)

    def test_rotated_scanner_grid(self):
        y, x = np.indices((512, 704), dtype=float)
        angle = np.deg2rad(3.5)
        u = x*np.cos(angle) + y*np.sin(angle)
        v = y*np.cos(angle) - x*np.sin(angle)
        mask = (v > 12) & (v < 450)
        field = 95 + 28*np.sin(u*2*np.pi/80) + 15*np.cos(v*2*np.pi/64)
        tissue = np.zeros_like(mask)
        originals = [arr.copy() for arr in (mask, field, tissue)]
        rot, width, height = detect_scanner_tile_geometry(mask, field, tissue, 44, 98)
        self.assertAlmostEqual(rot, 3.5, delta=.1)
        self.assertAlmostEqual(width, 80, delta=1)
        self.assertAlmostEqual(height, 64, delta=1)
        for actual, expected in zip((mask, field, tissue), originals):
            np.testing.assert_array_equal(actual, expected)

    def test_unidentifiable_grid(self):
        v = self.valid
        for mask, proxy, tissue in [(v, self.blank, ~v), (~v, self.x, ~v),
                                    (v, self.x, v), (v, self.x, ~v)]:
            with self.assertRaises(ValueError):
                detect_scanner_tile_geometry(mask, proxy, tissue, 44, 98)
        with self.assertRaises(ValueError):
            detect_scanner_tile_geometry(v, self.x, ~v, 300, 500)

    def test_flatfield_dim_uint16_and_border(self):
        shading = 28*np.sin(self.x*2*np.pi/64) + 15*np.cos(self.y*2*np.pi/48)
        truth = np.full_like(shading, 100)
        truth[72, 112] = 293
        raw = np.rint(truth + shading).astype(np.uint16)
        original = raw.copy()
        self.assertLess(raw.max(), 255)
        corrected, stats = flatfield_correct_channel(raw, self.valid, 0, 64, 48)
        self.assertEqual(stats["status"], "corrected")
        self.assertGreater(stats["reduction_pct"], 0)
        self.assertLess(np.linalg.norm(corrected - truth), np.linalg.norm(raw - truth))
        self.assertAlmostEqual(corrected[72, 112], 293, delta=10)
        np.testing.assert_array_equal(raw, original)
        np.testing.assert_array_equal(corrected[:16], original[:16])
        self.assertTrue(self.valid.all())

    def test_insufficient_or_constant_field(self):
        for image, mask, width in [(self.blank, self.valid, 64),
                                   (self.x, self.valid, self.x.shape[1] + 1), (self.x, ~self.valid, 64)]:
            out, stats = flatfield_correct_channel(image, mask, 0, width, 48)
            self.assertIsNone(stats["reduction_pct"])
            self.assertFalse(np.shares_memory(out, image))
            np.testing.assert_array_equal(out, image)

    def test_poisson_shot_noise(self):
        truth = 25 + 80*np.exp(-((self.y-120)**2+(self.x-170)**2)/(30**2))
        obs = np.random.default_rng(31415).poisson(truth).astype(np.uint16)
        original = obs.copy()
        denoised = anscombe_wavelet_denoise(obs)
        self.assertLess(np.linalg.norm(denoised - truth), np.linalg.norm(obs - truth))
        np.testing.assert_array_equal(anscombe_wavelet_denoise(obs, strength=0.), obs)
        np.testing.assert_array_equal(anscombe_wavelet_denoise(obs, ~self.valid), 0)
        np.testing.assert_array_equal(anscombe_wavelet_denoise(self.blank), 0)
        np.testing.assert_array_equal(obs, original)

    def test_af_known_mixture(self):
        af = np.maximum(self.x - 80., 0)
        truth = 50*((self.x-255)**2+(self.y-145)**2 < 400)
        observed = truth + .5*af
        copies = af.copy(), observed.copy()
        out, stats = lower_envelope_af_unmix(observed, af)
        self.assertAlmostEqual(stats["alpha_lower_envelope_p10"], .5)
        self.assertAlmostEqual(stats["alpha_applied"], .45)
        self.assertLess(np.linalg.norm(out - truth), np.linalg.norm(observed - truth))
        np.testing.assert_array_equal(af, copies[0])
        np.testing.assert_array_equal(observed, copies[1])

    def test_constant_af_or_signal(self):
        for im, bg in [(self.blank, self.x), (self.x, self.blank)]:
            out, stats = lower_envelope_af_unmix(im, bg)
            self.assertIsNone(stats["signal_af_pearson_r"])
            json.dumps(stats, allow_nan=False)
            np.testing.assert_array_equal(out, im)

    def test_invalid_inputs(self):
        cases = [(flatfield_correct_channel, (self.x, self.valid, 0, -1, 32)),
                 (anscombe_wavelet_denoise, (self.x, self.valid[:-1])),
                 (anscombe_wavelet_denoise, (self.x, None, "sym4", 0)),
                 (anscombe_wavelet_denoise, (np.full_like(self.x, np.nan),)),
                 (lower_envelope_af_unmix, (self.x, self.y[:-1])),
                 (lower_envelope_af_unmix, (self.x, self.y, 1.1))]
        for fn, args in cases:
            with self.subTest(fn=fn.__name__), self.assertRaises(ValueError):
                fn(*args)


if __name__ == "__main__":
    unittest.main()
