"""Unit tests for piecewise-linear, mean-preserving display resampling."""
import unittest

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from trueslide.photometry import photometric_resize


def means(large, scale):
    h, w = large.shape
    return large.reshape(h//scale, scale, w//scale, scale).mean(axis=(1, 3), dtype=np.float64)


class TestPhotometricResize(unittest.TestCase):
    def test_constants_and_native_units(self):
        for scale in (2, 4):
            for value in (0, 1, 100, 255):
                x = np.full((2, 9), value, dtype=np.uint8)
                self.assertTrue(np.all(photometric_resize(x, scale) == value*256))
                self.assertTrue(np.all(photometric_resize(x, scale, "float32") == value))
                self.assertTrue(np.all(photometric_resize(x.astype(np.uint16), scale) == value))
            for value in (0, 1, 65535):
                x = np.full((1, 1), value, np.uint16)
                native = photometric_resize(x, scale)
                self.assertEqual(native.shape, (scale, scale))
                self.assertTrue(np.all(native == value))

    def test_linear_ramp_reproduces_interior_and_is_monotonic(self):
        y, x = np.indices((11, 23))
        source = (800 + 16*x - 8*y).astype(np.uint16)
        for scale in (2, 4):
            out = photometric_resize(source, scale)
            yy, xx = np.indices(out.shape)
            expected = 800 + 16*((xx+.5)/scale-.5) - 8*((yy+.5)/scale-.5)
            interior = np.s_[scale:-scale, scale:-scale]
            np.testing.assert_array_equal(out[interior], expected[interior])
            self.assertTrue(np.all(np.diff(out.astype(float),axis=0) <= 0))
            self.assertTrue(np.all(np.diff(out.astype(float),axis=1) >= 0))
            np.testing.assert_array_equal(means(out, scale), source)

    def test_extreme_edges_local_range_and_strip_seams(self):
        rng = np.random.default_rng(204)
        source = rng.integers(0, 65536, (519, 51), dtype=np.uint16)
        source[235:280] = 0
        source[255:264, 10:30] = 65535
        source[:10, :10] = 0
        source[4, 4] = 65535
        for scale in (2, 4):
            out = photometric_resize(source, scale)
            np.testing.assert_array_equal(means(out, scale), source)
            blocks = out.reshape(len(source), scale, source.shape[1], scale)
            self.assertTrue(np.all(blocks.max(axis=(1, 3)) <= maximum_filter(source, size=3)))
            self.assertTrue(np.all(blocks.min(axis=(1, 3)) >= minimum_filter(source, size=3)))
            # An independently cropped neighborhood straddles the 256-row processing seam.
            crop = photometric_resize(source[230:285], scale)
            np.testing.assert_array_equal(out[231*scale:284*scale], crop[scale:-scale])

    def test_uint16_to_uint8_quantizes_centers(self):
        values = np.array([[0, 127, 128, 129, 256, 384, 640, 65280, 65535]], np.uint16)
        expected = [[0, 0, 0, 1, 1, 2, 2, 255, 255]]
        for scale in (2, 4):
            y = photometric_resize(values, scale, "uint8")
            self.assertEqual(y.dtype, np.uint8)
            np.testing.assert_array_equal(means(y, scale), expected)

    def test_float_roundoff_and_raw_units(self):
        x = np.random.default_rng(400).uniform(0, 2000, size=(65, 77)).astype(np.float32)
        for scale in (2, 4):
            y = photometric_resize(x, scale, "float32")
            self.assertEqual(y.dtype, np.float32)
            self.assertGreaterEqual(float(y.min()), 0.0)
            np.testing.assert_allclose(means(y, scale), x, rtol=1e-7)
            np.testing.assert_array_equal(means(photometric_resize(x, scale), scale), np.rint(x))

    def test_invalid_data_rejected(self):
        for value in (-1, np.nan, np.inf, 65536):
            with self.assertRaises(ValueError):
                photometric_resize(np.array([[value]], dtype=float))
        for x in (np.zeros((1,2,3)), np.zeros((0,2)), np.zeros((1,2),np.int16)):
            with self.assertRaises(ValueError):
                photometric_resize(x)
        for invalid in (1, 1.5, 3, 0):
            with self.assertRaises(ValueError):
                photometric_resize(np.zeros((3,3)), invalid)
        with self.assertRaises(ValueError):
            photometric_resize(np.zeros((3,3)), out_dtype="int32")


if __name__ == "__main__":
    unittest.main()
