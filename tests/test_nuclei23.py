"""Synthetic nuclei with known centres, partial edges and no physical scale."""
import unittest

import numpy as np

from trueslide.nuclei import segment_nuclei_px


class TestNuclearLabels(unittest.TestCase):
    @staticmethod
    def field(centres, radius=4, shape=(64, 80)):
        y, x = np.indices(shape)
        image = np.zeros(shape, np.uint16)
        for cy, cx in centres:
            image[(x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2] = 125
        return image

    def test_isolated_and_border_centres(self):
        centres = [(16, 19), (27, 37), (47, 60), (0, 41), (40, 0), (63, 24), (20, 79)]
        image = self.field(centres)
        original = image.copy()
        labels = segment_nuclei_px(image, 8)
        self.assertEqual(labels.dtype, np.int32)
        self.assertEqual(labels.shape, image.shape)
        self.assertEqual({labels[p] for p in centres}, set(range(1, len(centres)+1)))
        self.assertEqual(labels.max(), len(centres))
        self.assertEqual(labels[0, 0], 0)
        np.testing.assert_array_equal(image, original)

    def test_touching_nuclei_have_distinct_labels(self):
        centres = [(24, 25), (24, 33), (30, 39)]
        labels = segment_nuclei_px(self.field(centres), diameter_px=8)
        self.assertEqual(labels.max(), len(centres))
        self.assertEqual({labels[p] for p in centres}, {1, 2, 3})

    def test_size_scales_with_image_grid(self):
        centres = [(16, 18), (16, 27), (43, 59)]
        a = self.field(centres)
        b = self.field([(2*y, 2*x) for y, x in centres], radius=8, shape=(128, 160))
        for image, diameter in ((a, 8), (b, 16)):
            labels = segment_nuclei_px(image, diameter)
            self.assertEqual(labels.max(), len(centres))
            np.testing.assert_array_equal(
                labels, segment_nuclei_px(image.astype(float) * 10 + 200, diameter)
            )

    def test_blank_and_uniform_return_no_labels(self):
        for value in (0, 200):
            image = np.full((32, 32), value, dtype=np.uint16)
            np.testing.assert_array_equal(segment_nuclei_px(image, 8), np.zeros_like(image))

    def test_invalid_arguments(self):
        for image in (np.ones((4, 4, 1)), np.empty((10, 0)), -np.ones((32, 32)),
                      np.full((16, 16), np.nan), np.full((8, 8), np.inf)):
            with self.assertRaises(ValueError):
                segment_nuclei_px(image, 8)
        for diameter in (0, -1, 1, np.nan, np.inf, 65):
            with self.assertRaises(ValueError):
                segment_nuclei_px(np.ones((64, 64)), diameter)


if __name__ == "__main__":
    unittest.main()
