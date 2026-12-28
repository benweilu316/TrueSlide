"""TrueSlide 2.2 I/O and registration regressions. Synthetic data only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import tifffile

from examples.demo_synthetic_slide import make_synthetic_mif_phantom
from trueslide.io_ome import read_ome_channels, write_pyramidal_ome_tiff
from trueslide import registration as reg


class TestTiffAxes(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.path = Path(td.name) / "synthetic.tif"

    def test_rgb_and_planar_axes_are_samples_not_rows(self):
        rgb = np.zeros((96, 128, 3), dtype=np.uint8)
        rgb[...] = [10, 50, 100]
        for axes in ("YXS", "YXC", "SYX"):
            arr = np.moveaxis(rgb, -1, 0) if axes == "SYX" else rgb
            tifffile.imwrite(self.path, arr, photometric="rgb", metadata={"axes": axes},
                             planarconfig="separate" if axes == "SYX" else "contig")
            planes, names = read_ome_channels(self.path)
            self.assertEqual(names, ["Red", "Green", "Blue"])
            np.testing.assert_array_equal(np.stack(planes, axis=-1), rgb)

    def test_grayscale_and_singleton_axes(self):
        image = np.arange(64 * 100, dtype=np.uint16).reshape(64, 100)
        for axes in ("YX", "TZCYX"):
            arr = image.reshape((1,) * (len(axes) - 2) + image.shape)
            tifffile.imwrite(self.path, arr, photometric="minisblack", metadata={"axes": axes})
            planes, names = read_ome_channels(self.path)
            self.assertEqual(len(names), 1)
            np.testing.assert_array_equal(planes[0], image)

    def test_reject_ambiguous_stacks(self):
        for axes in ("ZYX", "TYX", "QYX", "CYXS"):
            arr = np.zeros((2, 64, 80) if axes != "CYXS" else (2, 64, 80, 3), np.uint8)
            tifffile.imwrite(self.path, arr, photometric="rgb" if axes == "CYXS" else "minisblack",
                             metadata={"axes": axes})
            with self.assertRaisesRegex(ValueError, "axes"):
                read_ome_channels(self.path)

    def test_partial_edges_and_selected_channel_order(self):
        rng = np.random.default_rng(77)
        arr = rng.integers(0, 65536, (4, 259, 322), dtype=np.uint16)
        names = ["A", "B", "C", "D"]
        info = write_pyramidal_ome_tiff(self.path, arr, names, 0.4, tile_size=128)
        self.assertEqual(info["n_pyramid_levels"], 3)
        json.dumps(info, allow_nan=False)
        with patch.object(tifffile.TiffPageSeries, "asarray", side_effect=AssertionError("full series read")):
            selected, labels = read_ome_channels(self.path, [3, 1])
            self.assertEqual(labels, ["D", "B"])
            np.testing.assert_array_equal(np.stack(selected), arr[[3, 1]])
        with tifffile.TiffFile(self.path) as tif:
            expected = arr
            for level in tif.series[0].levels:
                np.testing.assert_array_equal(level.asarray(), expected)
                _, h, w = expected.shape
                expected = np.stack([cv2.resize(p, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                                     for p in expected])
        for indices in ([], [-1], [4]):
            with self.assertRaises(ValueError):
                read_ome_channels(self.path, indices)

    def test_mixed_dtypes_cannot_be_silently_promoted(self):
        a = np.zeros((64, 64), np.uint8)
        with self.assertRaises(ValueError):
            write_pyramidal_ome_tiff(self.path, [a, a.astype(np.uint16)], ["A", "B"], 0.5)
        self.assertFalse(self.path.exists())


class TestRegistrationSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dapi = make_synthetic_mif_phantom(hr_size=512, seed=77)[1][0]

    def test_known_shift_8_and_native_16bit(self):
        for a in (self.dapi, self.dapi.astype(np.uint16) * 160 + 500):
            moving = np.roll(a, 6, axis=1)
            before = moving.copy()
            planes, audit = reg.align_rounds([a], [moving], 0, 0, 0.5)
            json.dumps(audit, allow_nan=False)
            self.assertAlmostEqual(audit["rigid_matrix"][0][2], 6.0, delta=0.25)
            self.assertGreater(audit["cc"], 0.9)
            self.assertEqual(planes[0].dtype, a.dtype)
            np.testing.assert_array_equal(before, moving)
            crop = np.s_[16:-16, 16:-16]
            corr = np.corrcoef(planes[0][crop].ravel(), a[crop].ravel())[0, 1]
            self.assertGreater(corr, 0.99)

    def test_reject_blank_mismatch_or_ecc_failure(self):
        a = self.dapi
        for invalid in (np.zeros_like(a), np.full_like(a, 500, dtype=np.uint16),
                        a.astype(np.uint16), a[:, :-1]):
            with self.assertRaises(ValueError):
                reg.align_rounds([a], [invalid])
        with self.assertRaises(ValueError):
            reg.prepare_dapi_preview(np.full_like(a, 500, dtype=np.uint16))
        with patch.object(cv2, "findTransformECC", side_effect=cv2.error("synthetic failure")):
            with self.assertRaisesRegex(ValueError, "ECC"):
                reg.align_rounds([a], [a])

    def test_fractional_shift_clips_ringing_before_unsigned_conversion(self):
        for dtype in (np.uint8, np.uint16):
            a = self.dapi.astype(dtype)
            edge = np.zeros_like(a)
            edge[:, 128:] = np.iinfo(dtype).max
            warp = np.eye(2, 3, dtype=np.float32)
            warp[0, 2] = 0.5
            with patch.object(reg, "estimate_global_rigid_dapi", return_value=(warp, 0.99)):
                out, audit = reg.align_rounds([a], [a, edge])
            self.assertEqual(audit["status"], "RIGID_ONLY")
            self.assertEqual(out[1][80, 126], 0)
            self.assertEqual(out[1][80, 128], np.iinfo(dtype).max)

    def test_reject_coarse_and_dense_jacobian_outliers(self):
        a = self.dapi
        disp = np.zeros((4, 4, 2), np.float32)
        disp[:, :, 1] = np.arange(4) * 80.0
        for gate in (False, True):
            forced = (None, (disp, None), {"diffeomorphic_pass": gate})
            with patch.object(reg, "fit_dapi_smooth_tps_field", return_value=forced):
                planes, audit = reg.align_rounds([a], [a])
                self.assertFalse(audit["tps_applied"])
                self.assertEqual(audit["tps_status"],
                                 "REJECTED_DENSE_JACOBIAN" if gate else "REJECTED_JACOBIAN")
                self.assertEqual(planes[0].shape, a.shape)
                pc = reg.run_registration_positive_control(a, rot_deg=2, shift_xy=(10,-8), wave_amp=3)
                self.assertFalse(pc["tps_applied"])
                self.assertFalse(pc["pass"])

    def test_no_tre_windows_is_unavailable(self):
        a = self.dapi[:96, :96]
        with patch.object(reg, "estimate_global_rigid_dapi",
                          return_value=(np.eye(2, 3, dtype=np.float32), 1.0)):
            pc = reg.run_registration_positive_control(a, rot_deg=0, shift_xy=(0,0), wave_amp=0)
        self.assertFalse(pc["pass"])
        self.assertEqual(pc["n_tre_windows"], 0)
        self.assertIsNone(pc["residual_tre_median_px"])


if __name__ == "__main__":
    unittest.main()
