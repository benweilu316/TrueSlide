"""Disk-backed restoration tests, including non-square boundary tiles."""
import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from trueslide.rnd_restore import close_restoration_maps, restore_slide_rnd


class TestMappedOutputs(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.sentinel = self.root / "trueslide-000-original.raw"
        self.sentinel.write_bytes(b"unrelated")
        self.images = np.random.default_rng(482).integers(0, 4096, size=(2, 33, 29), dtype=np.uint16)
        self.options = dict(tile_core=16, n_outer=1, margin=5, device="cpu")

    def restore(self, **kwargs):
        return restore_slide_rnd(self.images, [0.75, 0.8], **self.options, **kwargs)

    def assert_only_sentinel(self):
        self.assertEqual(list(self.root.iterdir()), [self.sentinel])
        self.assertEqual(self.sentinel.read_bytes(), b"unrelated")

    def test_equivalence_including_one_pixel_last_row(self):
        grid = np.array([[0.67, 0.75], [0.82, 0.93]], dtype=np.float32)
        cases = [(2, "uint16"), (4, "float32"), (4, "uint8")]
        for scale, dtype in cases:
            with self.subTest(scale=scale, dtype=dtype):
                kwargs = dict(scale=scale, out_dtype=dtype, psf_sigma_grid=[grid, grid[::-1]])
                expected = self.restore(**kwargs)
                progress = []
                actual = self.restore(output_dir=self.root, **kwargs,
                                      progress_cb=lambda i,n,t: progress.append((i,n)))
                try:
                    self.assertEqual(progress, [(i, 6) for i in range(1, 7)])
                    for disk, ram in zip(actual, expected):
                        self.assertIs(type(ram), np.ndarray)
                        self.assertIsInstance(disk, np.memmap)
                        self.assertEqual(disk.dtype, np.dtype(dtype))
                        self.assertEqual(disk.shape, (33*scale, 29*scale))
                        self.assertEqual(Path(disk.filename).stat().st_size, ram.nbytes)
                        np.testing.assert_array_equal(disk, ram)
                        np.testing.assert_array_equal(np.fromfile(disk.filename, dtype=dtype), ram.ravel())
                finally:
                    close_restoration_maps(actual)
                    close_restoration_maps(actual)  # Idempotent for CLI cleanup paths.
                    close_restoration_maps(expected)
                self.assertTrue(all(p._mmap.closed for p in actual))
        self.assertEqual(len(list(self.root.iterdir())), 7)
        self.assertEqual(self.sentinel.read_bytes(), b"unrelated")

    def test_invalid_output_dtype_and_directory(self):
        with self.assertRaises(ValueError):
            self.restore(output_dir=self.root, out_dtype="uint32")
        with self.assertRaises(ValueError):
            self.restore(output_dir="")
        with self.assertRaises(OSError):
            self.restore(output_dir=self.sentinel)
        self.assert_only_sentinel()

    def test_no_space_detected_before_solver(self):
        required = self.images.size * 4 * 2
        with patch("trueslide.rnd_restore.shutil.disk_usage", return_value=SimpleNamespace(free=required - 1)), \
             patch("trueslide.rnd_restore.restore_tile_rnd") as solver:
            with self.assertRaises(OSError) as error:
                self.restore(output_dir=self.root)
            self.assertEqual(error.exception.errno, errno.ENOSPC)
            solver.assert_not_called()
        self.assert_only_sentinel()

    @unittest.skipUnless(hasattr(os, "posix_fallocate"), "POSIX file reservation only")
    def test_partial_allocation_is_removed_on_quota_error(self):
        with patch("trueslide.rnd_restore.os.posix_fallocate",
                   side_effect=[None, OSError(errno.ENOSPC, "simulated quota")]):
            with self.assertRaisesRegex(OSError, "simulated quota"):
                self.restore(output_dir=self.root)
        self.assert_only_sentinel()

    def test_close_all_handles_even_when_flush_fails(self):
        mapped = self.restore(output_dir=self.root)
        with patch.object(mapped[0], "flush", side_effect=OSError("simulated write failure")):
            with self.assertRaisesRegex(OSError, "simulated write failure"):
                close_restoration_maps(mapped)
        self.assertTrue(all(p._mmap.closed for p in mapped))

    def test_cancel_after_first_strip_keeps_other_files(self):
        def cancel(i, n, t):
            if i == 3:
                raise RuntimeError("cancel")
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            self.restore(output_dir=self.root, progress_cb=cancel)
        self.assert_only_sentinel()


if __name__ == "__main__":
    unittest.main()
