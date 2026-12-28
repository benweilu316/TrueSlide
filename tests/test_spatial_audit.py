"""Synthetic controls for marker calls, spatial distance and audit denominators."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from trueslide.audit import audit_channel_restoration, single_cell_fidelity_audit
from trueslide.downstream import analyze_tumor_immune_spatial


def nuclei():
    y, x = np.indices((192, 192))
    img = np.zeros(y.shape, np.uint8)
    for k, (cy, cx) in enumerate((i, j) for i in (32, 96, 160) for j in (32, 96, 160)):
        img[(y - cy)**2 + (x - cx)**2 <= 100] = 125 + k * 10
    return img


class TestSpatial(unittest.TestCase):
    def setUp(self):
        self.dapi = nuclei()
        self.blank = np.zeros_like(self.dapi)

    def run_case(self, tumor, immune, **kw):
        return analyze_tumor_immune_spatial(self.dapi, tumor, immune, phys_um_px=0.5, **kw)

    def test_blank_and_sparse_marker(self):
        s, arrays = self.run_case(self.blank, self.blank, out_csv_path="")
        self.assertEqual(s["total_cells_segmented"], 9)
        self.assertEqual(s["immune_pos_total"], 0)
        self.assertEqual(s["tumor_pos_total"], 0)
        self.assertFalse(s["tumor_compartment_detected"])
        self.assertIsNone(s["immune_in_stroma"])
        self.assertTrue(all(c["dist_to_tumor_um"] is None for c in arrays["cells"]))
        sparse = self.blank.copy()
        sparse[14:50, 14:50] = 200
        s, arrays = self.run_case(self.blank, sparse)
        self.assertEqual(s["immune_pos_total"], 1)
        self.assertIsNone(s["stromal_immune_median_dist_to_tumor_um"])
        self.assertEqual(s["stromal_immune_distance_status"], "no_tumor_mask")
        self.assertEqual([c["centroid_x_px"] for c in arrays["cells"] if c["immune_positive"]], [32])
        json.dumps([s, arrays["cells"]], allow_nan=False)

    def test_marker_independent_of_compartment(self):
        tumor = self.blank.copy()
        tumor[56:136, 56:136] = 200
        tumor[81:112, 81:112] = 0  # central marker-negative nucleus surrounded by tumor
        s, arrays = self.run_case(tumor, self.blank)
        central = next(c for c in arrays["cells"] if c["centroid_x_px"] == c["centroid_y_px"] == 96)
        self.assertTrue(central["in_tumor_compartment"])
        self.assertFalse(central["tumor_positive"])
        self.assertNotEqual(central["phenotype"], "Tumor+")
        self.assertEqual(central["dist_to_tumor_um"], 0)
        self.assertIsNone(s["stromal_immune_median_dist_to_tumor_um"])
        self.assertEqual(s["stromal_immune_distance_status"], "no_stromal_immune_cells")

    def test_nonempty_distance_and_dual_flags(self):
        tumor = self.blank.copy()
        tumor[:, 64:128] = 250
        immune = self.blank.copy()
        immune[15:50, 15:116] = 240
        s, arrays = self.run_case(tumor, immune)
        self.assertEqual(s["immune_pos_total"], 2)
        self.assertEqual(s["immune_infiltrating_tumor"], 1)
        self.assertEqual(s["stromal_immune_distance_n"], 1)
        self.assertTrue(any(c["tumor_positive"] and c["immune_positive"] for c in arrays["cells"]))
        self.assertGreater(s["stromal_immune_median_dist_to_tumor_um"], 0)

    def test_empty_csv_and_missing_fields(self):
        with TemporaryDirectory() as td:
            csv_path = Path(td, "cells.csv")
            self.run_case(self.blank, self.blank, out_csv_path=csv_path)
            with csv_path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 9)
            self.assertEqual(rows[0]["dist_to_tumor_um"], "")
            s, _ = analyze_tumor_immune_spatial(self.blank, self.blank, self.blank, out_csv_path=csv_path)
            self.assertEqual(s["total_cells_segmented"], 0)
            with csv_path.open() as f:
                rows = csv.DictReader(f)
                self.assertIn("immune_positive", rows.fieldnames)
                self.assertEqual(list(rows), [])

    def test_reject_bad_geometry(self):
        with self.assertRaises(ValueError):
            self.run_case(self.blank, self.blank[:-1])
        with self.assertRaises(ValueError):
            analyze_tumor_immune_spatial(self.dapi, self.blank, self.blank, phys_um_px=0)


class TestAudits(unittest.TestCase):
    def setUp(self):
        self.img = nuclei()
        self.blank = np.zeros_like(self.img)

    def audit(self, a, b):
        return single_cell_fidelity_audit([a], [b], ["DAPI"], scale=1)

    def test_empty_undefined_metrics(self):
        s = self.audit(self.blank, self.blank)
        for key in ("n_cells_evaluated", "n_centroid_matches", "n_center_rim_pairs"):
            self.assertEqual(s[key], 0)
        for key in ("orig_hollow_pct", "rest_hollow_pct", "median_centroid_shift_px", "orig_center_rim_median"):
            self.assertIsNone(s[key])
        self.assertIsNone(s["single_cell_marker_pearson_r"]["DAPI"])
        summary, _ = audit_channel_restoration(self.blank, self.blank, scale=1)
        self.assertIsNone(summary["flux_err_pct"])
        self.assertIsNone(summary["squirrel_rsp_mean"])
        self.assertIsNone(summary["sharpness_gain_vs_lanczos"])
        json.dumps([s, summary], allow_nan=False)

    def test_centroid_shift_and_unmatched(self):
        s = self.audit(self.img, np.roll(self.img, 2, axis=1))
        self.assertEqual(s["n_centroid_matches"], 9)
        self.assertEqual(s["median_centroid_shift_px"], 2)
        self.assertEqual(s["median_centroid_shift_um"], 1)
        s = self.audit(self.img, np.roll(self.img, 9, axis=1))
        self.assertEqual(s["n_centroid_matches"], 0)
        self.assertIsNone(s["median_centroid_shift_px"])

    def test_constant_candidate_does_not_correlate(self):
        s = self.audit(self.img, self.blank)
        self.assertEqual(s["n_cells_evaluated"], 9)
        self.assertIsNone(s["single_cell_marker_pearson_r"]["DAPI"])
        self.assertIsNone(s["rest_hollow_pct"])
        self.assertIsNone(s["median_centroid_shift_px"])
        json.dumps(s, allow_nan=False)

    def test_full_rectangle_and_explicit_crop(self):
        native = np.hstack([self.blank, self.img])
        restored = np.repeat(np.repeat(native, 2, axis=0), 2, axis=1)
        s = single_cell_fidelity_audit([native], [restored], ["DAPI"])
        self.assertEqual(s["n_cells_evaluated"], 9)
        self.assertEqual(s["n_center_rim_pairs"], 9)
        self.assertEqual(s["single_cell_marker_pearson_r"]["DAPI"], 1)
        s, errors = audit_channel_restoration(native, restored)
        self.assertEqual(errors.shape, (172, 364))
        self.assertEqual(s["squirrel_rsp_mean"], 1)
        for roi in [("right", 192, 0, 192), ("right", 192, 0, 192, 192)]:
            s, errors = audit_channel_restoration(native, restored, rois=[roi])
            self.assertEqual(errors.shape, (172, 172))
        with self.assertRaises(ValueError):
            audit_channel_restoration(native, restored, rois=[("bad", 300, 0, 192)])

    def test_small_cohort_unestimable(self):
        s = self.audit(self.img[:60, :60], self.img[:60, :60])
        self.assertEqual(s["n_cells_evaluated"], 1)
        self.assertIsNone(s["single_cell_marker_pearson_r"]["DAPI"])


if __name__ == "__main__":
    unittest.main()
