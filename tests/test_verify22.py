"""Negative controls and boundary cases for the public verification path."""
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np
from trueslide import verify_channel_restoration, verify_slide_restoration
from trueslide.cli import main
from trueslide.verify import _infer_intensity_scale, _tile_starts
from trueslide.figures import diagnostic_panels


class TestVerification22(unittest.TestCase):
    def test_intensity_uses_encoding_not_extrema(self):
        b = np.zeros((32,32),np.uint8)
        d = b.astype(np.uint16)
        self.assertEqual(_infer_intensity_scale(b,d),256.)
        self.assertEqual(_infer_intensity_scale(d,b),1/256.)
        self.assertEqual(_infer_intensity_scale(d,d),1.)
        for bad in (0,-1,float('nan')):
            with self.assertRaises(ValueError):
                _infer_intensity_scale(b,d,bad)

    def test_no_fake_fidelity(self):
        empty = np.zeros((64,96),np.uint8)
        r,_ = verify_slide_restoration([empty],[empty],device="cpu")
        self.assertEqual(r["overall_verdict"],"WARN")
        self.assertTrue(r["single_cell_audit"]["skipped"])
        self.assertIsNone(r["single_cell_audit"]["single_cell_marker_pearson_r"]["Channel_0"])
        json.dumps(r,allow_nan=False)

    def test_ranges(self):
        for n in [512,513,1025,2048,2501]:
            starts = _tile_starts(n,512)
            self.assertEqual(starts[0],0)
            self.assertEqual(starts[-1],n-512)
            self.assertTrue(all(0 < b-a <= 384 for a,b in zip(starts,starts[1:])))

    def test_wide_image_and_remote_texture(self):
        # The left and right halves have identical structures.
        y,x = np.indices((96,1152))
        raw=(100+45*np.sin(x/6.)+22*np.sin(y/5.)).astype(np.uint8)
        candidate = cv2.resize(raw.astype(np.float32),None,fx=2,fy=2,interpolation=cv2.INTER_LANCZOS4)
        candidate[:,1540:2052] += np.tile([[30.,-30.],[-30.,30.]],(96,256))
        m,mp = verify_channel_restoration(raw,candidate,psf_sigma_lr=.76,device="cpu")
        self.assertEqual(m['verdict'],'HALLUCINATION_FAIL')
        self.assertEqual(m['nullspace_scan']['grid_yx'],[1,3])
        self.assertGreaterEqual(m['nullspace_scan']['max_hf_roi'][0],320)
        panels = diagnostic_panels(raw,candidate,m,mp)
        self.assertEqual([p['rgb'].shape[:2] for p in panels],
                         [(192,1024),(96,512),(192,1024),(192,1024)])
        self.assertTrue(np.all(panels[1]["rgb"][0]==225))

    def test_reject_invalid_inputs(self):
        im=np.zeros((64,64),np.uint8)
        for opts in [dict(ch_names=["A","A"]),dict(psf_sigmas=[.7]),dict(dapi_idx=2),
                     dict(scale=3),dict(intensity_scale=float('nan'))]:
            with self.assertRaises(ValueError):
                verify_slide_restoration([im,im],[im,im],**opts)

    def test_raw_preview_without_r(self):
        im = np.arange(4096,dtype=np.uint8).reshape(64,64)
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ,TRUESLIDE_PLOT_BACKEND="raster"):
            p = Path(td)/"preview.png"
            with self.assertWarns(RuntimeWarning):
                verify_slide_restoration([im],[im],psf_sigmas=[.76],dapi_idx=None,
                                         device="cpu",out_heatmap_path=str(p))
            self.assertEqual(cv2.imread(str(p)).shape,(64,256,3))

    def test_same_path_cannot_destroy_input(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"input.tif"
            p.write_bytes(b"sentinel")
            with self.assertRaises(SystemExit):
                main(["restore","-i",str(p),"-o",str(p),"--pixel-size","0.5"])
            self.assertEqual(p.read_bytes(),b"sentinel")
