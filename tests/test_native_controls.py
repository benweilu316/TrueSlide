"""The native image must not fail a subpixel check against itself."""
import unittest
import cv2
import numpy as np
from trueslide.verify import verify_channel_restoration


class NativeControls(unittest.TestCase):
    def test_identical_native_texture(self):
        a=np.random.default_rng(824).integers(0,150,(96,104),dtype=np.uint16)
        m,maps=verify_channel_restoration(a,a.copy(),scale=1,device='cpu')
        self.assertEqual(m['verdict'],'PASS')
        self.assertEqual(m['nullspace_scan']['sampling_model'],'identity')
        self.assertEqual(m['incoherent_null_hf_ratio'],0.)
        np.testing.assert_array_equal(maps['range_violation_map_hr'],0.)
        b=a.copy()
        b[31:42,41:52]+=150
        m,_=verify_channel_restoration(a,b,scale=1,device='cpu')
        self.assertEqual(m['verdict'],'HALLUCINATION_FAIL')
        self.assertGreater(m['n_anomaly_blobs'],0)

    def test_control_cannot_suppress_an_independent_failure(self):
        a=np.random.default_rng(96).integers(15,180,(80,80),dtype=np.uint8)
        b=np.maximum(cv2.resize(a.astype(np.float32),None,fx=2,fy=2,interpolation=cv2.INTER_LANCZOS4),0)
        m,_=verify_channel_restoration(a,b,psf_sigma_lr=1.,device="cpu")
        self.assertIn('lanczos_control',m['nullspace_scan']['windows'][0])
        self.assertFalse(m['nullspace_scan']['failed_above_control']['hf'])
        self.assertTrue(any('interpolation' in r for r in m['warn_reasons']))
        b[55:80,45:70]+=150.
        m,_=verify_channel_restoration(a,b,psf_sigma_lr=1.,device="cpu")
        self.assertEqual(m['verdict'],'HALLUCINATION_FAIL')
        self.assertTrue(m['top_anomalies'])
