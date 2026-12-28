"""Command-level checks using real TIFFs without external images."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import tifffile

from trueslide import inspect_slide, read_ome_channels, write_pyramidal_ome_tiff
from trueslide.cli import main
from trueslide.downstream import analyze_tumor_immune_spatial


class TestWorkflows(unittest.TestCase):
    def setUp(self):
        self.dir = TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.name = lambda file: str(Path(self.dir.name) / file)
        self.raw = self.name("d.ome.tif")
        y,x=np.indices((64,80))
        self.dapi=(((y-32)**2+(x-40)**2<12**2)*220).astype(np.uint8)
        self.tumor=np.zeros_like(self.dapi)
        self.imm=(((y-32)**2+(x-40)**2<20**2)*120).astype(np.uint8)
        write_pyramidal_ome_tiff(self.raw,[self.dapi,self.tumor,self.imm],["DAPI","T","I"],.32)

    def run_cli(self,*args):
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            main(list(args))
        return stream.getvalue()

    def test_inspect_is_metadata_only(self):
        with patch.object(tifffile.TiffPage,"asarray",side_effect=AssertionError("decoded")):
            r=json.loads(self.run_cli("inspect","-i",self.raw,"--channels","2,0","--scale","4"))
        self.assertEqual(r["selected_indices"],[2,0])
        self.assertEqual(r["output_bytes"],2*64*80*16*2)
        self.assertEqual(r["output_shape_cyx"],[2,256,320])
        self.assertEqual(r["output_pixel_size_um"],.08)
        self.assertEqual(r["channels"][1],{"index":1,"name":"T"})
        with self.assertRaises(ValueError):
            inspect_slide(self.raw,ch_indices=[5])

    def test_untagged(self):
        p=self.name("raw.tif")
        tifffile.imwrite(p,self.dapi)
        r=inspect_slide(p)
        self.assertIsNone(r["pixel_size_um"])
        self.assertTrue(r["warnings"])

    def test_restore_scratch_and_calibration_policy(self):
        audits=[]
        dirs=Path(self.dir.name)
        for scratch in (False,True):
            args=["--scratch-dir",self.dir.name] if scratch else []
            a=self.name(str(scratch)+".json")
            self.run_cli("restore","-i",self.raw,"-o",self.name(str(scratch)+".ome.tif"),
                         "--audit-json",a,"--auto-psf","--psf-fallback",".83",
                         "--psf-policy","strict","--margin","10","--outer-iters","1","--device","cpu",*args)
            audits.append(json.loads(Path(a).read_text()))
        self.assertFalse(list(dirs.glob("trueslide-*")))
        self.assertEqual(audits[1]["output_storage"],"disk")
        self.assertEqual(audits[0]["psf_sigmas"][1],.83)
        self.assertEqual(audits[0]["single_cell_audit"],audits[1]["single_cell_audit"])
        for a,b in zip(*[read_ome_channels(self.name(str(x)+".ome.tif"))[0] for x in (True,False)]):
            np.testing.assert_array_equal(a,b)

    def test_failure_removes_only_own_temp(self):
        sentinel=Path(self.name("keep"))
        sentinel.write_bytes(b"keep")
        with patch("trueslide.cli.write_pyramidal_ome_tiff",side_effect=OSError("test")):
            with self.assertRaises(OSError):
                self.run_cli("restore","-i",self.raw,"-o",self.name("o.ome.tif"),
                             "--margin","10","--outer-iters","1","--device","cpu","--scratch-dir",self.dir.name)
        self.assertFalse(list(Path(self.dir.name).glob("trueslide-*")))
        self.assertEqual(sentinel.read_bytes(),b"keep")

    def test_distinct_markers_absolute_units(self):
        args=["analyze","-i",self.raw,"--tumor-idx","1","--immune-idx","2"]
        for cutoff,n in ((120,1),(121,0)):
            j=self.name("summary.json")
            x=json.loads(self.run_cli(*args,"--immune-threshold",str(cutoff),"--out-json",j))
            self.assertEqual(x,json.loads(Path(j).read_text()))
            self.assertEqual(x["immune_pos_total"],n)
            self.assertEqual(x["immune_threshold_source"],"absolute")
            self.assertEqual(x["channels"]["immune"],"I")
        with self.assertRaises(ValueError):
            self.run_cli(*args,"--immune-idx","1")
        with self.assertRaises(ValueError):
            analyze_tumor_immune_spatial(self.dapi,self.tumor,self.imm,immune_threshold=np.nan)

    def test_tumor_cutoff_does_not_redefine_compartment(self):
        low,a=analyze_tumor_immune_spatial(self.dapi,self.imm,self.tumor,tumor_threshold=50)
        high,b=analyze_tumor_immune_spatial(self.dapi,self.imm,self.tumor,tumor_threshold=150)
        self.assertEqual((low["tumor_pos_total"],high["tumor_pos_total"]),(1,0))
        np.testing.assert_array_equal(a["tumor_mask"],b["tumor_mask"])
