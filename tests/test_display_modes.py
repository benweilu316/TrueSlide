import csv
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import tifffile
import trueslide
from trueslide.cli import main


class TestExtraModes(unittest.TestCase):
    def test_4x_regularization_and_negative_controls(self):
        y,x=np.indices((64,80))
        ref=(60+30*np.sin(x/4.)+20*np.cos(y/5.)).astype(np.uint8)
        cand=trueslide.photometric_resize(ref,4,"float32")
        m,_=trueslide.verify_channel_restoration(ref,cand,psf_sigma_lr=.76,device="cpu")
        self.assertAlmostEqual(m["nullspace_scan"]["regularization"],.00625)
        self.assertNotEqual(m["verdict"],"HALLUCINATION_FAIL")
        false=cand+np.tile([[18.,-18.],[-18.,18.]],(128,160))
        np.maximum(false,0,out=false)
        m,_=trueslide.verify_channel_restoration(ref,false,psf_sigma_lr=.76,device="cpu")
        self.assertEqual(m["verdict"],"HALLUCINATION_FAIL")

    def test_pixel_labels_without_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)
            y,x=np.indices((64,80))
            im=(((y-32)**2+(x-40)**2<=6**2)*200).astype(np.uint8)
            tifffile.imwrite(d/'v.tif',im)
            args=["segment","-i",str(d/'v.tif'),"-o",str(d/'ids.tif'),"--diameter-px","12",
                  "--out-csv",str(d/'nuclei.csv')]
            with redirect_stdout(io.StringIO()) as stream:
                main(args)
            self.assertEqual(json.loads(stream.getvalue())['nuclei'],1)
            mask=tifffile.imread(d/'ids.tif')
            self.assertEqual(mask[32,40],1)
            with (d/'nuclei.csv').open() as stream:
                row=next(csv.DictReader(stream))
            self.assertEqual(int(row['area_px']),int((mask==1).sum()))
            self.assertEqual(float(row['centroid_x_px']),40.)
            self.assertEqual(row['touches_border'],'False')

    def test_display_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)
            im=np.random.default_rng(86).integers(0,65536,(88,67),dtype=np.uint16)
            trueslide.write_pyramidal_ome_tiff(d/'input.ome.tif',[im],["DAPI"],.38)
            with redirect_stdout(io.StringIO()) as stream:
                main(["resize","-i",str(d/'input.ome.tif'),"-o",str(d/'out.ome.tif'),"--scale","4"])
            self.assertEqual(json.loads(stream.getvalue())["physical_um_px"],.095)
            out=tifffile.imread(d/'out.ome.tif')
            np.testing.assert_array_equal(out.reshape(88,4,67,4).mean(axis=(1,3)),im)
