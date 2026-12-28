import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import tifffile

from trueslide.calibration import pixel_size
from trueslide import write_pyramidal_ome_tiff


class TestSampling(unittest.TestCase):
    def test_read_and_override(self):
        with tempfile.TemporaryDirectory() as td:
            name = str(Path(td)/'x.ome.tif')
            write_pyramidal_ome_tiff(name,[np.zeros((64,64),np.uint16)],['DAPI'],.3125)
            args = SimpleNamespace(input=name,command='analyze',pixel_size=None)
            self.assertEqual(pixel_size(args),(.3125,'ome'))
            args.pixel_size=.4
            self.assertEqual(pixel_size(args),(.4,'explicit'))

    def test_convert_units_and_reject_mixed_spacing(self):
        with tempfile.TemporaryDirectory() as td:
            paths=[]
            for x,y in [(300,300),(450,450),(300,400)]:
                path = str(Path(td)/f'{x}_{y}.ome.tif')
                tifffile.imwrite(path,np.zeros((36,36),np.uint8),ome=True,
                                 metadata={'PhysicalSizeX':x,'PhysicalSizeY':y,
                                           'PhysicalSizeXUnit':'nm','PhysicalSizeYUnit':'nm'})
                paths.append(path)
            args=SimpleNamespace(input=paths[0],command='restore',pixel_size=None)
            self.assertEqual(pixel_size(args),(.3,'ome'))
            args.input=paths[2]
            with self.assertRaises(ValueError):
                pixel_size(args)
            with self.assertRaises(ValueError):
                pixel_size(SimpleNamespace(ref=paths[0],mov=paths[1],command='merge',pixel_size=None))
