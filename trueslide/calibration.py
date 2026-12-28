"""Read the spatial sampling of a single OME image in micrometres."""
import os
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import tifffile


def _ome_size(path):
    if os.path.splitext(path)[-1].lower() not in (".tif", ".tiff"):
        return None
    with tifffile.TiffFile(path) as tif:
        metadata = tif.ome_metadata
    if not metadata:
        return None
    p = ET.fromstring(metadata).find("./{*}Image/{*}Pixels")
    if p is None or any(f"PhysicalSize{k}" not in p.attrib for k in "XY"):
        return None
    values = []
    for axis in "XY":
        key = "PhysicalSize" + axis
        unit = p.get(key+"Unit","µm")
        factor = {"µm":1., "μm":1., "um":1., "nm":1e-3, "mm":1e3, "m":1e6}.get(unit)
        if factor is None:
            raise ValueError(f"Unsupported OME pixel-size unit {unit}. Supply --pixel-size in µm.")
        value = float(p.get(key))*factor
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Invalid OME pixel size")
        values.append(value)
    if not np.isclose(*values, rtol=1e-5, atol=0.):
        raise ValueError("Anisotropic pixels require resampling before TrueSlide processing")
    return values[0]


def pixel_size(args):
    """Explicit values override OME. Keep legacy defaults visible for uncalibrated input."""
    if args.pixel_size is not None:
        return args.pixel_size, "explicit"
    path = getattr(args,"raw",None) or getattr(args,"input",None) or args.ref
    size = _ome_size(path)
    if args.command == "merge":
        other = _ome_size(args.mov)
        if (size is None) != (other is None) or (
                size is not None and not np.isclose(size,other,rtol=1e-5,atol=0.)):
            raise ValueError("Inconsistent OME sampling between rounds. Verify or resample before merge.")
    if size is not None:
        return size, "ome"
    default = .25 if args.command == "analyze" else .5
    warnings.warn(f"No OME calibration. Assuming {default} µm/px. Supply --pixel-size to calibrate.",
                  RuntimeWarning)
    return default, "assumed"
