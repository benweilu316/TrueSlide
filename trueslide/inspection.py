"""TIFF preflight. None of these estimates include working buffers or compression."""
import numpy as np
import tifffile
from .io_ome import _describe
from .calibration import _ome_size


def inspect_slide(path, scale=2, out_dtype="uint16", ch_indices=None):
    """Inspect the first scene, returning JSON-compatible metadata without pixel decoding."""
    if scale not in (2,4) or out_dtype not in ("uint8","uint16"):
        raise ValueError("Choose scale 2 or 4 and uint8 or uint16")
    with tifffile.TiffFile(path) as tf:
        scene = tf.series[0]
        axes,shape,_,count,indices,labels = _describe(tf,ch_indices)
        h, w = int(shape[axes.index("Y")]), int(shape[axes.index("X")])
        selected = [int(i) for i in indices]
        names = [labels[i] for i in selected]
        samples = h*w*len(selected)
        info = dict(axes=scene.axes,shape=list(map(int,scene.shape)),dtype=str(scene.dtype),
                    is_ome=bool(tf.is_ome),scenes=len(tf.series),levels=len(scene.levels),
                    channels=[{"index":i,"name":s} for i,s in enumerate(labels)],
                    selected_indices=selected,selected_input_bytes=samples*scene.dtype.itemsize,
                    output_shape_cyx=[len(names),int(h*scale),int(w*scale)],
                    output_dtype=out_dtype,output_bytes=int(samples*scale**2*np.dtype(out_dtype).itemsize))
    notes = []
    if len(set(names)) != len(names):
        notes.append("Repeated channel names: use distinct names for restoration and verification.")
    if info["scenes"] > 1:
        notes.append("Only the first image series will be used.")
    try:
        size = _ome_size(path)
    except ValueError as exc:
        notes.append(str(exc))
        size = None
    if size is None:
        notes.append("Missing or unsuitable physical sampling. Check the source metadata.")
    info.update(pixel_size_um=size,output_pixel_size_um=size/scale if size else None,
                warnings=notes,estimate_scope="Selected arrays only, excluding pyramid, buffers and compression.")
    return info
