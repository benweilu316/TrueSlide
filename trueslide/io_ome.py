"""
QuPath & Indica Labs HALO Native Multi-Resolution Pyramidal OME-TIFF I/O
and Soft-Shoulder High-Dynamic-Range Composite Renderer.
"""

import hashlib
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import tifffile


DEFAULT_PALETTE = [
    (0.16, 0.44, 1.00),  # Royal Blue (DAPI)
    (1.00, 0.56, 0.06),  # Amber Orange
    (1.00, 0.16, 0.16),  # Crimson Red
    (0.12, 0.92, 0.30),  # Emerald Green
    (0.00, 0.88, 1.00),  # Cyan
    (0.95, 0.24, 0.95),  # Magenta
    (1.00, 0.92, 0.15),  # Gold Yellow
    (0.65, 0.98, 0.55),  # Mint Lime
]


def md5_file(path: str, chunk: int = 16 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def rgba_to_ome_int32(r: int, g: int, b: int, a: int = 255) -> int:
    """Convert RGBA (0-255) to signed 32-bit OME-XML Channel Color integer."""
    v = (int(r) << 24) | (int(g) << 16) | (int(b) << 8) | int(a)
    return v - (1 << 32) if v >= (1 << 31) else v


def read_ome_channels(path: str, ch_indices: Optional[Sequence[int]] = None) -> Tuple[List[np.ndarray], List[str]]:
    """Read fluorescence channels cleanly as contiguous native arrays from BigTIFF / OME-TIFF."""
    with tifffile.TiffFile(path) as tf:
        s0 = tf.series[0]
        arr = s0.asarray()
        if arr.ndim == 2:
            arr = arr[None, ...]
        C = arr.shape[0]
        indices = list(range(C)) if ch_indices is None else list(ch_indices)
        pages = [np.ascontiguousarray(arr[i]) for i in indices]
        names = [f"Channel_{i}" for i in indices]
        if tf.ome_metadata:
            import xml.etree.ElementTree as ET

            try:
                root = ET.fromstring(tf.ome_metadata)
                found = [el.attrib.get("Name", "") for el in root.iter() if el.tag.endswith("Channel")]
                if len(found) >= max(indices) + 1:
                    names = [found[i] or f"Channel_{i}" for i in indices]
            except Exception:
                pass
    return pages, names


def write_pyramidal_ome_tiff(
    out_path: str,
    channels: Sequence[np.ndarray],
    ch_names: Sequence[str],
    phys_um_px: float,
    ch_colors: Optional[Sequence[int]] = None,
    n_pyr_levels: int = 5,
    tile_size: int = 256,
) -> Dict:
    """
    Write lossless ZLIB-compressed, tiled, multi-resolution pyramidal OME-TIFF
    supporting both uint8 and uint16 HDR — natively compatible with QuPath, HALO,
    Fiji/Bio-Formats, and Napari.
    """
    C = len(channels)
    dtype = channels[0].dtype
    H, W = channels[0].shape
    max_levels = max(1, int(math.floor(math.log2(max(min(H, W) / 64.0, 1.0)))) + 1)
    n_levels = max(1, min(n_pyr_levels, max_levels))
    subifds = max(0, n_levels - 1)

    if ch_colors is None:
        ch_colors = [
            rgba_to_ome_int32(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
            for c in [DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)] for i in range(C)]
        ]

    metadata = {
        "axes": "CYX",
        "PhysicalSizeX": float(phys_um_px),
        "PhysicalSizeXUnit": "µm",
        "PhysicalSizeY": float(phys_um_px),
        "PhysicalSizeYUnit": "µm",
        "Channel": {"Name": list(ch_names), "Color": [int(c) for c in ch_colors]},
        "Creator": "TrueSlide v2.1 (RND-PhyRestore, Zero-Hallucination Physical Restoration)",
    }

    stack_l0 = np.stack(channels, axis=0)
    with tifffile.TiffWriter(out_path, bigtiff=True, ome=True) as tw:
        opts = dict(
            photometric="minisblack",
            tile=(tile_size, tile_size) if min(H, W) >= tile_size else None,
            compression="zlib",
            compressionargs={"level": 6},
        )
        tw.write(stack_l0, subifds=subifds, metadata=metadata, **opts)
        prev = stack_l0
        for _ in range(1, n_levels):
            nh, nw = max(1, prev.shape[1] // 2), max(1, prev.shape[2] // 2)
            curr = np.empty((C, nh, nw), dtype=dtype)
            for ci in range(C):
                curr[ci] = cv2.resize(prev[ci], (nw, nh), interpolation=cv2.INTER_AREA)
            tw.write(curr, subfiletype=1, **opts)
            prev = curr

    with tifffile.TiffFile(out_path) as tf:
        s0 = tf.series[0]
        assert tf.is_ome, "OME-XML header missing after write"
        assert len(s0.levels) == n_levels, f"Expected {n_levels} pyramid levels, got {len(s0.levels)}"
        return {
            "path": out_path,
            "size_bytes": os.path.getsize(out_path),
            "size_mb": round(os.path.getsize(out_path) / 1048576.0, 2),
            "shape_cyx": list(s0.shape),
            "dtype": str(s0.dtype),
            "n_pyramid_levels": len(s0.levels),
            "physical_um_px": round(float(phys_um_px), 6),
            "md5": md5_file(out_path),
        }


def render_soft_composite(
    channels: Sequence[np.ndarray],
    ref_channels: Optional[Sequence[np.ndarray]] = None,
    palette: Optional[Sequence[Tuple[float, float, float]]] = None,
    p_lo: float = 44.0,
    p_hi: float = 99.8,
) -> np.ndarray:
    """Render soft-shoulder asinh RGB composite without highlight blowout."""
    C = len(channels)
    H, W = channels[0].shape
    refs = channels if ref_channels is None else ref_channels
    cols = [DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)] for i in range(C)] if palette is None else list(palette)
    rgb = np.zeros((H, W, 3), dtype=np.float32)

    for ci in range(C):
        ref_arr = refs[ci].astype(np.float32)
        lo = float(np.percentile(ref_arr, p_lo))
        hi = max(float(np.percentile(ref_arr, p_hi)), lo + 4.0)
        x = np.clip((channels[ci].astype(np.float32) - lo) / (hi - lo), 0.0, 2.5)
        nm = np.clip(np.arcsinh(x * 1.8) / math.asinh(1.8), 0.0, 1.0)
        for cc in range(3):
            rgb[..., cc] += nm * cols[ci][cc]

    mx_c = np.max(rgb, axis=-1, keepdims=True)
    sc = np.where(mx_c > 0.85, (0.85 + 0.15 * np.tanh((mx_c - 0.85) / 0.35)) / np.maximum(mx_c, 1e-6), 1.0)
    return np.rint(np.clip(rgb * sc, 0.0, 1.0) * 255.0).astype(np.uint8)
