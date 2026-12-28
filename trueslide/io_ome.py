"""
QuPath & Indica Labs HALO Native Multi-Resolution Pyramidal OME-TIFF I/O
and Soft-Shoulder High-Dynamic-Range Composite Renderer.
"""

import hashlib
import math
import os
import xml.etree.ElementTree as ET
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


def _describe(tf, ch_indices=None):
    series = tf.series[0]
    dims = [(key, n) for key, n in zip(series.axes, series.shape) if n != 1 or key in "YX"]
    axes = "".join(key for key, _ in dims)
    if axes not in ("YX", "CYX", "YXC", "YXS", "SYX"):
        raise ValueError(f"Unsupported TIFF axes {series.axes!r} with shape {series.shape}. "
                         "Select one Z/T plane and label channels as CYX before reading.")
    shape = tuple(n for _, n in dims)
    channel_axis = next((i for i, key in enumerate(axes) if key in "CS"), None)
    count = shape[channel_axis] if channel_axis is not None else 1
    indices = list(range(count)) if ch_indices is None else list(ch_indices)
    if not indices or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= count for i in indices):
        raise ValueError(f"Select nonnegative TIFF channel indices below {count}, got {indices!r}")
    labels = [f"Channel_{i}" for i in range(count)]
    if count in (3, 4) and series.pages[0].photometric == tifffile.PHOTOMETRIC.RGB:
        labels = ["Red", "Green", "Blue", "Alpha"][:count]
    if tf.ome_metadata:
        # Do not assign names from subsequent scenes, or apply a single RGB
        # image name to just the red component.
        root = ET.fromstring(tf.ome_metadata)
        nodes = root.findall("./{*}Image/{*}Pixels")
        names = nodes[0].findall("./{*}Channel") if nodes else []
        if len(names) == count:
            labels = [node.get("Name") or labels[i] for i, node in enumerate(names)]
    return axes, shape, channel_axis, count, indices, labels


def read_ome_channels(path: str, ch_indices: Optional[Sequence[int]] = None) -> Tuple[List[np.ndarray], List[str]]:
    """Return level-zero YX planes from the first series, in the requested order.

    Read RGB samples in TIFF order (R, G, B), never one channel per row.
    A Z/T stack or unlabeled pages require explicit conversion to CYX first.
    """
    with tifffile.TiffFile(path) as tf:
        series = tf.series[0]
        axes, shape, channel_axis, count, indices, labels = _describe(tf, ch_indices)
        # CYX fluorescence stacks commonly contain one compressed page per channel.
        # Fetch requested pages only, including for pyramids (never the SubIFDs).
        if axes == "CYX" and len(series.pages) == count and all(
            series.pages[i] is not None and series.pages[i].shape == shape[1:] for i in indices
        ):
            pages = [np.ascontiguousarray(series.pages[i].asarray()) for i in indices]
        else:
            data = series.asarray().reshape(shape)
            cyx = data[None] if channel_axis is None else np.moveaxis(data, channel_axis, 0)
            pages = [np.ascontiguousarray(cyx[i]) for i in indices]

        return pages, [labels[i] for i in indices]


def _iter_planes(channels, level):
    """Resize one channel at a time, preserving the recursive area filter."""
    for img in channels:
        for _ in range(level):
            h, w = img.shape
            img = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        yield img


def _iter_tiles(planes, tile_size):
    # tifffile automatically zero-pads partial border tiles.
    for plane in planes:
        h, w = plane.shape
        for y in range(0, h, tile_size):
            for x in range(0, w, tile_size):
                yield plane[y:y+tile_size, x:x+tile_size]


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
    if C == 0 or len(ch_names) != C or (ch_colors is not None and len(ch_colors) != C):
        raise ValueError("Provide matching channels, names and optional colors")
    if not math.isfinite(phys_um_px) or phys_um_px <= 0:
        raise ValueError("Physical pixel size must be finite and positive")
    if tile_size <= 0 or tile_size % 16:
        raise ValueError("TIFF tile size must be a positive multiple of 16")
    if channels[0].ndim != 2 or not channels[0].size:
        raise ValueError("Each channel must be a nonempty YX plane")
    dtype = channels[0].dtype
    H, W = channels[0].shape
    if dtype not in (np.uint8, np.uint16) or any(
        p.shape != (H, W) or p.dtype != dtype for p in channels
    ):
        raise ValueError("OME channels must share a shape and one uint8 or uint16 dtype")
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
        "Creator": "TrueSlide v2.3",
    }

    # Write tiles/planes as iterators instead of duplicating the entire C*H*W stack.
    with tifffile.TiffWriter(out_path, bigtiff=True, ome=True) as tw:
        for level in range(n_levels):
            h, w = H >> level, W >> level
            planes = _iter_planes(channels, level)
            tiled = min(h, w) >= tile_size
            tw.write(
                _iter_tiles(planes, tile_size) if tiled else planes,
                shape=(C, h, w), dtype=dtype, photometric="minisblack",
                tile=(tile_size, tile_size) if tiled else None,
                compression="zlib", compressionargs={"level": 6},
                subifds=subifds if level == 0 else None,
                subfiletype=1 if level else None,
                metadata=metadata if level == 0 else None,
            )

    with tifffile.TiffFile(out_path) as tf:
        s0 = tf.series[0]
        if not tf.is_ome or len(s0.levels) != n_levels:
            raise OSError(f"Expected OME metadata and {n_levels} pyramid levels, got {len(s0.levels)}")
        if s0.dtype != dtype or not (s0.shape == (C, H, W) or (C == 1 and s0.shape == (H, W))):
            raise OSError(f"Unexpected level-zero shape/dtype {s0.shape} / {s0.dtype}")
        return {
            "path": os.fspath(out_path),
            "size_bytes": os.path.getsize(out_path),
            "size_mb": round(os.path.getsize(out_path) / 1048576.0, 2),
            "shape_cyx": [C, H, W],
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
