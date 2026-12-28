"""Conservative display interpolation. No deconvolution or sharpening is performed."""

import numpy as np


def _expand_axis(values, scale, integer):
    """Subdivide the last axis with symmetric offsets and a minmod slope."""
    # Set the slope to zero at both image edges and at local extrema.
    slope = np.zeros_like(values)
    left = values[..., 1:-1] - values[..., :-2]
    right = values[..., 2:] - values[..., 1:-1]
    slope[..., 1:-1] = np.where(
        np.signbit(left) == np.signbit(right),
        np.copysign(np.minimum(np.abs(left), np.abs(right)), left),
        0.0,
    )
    expanded = np.empty(values.shape[:-1] + (values.shape[-1] * scale,), dtype=values.dtype)
    for k in range(scale // 2):
        delta = slope * ((scale - 1 - 2 * k) / (2 * scale))
        if integer:
            # Round each displacement once, not the two endpoints independently.
            np.rint(delta, out=delta)
        expanded[..., k::scale] = values - delta
        expanded[..., scale - 1 - k::scale] = values + delta
    return expanded


def photometric_resize(image: np.ndarray, scale: int = 2, out_dtype: str = "uint16") -> np.ndarray:
    """Subdivide nonnegative 2D samples for display, preserving each source pixel's mean.

    The separable, piecewise linear reconstruction limits slopes on X and then Y.
    It does not sharpen, deblur, or increase optical resolution. Pixel area falls
    by scale**2, so compare block means or area-weighted sums, not raw sums.

    Native uint16 stays in native units. uint8 -> uint16 uses exactly x256.
    uint16 -> uint8 first divides by 256 and rounds to nearest even, saturating
    at 255. Float inputs stay in raw units. Integer outputs conserve the
    *quantized* center (float inputs round to nearest even); out-of-range float
    inputs require an explicit conversion or float32 output. float32 output
    preserves means to floating-point precision and never changes units.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2 or not image.size:
        raise ValueError("image must be a nonempty 2D channel")
    if image.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        raise ValueError("Expected uint8, uint16, float32 or float64 input")
    if not isinstance(scale, (int, np.integer)) or scale not in (2, 4):
        raise ValueError("scale must be 2 or 4")
    scale = int(scale)
    if out_dtype not in ("uint8", "uint16", "float32"):
        raise ValueError("out_dtype must be uint8, uint16 or float32")
    dtype = np.dtype(out_dtype)
    integer = dtype.kind == "u"
    if image.dtype.kind == "f":
        low, high = float(image.min()), float(image.max())
        ceiling = np.iinfo(dtype).max if integer else np.finfo(dtype).max
        if not np.isfinite(low) or not np.isfinite(high) or low < 0 or high > ceiling:
            raise ValueError("Float input must be finite, nonnegative and within the output range")

    h, w = image.shape
    result = np.empty((h * scale, w * scale), dtype=dtype)
    # Use adjoining rows from the original image at strip boundaries.
    step = max(1, min(256, 1_048_576 // (scale * scale * w)))
    for start in range(0, h, step):
        stop = min(h, start + step)
        first = max(0, start - 1)
        values = image[first:min(stop + 1, h)].astype(np.float64)
        if image.dtype == np.uint8 and dtype == np.uint16:
            values *= 256
        elif image.dtype == np.uint16 and dtype == np.uint8:
            values = np.minimum(np.rint(values / 256), 255)
        elif image.dtype.kind == "f" and integer:
            np.rint(values, out=values)
        rows = _expand_axis(values, scale, integer)
        band = _expand_axis(rows.T, scale, integer).T
        result[start*scale:stop*scale] = band[(start-first)*scale:(stop-first)*scale]
    return result
