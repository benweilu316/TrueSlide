"""Marker-controlled segmentation in pixels for fields without physical calibration."""

import math

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed


def segment_nuclei_px(dapi: np.ndarray, diameter_px: float) -> np.ndarray:
    """Return int32 labels (0 for background) for a 2D, bright nuclear stain.

    Supply the approximate diameter of a typical nucleus on this image grid.
    Adjust it when the image is resampled. No pixel size or physical distance
    is inferred. Border labels may be partial nuclei. Tune and check against
    independent annotations before using counts for quantitative endpoints.
    """
    if (not isinstance(dapi, np.ndarray) or dapi.ndim != 2 or not dapi.size
            or dapi.dtype.kind not in "iuf"):
        raise ValueError("dapi must be a nonempty 2D numeric image")
    if (not math.isfinite(diameter_px) or diameter_px < 2
            or diameter_px > max(dapi.shape)):
        raise ValueError("diameter_px must be between 2 and the longest image dimension")
    low, high = float(dapi.min()), float(dapi.max())
    if not (math.isfinite(low) and math.isfinite(high)) or low < 0:
        raise ValueError("Nuclear intensities must be finite and nonnegative")

    markers = np.zeros(dapi.shape, dtype=np.int32)
    if high == low:
        return markers
    image = ((dapi.astype(np.float64) - low) / (high - low)).astype(np.float32)
    d = float(diameter_px)
    smooth = gaussian_filter(image, sigma=d / 8)
    # A local background floor suppresses bridges between bright crowded nuclei.
    local = gaussian_filter(smooth, sigma=d)
    mask = (smooth > threshold_otsu(smooth)) & (smooth > local)
    if not mask.any():
        return markers

    # Scale depth by nuclear radius and intensity by a robust bright reference.
    # The two terms favour both well-centred and locally bright seed points.
    depth = gaussian_filter(distance_transform_edt(mask), sigma=d / 8)
    ref = float(np.percentile(smooth, 99.5))
    if ref <= 0:
        ref = float(smooth.max())
    intensity = np.clip(gaussian_filter(image, sigma=d / 5) / ref, 0, 1)
    score = depth / (d / 2) + intensity
    score[~mask] = 0
    # Separate 3x3 local-max detection from Euclidean seed suppression.
    # A large square footprint can merge nuclei that touch diagonally.
    coords = peak_local_max(
        score, labels=mask, footprint=np.ones((3, 3), dtype=bool),
        min_distance=max(1, int(round(.6 * d))), p_norm=2, exclude_border=False,
    )
    if not len(coords):
        return markers
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1, dtype=np.int32)
    labels = watershed(-score, markers, mask=mask)
    sizes = np.bincount(labels.ravel())
    # Keep partial profiles at the field boundary with a relaxed area cutoff.
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    nominal_area = math.pi * (d / 2) ** 2
    minimum = np.full(len(sizes), nominal_area / 2)
    minimum[border] = nominal_area / 4
    keep = sizes >= minimum
    keep[0] = False
    mapping = np.zeros(len(sizes), dtype=np.int32)
    mapping[keep] = np.arange(1, keep.sum() + 1, dtype=np.int32)
    return mapping[labels]
