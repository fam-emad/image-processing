"""Histogram processing (all counting and mapping written from scratch).

RGB handling (`mode` argument, default "luminance"):
  "luminance": the grey level Y (BT.601) is processed and each pixel's R, G, B are multiplied by
               Y_new / Y_old (pixels with Y = 0 become grey Y_new). Hue is kept approximately and
               no colour cast appears; very bright colours may clip slightly.
  "channels" : R, G and B are processed independently (can change colours).
Grayscale images ignore `mode`.
"""
import numpy as np

from .point_operations import to_grayscale
from .utils import check_number, to_uint8, validate_image

MODES = ("luminance", "channels")


def _count_levels(plane):
    """Count how many pixels have each grey level 0..255 (plain counting loop)."""
    counts = [0] * 256
    for value in plane.ravel().tolist():
        counts[value] += 1
    return np.array(counts, dtype=np.int64)


def compute_histogram(image):
    """Histogram data for plotting.

    Returns a dict:
        {"bins": array 0..255,
         "channels": {"gray": counts}                              for (H, W) images
                     {"red": ..., "green": ..., "blue": ...,
                      "luminance": counts of the grayscale version} for RGB images}
    Every `counts` is an int64 array of length 256 whose sum is H*W.
    """
    validate_image(image)
    bins = np.arange(256)
    if image.ndim == 2:
        return {"bins": bins, "channels": {"gray": _count_levels(image)}}
    return {"bins": bins, "channels": {
        "red": _count_levels(image[..., 0]),
        "green": _count_levels(image[..., 1]),
        "blue": _count_levels(image[..., 2]),
        "luminance": _count_levels(to_grayscale(image)),
    }}


def _check_mode(mode):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def _apply_lut_luminance(image, lut):
    """Apply a 256-entry lookup table to the grey level and re-colour (see module docstring)."""
    gray = to_grayscale(image)
    new_gray = lut[gray]
    ratio = np.divide(new_gray.astype(np.float64), gray.astype(np.float64),
                      out=np.zeros(gray.shape), where=gray > 0)
    out = image.astype(np.float64) * ratio[..., None]
    black = gray == 0
    out[black] = new_gray[black][:, None]
    return to_uint8(out)


def _apply_lut(image, lut, mode):
    if image.ndim == 2:
        return lut[image]
    if mode == "luminance":
        return _apply_lut_luminance(image, lut)
    return np.stack([lut[image[..., c]] for c in range(3)], axis=-1)


def _equalization_lut(counts):
    """s_k = round( (cdf(k) - cdf_min) / (N - cdf_min) * 255 )."""
    cdf = np.cumsum(counts)
    total = cdf[-1]
    cdf_min = cdf[counts > 0][0]
    if total == cdf_min:                       # constant image: nothing to equalise
        return np.arange(256, dtype=np.uint8)
    return to_uint8((cdf - cdf_min) / float(total - cdf_min) * 255.0)


def equalize_histogram(image, mode="luminance"):
    """Histogram equalization with the cumulative distribution function as the mapping."""
    validate_image(image)
    _check_mode(mode)
    if image.ndim == 2:
        return _equalization_lut(_count_levels(image))[image]
    if mode == "luminance":
        lut = _equalization_lut(_count_levels(to_grayscale(image)))
        return _apply_lut_luminance(image, lut)
    return np.stack([_equalization_lut(_count_levels(image[..., c]))[image[..., c]]
                     for c in range(3)], axis=-1)


def _stretch_lut(counts, low_percent, high_percent):
    """Linear map sending level `lo` -> 0 and `hi` -> 255, where lo/hi are the intensity range
    (min/max when the percents are 0/100, otherwise the percentile levels)."""
    cdf = np.cumsum(counts) * 100.0 / counts.sum()
    lo = int(np.argmax(cdf > low_percent))                     # first level with cdf > low%
    hi = int(np.argmax(cdf >= high_percent - 1e-9))            # first level with cdf >= high%
    if hi <= lo:                                               # (nearly) constant image
        return np.arange(256, dtype=np.uint8)
    levels = np.arange(256, dtype=np.float64)
    return to_uint8((levels - lo) / (hi - lo) * 255.0)


def contrast_stretch(image, low_percent=0.0, high_percent=100.0, mode="luminance"):
    """Contrast stretching: s = (r - r_min) / (r_max - r_min) * 255 using the image's intensity range.
    With low_percent / high_percent (0 <= low < high <= 100) the range is taken between those
    percentiles instead of min/max, which makes the stretch robust to a few outlier pixels
    (values outside are clipped). Defaults (0, 100) = classic min-max stretch."""
    validate_image(image)
    _check_mode(mode)
    check_number(low_percent, "low_percent")
    check_number(high_percent, "high_percent")
    if not 0 <= low_percent < high_percent <= 100:
        raise ValueError("need 0 <= low_percent < high_percent <= 100")
    if image.ndim == 2:
        return _stretch_lut(_count_levels(image), low_percent, high_percent)[image]
    if mode == "luminance":
        lut = _stretch_lut(_count_levels(to_grayscale(image)), low_percent, high_percent)
        return _apply_lut_luminance(image, lut)
    return np.stack([_stretch_lut(_count_levels(image[..., c]), low_percent, high_percent)[image[..., c]]
                     for c in range(3)], axis=-1)
