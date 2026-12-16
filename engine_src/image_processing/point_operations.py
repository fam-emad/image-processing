"""Point operations: each output pixel depends only on the same input pixel.

All functions: input uint8 grayscale (H, W) or RGB (H, W, 3); return a NEW uint8 array.
Exceptions: `to_grayscale` and `threshold_image` return a 2D (H, W) array.
"""
import numpy as np

from .utils import check_number, to_uint8, validate_image


def adjust_brightness(image, value):
    """out = in + value  (clipped to 0..255). value > 0 brightens, < 0 darkens."""
    validate_image(image)
    check_number(value, "value")
    return to_uint8(image.astype(np.float64) + value)


def adjust_contrast(image, factor):
    """out = (in - 128) * factor + 128  (clipped). factor > 1 raises contrast,
    0 <= factor < 1 lowers it, factor = 1 leaves the image unchanged."""
    validate_image(image)
    check_number(factor, "factor")
    if factor < 0:
        raise ValueError("factor must be >= 0")
    return to_uint8((image.astype(np.float64) - 128.0) * factor + 128.0)


def negative_image(image):
    """out = 255 - in."""
    validate_image(image)
    return (255 - image.astype(np.int16)).astype(np.uint8)


def to_grayscale(image):
    """Luminance conversion Y = 0.299 R + 0.587 G + 0.114 B (ITU-R BT.601).
    Grayscale input is returned as an unchanged copy. Output shape (H, W)."""
    validate_image(image)
    if image.ndim == 2:
        return image.copy()
    f = image.astype(np.float64)
    return to_uint8(0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2])


def gamma_correction(image, gamma):
    """out = 255 * (in / 255) ** gamma, gamma > 0.
    gamma < 1 brightens (lifts shadows), gamma > 1 darkens. Uses a 256-entry lookup table."""
    validate_image(image)
    check_number(gamma, "gamma")
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    levels = np.arange(256, dtype=np.float64) / 255.0
    lut = to_uint8(255.0 * levels ** gamma)
    return lut[image]


def threshold_image(image, threshold=127):
    """Binary thresholding: 255 where gray(in) > threshold, else 0.
    RGB input is converted to grayscale first. Output shape (H, W), values {0, 255}."""
    validate_image(image)
    check_number(threshold, "threshold")
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be in [0, 255]")
    gray = to_grayscale(image)
    return np.where(gray > threshold, 255, 0).astype(np.uint8)
