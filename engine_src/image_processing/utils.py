"""Shared helpers: input validation and safe conversion back to uint8.

Image convention used by the whole backend
------------------------------------------
* type   : numpy.ndarray with dtype uint8
* range  : 0..255
* shape  : (H, W)    -> grayscale
           (H, W, 3) -> RGB (channel order R, G, B)
RGBA is NOT supported: the GUI must convert RGBA images to RGB first.
"""
import numbers

import numpy as np


def validate_image(image, name="image"):
    """Raise TypeError / ValueError unless `image` follows the convention above."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise TypeError(f"{name} must have dtype uint8, got {image.dtype}")
    is_gray = image.ndim == 2
    is_rgb = image.ndim == 3 and image.shape[2] == 3
    if not (is_gray or is_rgb):
        raise ValueError(
            f"{name} must have shape (H, W) or (H, W, 3), got {image.shape} "
            "(RGBA is not supported; convert to RGB first)"
        )
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError(f"{name} must not be empty, got shape {image.shape}")


def is_rgb(image):
    """True for (H, W, 3) images, False for (H, W)."""
    return image.ndim == 3


def check_number(value, name):
    """Require a finite real number (bool is rejected on purpose)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


def check_odd_size(size, name="kernel_size"):
    """Require a positive odd integer (used for window / kernel sizes)."""
    if isinstance(size, bool) or not isinstance(size, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(size).__name__}")
    if size < 1 or size % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer, got {size}")


def to_uint8(array):
    """Round to nearest integer and clip to 0..255 (no overflow / wrap-around)."""
    return np.clip(np.floor(np.asarray(array, dtype=np.float64) + 0.5), 0, 255).astype(np.uint8)
