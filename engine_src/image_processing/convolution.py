"""2D convolution implemented from scratch.

y[r, c] = sum_{i, j} k[i, j] * x[r - i + cy, c - j + cx]     (true convolution,
the kernel is flipped, as in the lecture's convolution sum); (cy, cx) is the kernel centre.

Boundary handling (`padding`):
    "reflect" (default): mirror WITHOUT repeating the border pixel,
                         e.g. the row sequence 0 1 2 3 is extended as ... 2 1 | 0 1 2 3 | 2 1 ...
    "edge"             : replicate the border pixel
    "zero"             : treat outside pixels as 0
The output always has the same size as the input ("same" convolution).
Kernels must be 2D, finite, non-empty, with ODD height and width.
"""
import numpy as np

from .utils import to_uint8, validate_image

PADDING_MODES = ("reflect", "edge", "zero")


def validate_kernel(kernel):
    """Return the kernel as a float64 2D array or raise ValueError / TypeError."""
    try:
        k = np.asarray(kernel, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError("kernel must be a 2D array of numbers") from None
    if k.ndim != 2 or k.size == 0:
        raise ValueError(f"kernel must be a non-empty 2D array, got shape {k.shape}")
    if k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0:
        raise ValueError(f"kernel height and width must be odd, got {k.shape}")
    if not np.all(np.isfinite(k)):
        raise ValueError("kernel contains NaN or infinity")
    return k


def _index_map(length, pad, mode):
    """Source indices for positions -pad .. length+pad-1 (works even when pad > length)."""
    idx = np.arange(-pad, length + pad)
    if mode == "edge":
        return np.clip(idx, 0, length - 1)
    # reflect
    if length == 1:
        return np.zeros_like(idx)
    period = 2 * (length - 1)
    idx = np.mod(idx, period)
    return np.where(idx >= length, period - idx, idx)


def pad_image(image, pad_y, pad_x, mode="reflect"):
    """Pad a float or integer array (H, W[, C]) by pad_y rows / pad_x columns on every side."""
    if mode not in PADDING_MODES:
        raise ValueError(f"padding must be one of {PADDING_MODES}, got {mode!r}")
    h, w = image.shape[:2]
    if mode == "zero":
        out = np.zeros((h + 2 * pad_y, w + 2 * pad_x) + image.shape[2:], dtype=image.dtype)
        out[pad_y:pad_y + h, pad_x:pad_x + w] = image
        return out
    rows = _index_map(h, pad_y, mode)
    cols = _index_map(w, pad_x, mode)
    return image[rows[:, None], cols[None, :]]


def convolve2d(image, kernel, padding="reflect", clip=True):
    """Convolve a grayscale (H, W) or RGB (H, W, 3) uint8 image with a 2D kernel.

    clip=True  -> uint8 result (rounded, clipped to 0..255), same shape as input.
    clip=False -> float64 result with the raw (possibly negative / > 255) values,
                  useful for gradients. Each RGB channel is convolved independently.
    The cost is O(H * W * kh * kw); the loop runs over kernel taps and each tap is a
    vectorised array operation.
    """
    validate_image(image)
    k = validate_kernel(kernel)
    kh, kw = k.shape
    pad_y, pad_x = kh // 2, kw // 2
    h, w = image.shape[:2]

    padded = pad_image(image.astype(np.float64), pad_y, pad_x, padding)
    flipped = k[::-1, ::-1]
    out = np.zeros(image.shape, dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            weight = flipped[i, j]
            if weight != 0.0:
                out += weight * padded[i:i + h, j:j + w]
    return to_uint8(out) if clip else out
