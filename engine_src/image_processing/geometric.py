"""Geometric transformations by INVERSE MAPPING with our own interpolation.

Coordinate convention: pixel (row r, column c) sits at x = c, y = r (x to the right, y downwards,
pixel centres at integer coordinates). For every OUTPUT pixel we compute the source coordinate it
comes from and sample the input there; this leaves no holes in the output.

Interpolation ("nearest" or "bilinear"):
  nearest : value of the closest input pixel.
  bilinear: weighted mean of the 4 surrounding pixels, weights = fractional distances.
Source coordinates outside the image (more than half a pixel beyond the border) get `fill_value`.
Border pixels are replicated for the last half pixel, so a 90-degree rotation / identity is exact.
Note: shrinking an image does NOT low-pass filter first (no anti-aliasing), so strong
down-scaling can alias (Lecture 3, sampling); blur before shrinking if that matters.
"""
import math

import numpy as np

from .utils import check_number, to_uint8, validate_image

INTERPOLATIONS = ("nearest", "bilinear")


def _check_interpolation(method):
    if method not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}, got {method!r}")


def _check_fill(fill_value):
    check_number(fill_value, "fill_value")
    if not 0 <= fill_value <= 255:
        raise ValueError("fill_value must be in [0, 255]")


def sample_image(image, x_coords, y_coords, interpolation="bilinear", fill_value=0):
    """Image interpolation: value of `image` at arbitrary (float) positions.

    x_coords, y_coords: float arrays of equal shape (any shape S). Returns uint8 array of shape
    S (grayscale input) or S + (3,) (RGB input). Positions outside the image -> fill_value."""
    validate_image(image)
    _check_interpolation(interpolation)
    _check_fill(fill_value)
    x = np.asarray(x_coords, dtype=np.float64)
    y = np.asarray(y_coords, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("x_coords and y_coords must have the same shape")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("coordinates must be finite")
    h, w = image.shape[:2]
    inside = (x >= -0.5) & (x < w - 0.5) & (y >= -0.5) & (y < h - 0.5)

    if interpolation == "nearest":
        xi = np.clip(np.floor(x + 0.5).astype(np.int64), 0, w - 1)
        yi = np.clip(np.floor(y + 0.5).astype(np.int64), 0, h - 1)
        values = image[yi, xi].astype(np.float64)
    else:
        x0 = np.floor(x).astype(np.int64)
        y0 = np.floor(y).astype(np.int64)
        fx, fy = x - x0, y - y0
        x0c, x1c = np.clip(x0, 0, w - 1), np.clip(x0 + 1, 0, w - 1)
        y0c, y1c = np.clip(y0, 0, h - 1), np.clip(y0 + 1, 0, h - 1)
        if image.ndim == 3:
            fx, fy = fx[..., None], fy[..., None]
        img = image.astype(np.float64)
        top = img[y0c, x0c] * (1 - fx) + img[y0c, x1c] * fx
        bottom = img[y1c, x0c] * (1 - fx) + img[y1c, x1c] * fx
        values = top * (1 - fy) + bottom * fy

    if image.ndim == 3:
        inside = inside[..., None]
    return to_uint8(np.where(inside, values, float(fill_value)))


def _output_grid(out_h, out_w):
    ys, xs = np.mgrid[0:out_h, 0:out_w]
    return xs.astype(np.float64), ys.astype(np.float64)


def translate(image, shift_x, shift_y, interpolation="nearest", fill_value=0):
    """Move the content shift_x pixels right and shift_y pixels down (negative = left / up).
    Output size = input size; uncovered area is filled with fill_value. Fractional shifts are
    allowed (use bilinear for sub-pixel accuracy)."""
    validate_image(image)
    check_number(shift_x, "shift_x")
    check_number(shift_y, "shift_y")
    h, w = image.shape[:2]
    xs, ys = _output_grid(h, w)
    return sample_image(image, xs - shift_x, ys - shift_y, interpolation, fill_value)


def rotate(image, angle, expand=True, interpolation="bilinear", fill_value=0):
    """Rotate counter-clockwise by `angle` degrees about the image centre ((W-1)/2, (H-1)/2).

    expand=True  (default): the canvas grows to the bounding box of the rotated image:
                 W' = ceil(W|cos a| + H|sin a|),  H' = ceil(W|sin a| + H|cos a|)  (nothing is cut off).
    expand=False: output size = input size (corners are cropped).
    Pixels with no source (the empty corners) get fill_value (default 0).
    Inverse mapping for output offset (dx, dy) from the output centre:
        x_src = cx + dx cos a - dy sin a,    y_src = cy + dx sin a + dy cos a."""
    validate_image(image)
    check_number(angle, "angle")
    _check_interpolation(interpolation)
    h, w = image.shape[:2]
    a = math.radians(angle)
    cos_a, sin_a = math.cos(a), math.sin(a)
    if expand:
        out_w = max(1, math.ceil(round(w * abs(cos_a) + h * abs(sin_a), 6)))
        out_h = max(1, math.ceil(round(w * abs(sin_a) + h * abs(cos_a), 6)))
    else:
        out_w, out_h = w, h
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    ocx, ocy = (out_w - 1) / 2.0, (out_h - 1) / 2.0
    xs, ys = _output_grid(out_h, out_w)
    dx, dy = xs - ocx, ys - ocy
    src_x = cx + dx * cos_a - dy * sin_a
    src_y = cy + dx * sin_a + dy * cos_a
    return sample_image(image, src_x, src_y, interpolation, fill_value)


def resize(image, new_width, new_height, interpolation="bilinear"):
    """Resize to exactly new_width x new_height pixels. Output shape (new_height, new_width[, 3]).
    Mapping uses pixel-area alignment: x_src = (x_out + 0.5) * W / new_width - 0.5 (same for y)."""
    validate_image(image)
    _check_interpolation(interpolation)
    for name, v in (("new_width", new_width), ("new_height", new_height)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"{name} must be an integer >= 1")
    h, w = image.shape[:2]
    xs, ys = _output_grid(int(new_height), int(new_width))
    src_x = (xs + 0.5) * w / new_width - 0.5
    src_y = (ys + 0.5) * h / new_height - 0.5
    return sample_image(image, src_x, src_y, interpolation)


def scale_image(image, scale_x, scale_y=None, interpolation="bilinear"):
    """Scale by factors (scale_y defaults to scale_x). New size = round(size * factor), at least 1."""
    validate_image(image)
    check_number(scale_x, "scale_x")
    if scale_y is None:
        scale_y = scale_x
    check_number(scale_y, "scale_y")
    if scale_x <= 0 or scale_y <= 0:
        raise ValueError("scale factors must be > 0")
    h, w = image.shape[:2]
    return resize(image, max(1, int(round(w * scale_x))), max(1, int(round(h * scale_y))), interpolation)
