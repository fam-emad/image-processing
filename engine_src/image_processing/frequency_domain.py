"""Frequency-domain processing with a Fourier transform written from scratch (no numpy.fft).

Provided transforms
  dft2 / idft2 : direct 2D DFT straight from the definition, written as matrix products
                 X = W_h x W_w with W[k, n] = exp(-2*pi*i*k*n / N). Works for any size but costs
                 O(N^3) per square image and O(N^2) memory per matrix (fine for <= ~512, slow beyond).
  fft2 / ifft2 : our own iterative radix-2 Cooley-Tukey FFT (O(N^2 log N)); sizes must be powers of 2.

High level (GUI) functions pad the image (bottom/right, replicating the border pixels) to the next
power-of-2 size so the FFT can be used, filter, and crop back to the original size. Consequences: the
spectrum has the padded size, and for non-power-of-2 images the filtering is not exactly periodic
convolution of the original image (small differences near the right/bottom border).
RGB: spectra are computed from the luminance; filters are applied to each colour channel independently.
Ideal filters ring (Gibbs ripples) near edges; the Gaussian filter does not.
Cut-off convention: `cutoff` is a fraction of the Nyquist frequency, 0 < cutoff <= 1 (size independent).
"""
import numpy as np

from .point_operations import to_grayscale
from .utils import check_number, to_uint8, validate_image

FILTER_TYPES = ("ideal", "gaussian")


# ------------------------------------------------------------------ transforms
def dft_matrix(n, inverse=False):
    """n x n DFT matrix W[k, m] = exp(-+2*pi*i*k*m/n) (sign + for inverse, without 1/n)."""
    k = np.arange(n)
    # (k*m mod n) keeps the angle small -> better numerical accuracy for large n
    angle = 2.0 * np.pi * (np.outer(k, k) % n) / n
    return np.exp((1j if inverse else -1j) * angle)


def dft2(array):
    """Direct 2D DFT of a 2D real/complex array (any size)."""
    a = np.asarray(array, dtype=np.complex128)
    if a.ndim != 2:
        raise ValueError("dft2 expects a 2D array")
    return dft_matrix(a.shape[0]) @ a @ dft_matrix(a.shape[1]).T


def idft2(spectrum):
    """Direct inverse 2D DFT (includes the 1/(H*W) factor)."""
    s = np.asarray(spectrum, dtype=np.complex128)
    if s.ndim != 2:
        raise ValueError("idft2 expects a 2D array")
    h, w = s.shape
    return dft_matrix(h, True) @ s @ dft_matrix(w, True).T / (h * w)


def is_power_of_two(n):
    return n >= 1 and (n & (n - 1)) == 0


def next_power_of_two(n):
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()


def _bit_reversal(n):
    bits = n.bit_length() - 1
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):                       # reverse the bits of every index
        rev |= ((np.arange(n) >> b) & 1) << (bits - 1 - b)
    return rev


def _fft_last_axis(a, inverse=False):
    """Radix-2 decimation-in-time FFT along the last axis (length must be a power of 2)."""
    n = a.shape[-1]
    if not is_power_of_two(n):
        raise ValueError(f"FFT length must be a power of 2, got {n}")
    a = a[..., _bit_reversal(n)].astype(np.complex128)
    sign = 1j if inverse else -1j
    size = 2
    while size <= n:
        half = size // 2
        twiddle = np.exp(sign * 2.0 * np.pi * np.arange(half) / size)
        blocks = a.reshape(a.shape[:-1] + (n // size, size))
        even = blocks[..., :half]
        odd = blocks[..., half:] * twiddle
        a = np.concatenate([even + odd, even - odd], axis=-1).reshape(a.shape)
        size *= 2
    return a / n if inverse else a


def fft2(array):
    """2D FFT (rows then columns) of a 2D array whose sides are powers of 2."""
    a = np.asarray(array)
    if a.ndim != 2:
        raise ValueError("fft2 expects a 2D array")
    a = _fft_last_axis(a)
    return _fft_last_axis(a.T).T


def ifft2(spectrum):
    """Inverse of `fft2` (includes the 1/(H*W) factor)."""
    s = np.asarray(spectrum)
    if s.ndim != 2:
        raise ValueError("ifft2 expects a 2D array")
    s = _fft_last_axis(s, inverse=True)
    return _fft_last_axis(s.T, inverse=True).T


def shift_spectrum(spectrum):
    """Move the zero-frequency (DC) term to the centre (even sizes: self-inverse)."""
    h, w = spectrum.shape
    return np.roll(spectrum, (h // 2, w // 2), axis=(0, 1))


def unshift_spectrum(spectrum):
    h, w = spectrum.shape
    return np.roll(spectrum, (-(h // 2), -(w // 2)), axis=(0, 1))


# ------------------------------------------------------------------ GUI-level functions
def _pad_to_power_of_two(plane):
    """Pad (bottom/right) to power-of-2 sides by REPLICATING the border pixels. Zero padding would
    add an artificial dark frame (a strong edge) that leaks into every filtered result."""
    h, w = plane.shape
    ph, pw = next_power_of_two(h), next_power_of_two(w)
    rows = np.minimum(np.arange(ph), h - 1)
    cols = np.minimum(np.arange(pw), w - 1)
    return plane[rows[:, None], cols[None, :]].astype(np.float64)


def fourier_transform(image):
    """2D Fourier transform of an image (luminance for RGB).
    Returns a complex128 array of the padded power-of-2 size, DC term at the centre."""
    validate_image(image)
    plane = to_grayscale(image).astype(np.float64)
    return shift_spectrum(fft2(_pad_to_power_of_two(plane)))


def inverse_fourier_transform(spectrum, output_shape=None):
    """Inverse of `fourier_transform` (expects the centred spectrum). Returns the REAL part as a
    float64 array (the imaginary part is numerical noise ~1e-12 for real-valued images), cropped to
    `output_shape` = (H, W) if given. Values are not clipped."""
    s = np.asarray(spectrum, dtype=np.complex128)
    if s.ndim != 2:
        raise ValueError("spectrum must be 2D")
    plane = ifft2(unshift_spectrum(s)).real
    if output_shape is not None:
        h, w = output_shape
        if h > plane.shape[0] or w > plane.shape[1]:
            raise ValueError("output_shape is larger than the spectrum")
        plane = plane[:h, :w]
    return plane


def magnitude_spectrum(image, log_scale=True):
    """Magnitude spectrum ready for display: float64 array (padded_H, padded_W) scaled to [0, 1],
    DC at the centre. log_scale=True uses log(1 + |F|) so weak high frequencies are visible."""
    mag = np.abs(fourier_transform(image))
    if log_scale:
        mag = np.log1p(mag)
    peak = mag.max()
    return mag / peak if peak > 0 else mag


def _frequency_grid(h, w):
    """Normalised radial distance D in [0, sqrt(2)): 1.0 = Nyquist along an axis, DC at (h/2, w/2)."""
    u = (np.arange(h) - h // 2) / (h / 2.0)
    v = (np.arange(w) - w // 2) / (w / 2.0)
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def lowpass_mask(shape, cutoff, filter_type="gaussian"):
    """Centred low-pass transfer function H(u, v) of the given shape.
    ideal   : 1 if D <= cutoff else 0.     gaussian: exp(-D^2 / (2 cutoff^2))."""
    check_number(cutoff, "cutoff")
    if not 0 < cutoff <= 1:
        raise ValueError("cutoff must be in (0, 1]")
    if filter_type not in FILTER_TYPES:
        raise ValueError(f"filter_type must be one of {FILTER_TYPES}")
    d = _frequency_grid(*shape)
    if filter_type == "ideal":
        return (d <= cutoff).astype(np.float64)
    return np.exp(-(d ** 2) / (2.0 * cutoff ** 2))


def highpass_mask(shape, cutoff, filter_type="gaussian"):
    """High-pass transfer function = 1 - low-pass."""
    return 1.0 - lowpass_mask(shape, cutoff, filter_type)


def _filter_plane(plane, mask_function, cutoff, filter_type):
    h, w = plane.shape
    padded = _pad_to_power_of_two(plane)
    mask = mask_function(padded.shape, cutoff, filter_type)
    result = ifft2(unshift_spectrum(shift_spectrum(fft2(padded)) * mask)).real
    return result[:h, :w]


def _filter_image(image, mask_function, cutoff, filter_type, offset):
    validate_image(image)
    check_number(offset, "offset")
    if image.ndim == 2:
        return to_uint8(_filter_plane(image.astype(np.float64), mask_function, cutoff, filter_type) + offset)
    channels = [_filter_plane(image[..., c].astype(np.float64), mask_function, cutoff, filter_type) + offset
                for c in range(3)]
    return to_uint8(np.stack(channels, axis=-1))


def lowpass_filter(image, cutoff=0.2, filter_type="gaussian"):
    """Frequency-domain low-pass (smoothing). Same shape and dtype as the input."""
    return _filter_image(image, lowpass_mask, cutoff, filter_type, 0.0)


def highpass_filter(image, cutoff=0.1, filter_type="gaussian", offset=128.0):
    """Frequency-domain high-pass (edges / detail). The DC term is removed, so the result has mean ~0;
    `offset` (default 128) is added so negative values stay visible (mid-grey background).
    Use offset=0 to get only the positive part. Same shape and dtype as the input."""
    return _filter_image(image, highpass_mask, cutoff, filter_type, offset)
