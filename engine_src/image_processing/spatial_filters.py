"""Spatial filters built on `convolve2d` (grayscale and RGB unless stated otherwise)."""
import numpy as np

from .convolution import convolve2d, pad_image
from .point_operations import to_grayscale
from .utils import check_number, check_odd_size, to_uint8, validate_image

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
LAPLACIAN = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)


def mean_blur(image, kernel_size=3, padding="reflect"):
    """Box filter: every output pixel is the average of a kernel_size x kernel_size window."""
    check_odd_size(kernel_size)
    kernel = np.full((kernel_size, kernel_size), 1.0 / (kernel_size ** 2))
    return convolve2d(image, kernel, padding)


def gaussian_kernel(size, sigma=None):
    """2D Gaussian kernel G(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)), normalised to sum 1.
    Default sigma = 0.3 * ((size - 1) / 2 - 1) + 0.8."""
    check_odd_size(size, "size")
    if sigma is None:
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    check_number(sigma, "sigma")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    axis = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    xx, yy = np.meshgrid(axis, axis)
    g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def gaussian_blur(image, kernel_size=5, sigma=None, padding="reflect"):
    """Convolution with a Gaussian kernel (see `gaussian_kernel`)."""
    return convolve2d(image, gaussian_kernel(kernel_size, sigma), padding)


def sharpen(image, amount=1.0, padding="reflect"):
    """Sharpening: out = in + amount * Laplacian(in), i.e. convolution with
    identity + amount * [[0,-1,0],[-1,4,-1],[0,-1,0]]. amount = 1 gives the classic
    [[0,-1,0],[-1,5,-1],[0,-1,0]] kernel. The kernel sums to 1, so flat areas are unchanged."""
    check_number(amount, "amount")
    if amount < 0:
        raise ValueError("amount must be >= 0")
    identity = np.zeros((3, 3))
    identity[1, 1] = 1.0
    return convolve2d(image, identity + amount * LAPLACIAN, padding)


def sobel_gradients(image, padding="reflect"):
    """Return (gx, gy): float64 horizontal / vertical Sobel responses of the grayscale
    version of the image (shape (H, W), raw values, may be negative)."""
    gray = to_grayscale(image)
    gx = convolve2d(gray, SOBEL_X, padding, clip=False)
    gy = convolve2d(gray, SOBEL_Y, padding, clip=False)
    return gx, gy


def detect_edges(image, padding="reflect"):
    """Sobel edge detection: magnitude sqrt(gx^2 + gy^2) of the gradient, scaled so the
    strongest edge becomes 255 (a completely flat image gives all zeros).
    Output: uint8 grayscale (H, W)."""
    validate_image(image)
    gx, gy = sobel_gradients(image, padding)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    peak = magnitude.max()
    if peak == 0:
        return np.zeros(magnitude.shape, dtype=np.uint8)
    return to_uint8(magnitude / peak * 255.0)


EMBOSS = np.array([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], dtype=np.float64)   # sums to 0


def median_filter(image, kernel_size=3, padding="reflect"):
    """Median filter (removes salt-and-pepper noise while keeping edges).

    For every pixel the kernel_size x kernel_size neighbourhood is collected, sorted and the
    middle value is taken. No ready-made median function is used: neighbourhoods are gathered
    with shifted slices, sorted with a plain sort, and the middle element is picked by index.
    RGB channels are processed independently. Memory/time: O(H*W*k^2) (k^2 sorted values per pixel).
    """
    validate_image(image)
    check_odd_size(kernel_size)
    pad = kernel_size // 2
    h, w = image.shape[:2]
    padded = pad_image(image, pad, pad, padding)          # stays uint8 (compact)
    windows = [padded[i:i + h, j:j + w] for i in range(kernel_size) for j in range(kernel_size)]
    stack = np.stack(windows, axis=-1)                     # (..., k*k)
    stack.sort(axis=-1)
    return stack[..., (kernel_size * kernel_size) // 2].copy()


def emboss(image, padding="reflect"):
    """Emboss effect: grayscale image convolved with the zero-sum kernel [[-2,-1,0],[-1,0,1],[0,1,2]]
    (directional derivative along the diagonal) plus an offset of 128, so flat areas become mid-grey. Output: uint8 grayscale (H, W)."""
    gray = to_grayscale(image)
    return to_uint8(convolve2d(gray, EMBOSS, padding, clip=False) + 128.0)
