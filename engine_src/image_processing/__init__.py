"""Image Processing Studio - Version 2 (complete project) backend.

Image convention: numpy uint8, shape (H, W) grayscale or (H, W, 3) RGB, values 0..255 (no RGBA).
"""
from .convolution import convolve2d, pad_image, validate_kernel
from .frequency_domain import (dft2, fft2, fourier_transform, highpass_filter, highpass_mask,
                               idft2, ifft2, inverse_fourier_transform, lowpass_filter,
                               lowpass_mask, magnitude_spectrum)
from .geometric import resize, rotate, sample_image, scale_image, translate
from .histogram import compute_histogram, contrast_stretch, equalize_histogram
from .point_operations import (adjust_brightness, adjust_contrast, gamma_correction,
                               negative_image, threshold_image, to_grayscale)
from .spatial_filters import (detect_edges, emboss, gaussian_blur, gaussian_kernel,
                              mean_blur, median_filter, sharpen, sobel_gradients)

__all__ = [
    "adjust_brightness", "adjust_contrast", "negative_image", "to_grayscale",
    "gamma_correction", "threshold_image",
    "convolve2d", "pad_image", "validate_kernel", "mean_blur", "gaussian_kernel", "gaussian_blur",
    "median_filter", "sharpen", "sobel_gradients", "detect_edges", "emboss",
    "compute_histogram", "equalize_histogram", "contrast_stretch",
    "dft2", "idft2", "fft2", "ifft2", "fourier_transform", "inverse_fourier_transform",
    "magnitude_spectrum", "lowpass_mask", "highpass_mask", "lowpass_filter", "highpass_filter",
    "translate", "rotate", "resize", "scale_image", "sample_image",
]
