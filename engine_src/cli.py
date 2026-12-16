"""Command line bridge: engine <op> <input> <output> [json_params]"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import image_processing as ip


def rotate(image, angle, canvas="expand", interpolation="bilinear"):
    return ip.rotate(image, angle, expand=(canvas == "expand"), interpolation=interpolation)


def reconstruct(image):
    """FFT then inverse FFT: shows the spectrum loses no information."""
    gray = ip.to_grayscale(image)
    back = ip.inverse_fourier_transform(ip.fourier_transform(gray), gray.shape)
    return np.clip(np.rint(back), 0, 255).astype(np.uint8)


OPS = {
    # phase 1
    "brightness": ip.adjust_brightness, "contrast": ip.adjust_contrast,
    "negative": ip.negative_image, "grayscale": ip.to_grayscale,
    "gamma": ip.gamma_correction, "threshold": ip.threshold_image,
    "mean_blur": ip.mean_blur, "gaussian_blur": ip.gaussian_blur,
    "sharpen": ip.sharpen, "edges": ip.detect_edges,
    "convert": lambda image: image,  # used for open / save
    # phase 2
    "median": ip.median_filter, "emboss": ip.emboss,
    "equalize": ip.equalize_histogram, "stretch": ip.contrast_stretch,
    "lowpass": ip.lowpass_filter, "highpass": ip.highpass_filter,
    "reconstruct": reconstruct,
    "rotate": rotate, "scale": ip.scale_image, "translate": ip.translate,
}


def histogram_plot(image):
    channels = ip.compute_histogram(image)["channels"]
    colors = {"gray": (60, 60, 60), "red": (200, 50, 50), "green": (40, 150, 60), "blue": (50, 80, 210)}
    width, height = 512, 160
    plot = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(plot)
    peak = max(int(channels[name].max()) for name in colors if name in channels) or 1
    for name, color in colors.items():
        if name not in channels:
            continue
        points = [(level * 2, height - 2 - int(count) * (height - 6) // peak)
                  for level, count in enumerate(channels[name])]
        draw.line(points, fill=color, width=2)
    return plot


def spectrum_plot(image):
    return Image.fromarray(np.rint(ip.magnitude_spectrum(image) * 255).astype(np.uint8))


PLOTS = {"histogram": histogram_plot, "spectrum": spectrum_plot}


def main(argv):
    op, src, dst = argv[:3]
    params = json.loads(argv[3]) if len(argv) > 3 else {}
    with Image.open(src) as file:
        picture = ImageOps.exif_transpose(file)
        picture = picture.convert("L" if picture.mode == "L" else "RGB")
    array = np.array(picture)
    if op in PLOTS:
        PLOTS[op](array).save(dst)
    else:
        Image.fromarray(OPS[op](array, **params)).save(dst)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as error:
        print(error, file=sys.stderr)
        sys.exit(1)
