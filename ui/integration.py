"""Dispatch GUI operation requests to the core processing functions."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from core.frequency_domain import (
    dft2,
    frequency_filter,
    magnitude_spectrum,
    reconstruct_uint8,
    reconstructed_real,
    signed_frequency_display,
)
from core.geometric import rotate, scale, translate
from core.histogram import compute_histogram, contrast_stretching, histogram_equalization
from core.point_operations import (
    adjust_brightness,
    adjust_contrast,
    binary_threshold,
    gamma_correction,
    negative,
    rgb_to_grayscale,
)
from core.spatial_filters import (
    edge_detection,
    emboss,
    gaussian_blur,
    mean_blur,
    median_filter,
    sharpen,
)


@dataclass(frozen=True)
class IntegrationResult:
    image: np.ndarray | None
    visualization: str | None = None
    visualization_data: np.ndarray | None = None
    signed_result: np.ndarray | None = None
    display_policy: str | None = None
    elapsed_seconds: float = 0.0
    note: str | None = None


GRAYSCALE_CATEGORIES = frozenset({"Histogram Processing", "Frequency Domain"})
AUTO_GRAYSCALE_NOTE = "auto-grayscale"


def _run(request: dict, image: np.ndarray) -> IntegrationResult:
    category = request["category"]
    operation = request["operation"]
    p = request["parameters"]

    if category == "Point Operations":
        functions = {
            "brightness": lambda: adjust_brightness(image, p["amount"]),
            "contrast": lambda: adjust_contrast(image, p["factor"]),
            "negative": lambda: negative(image),
            "grayscale": lambda: rgb_to_grayscale(image),
            "gamma": lambda: gamma_correction(image, p["gamma"]),
            "threshold": lambda: binary_threshold(image, p["threshold"]),
        }
        return IntegrationResult(functions[operation]())

    if category == "Spatial Filtering":
        functions = {
            "mean": lambda: mean_blur(image, size=p["size"]),
            "gaussian": lambda: gaussian_blur(image, size=p["size"], sigma=p["sigma"]),
            "median": lambda: median_filter(image, size=p["size"]),
            "sharpen": lambda: sharpen(image),
            "edge": lambda: edge_detection(image),
            "emboss": lambda: emboss(image),
        }
        return IntegrationResult(functions[operation]())

    if category in GRAYSCALE_CATEGORIES and image.ndim == 3:
        # Histogram and Fourier processing are defined on one intensity
        # channel, so colour input is converted with Y = 0.299R + 0.587G + 0.114B.
        gray = rgb_to_grayscale(image)
        outcome = _run(request, gray)
        # A view-only operation leaves the colour image itself untouched.
        return IntegrationResult(
            outcome.image, outcome.visualization, outcome.visualization_data,
            outcome.signed_result, outcome.display_policy, note=AUTO_GRAYSCALE_NOTE,
        )

    if category == "Histogram Processing":
        if operation == "histogram":
            return IntegrationResult(None, "histogram", compute_histogram(image))
        result = histogram_equalization(image) if operation == "equalize" else contrast_stretching(image)
        return IntegrationResult(result, "histogram", compute_histogram(result))

    if category == "Frequency Domain":
        if operation == "spectrum":
            display = magnitude_spectrum(dft2(image), centered=p["centered"])
            return IntegrationResult(None, "spectrum", display)
        mode = "low-pass" if operation == "low_pass" else "high-pass"
        _spectrum, _mask, filtered, _inverse = frequency_filter(image, p["cutoff"], mode=mode)
        if operation == "low_pass":
            result = reconstruct_uint8(filtered)
            display = magnitude_spectrum(filtered, centered=True)
            return IntegrationResult(result, "spectrum", display)
        signed = reconstructed_real(filtered)
        display_image = signed_frequency_display(signed)
        spectrum_display = magnitude_spectrum(filtered, centered=True)
        return IntegrationResult(
            display_image,
            "spectrum",
            spectrum_display,
            signed_result=signed,
            display_policy="Signed high-pass mapped to uint8 with mathematical zero at 128.",
        )

    if category == "Geometric":
        if operation == "translate":
            result = translate(image, p["tx"], p["ty"], interpolation=p["interpolation"], fill=p["fill"])
        elif operation == "scale":
            result = scale(image, p["sx"], p["sy"], interpolation=p["interpolation"], antialias=p["antialias"], fill=p["fill"])
        else:
            result = rotate(image, p["angle"], interpolation=p["interpolation"], canvas=p["canvas"], fill=p["fill"])
        return IntegrationResult(result)

    raise ValueError(f"Unsupported operation category: {category}")


def dispatch_operation(request: dict, image: np.ndarray) -> IntegrationResult:
    """Execute exactly one validated request against an independent current image."""
    started = perf_counter()
    outcome = _run(request, image.copy())
    return IntegrationResult(
        outcome.image,
        outcome.visualization,
        outcome.visualization_data,
        outcome.signed_result,
        outcome.display_policy,
        perf_counter() - started,
        outcome.note,
    )
