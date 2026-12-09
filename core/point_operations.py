"""Simple from-scratch Member 1 point operations.

Every function validates the canonical image contract, leaves its input
unchanged, and returns an independent canonical image.  Pillow and ready-made
image-processing helpers are not used.
"""

from __future__ import annotations

from numbers import Real

import numpy as np

from core.image_manager import to_uint8, validate_image_array


def _real_parameter(value: Real, *, name: str, minimum: float, maximum: float) -> float:
    """Validate a finite Python/NumPy real scalar in an inclusive range."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real numeric scalar, not a boolean.")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    if number < minimum or number > maximum:
        raise ValueError(f"{name} must be between {minimum:g} and {maximum:g} inclusive.")
    return number


def adjust_brightness(image: np.ndarray, amount: Real) -> np.ndarray:
    """Add ``amount`` intensity units, where amount is in [-255, 255].

    Equation: ``s = r + amount`` followed by final clipping and rounding.
    Positive values brighten, negative values darken, and zero is neutral.
    """
    validate_image_array(image)
    offset = _real_parameter(amount, name="Brightness amount", minimum=-255, maximum=255)
    return to_uint8(image.astype(np.float64) + offset)


def adjust_contrast(image: np.ndarray, factor: Real) -> np.ndarray:
    """Scale distance from mid-gray using a factor in [0, 4].

    Equation: ``s = (r - 127.5) * factor + 127.5``.  Factor 1 is neutral,
    factor 0 produces uniform mid-gray, and factors above 1 increase contrast.
    """
    validate_image_array(image)
    scale = _real_parameter(factor, name="Contrast factor", minimum=0, maximum=4)
    samples = image.astype(np.float64)
    return to_uint8((samples - 127.5) * scale + 127.5)


def negative(image: np.ndarray) -> np.ndarray:
    """Reverse every intensity with ``s = 255 - r``."""
    validate_image_array(image)
    return to_uint8(255.0 - image.astype(np.float64))


def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert RGB to one luminance-like channel using fixed RGB weights.

    Equation: ``Y = 0.299 R + 0.587 G + 0.114 B``.  A grayscale input is
    already in the requested representation and is returned as a fresh copy.
    """
    validate_image_array(image)
    if image.ndim == 2:
        return image.copy()
    samples = image.astype(np.float64)
    gray = 0.299 * samples[:, :, 0] + 0.587 * samples[:, :, 1] + 0.114 * samples[:, :, 2]
    return to_uint8(gray)


def gamma_correction(image: np.ndarray, gamma: Real) -> np.ndarray:
    """Apply normalized power-law mapping for gamma in [0.1, 10].

    Equation: ``s = 255 * (r / 255) ** gamma``.  Gamma 1 is neutral, gamma
    greater than 1 darkens intermediate values, and gamma below 1 brightens.
    """
    validate_image_array(image)
    exponent = _real_parameter(gamma, name="Gamma", minimum=0.1, maximum=10)
    normalized = image.astype(np.float64) / 255.0
    return to_uint8(255.0 * normalized**exponent)


def binary_threshold(image: np.ndarray, threshold: Real) -> np.ndarray:
    """Map each channel/sample to 255 when ``r >= threshold``, otherwise 0.

    ``threshold`` is a finite real intensity in [0, 255].  RGB channels are
    compared independently; equality deliberately belongs to the white class.
    """
    validate_image_array(image)
    level = _real_parameter(threshold, name="Threshold", minimum=0, maximum=255)
    result = np.zeros(image.shape, dtype=np.uint8)
    result[image.astype(np.float64) >= level] = 255
    return result
