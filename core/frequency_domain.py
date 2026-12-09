"""From-scratch DFT/IDFT and ideal frequency-domain filters (no FFT).

Two equivalent forms of the same definition are provided:

* ``direct_dft`` / ``direct_idft`` evaluate the defining 1D sum
  X[k] = sum_n x[n] exp(-2 pi i k n / N) term by term.  They are kept as a
  readable reference implementation for short signals.
* ``dft2`` / ``idft2`` use the matrix form of the same sum.  The DFT of a
  length-N signal is X = W_N x with W_N[k, n] = exp(-2 pi i k n / N), so the
  separable 2D DFT of an H x W image is F = W_H f W_W (rows, then columns).
  This is still the direct DFT (O(N^2) work per row), not a fast Fourier
  transform; NumPy's matrix product only performs the multiply-adds.
"""

from __future__ import annotations

import cmath
import math

import numpy as np

from core.image_manager import validate_image_array


MAX_1D_LENGTH = 64
MAX_IMAGE_DIMENSION = 1024


def _validate_signal(signal: np.ndarray, *, label: str) -> np.ndarray:
    if not isinstance(signal, np.ndarray):
        raise TypeError(f"{label} must be a NumPy array.")
    if signal.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional.")
    if signal.size == 0:
        raise ValueError(f"{label} cannot be empty.")
    if signal.dtype.kind not in "iufc" or signal.dtype.kind == "b":
        raise TypeError(f"{label} must contain real or complex numeric values.")
    if not np.all(np.isfinite(signal)):
        raise ValueError(f"{label} cannot contain NaN or infinity.")
    if signal.size > MAX_1D_LENGTH:
        raise ValueError(
            f"{label} length exceeds the educational limit of {MAX_1D_LENGTH}."
        )
    return signal


def _validate_spectrum(spectrum: np.ndarray) -> np.ndarray:
    if not isinstance(spectrum, np.ndarray):
        raise TypeError("Spectrum must be a NumPy array.")
    if spectrum.ndim != 2:
        raise ValueError("Spectrum must be a two-dimensional array.")
    if spectrum.shape[0] == 0 or spectrum.shape[1] == 0:
        raise ValueError("Spectrum dimensions must be positive.")
    if spectrum.dtype.kind not in "iufc" or spectrum.dtype.kind == "b":
        raise TypeError("Spectrum must contain real or complex numeric values.")
    if not np.all(np.isfinite(spectrum)):
        raise ValueError("Spectrum cannot contain NaN or infinity.")
    if max(spectrum.shape) > MAX_IMAGE_DIMENSION:
        raise ValueError(
            "Spectrum dimensions exceed the direct-DFT limit of "
            f"{MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}."
        )
    return spectrum


# ---------------------------------------------------------------------------
# 1D reference implementation: the defining sums, evaluated term by term.
# ---------------------------------------------------------------------------

def direct_dft(signal: np.ndarray) -> np.ndarray:
    """Return the direct one-dimensional DFT using its defining sum."""
    values = _validate_signal(signal, label="Signal")
    length = values.size
    result = np.zeros(length, dtype=np.complex128)
    for frequency in range(length):
        total = 0.0 + 0.0j
        for sample in range(length):
            angle = -2.0 * math.pi * frequency * sample / length
            total += complex(values[sample]) * cmath.exp(1j * angle)
        result[frequency] = total
    return result


def direct_idft(spectrum: np.ndarray) -> np.ndarray:
    """Return the direct one-dimensional IDFT with 1/N normalization."""
    values = _validate_signal(spectrum, label="Spectrum")
    length = values.size
    result = np.zeros(length, dtype=np.complex128)
    for sample in range(length):
        total = 0.0 + 0.0j
        for frequency in range(length):
            angle = 2.0 * math.pi * frequency * sample / length
            total += complex(values[frequency]) * cmath.exp(1j * angle)
        result[sample] = total / length
    return result


# ---------------------------------------------------------------------------
# 2D transforms: the same sums written as matrix products.
# ---------------------------------------------------------------------------

def dft_matrix(length: int, *, inverse: bool = False) -> np.ndarray:
    """Return the N x N DFT matrix W[k, n] = exp(-2 pi i k n / N).

    With ``inverse=True`` the matrix is exp(+2 pi i k n / N) / N, so that
    ``dft_matrix(N, inverse=True) @ dft_matrix(N)`` is the identity.  The
    product k*n is reduced modulo N before dividing, which keeps every angle
    in [0, 2 pi) and the matrix accurate for large N.
    """
    if isinstance(length, (bool, np.bool_)) or not isinstance(length, (int, np.integer)):
        raise TypeError("DFT length must be an integer.")
    if length <= 0:
        raise ValueError("DFT length must be positive.")
    index = np.arange(int(length), dtype=np.int64)
    phase = np.outer(index, index) % length
    sign = 1.0 if inverse else -1.0
    matrix = np.exp(sign * 2j * np.pi * phase / length)
    return matrix / length if inverse else matrix


def dft2(image: np.ndarray) -> np.ndarray:
    """Separable 2D DFT of a grayscale image: F = W_H @ f @ W_W."""
    validate_image_array(image)
    if image.ndim != 2:
        raise ValueError("The 2D DFT requires a grayscale (H, W) image.")
    if max(image.shape) > MAX_IMAGE_DIMENSION:
        raise ValueError(
            "Image dimensions exceed the direct-DFT limit of "
            f"{MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}."
        )
    height, width = image.shape
    samples = image.astype(np.float64)
    # W is symmetric, so right-multiplying transforms every row and
    # left-multiplying transforms every column.
    return dft_matrix(height) @ (samples @ dft_matrix(width))


def idft2(spectrum: np.ndarray) -> np.ndarray:
    """Separable 2D inverse DFT with 1/(H W) normalization."""
    values = _validate_spectrum(spectrum)
    height, width = values.shape
    data = values.astype(np.complex128)
    return dft_matrix(height, inverse=True) @ (data @ dft_matrix(width, inverse=True))


def _centering_indices(height: int, width: int, centered: bool = True):
    """Index arrays that move frequency (0, 0) to (height // 2, width // 2)."""
    row_shift = height // 2 if centered else 0
    column_shift = width // 2 if centered else 0
    rows = (np.arange(height) - row_shift) % height
    columns = (np.arange(width) - column_shift) % width
    return np.ix_(rows, columns)


def magnitude_spectrum(spectrum: np.ndarray, *, centered: bool = True) -> np.ndarray:
    """Return log(1+|F|), optionally shifted so DC is at the display center."""
    values = _validate_spectrum(spectrum)
    height, width = values.shape
    magnitude = np.log1p(np.abs(values)).astype(np.float64)
    # display[(r + shift) % H, ...] = magnitude[r, ...]
    return magnitude[_centering_indices(height, width, centered)]


def _round_half_up_uint8(values: np.ndarray) -> np.ndarray:
    return np.floor(np.clip(values, 0.0, 255.0) + 0.5).astype(np.uint8)


def _validate_tolerance(tolerance) -> float:
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise TypeError("Tolerance must be a positive finite real number.")
    if not math.isfinite(float(tolerance)) or tolerance <= 0:
        raise ValueError("Tolerance must be a positive finite real number.")
    return float(tolerance)


def _near_real_inverse(spectrum: np.ndarray, tolerance: float) -> np.ndarray:
    reconstructed = idft2(spectrum)
    residual = float(np.max(np.abs(reconstructed.imag)))
    scale = max(1.0, float(np.max(np.abs(reconstructed.real))))
    if residual > tolerance * scale:
        raise ValueError("Inverse result has a material imaginary residual.")
    return reconstructed.real.astype(np.float64, copy=True)


def reconstruct_uint8(spectrum: np.ndarray, *, tolerance: float = 1e-9) -> np.ndarray:
    """Invert a spectrum and convert a near-real result to displayable uint8."""
    limit = _validate_tolerance(tolerance)
    return _round_half_up_uint8(_near_real_inverse(spectrum, limit))


def reconstructed_real(spectrum: np.ndarray, *, tolerance: float = 1e-9) -> np.ndarray:
    """Return a near-real inverse as signed float64 without clipping information."""
    limit = _validate_tolerance(tolerance)
    return _near_real_inverse(spectrum, limit)


# ---------------------------------------------------------------------------
# Ideal low-pass / high-pass filtering.
# ---------------------------------------------------------------------------

def _validate_frequency_shape(shape: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise TypeError("Shape must be a (height, width) tuple.")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in shape):
        raise TypeError("Shape dimensions must be integers.")
    height, width = shape
    if height <= 0 or width <= 0:
        raise ValueError("Shape dimensions must be positive.")
    if max(shape) > MAX_IMAGE_DIMENSION:
        raise ValueError(
            "Mask dimensions exceed the direct-DFT limit of "
            f"{MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}."
        )
    return height, width


def _validate_cutoff(shape: tuple[int, int], cutoff: float) -> float:
    height, width = _validate_frequency_shape(shape)
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)):
        raise TypeError("Cutoff must be a finite real number.")
    cutoff_value = float(cutoff)
    if not math.isfinite(cutoff_value):
        raise ValueError("Cutoff must be finite.")
    maximum = math.hypot(height // 2, width // 2)
    if cutoff_value < 0.0 or cutoff_value > maximum:
        raise ValueError(f"Cutoff must be between 0 and {maximum}.")
    return cutoff_value


def ideal_low_pass_mask(shape: tuple[int, int], cutoff: float) -> np.ndarray:
    """Centered circular mask H(u, v) = 1 if D(u, v) <= D0 else 0."""
    height, width = _validate_frequency_shape(shape)
    cutoff_value = _validate_cutoff(shape, cutoff)
    rows = np.arange(height, dtype=np.float64)[:, None] - height // 2
    columns = np.arange(width, dtype=np.float64)[None, :] - width // 2
    distance = np.hypot(rows, columns)
    return (distance <= cutoff_value).astype(np.float64)


def ideal_high_pass_mask(shape: tuple[int, int], cutoff: float) -> np.ndarray:
    """Return the exact complement of the inclusive centered low-pass mask."""
    return 1.0 - ideal_low_pass_mask(shape, cutoff)


def apply_centered_mask(spectrum: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Multiply an unshifted DFT by a centered display-layout frequency mask."""
    values = _validate_spectrum(spectrum)
    if not isinstance(mask, np.ndarray):
        raise TypeError("Mask must be a NumPy array.")
    if mask.ndim != 2 or mask.shape != values.shape:
        raise ValueError("Mask shape must match the two-dimensional spectrum.")
    if mask.dtype.kind not in "iuf" or mask.dtype.kind == "b":
        raise TypeError("Mask must contain real numeric values.")
    if not np.all(np.isfinite(mask)):
        raise ValueError("Mask cannot contain NaN or infinity.")
    if np.any(mask < 0.0) or np.any(mask > 1.0):
        raise ValueError("Mask values must lie in the closed interval [0, 1].")

    height, width = values.shape
    # Unshifted frequency (r, c) sits at centered position ((r + H//2) % H, ...).
    rows = (np.arange(height) + height // 2) % height
    columns = (np.arange(width) + width // 2) % width
    unshifted_mask = mask.astype(np.float64)[np.ix_(rows, columns)]
    return values.astype(np.complex128) * unshifted_mask


def frequency_filter(
    image: np.ndarray, cutoff: float, *, mode: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return spectrum, centered mask, filtered spectrum, and complex inverse."""
    if mode not in {"low-pass", "high-pass"}:
        raise ValueError("Mode must be 'low-pass' or 'high-pass'.")
    spectrum = dft2(image)
    if mode == "low-pass":
        mask = ideal_low_pass_mask(image.shape, cutoff)
    else:
        mask = ideal_high_pass_mask(image.shape, cutoff)
    filtered = apply_centered_mask(spectrum, mask)
    reconstructed = idft2(filtered)
    return spectrum, mask, filtered, reconstructed


def signed_frequency_display(values: np.ndarray) -> np.ndarray:
    """Map signed real filter output to uint8 with mathematical zero at 128."""
    if not isinstance(values, np.ndarray):
        raise TypeError("Values must be a NumPy array.")
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError("Values must be a nonempty two-dimensional array.")
    if values.dtype.kind not in "iuf" or values.dtype.kind == "b":
        raise TypeError("Values must contain real numeric samples.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Values cannot contain NaN or infinity.")
    maximum = float(np.max(np.abs(values)))
    if maximum == 0.0:
        return np.full(values.shape, 128, dtype=np.uint8)
    mapped = 128.0 + 127.0 * values.astype(np.float64) / maximum
    return _round_half_up_uint8(mapped)
