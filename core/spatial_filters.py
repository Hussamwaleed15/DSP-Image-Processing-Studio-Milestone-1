"""From-scratch spatial filtering (convolution, median, edges, emboss).

The arithmetic is written out explicitly, but it is organised so that NumPy
processes a whole image plane per step instead of one pixel per Python loop
iteration.  For a k x k kernel the convolution loop runs k*k times (once per
kernel tap), so a 3x3 filter needs 9 vectorised multiply-adds regardless of
the image size.  No ready-made convolution, filtering, or median function is
used.
"""

from __future__ import annotations

from numbers import Real

import numpy as np

from core.image_manager import to_uint8, validate_image_array

# Upper bound on the number of samples sorted at once by the median filter.
# Large images are processed in horizontal strips to keep memory bounded.
_MEDIAN_CHUNK_SAMPLES = 24_000_000

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
SHARPEN = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64)
# Zero-sum emboss kernel: flat regions give 0, so after the +128 bias they
# become mid-gray and only edges appear raised or sunken.
EMBOSS = np.array([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], dtype=np.float64)
EMBOSS_BIAS = 128.0


def _kernel(kernel):
    if not isinstance(kernel, np.ndarray):
        raise TypeError("Kernel must be a NumPy array.")
    if kernel.dtype.kind not in "iuf":
        raise TypeError("Kernel must be a real, non-boolean numeric array.")
    if kernel.ndim != 2 or min(kernel.shape) <= 0:
        raise ValueError("Kernel must be a nonempty two-dimensional array.")
    if any(n % 2 == 0 for n in kernel.shape):
        raise ValueError("Kernel dimensions must be odd.")
    result = kernel.astype(np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError("Kernel values must be finite.")
    return result


def _size(size):
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)):
        raise TypeError("Window size must be an odd integer.")
    size = int(size)
    if size < 1 or size > 15 or size % 2 == 0:
        raise ValueError("Window size must be an odd integer between 1 and 15.")
    return size


def _sigma(sigma):
    if isinstance(sigma, (bool, np.bool_)) or not isinstance(sigma, Real):
        raise TypeError("Sigma must be a positive real scalar.")
    value = float(sigma)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Sigma must be finite and positive.")
    return value


def _zero_pad(image, ry, rx, dtype=np.float64):
    """Return the image surrounded by ``ry`` rows and ``rx`` columns of zeros."""
    height, width = image.shape[:2]
    padded = np.zeros((height + 2 * ry, width + 2 * rx) + image.shape[2:], dtype=dtype)
    padded[ry:ry + height, rx:rx + width] = image
    return padded


def _response(image, kernel):
    """Signed float64 result of true 2D convolution with zero padding.

    g(y, x) = sum_j sum_i h(j, i) * f(y - j, x - i)

    Implemented as correlation with the kernel flipped on both axes.  Each
    iteration adds one kernel tap multiplied by a shifted copy of the image.
    RGB channels are filtered independently with the same kernel.
    """
    k = _kernel(kernel)
    flipped = k[::-1, ::-1]
    ry, rx = k.shape[0] // 2, k.shape[1] // 2
    height, width = image.shape[:2]
    padded = _zero_pad(image, ry, rx)
    result = np.zeros(image.shape, dtype=np.float64)
    for j in range(k.shape[0]):
        for i in range(k.shape[1]):
            weight = flipped[j, i]
            if weight != 0.0:
                result += weight * padded[j:j + height, i:i + width]
    return result


def _separable_response(image, column_kernel, row_kernel):
    """Convolution with the separable kernel h(y, x) = c(y) * r(x).

    A separable 2D convolution equals a 1D convolution along every row with
    r followed by a 1D convolution along every column with c.  An n x n
    kernel then costs 2n multiply-adds per pixel instead of n^2.
    """
    height, width = image.shape[:2]
    rx, ry = len(row_kernel) // 2, len(column_kernel) // 2
    padded = _zero_pad(image, 0, rx)
    rows_done = np.zeros(image.shape, dtype=np.float64)
    for i, weight in enumerate(row_kernel[::-1]):
        rows_done += weight * padded[:, i:i + width]
    padded = _zero_pad(rows_done, ry, 0)
    result = np.zeros(image.shape, dtype=np.float64)
    for j, weight in enumerate(column_kernel[::-1]):
        result += weight * padded[j:j + height, :]
    return result


def convolve2d(image, kernel, *, divisor=1.0):
    """True convolution with both-axis kernel flipping and zero padding."""
    validate_image_array(image)
    k = _kernel(kernel)
    if isinstance(divisor, (bool, np.bool_)) or not isinstance(divisor, Real):
        raise TypeError("Divisor must be a finite nonzero real scalar.")
    d = float(divisor)
    if not np.isfinite(d) or d == 0:
        raise ValueError("Divisor must be finite and nonzero.")
    return to_uint8(_response(image, k) / d)


def mean_blur(image, size=3):
    """Average every pixel with its n x n neighbourhood (box filter).

    The n x n box of ones is the outer product of two length-n vectors of
    ones, so it is applied separably; the integer sums are exact either way.
    """
    validate_image_array(image)
    n = _size(size)
    ones = np.ones(n, dtype=np.float64)
    return to_uint8(_separable_response(image, ones, ones) / float(n * n))


def gaussian_kernel(size=3, sigma=1.0):
    """Normalised kernel G(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)) / sum."""
    n = _size(size)
    s = _sigma(sigma)
    r = n // 2
    k = np.zeros((n, n), dtype=np.float64)
    for y in range(-r, r + 1):
        for x in range(-r, r + 1):
            k[y + r, x + r] = np.exp(-(x * x + y * y) / (2 * s * s))
    return k / np.sum(k)


def gaussian_kernel_1d(size=3, sigma=1.0):
    """Normalised 1D kernel g(x) = exp(-x^2 / (2 sigma^2)) / sum."""
    n = _size(size)
    s = _sigma(sigma)
    offsets = np.arange(n, dtype=np.float64) - n // 2
    g = np.exp(-(offsets * offsets) / (2 * s * s))
    return g / np.sum(g)


def gaussian_blur(image, size=3, sigma=1.0):
    """Gaussian smoothing using separability: G(x, y) = g(x) g(y)."""
    validate_image_array(image)
    g = gaussian_kernel_1d(size, sigma)
    return to_uint8(_separable_response(image, g, g))


def median_filter(image, size=3):
    """Replace each sample with the median of its zero-padded n x n window.

    For every output strip, the n*n shifted copies of the image are stacked
    and sorted along the stack axis; the middle element of each sorted column
    is the median (n*n is odd, so it is a single sample).
    """
    validate_image_array(image)
    n = _size(size)
    r = n // 2
    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else 3
    padded = _zero_pad(image, r, r, dtype=np.uint8)
    middle = (n * n) // 2
    rows_per_chunk = max(1, _MEDIAN_CHUNK_SAMPLES // (n * n * width * channels))
    result = np.empty(image.shape, dtype=np.uint8)
    for top in range(0, height, rows_per_chunk):
        bottom = min(height, top + rows_per_chunk)
        windows = np.empty((n * n, bottom - top, width) + image.shape[2:], dtype=np.uint8)
        index = 0
        for j in range(n):
            for i in range(n):
                windows[index] = padded[top + j:bottom + j, i:i + width]
                index += 1
        windows.sort(axis=0)
        result[top:bottom] = windows[middle]
    return result


def sharpen(image):
    return convolve2d(image, SHARPEN)


def edge_detection(image):
    """Sobel gradient magnitude sqrt(Gx^2 + Gy^2)."""
    validate_image_array(image)
    gx = _response(image, SOBEL_X)
    gy = _response(image, SOBEL_Y)
    return to_uint8(np.sqrt(gx * gx + gy * gy))


def emboss(image):
    """Directional relief: zero-sum emboss kernel response plus a 128 bias."""
    validate_image_array(image)
    return to_uint8(_response(image, EMBOSS) + EMBOSS_BIAS)
