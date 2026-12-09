"""From-scratch inverse-mapped geometric transformations."""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np

from core.image_manager import to_uint8, validate_image_array
from core.spatial_filters import gaussian_blur


def _real(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a finite real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite.")
    return result


def _interpolation(value):
    if value not in {"nearest", "bilinear"}:
        raise ValueError("Interpolation must be 'nearest' or 'bilinear'.")
    return value


def _fill(image, value):
    if image.ndim == 2:
        values = [value]
    else:
        values = list(value) if isinstance(value, (tuple, list)) else [value] * 3
        if len(values) != 3:
            raise ValueError("RGB fill must contain exactly three values.")
    converted = []
    for item in values:
        number = _real(item, "Fill value")
        if number < 0 or number > 255:
            raise ValueError("Fill values must lie between 0 and 255.")
        converted.append(number)
    return np.array(converted[0] if image.ndim == 2 else converted, dtype=np.float64)


def _gather(image, rows, columns, inside, fill):
    """Read image[rows, columns] where ``inside`` is true, else the fill value."""
    safe_rows = np.where(inside, rows, 0.0).astype(np.intp)
    safe_columns = np.where(inside, columns, 0.0).astype(np.intp)
    samples = image[safe_rows, safe_columns].astype(np.float64)
    if image.ndim == 3:
        return np.where(inside[..., None], samples, fill)
    return np.where(inside, samples, fill)


# Largest result a geometric transform may produce (about 10000 x 10000).
# Larger requests are refused up front instead of exhausting memory.
MAX_OUTPUT_PIXELS = 100_000_000
# Output rows are computed in strips of at most this many pixels, which keeps
# the temporary coordinate grids small even for very large images.
_STRIP_PIXELS = 1_000_000


def _check_output_size(height, width):
    if height * width > MAX_OUTPUT_PIXELS:
        raise ValueError(
            f"The result would be {width}×{height} pixels; the maximum is "
            f"{MAX_OUTPUT_PIXELS // 1_000_000} megapixels. Use a smaller factor."
        )


def _render(image, output_shape, inverse, interpolation, fill):
    """Inverse mapping: for every output pixel, find its source location.

    ``inverse`` maps output coordinates (x, y) to source coordinates.  It is
    evaluated on whole coordinate grids, one horizontal strip of output rows
    at a time, so every pixel of a strip is computed in one vectorised step.
    """
    output_height, output_width = output_shape
    _check_output_size(output_height, output_width)
    result = np.empty((output_height, output_width) + image.shape[2:], dtype=np.uint8)
    rows_per_strip = max(1, _STRIP_PIXELS // output_width)
    for top in range(0, output_height, rows_per_strip):
        bottom = min(output_height, top + rows_per_strip)
        result[top:bottom] = _render_rows(
            image, top, bottom, output_width, inverse, interpolation, fill
        )
    return result


def _render_rows(image, top, bottom, output_width, inverse, interpolation, fill):
    """Render output rows ``top``..``bottom - 1`` by inverse mapping."""
    height, width = image.shape[:2]
    out_y, out_x = np.meshgrid(
        np.arange(top, bottom, dtype=np.float64),
        np.arange(output_width, dtype=np.float64),
        indexing="ij",
    )
    source_x, source_y = inverse(out_x, out_y)
    source_x = np.broadcast_to(np.asarray(source_x, dtype=np.float64), out_x.shape)
    source_y = np.broadcast_to(np.asarray(source_y, dtype=np.float64), out_y.shape)

    if interpolation == "nearest":
        # Half-up rounding to the nearest source pixel centre.
        rows = np.floor(source_y + 0.5)
        columns = np.floor(source_x + 0.5)
        inside = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
        return to_uint8(_gather(image, rows, columns, inside, fill))

    # Bilinear: weighted average of the four surrounding pixels,
    # f = sum (1-|dy|)(1-|dx|) f(y_i, x_j); outside samples use the fill value.
    y0 = np.floor(source_y)
    x0 = np.floor(source_x)
    fy = source_y - y0
    fx = source_x - x0
    total = np.zeros(out_x.shape + image.shape[2:], dtype=np.float64)
    for rows, wy in ((y0, 1.0 - fy), (y0 + 1.0, fy)):
        for columns, wx in ((x0, 1.0 - fx), (x0 + 1.0, fx)):
            inside = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
            sample = _gather(image, rows, columns, inside, fill)
            if image.ndim == 3:
                total = total + sample * wy[..., None] * wx[..., None]
            else:
                total = total + sample * wy * wx
    return to_uint8(total)


def translate(image, tx, ty, *, interpolation="nearest", fill=0):
    """Translate on the original canvas; positive x/y move right/down."""
    validate_image_array(image); method = _interpolation(interpolation)
    dx, dy = _real(tx, "Horizontal translation"), _real(ty, "Vertical translation")
    background = _fill(image, fill)
    return _render(image, image.shape[:2], lambda x, y: (x - dx, y - dy), method, background)


def scale(image, sx, sy=None, *, interpolation="nearest", antialias=False, fill=0):
    """Scale with pixel-center inverse mapping and half-up output dimensions."""
    validate_image_array(image); method = _interpolation(interpolation)
    scale_x = _real(sx, "Horizontal scale")
    scale_y = scale_x if sy is None else _real(sy, "Vertical scale")
    if scale_x <= 0 or scale_y <= 0:
        raise ValueError("Scale factors must be positive.")
    if not isinstance(antialias, (bool, np.bool_)):
        raise TypeError("Antialias must be boolean.")
    source = image
    if antialias and (scale_x < 1.0 or scale_y < 1.0):
        minimum = min(scale_x, scale_y)
        sigma = max(0.5, 0.5 / minimum)
        size = min(15, max(3, int(math.ceil(6.0 * sigma)) | 1))
        source = gaussian_blur(image, size=size, sigma=sigma)
    height = max(1, math.floor(image.shape[0] * scale_y + 0.5))
    width = max(1, math.floor(image.shape[1] * scale_x + 0.5))
    _check_output_size(height, width)
    background = _fill(image, fill)
    return _render(source, (height, width),
                   lambda x, y: ((x + 0.5) / scale_x - 0.5, (y + 0.5) / scale_y - 0.5),
                   method, background)


def rotate(image, angle, *, interpolation="nearest", canvas="same", fill=0):
    """Rotate counter-clockwise visually in image coordinates about pixel centers."""
    validate_image_array(image); method = _interpolation(interpolation)
    degrees = _real(angle, "Angle")
    if canvas not in {"same", "fit"}:
        raise ValueError("Canvas must be 'same' or 'fit'.")
    normalized = degrees % 360.0
    quadrant = round(normalized / 90.0)
    if abs(normalized - quadrant * 90.0) < 1e-12:
        radians = quadrant * math.pi / 2.0
        cosine, sine = round(math.cos(radians)), round(math.sin(radians))
    else:
        radians = math.radians(degrees); cosine, sine = math.cos(radians), math.sin(radians)
    height, width = image.shape[:2]
    source_cx, source_cy = (width - 1) / 2.0, (height - 1) / 2.0
    if canvas == "fit":
        output_width = max(1, math.ceil(abs(width * cosine) + abs(height * sine) - 1e-12))
        output_height = max(1, math.ceil(abs(height * cosine) + abs(width * sine) - 1e-12))
    else:
        output_height, output_width = height, width
    output_cx, output_cy = (output_width - 1) / 2.0, (output_height - 1) / 2.0
    def inverse(x, y):
        dx, dy = x - output_cx, y - output_cy
        return source_cx + cosine * dx - sine * dy, source_cy + sine * dx + cosine * dy
    return _render(image, (output_height, output_width), inverse, method, _fill(image, fill))
