"""Deterministic 23-check smoke test for source and frozen Windows builds."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core.frequency_domain import dft2, frequency_filter, magnitude_spectrum
from core.geometric import rotate, scale, translate
from core.histogram import compute_histogram, contrast_stretching, histogram_equalization
from core.image_manager import load_image, save_image
from core.point_operations import (
    adjust_brightness, adjust_contrast, binary_threshold, gamma_correction,
    negative, rgb_to_grayscale,
)
from core.spatial_filters import (
    edge_detection, emboss, gaussian_blur, mean_blur, median_filter, sharpen,
)
from ui.controls import OPERATIONS


def _canonical(value: np.ndarray, shape: tuple[int, ...]) -> bool:
    return value.shape == shape and value.dtype == np.uint8


def run_self_test() -> None:
    """Exercise all 21 advertised operations, image I/O, and GUI integration."""
    gray = np.array(
        [[0, 32, 64], [96, 128, 160], [192, 224, 255]], dtype=np.uint8
    )
    rgb = np.dstack((gray, np.flipud(gray), np.fliplr(gray)))
    low = frequency_filter(gray, 1.0, mode="low-pass")
    high = frequency_filter(gray, 1.0, mode="high-pass")
    checks = {
        "point_brightness": _canonical(adjust_brightness(gray, 10), gray.shape),
        "point_contrast": _canonical(adjust_contrast(gray, 1.2), gray.shape),
        "point_negative": np.array_equal(negative(gray), 255 - gray),
        "point_grayscale": _canonical(rgb_to_grayscale(rgb), gray.shape),
        "point_gamma": _canonical(gamma_correction(gray, 1.1), gray.shape),
        "point_threshold": set(np.unique(binary_threshold(gray, 128))).issubset({0, 255}),
        "spatial_mean": _canonical(mean_blur(gray, 3), gray.shape),
        "spatial_gaussian": _canonical(gaussian_blur(gray, 3, 1.0), gray.shape),
        "spatial_median": _canonical(median_filter(gray, 3), gray.shape),
        "spatial_sharpen": _canonical(sharpen(gray), gray.shape),
        "spatial_edge": _canonical(edge_detection(gray), gray.shape),
        "spatial_emboss": _canonical(emboss(gray), gray.shape),
        "histogram_counts": int(compute_histogram(gray).sum()) == gray.size,
        "histogram_equalization": _canonical(histogram_equalization(gray), gray.shape),
        "histogram_stretch": _canonical(contrast_stretching(gray), gray.shape),
        "frequency_spectrum": magnitude_spectrum(dft2(gray)).shape == gray.shape,
        "frequency_low_pass": low[1].shape == gray.shape and np.isfinite(low[3]).all(),
        "frequency_high_pass": high[1].shape == gray.shape and np.isfinite(high[3]).all(),
        "geometry_translate": _canonical(translate(gray, 1, 1), gray.shape),
        "geometry_scale": _canonical(scale(gray, 2.0), (6, 6)),
        "geometry_rotate": _canonical(rotate(gray, 90, canvas="fit"), gray.shape),
        "gui_21_operations": sum(len(specs) for specs in OPERATIONS.values()) == 21,
    }
    with TemporaryDirectory(prefix="dsp-studio-self-test-") as temporary:
        target = Path(temporary) / "roundtrip.png"
        save_image(rgb, target)
        checks["image_io_round_trip"] = np.array_equal(load_image(target), rgb)

    checks = {name: bool(result) for name, result in checks.items()}
    if len(checks) != 23:
        raise RuntimeError(f"self-test definition error: expected 23 checks, got {len(checks)}")
    if not all(checks.values()):
        raise RuntimeError(f"self-test failed: {checks}")
    print(json.dumps(
        {"status": "PASS", "check_count": len(checks), "checks": checks},
        sort_keys=True,
    ))
