"""Deterministic smoke test for source and frozen Windows builds."""

import json

import numpy as np

from core.frequency_domain import dft2, reconstruct_uint8
from core.geometric import scale
from core.histogram import compute_histogram, histogram_equalization
from core.point_operations import adjust_brightness, negative
from core.spatial_filters import mean_blur


def run_self_test() -> None:
    """Exercise every mandatory processing category and emit one JSON result."""
    source = np.array(
        [[0, 32, 64], [96, 128, 160], [192, 224, 255]], dtype=np.uint8
    )

    point = negative(adjust_brightness(source, 10))
    spatial = mean_blur(point, 3)
    histogram = compute_histogram(spatial)
    equalized = histogram_equalization(spatial)
    spectrum = dft2(source)
    reconstructed = reconstruct_uint8(spectrum)
    geometric = scale(source, 2.0, interpolation="nearest")

    checks = {
        "point": point.shape == source.shape and point.dtype == np.uint8,
        "spatial": spatial.shape == source.shape and spatial.dtype == np.uint8,
        "histogram": int(histogram.sum()) == source.size,
        "equalization": equalized.shape == source.shape,
        "frequency_round_trip": np.array_equal(reconstructed, source),
        "geometric": geometric.shape == (6, 6),
    }
    if not all(checks.values()):
        raise RuntimeError(f"self-test failed: {checks}")

    print(json.dumps({"status": "PASS", "checks": checks}, sort_keys=True))
