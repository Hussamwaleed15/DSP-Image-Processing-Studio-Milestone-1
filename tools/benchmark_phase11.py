"""Deterministic Phase 11 timing and Python-allocation measurements."""
import json, platform, statistics, sys, time, tracemalloc
from pathlib import Path

import matplotlib, numpy as np
from PIL import Image, __version__ as pillow_version

# Allow running as "python tools/benchmark_phase11.py" from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.frequency_domain import dft2, frequency_filter, reconstruct_uint8
from core.geometric import rotate, scale, translate
from core.histogram import compute_histogram, histogram_equalization
from core.image_manager import load_image, save_image
from core.point_operations import adjust_brightness, rgb_to_grayscale
from core.spatial_filters import gaussian_blur


OUT = Path("artifacts/phase11")
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(12011)
gray256 = rng.integers(0, 256, (256, 256), dtype=np.uint8)
rgb256 = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
gray32 = rng.integers(0, 256, (32, 32), dtype=np.uint8)


def measure(name, fn, repetitions=7, warmups=1, metadata=None):
    for _ in range(warmups): fn()
    samples = []
    tracemalloc.start()
    for _ in range(repetitions):
        started = time.perf_counter(); fn(); samples.append(time.perf_counter() - started)
    current, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    return {"name": name, "repetitions": repetitions, "warmups": warmups,
            "min_ms": min(samples)*1000, "median_ms": statistics.median(samples)*1000,
            "max_ms": max(samples)*1000, "samples_ms": [x*1000 for x in samples],
            "python_peak_bytes": peak, "metadata": metadata or {}}


records = [
    measure("point_brightness_rgb_256", lambda: adjust_brightness(rgb256, 20), metadata={"shape": list(rgb256.shape), "amount": 20}),
    measure("point_grayscale_rgb_256", lambda: rgb_to_grayscale(rgb256), metadata={"shape": list(rgb256.shape)}),
    measure("spatial_gaussian_rgb_256_k3", lambda: gaussian_blur(rgb256, size=3, sigma=1), repetitions=5, metadata={"shape": list(rgb256.shape), "kernel": 3}),
    measure("histogram_gray_256", lambda: compute_histogram(gray256), metadata={"shape": list(gray256.shape)}),
    measure("histogram_equalize_gray_256", lambda: histogram_equalization(gray256), metadata={"shape": list(gray256.shape)}),
    measure("dft_gray_16", lambda: dft2(gray32[:16,:16]), repetitions=5, metadata={"shape": [16,16]}),
    measure("dft_gray_32_max", lambda: dft2(gray32), repetitions=3, metadata={"shape": [32,32], "maximum_supported": True}),
    measure("low_pass_gray_32", lambda: reconstruct_uint8(frequency_filter(gray32, 5, mode="low-pass")[2]), repetitions=3, metadata={"shape": [32,32], "cutoff": 5}),
    measure("high_pass_gray_32", lambda: frequency_filter(gray32, 5, mode="high-pass"), repetitions=3, metadata={"shape": [32,32], "cutoff": 5}),
    measure("translate_nearest_rgb_256", lambda: translate(rgb256, 10, -7, interpolation="nearest", fill=0), repetitions=5, metadata={"shape": list(rgb256.shape)}),
    measure("scale_bilinear_rgb_256", lambda: scale(rgb256, 1.25, 1.25, interpolation="bilinear", antialias=False, fill=0), repetitions=3, metadata={"shape": list(rgb256.shape)}),
    measure("rotate_bilinear_rgb_256", lambda: rotate(rgb256, 30, interpolation="bilinear", canvas="same", fill=0), repetitions=3, metadata={"shape": list(rgb256.shape)}),
    measure("sequential_point_spatial", lambda: gaussian_blur(adjust_brightness(rgb256, 10), size=3, sigma=1), repetitions=5, metadata={"shape": list(rgb256.shape)}),
]

source = OUT / "benchmark-source.png"; save_image(rgb256, source, overwrite=True)
records += [
    measure("load_png_rgb_256", lambda: load_image(source), metadata={"shape": list(rgb256.shape)}),
    measure("save_png_rgb_256_atomic", lambda: save_image(rgb256, OUT / "benchmark-save.png", overwrite=True), metadata={"shape": list(rgb256.shape)}),
    measure("save_jpeg_rgb_256_atomic", lambda: save_image(rgb256, OUT / "benchmark-save.jpg", overwrite=True), metadata={"shape": list(rgb256.shape)}),
    measure("save_bmp_rgb_256_atomic", lambda: save_image(rgb256, OUT / "benchmark-save.bmp", overwrite=True), metadata={"shape": list(rgb256.shape)}),
]

payload = {"environment": {"platform": platform.platform(), "processor": platform.processor(),
    "python": sys.version, "numpy": np.__version__, "pillow": pillow_version,
    "matplotlib": matplotlib.__version__, "timer": "time.perf_counter",
    "memory_scope": "tracemalloc Python allocations only; not total process RSS"}, "records": records}
(OUT / "TASK-012_RAW_BENCHMARKS.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps({r["name"]: round(r["median_ms"], 3) for r in records}, indent=2))
