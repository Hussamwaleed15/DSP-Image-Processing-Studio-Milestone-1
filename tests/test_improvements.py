"""Regression tests for the performance, correctness, and usability fixes."""

import tkinter as tk

import numpy as np
import pytest

from core import spatial_filters
from core.frequency_domain import (
    MAX_IMAGE_DIMENSION,
    dft2,
    dft_matrix,
    direct_dft,
    idft2,
    reconstruct_uint8,
)
from core.point_operations import negative, rgb_to_grayscale
from core.spatial_filters import emboss, median_filter
from ui.main_window import StudioApplication


# --- Frequency domain -------------------------------------------------------

def test_matrix_dft2_equals_row_then_column_defining_sums():
    image = np.random.default_rng(3).integers(0, 256, (12, 17), dtype=np.uint8)
    rows = np.array([direct_dft(row.astype(np.float64)) for row in image])
    expected = np.array([direct_dft(column) for column in rows.T]).T
    assert np.max(np.abs(dft2(image) - expected)) < 1e-9


def test_dft_matrix_inverse_is_identity():
    for n in (1, 2, 7, 64):
        product = dft_matrix(n, inverse=True) @ dft_matrix(n)
        assert np.max(np.abs(product - np.eye(n))) < 1e-12


def test_realistic_image_sizes_round_trip():
    image = np.random.default_rng(4).integers(0, 256, (240, 320), dtype=np.uint8)
    assert np.array_equal(reconstruct_uint8(dft2(image)), image)
    assert np.max(np.abs(idft2(dft2(image)).real - image)) < 1e-8


def test_dimension_limit_is_enforced():
    with pytest.raises(ValueError, match="direct-DFT limit"):
        dft2(np.zeros((MAX_IMAGE_DIMENSION + 1, 1), dtype=np.uint8))


# --- Spatial filters --------------------------------------------------------

def test_emboss_does_not_saturate_bright_flat_regions():
    flat = np.full((7, 7), 230, dtype=np.uint8)
    assert np.all(emboss(flat)[1:-1, 1:-1] == 128)


def test_median_strip_processing_matches_single_pass(monkeypatch):
    image = np.random.default_rng(5).integers(0, 256, (23, 19, 3), dtype=np.uint8)
    single_pass = median_filter(image, 5)
    monkeypatch.setattr(spatial_filters, "_MEDIAN_CHUNK_SAMPLES", 1)
    assert np.array_equal(median_filter(image, 5), single_pass)


# --- GUI history and auto-grayscale ----------------------------------------

@pytest.fixture
def studio(new_tk_root):
    root = new_tk_root()
    root.withdraw()
    app = StudioApplication(root)
    yield app
    try:
        app.close()
    except tk.TclError:
        pass


def _load(app, image):
    app.state._original = image.copy()
    app.state._current = image.copy()
    app.state._history.clear()
    app._history_entries.clear()
    app.original_view.show(image)
    app.processed_view.show(image)
    app._update_actions()


def _request(category, operation, **parameters):
    return {"category": category, "operation": operation, "parameters": parameters}


def test_view_only_operation_does_not_desynchronise_undo_history(studio):
    image = np.arange(20, dtype=np.uint8).reshape(4, 5)
    _load(studio, image)
    studio._execute_request(_request("Point Operations", "negative"))
    studio._execute_request(_request("Histogram Processing", "histogram"))
    assert np.array_equal(studio.state.current, negative(image))
    assert "view only" in studio.history.get()
    studio.undo()
    assert np.array_equal(studio.state.current, image)
    assert studio.history.get() == "No operations yet."


def test_undo_keeps_earlier_operations_listed(studio):
    image = np.arange(20, dtype=np.uint8).reshape(4, 5)
    _load(studio, image)
    studio._execute_request(_request("Point Operations", "brightness", amount=10.0))
    studio._execute_request(_request("Frequency Domain", "spectrum", centered=True))
    studio._execute_request(_request("Point Operations", "negative"))
    studio.undo()
    assert "brightness" in studio.history.get()
    assert "negative" not in studio.history.get()


def test_rgb_equalize_converts_to_grayscale_and_reports_it(studio):
    rgb = np.random.default_rng(6).integers(0, 256, (6, 7, 3), dtype=np.uint8)
    _load(studio, rgb)
    studio._execute_request(_request("Histogram Processing", "equalize"))
    assert studio.state.current.ndim == 2
    assert studio.state.current.shape == rgb_to_grayscale(rgb).shape
    assert "grayscale" in studio.history.get()
    studio.undo()
    assert np.array_equal(studio.state.current, rgb)


def test_failed_operation_updates_status(studio):
    _load(studio, np.zeros((4, 4), dtype=np.uint8))
    with pytest.raises(Exception):
        studio._execute_request(_request("Frequency Domain", "low_pass", cutoff=-1.0))
    assert "failed" in studio.status.get()


def test_slow_operation_keeps_gui_responsive_and_defers_close(studio, monkeypatch):
    import time

    import ui.main_window as main_window

    image = np.arange(20, dtype=np.uint8).reshape(4, 5)
    _load(studio, image)
    real_dispatch = main_window.dispatch_operation
    ticks = []

    def slow_dispatch(request, current):
        time.sleep(0.4)
        return real_dispatch(request, current)

    monkeypatch.setattr(main_window, "dispatch_operation", slow_dispatch)
    studio.root.after(50, lambda: ticks.append(studio._busy))
    studio.root.after(100, studio.close)  # user closes the window mid-operation
    studio._execute_request(_request("Point Operations", "negative"))
    assert ticks == [True]  # the Tk event loop kept running during the work
    assert studio._busy is False
    with pytest.raises(tk.TclError):
        studio.root.winfo_exists()  # the deferred close happened afterwards


# --- Geometric memory safety and JPEG quality --------------------------------

def test_oversized_geometric_result_is_refused_before_allocating():
    from core.geometric import scale

    image = np.zeros((64, 64), dtype=np.uint8)
    with pytest.raises(ValueError, match="megapixels"):
        scale(image, 1e9, 1.0)
    with pytest.raises(ValueError, match="megapixels"):
        scale(image, 200.0, 200.0)


def test_strip_rendering_matches_single_pass(monkeypatch):
    from core import geometric

    image = np.random.default_rng(7).integers(0, 256, (31, 23, 3), dtype=np.uint8)
    expected = [
        geometric.rotate(image, 33, interpolation="bilinear", canvas="fit", fill=(9, 99, 199)),
        geometric.scale(image, 1.7, 0.6, interpolation="nearest"),
        geometric.translate(image, 2.5, -3.25, interpolation="bilinear"),
    ]
    monkeypatch.setattr(geometric, "_STRIP_PIXELS", 1)  # one output row per strip
    actual = [
        geometric.rotate(image, 33, interpolation="bilinear", canvas="fit", fill=(9, 99, 199)),
        geometric.scale(image, 1.7, 0.6, interpolation="nearest"),
        geometric.translate(image, 2.5, -3.25, interpolation="bilinear"),
    ]
    for want, got in zip(expected, actual):
        assert np.array_equal(want, got)


def test_jpeg_is_saved_at_high_quality(tmp_path):
    from core.image_manager import load_image, save_image

    yy, xx = np.mgrid[0:64, 0:64]
    image = np.dstack([xx * 4, yy * 4, (xx + yy) * 2]).astype(np.uint8)
    path = tmp_path / "result.jpg"
    save_image(image, path)
    error = np.abs(load_image(path).astype(int) - image).mean()
    assert error < 1.0
