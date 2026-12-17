import math
import tkinter as tk

import numpy as np
import pytest

from core.frequency_domain import signed_frequency_display
from core.histogram import histogram_equalization
from core.point_operations import adjust_brightness, rgb_to_grayscale
from core.spatial_filters import gaussian_blur
from ui.integration import dispatch_operation
from ui.main_window import StudioApplication


@pytest.fixture(scope="module")
def integrated_app(new_tk_root):
    root = new_tk_root()
    root.withdraw()
    app = StudioApplication(root)
    root.update_idletasks()
    yield root, app
    try:
        if root.winfo_exists():
            app.close()
    except tk.TclError:
        pass


def load_array(app, image):
    app.state._original = image.copy()
    app.state._current = image.copy()
    app.state._history.clear()
    app._history_entries.clear()
    app.original_view.show(image)
    app.processed_view.show(image)
    app._update_actions()


def select(panel, key):
    for index, spec in enumerate(panel.specs):
        if spec.key == key:
            panel.selector.current(index)
            panel._switch()
            return
    raise AssertionError(key)


OPERATIONS = [
    (0, "brightness"), (0, "contrast"), (0, "negative"), (0, "grayscale"),
    (0, "gamma"), (0, "threshold"), (1, "mean"), (1, "gaussian"),
    (1, "median"), (1, "sharpen"), (1, "edge"), (1, "emboss"),
    (2, "histogram"), (2, "equalize"), (2, "stretch"), (3, "spectrum"),
    (3, "low_pass"), (3, "high_pass"), (4, "translate"), (4, "scale"),
    (4, "rotate"),
]


@pytest.mark.parametrize("panel_index,operation", OPERATIONS)
def test_every_operation_dispatches_through_actual_tk_callback(integrated_app, panel_index, operation):
    root, app = integrated_app
    image = np.arange(48, dtype=np.uint8).reshape(6, 8)
    if panel_index not in (2, 3):
        image = np.dstack((image, image, image))
    load_array(app, image)
    panel = app.operation_panels[panel_index]
    select(panel, operation)
    request = panel.submit()
    root.update_idletasks()
    assert request is not None
    assert operation in app.history.get()
    assert app.last_processing_seconds is not None and app.last_processing_seconds >= 0
    assert str(app.open_button.cget("state")) == "normal"


def test_point_then_spatial_chain_uses_current_image(integrated_app):
    _root, app = integrated_app
    source = np.arange(25, dtype=np.uint8).reshape(5, 5)
    load_array(app, source)
    point, spatial = app.operation_panels[:2]
    select(point, "brightness")
    point.fields["amount"].value.set("10")
    assert point.submit() is not None
    select(spatial, "gaussian")
    spatial.fields["size"].value.set("3")
    spatial.fields["sigma"].value.set("1")
    assert spatial.submit() is not None
    expected = gaussian_blur(adjust_brightness(source, 10), size=3, sigma=1)
    assert np.array_equal(app.state.current, expected)
    assert np.array_equal(app.state.original, source)


def test_grayscale_then_equalize_and_undo_reset(integrated_app):
    _root, app = integrated_app
    gray = np.array([[0, 20], [100, 255]], dtype=np.uint8)
    source = np.dstack((gray, gray, gray))
    load_array(app, source)
    point, histogram = app.operation_panels[0], app.operation_panels[2]
    select(point, "grayscale")
    point.submit()
    select(histogram, "equalize")
    histogram.submit()
    expected_gray = rgb_to_grayscale(source)
    assert np.array_equal(app.state.current, histogram_equalization(expected_gray))
    app.undo()
    assert np.array_equal(app.state.current, expected_gray)
    app.reset()
    assert np.array_equal(app.state.current, source)
    assert app.visualization.mode == "empty"


def test_geometry_changes_current_cutoff_context(integrated_app):
    _root, app = integrated_app
    source = np.arange(16, dtype=np.uint8).reshape(4, 4)
    load_array(app, source)
    geometric, frequency = app.operation_panels[4], app.operation_panels[3]
    select(geometric, "scale")
    geometric.fields["sx"].value.set("2")
    geometric.fields["sy"].value.set("2")
    geometric.submit()
    assert app.state.current.shape == (8, 8)
    select(frequency, "low_pass")
    maximum = math.hypot(4, 4)
    frequency.fields["cutoff"].value.set(repr(maximum))
    assert frequency.submit() is not None
    frequency.fields["cutoff"].value.set(repr(math.nextafter(maximum, math.inf)))
    assert frequency.submit() is None


def test_signed_high_pass_policy_preserves_math_and_maps_zero(integrated_app):
    _root, app = integrated_app
    source = np.full((4, 4), 50, dtype=np.uint8)
    load_array(app, source)
    frequency = app.operation_panels[3]
    select(frequency, "high_pass")
    frequency.fields["cutoff"].value.set("0")
    assert frequency.submit() is not None
    assert app.last_signed_result is not None
    assert np.array_equal(app.state.current, signed_frequency_display(app.last_signed_result))
    assert "signed display mapping" in app.history.get()


def test_display_only_operations_do_not_create_undo_state(integrated_app):
    _root, app = integrated_app
    source = np.arange(16, dtype=np.uint8).reshape(4, 4)
    load_array(app, source)
    for panel, key in ((app.operation_panels[2], "histogram"), (app.operation_panels[3], "spectrum")):
        select(panel, key)
        assert panel.submit() is not None
    assert app.state.history_length == 0
    assert np.array_equal(app.state.current, source)
    assert app.visualization.mode == "spectrum"


def test_failed_dispatch_is_transactional_and_restores_controls(integrated_app, monkeypatch):
    _root, app = integrated_app
    source = np.arange(9, dtype=np.uint8).reshape(3, 3)
    load_array(app, source)
    before_history = app.state.history_length
    def fail(_request, _image):
        raise RuntimeError("controlled integration failure")
    monkeypatch.setattr("ui.main_window.dispatch_operation", fail)
    panel = app.operation_panels[0]
    select(panel, "negative")
    assert panel.submit() is None
    assert np.array_equal(app.state.current, source)
    assert app.state.history_length == before_history
    assert str(app.open_button.cget("state")) == "normal"
    assert "controlled integration failure" in panel.message.get()


def test_dispatch_matches_independent_core_oracles():
    source = np.arange(25, dtype=np.uint8).reshape(5, 5)
    brightness = {"category": "Point Operations", "operation": "brightness", "parameters": {"amount": 7.5}}
    gaussian = {"category": "Spatial Filtering", "operation": "gaussian", "parameters": {"size": 3, "sigma": 1.25}}
    assert np.array_equal(dispatch_operation(brightness, source).image, adjust_brightness(source, 7.5))
    assert np.array_equal(dispatch_operation(gaussian, source).image, gaussian_blur(source, size=3, sigma=1.25))


def test_repeated_updates_and_shutdown_lifecycle(integrated_app):
    root, app = integrated_app
    source = np.arange(16, dtype=np.uint8).reshape(4, 4)
    load_array(app, source)
    panel = app.operation_panels[0]
    select(panel, "negative")
    for _ in range(20):
        assert panel.submit() is not None
        root.update_idletasks()
    assert app.state.history_length == app.state.history_limit
    assert app.processed_view.has_image
