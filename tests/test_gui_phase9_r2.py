import math
import tkinter as tk

import numpy as np
import pytest

from core.frequency_domain import MAX_IMAGE_DIMENSION, ideal_low_pass_mask
from ui.main_window import StudioApplication


@pytest.fixture(scope="module")
def app(new_tk_root):
    try:
        root = new_tk_root()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    studio = StudioApplication(root)
    yield root, studio
    try:
        if root.winfo_exists():
            studio.close()
    except tk.TclError:
        pass


def load_current(studio, shape, *, rgb=False):
    image = np.zeros(shape + ((3,) if rgb else ()), dtype=np.uint8)
    studio.state._original = image.copy()
    studio.state._current = image.copy()
    studio._update_actions()
    return image


def select(panel, operation):
    index = next(i for i, spec in enumerate(panel.specs) if spec.key == operation)
    panel.selector.current(index)
    panel._switch()


@pytest.mark.parametrize("operation", ["mean", "gaussian", "median"])
@pytest.mark.parametrize("size", [1, 3, 5, 7, 9, 11, 13, 15])
def test_every_approved_kernel_size_reaches_payload(app, operation, size):
    _root, studio = app
    load_current(studio, (8, 10))
    panel = studio.operation_panels[1]
    select(panel, operation)
    panel.fields["size"].value.set(str(size))
    request = panel.collect_request()
    assert request["parameters"]["size"] == size


@pytest.mark.parametrize("operation", ["mean", "gaussian", "median"])
@pytest.mark.parametrize("value", ["", "text", "1.5", "-1", "0", "2", "4", "16", "17"])
def test_invalid_kernel_sizes_are_rejected_by_actual_panel(app, operation, value):
    _root, studio = app
    load_current(studio, (8, 10))
    panel = studio.operation_panels[1]
    select(panel, operation)
    panel.fields["size"].value.set(value)
    assert panel.submit() is None


@pytest.mark.parametrize("operation", ["low_pass", "high_pass"])
@pytest.mark.parametrize("shape", [(8, 10), (7, 9), (1, 8), (9, 1), (1, 1)])
def test_cutoff_exact_core_boundaries_and_payloads(app, operation, shape):
    _root, studio = app
    load_current(studio, shape)
    panel = studio.operation_panels[3]
    select(panel, operation)
    maximum = math.hypot(shape[0] // 2, shape[1] // 2)
    for value in (0.0, maximum / 2.0, maximum):
        ideal_low_pass_mask(shape, value)  # independent Core contract oracle
        panel.fields["cutoff"].value.set(repr(value))
        request = panel.collect_request()
        assert request["parameters"]["cutoff"] == value


@pytest.mark.parametrize("operation", ["low_pass", "high_pass"])
def test_cutoff_rejects_outside_nonfinite_text_and_missing_context(app, operation):
    _root, studio = app
    panel = studio.operation_panels[3]
    select(panel, operation)
    shape = (8, 10)
    maximum = math.hypot(4, 5)
    load_current(studio, shape)
    for value in ("-0.000001", repr(math.nextafter(maximum, math.inf)), "999999", "nan", "inf", "text", ""):
        panel.fields["cutoff"].value.set(value)
        assert panel.submit() is None
    studio.state._original = None
    studio.state._current = None
    panel.fields["cutoff"].value.set("0")
    assert panel.submit() is None
    assert "Load an image" in panel.message.get()


def test_cutoff_uses_current_not_original_or_preview_dimensions(app):
    _root, studio = app
    panel = studio.operation_panels[3]
    select(panel, "low_pass")
    studio.state._original = np.zeros((32, 32), dtype=np.uint8)
    studio.state._current = np.zeros((3, 5), dtype=np.uint8)
    panel.fields["cutoff"].value.set("3")
    assert panel.submit() is None
    assert "current 3×5 image" in panel.message.get()
    studio.state._current = np.zeros((8, 10), dtype=np.uint8)
    assert panel.submit() is not None


@pytest.mark.parametrize("category_index", [2, 3])
def test_grayscale_categories_convert_rgb_automatically(app, category_index):
    _root, studio = app
    rgb = load_current(studio, (8, 10), rgb=True)
    panel = studio.operation_panels[category_index]
    select(panel, panel.specs[0].key)
    assert panel.submit() is not None
    # The first operation in both categories is view-only: the colour image
    # is analysed through its grayscale version but is not replaced.
    assert np.array_equal(studio.state.current, rgb)
    assert "grayscale" in studio.status.get()


def test_frequency_educational_dimension_limit_tracks_core(app):
    _root, studio = app
    load_current(studio, (MAX_IMAGE_DIMENSION + 1, 2))
    panel = studio.operation_panels[3]
    select(panel, "spectrum")
    assert panel.submit() is None
    assert f"{MAX_IMAGE_DIMENSION}×{MAX_IMAGE_DIMENSION}" in panel.message.get()


def test_additional_core_contract_reconciliation(app):
    _root, studio = app
    load_current(studio, (8, 10))
    spatial = studio.operation_panels[1]
    select(spatial, "gaussian")
    spatial.fields["sigma"].value.set("1e-12")
    assert spatial.collect_request()["parameters"]["sigma"] == 1e-12
    geometric = studio.operation_panels[4]
    select(geometric, "scale")
    geometric.fields["sx"].value.set("1e-12")
    geometric.fields["sy"].value.set("2e-12")
    geometric.fields["fill"].value.set("127.5")
    request = geometric.collect_request()["parameters"]
    assert request["sx"] == 1e-12 and request["sy"] == 2e-12 and request["fill"] == 127.5

