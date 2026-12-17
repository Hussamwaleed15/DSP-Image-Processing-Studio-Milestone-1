import tkinter as tk

import numpy as np
import pytest
from PIL import Image

from ui.controls import parse_finite_real, parse_integer, parse_positive_real
from ui.image_viewer import make_preview_image, preview_size
from ui.main_window import CATEGORIES, StudioApplication


@pytest.mark.parametrize("shape,box,expected", [
    ((100, 200), (100, 100), (100, 50)),
    ((200, 100), (100, 100), (50, 100)),
    ((10, 20), (100, 100), (20, 10)),
    ((1, 1), (1, 1), (1, 1)),
])
def test_preview_size_preserves_aspect_and_never_enlarges(shape, box, expected):
    assert preview_size(shape, *box) == expected


@pytest.mark.parametrize("shape,box", [((0, 2), (2, 2)), ((2, 0), (2, 2)), ((2, 2), (0, 2)), ((2, 2), (2, -1))])
def test_preview_size_rejects_invalid_dimensions(shape, box):
    with pytest.raises(ValueError):
        preview_size(shape, *box)


def test_grayscale_preview_is_independent_and_preserves_source():
    source = np.arange(12, dtype=np.uint8).reshape(3, 4)
    original = source.copy()
    preview = make_preview_image(source, 2, 2)
    assert preview.mode == "L" and preview.size == (2, 2)
    assert np.array_equal(source, original)


def test_rgb_preview_and_no_upscale():
    source = np.zeros((3, 4, 3), dtype=np.uint8)
    preview = make_preview_image(source, 100, 100)
    assert preview.mode == "RGB" and preview.size == (4, 3)


@pytest.mark.parametrize("text,expected", [("1", 1.0), (" -2.5 ", -2.5), ("3e2", 300.0)])
def test_parse_finite_real(text, expected):
    assert parse_finite_real(text) == expected


@pytest.mark.parametrize("text", ["", " ", "abc", "nan", "inf", "-inf"])
def test_parse_finite_real_rejects_invalid(text):
    with pytest.raises(ValueError):
        parse_finite_real(text, label="Angle")


def test_positive_real_and_integer_validation():
    assert parse_positive_real("0.25") == .25
    assert parse_integer("5", minimum=3) == 5
    for text in ("0", "-1"):
        with pytest.raises(ValueError):
            parse_positive_real(text)
    with pytest.raises(ValueError):
        parse_integer("2", minimum=3)
    with pytest.raises(ValueError):
        parse_integer("2.5")


class FakeDialogs:
    open_path = ""
    save_path = ""

    @classmethod
    def askopenfilename(cls, **_kwargs):
        return cls.open_path

    @classmethod
    def asksaveasfilename(cls, **_kwargs):
        return cls.save_path


class FakeMessages:
    errors = []

    @classmethod
    def showerror(cls, title, message, **_kwargs):
        cls.errors.append((title, message))


@pytest.fixture
def gui(new_tk_root):
    try:
        root = new_tk_root()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    FakeDialogs.open_path = ""
    FakeDialogs.save_path = ""
    FakeMessages.errors = []
    app = StudioApplication(root, dialogs=FakeDialogs, messages=FakeMessages)
    root.update_idletasks()
    yield root, app
    try:
        if root.winfo_exists():
            root.destroy()
    except tk.TclError:
        pass


def test_gui_smoke_and_local_behaviors(gui, tmp_path):
    root, app = gui
    assert root.title() == "DSP Image Processing Studio"
    assert len(app.operation_panels) == len(CATEGORIES) == 5
    assert str(app.save_button["state"]) == "disabled"
    assert not app.original_view.has_image and not app.processed_view.has_image
    app.open_image()
    assert app.status.get() == "Open cancelled."
    app.save_as()
    assert app.status.get() == "Save cancelled."
    for mode in ("L", "RGB"):
        array = np.arange(24, dtype=np.uint8).reshape(4, 6)
        if mode == "RGB":
            array = np.dstack((array, array, array))
        path = tmp_path / f"sample-{mode}.png"
        Image.fromarray(array, mode=mode).save(path)
        FakeDialogs.open_path = str(path)
        app.open_image()
        root.update()
        assert app.original_view.has_image and app.processed_view.has_image
        assert np.array_equal(app.state.current, array)
    before = app.state.current
    FakeDialogs.open_path = str(tmp_path / "missing.png")
    app.open_image()
    assert FakeMessages.errors and np.array_equal(app.state.current, before)
    target = tmp_path / "result.png"
    FakeDialogs.save_path = str(target)
    app.save_as()
    assert target.exists()
    app.save_as()
    assert "prevent an overwrite" in app.status.get()
    app.state._original = np.zeros((2, 2), dtype=np.uint8)
    app.state._current = np.ones((2, 2), dtype=np.uint8)
    app.reset()
    assert app.state.history_length == 1
    assert str(app.undo_button["state"]) == "normal"
    app.close()
    with pytest.raises(tk.TclError):
        root.winfo_exists()
