"""Capture direct, unobstructed Phase 10 Tk integration evidence."""

from pathlib import Path
import sys
import tkinter as tk

import numpy as np
from PIL import Image, ImageGrab

root_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root_dir))

from ui.main_window import StudioApplication


out = root_dir / "artifacts" / "phase10"
out.mkdir(parents=True, exist_ok=True)
gray_path = out / "fixture-gray.png"
rgb_path = out / "fixture-rgb.png"
saved_path = out / "saved-current.png"
gray = np.arange(64, dtype=np.uint8).reshape(8, 8) * 4
rgb = np.dstack((gray, np.flipud(gray), np.fliplr(gray)))
Image.fromarray(gray, mode="L").save(gray_path)
Image.fromarray(rgb, mode="RGB").save(rgb_path)


class Dialogs:
    open_path = str(gray_path)
    save_path = str(saved_path)
    @classmethod
    def askopenfilename(cls, **_kwargs): return cls.open_path
    @classmethod
    def asksaveasfilename(cls, **_kwargs): return cls.save_path


class Messages:
    @classmethod
    def showerror(cls, *_args, **_kwargs): pass


root = tk.Tk()
app = StudioApplication(root, dialogs=Dialogs, messages=Messages)
root.geometry("1180x720+20+20")
root.attributes("-topmost", True)


def select(panel, key):
    for index, spec in enumerate(panel.specs):
        if spec.key == key:
            panel.selector.current(index)
            panel._switch()
            return
    raise AssertionError(key)


def shot(name):
    root.update()
    root.lift()
    root.update()
    x, y = root.winfo_rootx(), root.winfo_rooty()
    w, h = root.winfo_width(), root.winfo_height()
    ImageGrab.grab((x, y, x + w, y + h)).save(out / name)


app.open_image()
shot("01-loaded-grayscale.png")

point, spatial, histogram, frequency, geometric = app.operation_panels
app.notebook.select(0)
select(point, "brightness")
point.fields["amount"].value.set("35")
point.submit()
shot("02-point-brightness-result.png")

app.notebook.select(1)
select(spatial, "gaussian")
spatial.fields["size"].value.set("3")
spatial.fields["sigma"].value.set("1")
spatial.submit()
shot("03-spatial-gaussian-result.png")

app.notebook.select(2)
select(histogram, "equalize")
histogram.submit()
shot("04-histogram-equalization-result.png")
select(histogram, "histogram")
histogram.submit()
shot("05-embedded-histogram.png")

app.notebook.select(3)
select(frequency, "spectrum")
frequency.submit()
shot("06-embedded-spectrum.png")
select(frequency, "low_pass")
frequency.fields["cutoff"].value.set("2")
frequency.submit()
shot("07-frequency-low-pass-result.png")

app.notebook.select(4)
select(geometric, "rotate")
geometric.fields["angle"].value.set("30")
geometric.fields["canvas"].value.set("fit")
geometric.fields["interpolation"].value.set("bilinear")
geometric.submit()
shot("08-geometric-rotation-result.png")
shot("09-sequential-five-category-history.png")

app.undo()
shot("10-undo.png")
app.reset()
shot("11-reset.png")

Dialogs.save_path = str(saved_path)
app.save_as()
shot("12-successful-save.png")

Dialogs.open_path = str(rgb_path)
app.open_image()
shot("13-loaded-rgb.png")

app.notebook.select(3)
select(frequency, "low_pass")
frequency.fields["cutoff"].value.set("1")
frequency.submit()
shot("14-rgb-frequency-auto-grayscale.png")

root.attributes("-topmost", False)
app.close()
print(f"captured={len(list(out.glob('*.png')))} saved={saved_path.exists()} directory={out}")
