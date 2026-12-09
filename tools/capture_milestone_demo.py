"""Generate original synthetic samples and capture a scripted GUI walkthrough."""
import ctypes
from pathlib import Path
import sys
import time
import tkinter as tk

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from ui.main_window import StudioApplication

samples = PROJECT / "samples"
samples.mkdir(exist_ok=True)
frames = Path(sys.argv[1]).resolve()
frames.mkdir(exist_ok=True)

y, x = np.indices((256, 256))
rng = np.random.default_rng(15)
chart = 25 + 200 * (((x // 32) + (y // 32)) % 2)
noisy = chart.copy()
noise = rng.random(chart.shape)
noisy[noise < .04] = 0
noisy[noise > .96] = 255
images = {
    "color_wheel.png": np.stack([128 + 110 * np.cos(np.arctan2(y-128, x-128) + phase)
                                 for phase in (0, 2.1, 4.2)], axis=-1),
    "checkerboard.png": chart,
    "low_contrast.png": 115 + 8 * np.sin(x / 18) + 9 * np.cos(y / 23),
    "salt_pepper_noise.png": noisy,
    "frequency_grating.png": 128 + 60 * np.sin(x * np.pi / 16) + 52 * np.cos(y * np.pi / 4),
    "geometry_target.png": np.where((x > 45) & (x < 95) & (y > 40) & (y < 200), 235,
                                    np.where((x-155)**2 + (y-160)**2 < 40**2, 155, 25)),
}
for name, pixels in images.items():
    Image.fromarray(pixels.astype(np.uint8)).save(samples / name)
Image.open(samples / "color_wheel.png").save(frames / "input.jpeg")
Image.open(samples / "geometry_target.png").convert("RGB").save(frames / "input.bmp")


class Dialogs:
    source = ""
    destination = str(frames / "saved.bmp")

    @classmethod
    def askopenfilename(cls, **_):
        return cls.source

    @classmethod
    def asksaveasfilename(cls, **_):
        return cls.destination


ctypes.windll.user32.SetProcessDPIAware()
root = tk.Tk()
studio = StudioApplication(root, dialogs=Dialogs)
root.geometry("1180x660+12+35")
root.attributes("-topmost", True)
font = ImageFont.truetype("arial.ttf", 24)


def capture(index, caption):
    root.update()
    root.lift()
    root.update()
    x, y = root.winfo_rootx(), root.winfo_rooty()
    w, h = root.winfo_width(), root.winfo_height()
    picture = Image.new("RGB", (1180, 720), "#111a29")
    picture.paste(ImageGrab.grab((x, y, x+w, y+h)), (0, 0))
    ImageDraw.Draw(picture).text((20, 675), caption, fill="white", font=font)
    picture.save(frames / f"frame-{index:02}.png")


def load(name):
    Dialogs.source = str((samples if name in images else frames) / name)
    studio.open_image()
    assert studio.state.current is not None


def apply(category, key, **parameters):
    studio.notebook.select(category)
    panel = studio.operation_panels[category]
    panel.selector.current(next(i for i, spec in enumerate(panel.specs) if spec.key == key))
    panel._switch()
    for field, value in parameters.items():
        panel.fields[field].value.set(str(value))
    assert panel.submit() is not None
    deadline = time.monotonic() + 15
    while studio._busy and time.monotonic() < deadline:
        root.update()
        time.sleep(.01)
    assert not studio._busy


try:
    load("input.jpeg")
    load("input.bmp")
    load("color_wheel.png")
    apply(0, "negative")
    capture(1, "Point operations | color_wheel.png | RGB negative")
    load("checkerboard.png")
    apply(1, "gaussian")
    capture(2, "Spatial filtering | checkerboard.png | Gaussian blur")
    load("salt_pepper_noise.png")
    apply(1, "median")
    capture(3, "Spatial filtering | salt_pepper_noise.png | Median filter")
    load("low_contrast.png")
    apply(2, "histogram")
    capture(4, "Histogram processing | low_contrast.png | Input histogram")
    apply(2, "equalize")
    capture(5, "Histogram processing | low_contrast.png | Equalization")
    load("frequency_grating.png")
    apply(3, "spectrum")
    capture(6, "Frequency domain | frequency_grating.png | Magnitude spectrum")
    load("geometry_target.png")
    apply(0, "negative")
    apply(4, "rotate", angle=30)
    studio.save_as()
    with Image.open(Dialogs.destination) as saved:
        assert np.array_equal(np.asarray(saved.convert("L")), studio.state.current)
    capture(7, "Geometry | geometry_target.png | Negative followed by rotation, saved as BMP")
finally:
    studio.close()
