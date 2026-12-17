# DSP Image Processing Studio

A desktop image editor built for the Digital Signal Processing course (`DSP Projects.pdf`, Project 6, *Build Your Own Digital Image Editor Using DSP*). Every processing algorithm is implemented from scratch on NumPy arrays; libraries are used only for loading, saving, displaying, and plotting.

## Features

21 operations across the five required categories:

| Category | Operations |
|---|---|
| Point operations | Brightness, contrast, negative, RGB → grayscale, gamma correction, thresholding |
| Spatial filtering | Mean, Gaussian, median, sharpening, Sobel edge detection, emboss |
| Histogram processing | Histogram display, equalization, contrast stretching |
| Frequency domain | Magnitude spectrum, ideal low-pass, ideal high-pass (direct DFT/IDFT) |
| Geometric | Translation, scaling, rotation (nearest-neighbour or bilinear interpolation) |

Also included:

- Side-by-side original and processed views, with histogram and spectrum plots.
- Operations can be chained on the current image; the original is never modified.
- Undo (last 10 steps), reset, operation history with processing time, and safe saving to PNG, JPEG, or BMP.
- Colour images are converted to grayscale automatically for histogram and frequency operations, and the history notes when that happens.
- Processing runs in a background thread, so the window keeps repainting during long operations.

## How the algorithms are implemented

- **Convolution** is true 2D convolution (kernel flipped on both axes) with zero padding. It loops over the kernel taps and processes the whole image per tap, so a 3×3 filter is 9 vectorised multiply-adds instead of one Python iteration per pixel.
- **Mean and Gaussian blur** use kernel separability (`G(x, y) = g(x)·g(y)`): one pass along rows, then one along columns.
- **Median** gathers the k² shifted copies of each image strip, sorts them, and takes the middle value.
- **DFT** is the direct transform in matrix form, `F = W_H · f · W_W` with `W[k, n] = exp(-2πi·kn/N)`. It is not an FFT. The term-by-term 1D sums (`direct_dft`, `direct_idft`) are kept as a reference, and a test checks that both forms agree.
- **Geometric transforms** use inverse mapping evaluated on the whole output coordinate grid.

Library boundaries:

- NumPy: arrays and basic arithmetic only. No `numpy.fft`, `numpy.histogram`, or ready-made filters.
- Pillow: image input/output and display resizing only.
- Matplotlib: plotting precomputed values only.
- OpenCV, SciPy, and scikit-image are not used.

See `docs/` for the mathematics of each operation, and `docs/LIBRARY_POLICY.md` for the full rules.

## Performance

Measured on a 4000×3000 RGB image (12 MP):

| Operation | Time |
|---|---|
| Mean blur 3×3 | ≈ 1.8 s |
| Gaussian blur 7×7 (grayscale) | ≈ 1.0 s |
| Median 3×3 | ≈ 4.7 s |
| Sobel edges | ≈ 2.7 s |
| Histogram equalization (grayscale) | ≈ 0.06 s |
| Rotation 30°, bilinear | ≈ 5.9 s |

At 512×512, every spatial filter takes about 0.1 s or less. A frequency filter (DFT, mask, inverse DFT) takes about 0.2 s at 512×512 and about 1 s at 1024×1024. Images larger than 1024×1024 should be reduced with **Geometric → Scale** before frequency operations.

## Requirements

- Python 3.12 with Tkinter (included in the python.org installers on Windows and macOS; on Debian/Ubuntu install `python3-tk`)
- The packages pinned in `requirements.txt`

## Installation

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux / macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run

```bash
python main.py        # from inside the activated virtual environment
```

The private Milestone 1 release also provides a standalone Windows executable.
It does not require Python. To verify a source checkout or executable without
opening the GUI:

```powershell
python main.py --self-test
.\DSP-Image-Processing-Studio-Milestone-1.exe --self-test
```

The self-test reports 23 named checks: every one of the 21 advertised
operations, a PNG save/load round trip, and the GUI operation registry.

1. Open a PNG, JPEG, or BMP image.
2. Choose a category tab and an operation.
3. Enter the parameters and press **Apply Operation**.
4. Use **Save As…** to save the processed image.

## Tests

```bash
python -m pytest -q
```

The GUI tests need a display; on a headless Linux machine, use `xvfb-run -a python -m pytest -q`.

## Build the Windows executable

```powershell
python -m pip install -r requirements-build.txt
.\build_windows.ps1
```

The script builds `dist\DSP-Image-Processing-Studio-Milestone-1.exe` and then
runs its packaged self-test. GitHub Actions repeats the regression, build, and
self-test steps and publishes the executable as a private workflow artifact.

## Project structure

| Path | Contents |
|---|---|
| `main.py` | Application entry point |
| `core/` | Image I/O, editing state, and all processing algorithms (no GUI code) |
| `ui/` | Tkinter window, controls, operation dispatch, and visualisations |
| `tests/` | Unit, integration, GUI, and regression tests with independently calculated expected values |
| `tools/` | Benchmark, stress-test, and screenshot helpers |
| `docs/` | Mathematics, architecture, requirements traceability, and course mapping |
| `docs/project-history/` | Internal process reports kept for reference |

## Samples and demonstration

The [replacement walkthrough](demo/DSP-Image-Processing-Studio-demo.mp4)
uses every image listed in the [sample source and license notes](samples/README.md).
It shows the live Windows GUI through scripted actions and uses still captures
with captions. See the [clean Windows test checklist](docs/CLEAN_WINDOWS_TEST.md)
for the standalone build.

## Team responsibilities

The table below records the approved task allocation. The preserved Git
history identifies Hussam Waleed Elgandour as the commit author. Individual
implementation credits for the six assignments have not been independently
verified. Claude's recovered changes were integrated in the Milestone 1
baseline. Codex prepared the replacement media and executed release checks.

The team lead confirmed the following member-to-role allocation for Team T22.

| Member | Full name | Responsibility |
|---|---|---|
| 1 | ريمون عاطف وليم | Point operations: brightness, contrast, negative, RGB-to-grayscale, gamma correction, and thresholding. |
| 2 | انس عبدالفتاح حافظ | Spatial filtering and convolution: mean, Gaussian, median, sharpening, Sobel edge detection, and emboss. |
| 3 | حسام وليد صبري | Histogram processing: histogram calculation/display, equalization, and contrast stretching. |
| 4 | عمرو ايمن عبدالحليم عبدالعال | DFT/IDFT and frequency filtering: direct transforms, magnitude spectrum, and ideal low-pass/high-pass filtering. |
| 5 | محمود محمد محمود سلامه | Geometric transformations and interpolation: translation, scaling, rotation, nearest-neighbour, and bilinear interpolation. |
| 6 | شهد علي حسين | GUI, image loading/saving and state management, operation integration, undo/reset, and testing. |

## Known limitations

- Zero padding darkens image borders after blurring, and ideal (sharp-cutoff) frequency masks cause ringing. Both are expected behaviour of these textbook definitions.
- Frequency operations are limited to 1024×1024 because the direct DFT is O(N³).
- JPEG output is lossy (saved at quality 95).
- Geometric results are limited to 100 megapixels; larger scale factors are refused with a message instead of running out of memory.
