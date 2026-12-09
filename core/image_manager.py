"""Canonical image I/O, validation, conversion, and editing-session state."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp"})


def _as_path(path: str | Path, *, label: str) -> Path:
    if not isinstance(path, (str, Path)):
        raise TypeError(f"{label} must be a string or pathlib.Path.")
    if isinstance(path, str) and not path.strip():
        raise ValueError(f"{label} cannot be empty.")
    return Path(path)


def _validate_supported_extension(path: Path) -> None:
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported image format. Use PNG, JPEG (.jpg/.jpeg), or BMP.")


def _validate_image_shape(array: np.ndarray) -> None:
    if array.ndim == 2:
        height, width = array.shape
    elif array.ndim == 3:
        height, width, channels = array.shape
        if channels != 3:
            raise ValueError("RGB images must have exactly 3 channels.")
    else:
        raise ValueError("Images must have shape (height, width) or (height, width, 3).")
    if height <= 0 or width <= 0:
        raise ValueError("Image height and width must both be positive.")


def validate_image_array(image: np.ndarray) -> None:
    """Validate, but never repair, a canonical uint8 grayscale/RGB image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")
    _validate_image_shape(image)
    if image.dtype != np.uint8:
        raise TypeError("Canonical images must use the uint8 data type.")
    if image.size and (int(image.min()) < 0 or int(image.max()) > 255):
        raise ValueError("Canonical image intensities must be between 0 and 255.")


def to_uint8(values: np.ndarray) -> np.ndarray:
    """Safely clip and half-up round a real image result to canonical uint8.

    This final-output utility must not be used prematurely on signed or complex
    intermediate values required by future filtering or frequency algorithms.
    """
    if not isinstance(values, np.ndarray):
        raise TypeError("Values must be a NumPy array.")
    _validate_image_shape(values)
    if values.dtype.kind not in "iuf":
        raise TypeError("Values must use a real numeric data type (not bool or complex).")
    numeric = values.astype(np.float64, copy=True)
    if not np.isfinite(numeric).all():
        raise ValueError("Values must not contain NaN or infinity.")
    return np.floor(np.clip(numeric, 0.0, 255.0) + 0.5).astype(np.uint8)


def _composite_rgba_on_white(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[..., :3].astype(np.uint16)
    alpha = rgba[..., 3:4].astype(np.uint16)
    return ((rgb * alpha + 255 * (255 - alpha) + 127) // 255).astype(np.uint8)


def _decode_image(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    source = _as_path(path, label="Source path")
    _validate_supported_extension(source)
    if not source.exists():
        raise FileNotFoundError(f"Image file does not exist: {source}")
    if not source.is_file():
        raise ValueError(f"Source path is not a file: {source}")
    try:
        with Image.open(source) as decoded:
            decoded.load()
            original_mode = decoded.mode
            file_format = decoded.format or source.suffix.lstrip(".").upper()
            if original_mode == "L":
                array = np.array(decoded, dtype=np.uint8, copy=True)
                normalization = "none"
            elif original_mode == "RGB":
                array = np.array(decoded, dtype=np.uint8, copy=True)
                normalization = "none"
            elif original_mode == "RGBA":
                array = _composite_rgba_on_white(np.array(decoded, dtype=np.uint8, copy=True))
                normalization = "RGBA alpha composited on white"
            elif original_mode == "P":
                if "transparency" in decoded.info:
                    rgba = np.array(decoded.convert("RGBA"), dtype=np.uint8, copy=True)
                    array = _composite_rgba_on_white(rgba)
                    normalization = "palette expanded and alpha composited on white"
                else:
                    array = np.array(decoded.convert("RGB"), dtype=np.uint8, copy=True)
                    normalization = "palette expanded to RGB"
            elif original_mode == "1":
                array = np.array(decoded.convert("L"), dtype=np.uint8, copy=True)
                normalization = "1-bit samples expanded to grayscale 0/255"
            else:
                raise ValueError(
                    f"Unsupported image mode {original_mode!r}; high-bit-depth and "
                    "non-RGB color modes are not reduced silently."
                )
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Image file is corrupted or cannot be decoded: {source}") from exc
    validate_image_array(array)
    height, width = array.shape[:2]
    metadata = {
        "format": str(file_format), "original_mode": original_mode,
        "canonical_mode": "L" if array.ndim == 2 else "RGB",
        "normalization": normalization, "width": width, "height": height,
        "channels": 1 if array.ndim == 2 else 3, "dtype": str(array.dtype),
    }
    return array, metadata


def load_image(path: str | Path) -> np.ndarray:
    """Decode a PNG/JPEG/BMP into an independent canonical image array."""
    image, _ = _decode_image(path)
    return image


def save_image(
    image: np.ndarray,
    destination: str | Path,
    *,
    source_path: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Validate and encode a canonical image; never replace its source path."""
    validate_image_array(image)
    target = _as_path(destination, label="Destination path")
    _validate_supported_extension(target)
    parent = target.parent if str(target.parent) else Path(".")
    if not parent.exists() or not parent.is_dir():
        raise ValueError(f"Destination directory does not exist: {parent}")
    resolved_target = target.resolve(strict=False)
    if source_path is not None:
        source = _as_path(source_path, label="Source path").resolve(strict=False)
        if str(resolved_target).casefold() == str(source).casefold():
            raise ValueError("Refusing to overwrite the source image; choose a new path.")
    if target.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists: {target}")
    mode = "L" if image.ndim == 2 else "RGB"
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{target.stem}.", suffix=target.suffix, dir=parent
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)
        options = {}
        if target.suffix.lower() in {".jpg", ".jpeg"}:
            # Pillow's default JPEG quality (75) visibly degrades processed
            # images; 95 keeps compression artefacts small.
            options = {"quality": 95, "subsampling": 0}
        Image.fromarray(image, mode=mode).save(temporary_path, **options)
        with temporary_path.open("r+b") as encoded:
            encoded.flush()
            os.fsync(encoded.fileno())
        os.replace(temporary_path, target)
        temporary_path = None
    except (OSError, ValueError) as exc:
        raise ValueError(f"Image could not be saved to: {target}") from exc
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
    return target


class ImageStateManager:
    """One editing session with a bounded history (10 images by default)."""

    def __init__(self, history_limit: int = 10) -> None:
        if isinstance(history_limit, bool) or not isinstance(history_limit, int):
            raise TypeError("History limit must be a positive integer.")
        if history_limit <= 0:
            raise ValueError("History limit must be a positive integer.")
        self._history_limit = history_limit
        self._original: np.ndarray | None = None
        self._current: np.ndarray | None = None
        self._source_path: Path | None = None
        self._metadata: dict[str, Any] = {}
        self._history: list[np.ndarray] = []

    @property
    def has_image(self) -> bool:
        return self._current is not None

    @property
    def original(self) -> np.ndarray | None:
        return None if self._original is None else self._original.copy()

    @property
    def current(self) -> np.ndarray | None:
        return None if self._current is None else self._current.copy()

    @property
    def source_path(self) -> Path | None:
        return self._source_path

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata.copy()

    @property
    def history_length(self) -> int:
        return len(self._history)

    @property
    def history_limit(self) -> int:
        return self._history_limit

    def load(self, path: str | Path) -> np.ndarray:
        image, metadata = _decode_image(path)
        self._original, self._current = image.copy(), image.copy()
        self._source_path = Path(path).resolve(strict=False)
        self._metadata = metadata.copy()
        self._history.clear()
        return image.copy()

    def _require_current(self) -> np.ndarray:
        if self._current is None:
            raise RuntimeError("No image is loaded.")
        return self._current

    def _remember_current(self) -> None:
        self._history.append(self._require_current().copy())
        if len(self._history) > self._history_limit:
            del self._history[0]

    def apply_result(self, result: np.ndarray) -> np.ndarray:
        self._require_current()
        validate_image_array(result)
        self._remember_current()
        self._current = result.copy()
        return self._current.copy()

    def undo(self) -> np.ndarray:
        self._require_current()
        if not self._history:
            raise RuntimeError("No undo history is available.")
        self._current = self._history.pop().copy()
        return self._current.copy()

    def reset(self) -> np.ndarray:
        self._require_current()
        assert self._original is not None
        self._remember_current()
        self._current = self._original.copy()
        return self._current.copy()

    def save_current(self, destination: str | Path, *, overwrite: bool = False) -> Path:
        return save_image(
            self._require_current(), destination,
            source_path=self._source_path, overwrite=overwrite,
        )
