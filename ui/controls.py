"""Validated operation controls that send requests to the dispatcher."""

import math, tkinter as tk
from dataclasses import dataclass
from tkinter import ttk

from core.frequency_domain import MAX_IMAGE_DIMENSION


def parse_finite_real(text, *, label="Value"):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{label} is required.")
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite.")
    return value


def parse_positive_real(text, *, label="Value"):
    value = parse_finite_real(text, label=label)
    if value <= 0:
        raise ValueError(f"{label} must be positive.")
    return value


def parse_integer(text, *, label="Value", minimum=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{label} is required.")
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be an integer.") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    return value


@dataclass(frozen=True)
class FieldSpec:
    name: str
    label: str
    kind: str = "real"
    default: str = ""
    choices: tuple = ()
    minimum: float | None = None
    maximum: float | None = None
    odd: bool = False
    exclusive_minimum: bool = False


@dataclass(frozen=True)
class OperationSpec:
    key: str
    label: str
    fields: tuple = ()


F = FieldSpec
O = OperationSpec
OPERATIONS = {
    "Point Operations": (
        O(
            "brightness",
            "Brightness",
            (F("amount", "Amount (-255..255)", default="0", minimum=-255, maximum=255),),
        ),
        O(
            "contrast",
            "Contrast",
            (F("factor", "Factor (0..4)", default="1", minimum=0, maximum=4),),
        ),
        O("negative", "Negative"),
        O("grayscale", "RGB to Grayscale"),
        O("gamma", "Gamma", (F("gamma", "Gamma (0.1..10)", default="1", minimum=0.1, maximum=10),)),
        O(
            "threshold",
            "Binary Threshold",
            (F("threshold", "Threshold (0..255)", default="128", minimum=0, maximum=255),),
        ),
    ),
    "Spatial Filtering": (
        O(
            "mean",
            "Mean Blur",
            (F("size", "Kernel size", "int", "3", minimum=1, maximum=15, odd=True),),
        ),
        O(
            "gaussian",
            "Gaussian Blur",
            (
                F("size", "Kernel size", "int", "3", minimum=1, maximum=15, odd=True),
                F("sigma", "Sigma", default="1", minimum=0, exclusive_minimum=True),
            ),
        ),
        O(
            "median",
            "Median Filter",
            (F("size", "Kernel size", "int", "3", minimum=1, maximum=15, odd=True),),
        ),
        O("sharpen", "Sharpen"),
        O("edge", "Edge Detection"),
        O("emboss", "Emboss"),
    ),
    "Histogram Processing": (
        O("histogram", "Show Histogram"),
        O("equalize", "Equalize"),
        O("stretch", "Contrast Stretch"),
    ),
    "Frequency Domain": (
        O("spectrum", "Magnitude Spectrum", (F("centered", "Centered", "bool", "true"),)),
        O("low_pass", "Ideal Low-pass", (F("cutoff", "Cutoff (>=0)", default="1", minimum=0),)),
        O("high_pass", "Ideal High-pass", (F("cutoff", "Cutoff (>=0)", default="1", minimum=0),)),
    ),
    "Geometric": (
        O(
            "translate",
            "Translate",
            (
                F("tx", "X translation", default="0"),
                F("ty", "Y translation", default="0"),
                F("interpolation", "Interpolation", "choice", "nearest", ("nearest", "bilinear")),
                F("fill", "Fill (0..255)", default="0", minimum=0, maximum=255),
            ),
        ),
        O(
            "scale",
            "Scale",
            (
                F("sx", "X scale", default="1", minimum=0, exclusive_minimum=True),
                F("sy", "Y scale", default="1", minimum=0, exclusive_minimum=True),
                F("interpolation", "Interpolation", "choice", "nearest", ("nearest", "bilinear")),
                F("antialias", "Anti-alias", "bool", "false"),
                F("fill", "Fill (0..255)", default="0", minimum=0, maximum=255),
            ),
        ),
        O(
            "rotate",
            "Rotate",
            (
                F("angle", "Angle (degrees)", default="0"),
                F("interpolation", "Interpolation", "choice", "nearest", ("nearest", "bilinear")),
                F("canvas", "Canvas", "choice", "same", ("same", "fit")),
                F("fill", "Fill (0..255)", default="0", minimum=0, maximum=255),
            ),
        ),
    ),
}


def validate_request_context(request, image):
    """Validate only image-dependent Core preconditions for a GUI request."""
    category = request["category"]
    operation = request["operation"]
    if category not in {"Histogram Processing", "Frequency Domain"}:
        return request
    if image is None:
        raise ValueError("Load an image before validating this operation.")
    if getattr(image, "ndim", None) not in (2, 3):
        raise ValueError(f"{category} operations require a grayscale or RGB image.")
    height, width = image.shape[:2]
    if category == "Frequency Domain":
        if max(height, width) > MAX_IMAGE_DIMENSION:
            raise ValueError(
                f"Frequency operations require image dimensions no larger than {MAX_IMAGE_DIMENSION}×{MAX_IMAGE_DIMENSION}; use Geometric → Scale to shrink the image first."
            )
        if operation in {"low_pass", "high_pass"}:
            cutoff = request["parameters"]["cutoff"]
            maximum = math.hypot(height // 2, width // 2)
            if cutoff > maximum:
                raise ValueError(
                    f"Cutoff must be between 0 and {maximum} for the current {height}×{width} image."
                )
    return request


class ParameterField(ttk.Frame):
    def __init__(self, parent, spec):
        super().__init__(parent)
        self.spec = spec
        self.value = tk.StringVar(value=spec.default)
        ttk.Label(self, text=spec.label).grid(row=0, column=0, sticky="w", padx=(0, 8))
        if spec.kind == "choice":
            self.input = ttk.Combobox(
                self, textvariable=self.value, values=spec.choices, state="readonly", width=13
            )
        elif spec.kind == "bool":
            self.bool_value = tk.BooleanVar(value=spec.default == "true")
            self.input = ttk.Checkbutton(self, variable=self.bool_value)
        else:
            self.input = ttk.Entry(self, textvariable=self.value, width=15)
        self.input.grid(row=0, column=1, sticky="ew")
        self.columnconfigure(1, weight=1)

    def parsed(self):
        s = self.spec
        if s.kind == "bool":
            return bool(self.bool_value.get())
        if s.kind == "choice":
            value = self.value.get()
            if value not in s.choices:
                raise ValueError(f"{s.label} has an invalid choice.")
            return value
        value = (
            parse_integer(self.value.get(), label=s.label)
            if s.kind == "int"
            else parse_finite_real(self.value.get(), label=s.label)
        )
        if s.minimum is not None and s.exclusive_minimum and value <= s.minimum:
            raise ValueError(f"{s.label} must be greater than {s.minimum:g}.")
        if s.minimum is not None and not s.exclusive_minimum and value < s.minimum:
            raise ValueError(f"{s.label} must be at least {s.minimum:g}.")
        if s.maximum is not None and value > s.maximum:
            raise ValueError(f"{s.label} must be at most {s.maximum:g}.")
        if s.odd and value % 2 == 0:
            raise ValueError(f"{s.label} must be odd.")
        return value

    def set_enabled(self, enabled):
        self.input.configure(
            state=(
                ("readonly" if enabled else "disabled")
                if isinstance(self.input, ttk.Combobox)
                else ("normal" if enabled else "disabled")
            )
        )


class OperationPanel(ttk.LabelFrame):
    def __init__(self, parent, title, description, callback=None, image_provider=None):
        super().__init__(parent, text=title, padding=10)
        self.callback = callback
        self.image_provider = image_provider or (lambda: None)
        self.specs = OPERATIONS[title]
        self.message = tk.StringVar()
        ttk.Label(self, text=description, wraplength=270).pack(fill="x")
        self.selector = ttk.Combobox(self, state="readonly", values=[s.label for s in self.specs])
        self.selector.current(0)
        self.selector.pack(fill="x", pady=(8, 6))
        self.selector.bind("<<ComboboxSelected>>", self._switch)
        self.fields_box = ttk.Frame(self)
        self.fields_box.pack(fill="x")
        self.fields = {}
        self.apply_button = ttk.Button(
            self, text="Apply Operation", command=self.submit, state="disabled"
        )
        self.apply_button.pack(fill="x", pady=(8, 4))
        ttk.Label(self, textvariable=self.message, wraplength=270, foreground="#4b5563").pack(
            fill="x"
        )
        self._switch()

    @property
    def operation(self):
        return self.specs[self.selector.current()]

    def _switch(self, _event=None):
        for child in self.fields_box.winfo_children():
            child.destroy()
        self.fields = {}
        for spec in self.operation.fields:
            field = ParameterField(self.fields_box, spec)
            field.pack(fill="x", pady=2)
            self.fields[spec.name] = field
        self.message.set(
            "No parameters required." if not self.fields else "Enter the required values."
        )

    def collect_request(self):
        request = {
            "category": self.cget("text"),
            "operation": self.operation.key,
            "parameters": {n: f.parsed() for n, f in self.fields.items()},
        }
        return validate_request_context(request, self.image_provider())

    def submit(self):
        try:
            request = self.collect_request()
            if self.callback:
                self.callback(request)
            self.message.set("Operation completed successfully.")
            return request
        except Exception as exc:
            self.message.set(str(exc))
            return None

    def set_enabled(self, enabled):
        self.selector.configure(state="readonly" if enabled else "disabled")
        self.apply_button.configure(state="normal" if enabled else "disabled")
        for field in self.fields.values():
            field.set_enabled(enabled)
