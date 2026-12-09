"""Main Tkinter window of the DSP Image Processing Studio."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from core.image_manager import ImageStateManager
from ui.controls import OperationPanel
from ui.image_viewer import ImageViewer
from ui.integration import dispatch_operation
from ui.visualization_panel import VisualizationPanel


CATEGORIES = (
    ("Point Operations", "Brightness, contrast, negative, gamma, and threshold controls."),
    ("Spatial Filtering", "Mean, Gaussian, median, sharpen, edge, and emboss controls."),
    ("Histogram Processing", "Histogram display, equalization, and contrast controls."),
    ("Frequency Domain", "Magnitude spectrum and ideal low/high-pass filters."),
    ("Geometric", "Translation, scaling, rotation, and interpolation controls."),
)


class StudioApplication:
    """Own GUI presentation and the image-editing session state."""

    def __init__(self, root: tk.Tk, *, dialogs=filedialog, messages=messagebox):
        self.root = root
        self.dialogs = dialogs
        self.messages = messages
        self.state = ImageStateManager()
        self.status = tk.StringVar(value="Ready — open an image to begin.")
        self.history = tk.StringVar(value="No operations yet.")
        self._history_entries = []
        self.last_signed_result = None
        self.last_processing_seconds = None
        self._busy = False
        self._close_requested = False
        self._build()
        self._update_actions()

    def _build(self) -> None:
        self.root.title("DSP Image Processing Studio")
        self.root.geometry("1180x720")
        self.root.minsize(880, 560)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        shell = ttk.Frame(self.root, padding=10)
        shell.pack(fill="both", expand=True)
        shell.columnconfigure(1, weight=1)
        shell.rowconfigure(1, weight=1)
        header = ttk.Frame(shell)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(header, text="DSP Image Processing Studio", font=("Segoe UI", 18, "bold")).pack(side="left")
        ttk.Label(header, text="Image processing implemented from scratch", foreground="#4b5563").pack(side="left", padx=16)
        self.open_button = ttk.Button(header, text="Open Image", command=self.open_image)
        self.open_button.pack(side="right", padx=(6, 0))
        self.save_button = ttk.Button(header, text="Save As…", command=self.save_as)
        self.save_button.pack(side="right", padx=(6, 0))
        self.reset_button = ttk.Button(header, text="Reset", command=self.reset)
        self.reset_button.pack(side="right", padx=(6, 0))
        self.undo_button = ttk.Button(header, text="Undo", command=self.undo)
        self.undo_button.pack(side="right")
        navigation = ttk.Frame(shell, padding=(0, 0, 10, 0))
        navigation.grid(row=1, column=0, sticky="ns")
        ttk.Label(navigation, text="Operation Categories", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
        self.notebook = ttk.Notebook(navigation, width=290, height=460)
        self.notebook.pack(fill="both", expand=True)
        self.operation_panels = []
        for title, description in CATEGORIES:
            page = ttk.Frame(self.notebook, padding=8)
            panel = OperationPanel(page, title, description, self._execute_request, self._current_image_context)
            panel.pack(fill="both", expand=True)
            self.notebook.add(page, text=title.split()[0])
            self.operation_panels.append(panel)
        history_box = ttk.LabelFrame(navigation, text="Operation History", padding=8)
        history_box.pack(fill="x", pady=(8, 0))
        ttk.Label(history_box, textvariable=self.history, wraplength=260).pack(anchor="w")
        content = ttk.Panedwindow(shell, orient="vertical")
        content.grid(row=1, column=1, sticky="nsew")
        workspace = ttk.Panedwindow(content, orient="horizontal")
        self.original_view = ImageViewer(workspace, "Original")
        self.processed_view = ImageViewer(workspace, "Processed")
        workspace.add(self.original_view, weight=1)
        workspace.add(self.processed_view, weight=1)
        self.visualization = VisualizationPanel(content)
        content.add(workspace, weight=3)
        content.add(self.visualization, weight=2)
        ttk.Label(shell, textvariable=self.status, anchor="w", relief="sunken", padding=(8, 4)).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))

    def _current_image_context(self):
        """Return current canonical data, never preview dimensions or stale original data."""
        return self.state.current if self.state.has_image else None

    def _set_busy(self, busy: bool, text: str | None = None) -> None:
        self._busy = busy
        self.open_button.configure(state="disabled" if busy else "normal")
        if busy:
            # Block every other action until the running one finishes.
            for button in (self.save_button, self.reset_button, self.undo_button):
                button.configure(state="disabled")
            for panel in self.operation_panels:
                panel.set_enabled(False)
        try:
            self.root.configure(cursor="watch" if busy else "")
        except tk.TclError:
            pass
        if text:
            self.status.set(text)
        self.root.update_idletasks()
        if not busy:
            self._update_actions()

    def _run_in_background(self, function):
        """Run ``function`` in a worker thread while the window keeps repainting.

        The call still returns the result (or raises the error) synchronously,
        so callers and tests see the same behaviour as a direct call.  NumPy
        releases the GIL during large array operations, which lets Tk redraw
        the window instead of freezing on big images.
        """
        outcome = {}

        def work():
            try:
                outcome["value"] = function()
            except BaseException as exc:  # re-raised in the GUI thread
                outcome["error"] = exc

        worker = threading.Thread(target=work, name="dsp-operation", daemon=True)
        worker.start()
        worker.join(0.05)
        while worker.is_alive():
            try:
                self.root.update()
            except tk.TclError:
                pass
            worker.join(0.03)
        if "error" in outcome:
            raise outcome["error"]
        return outcome["value"]

    def _update_actions(self) -> None:
        loaded = self.state.has_image
        self.save_button.configure(state="normal" if loaded else "disabled")
        self.reset_button.configure(state="normal" if loaded else "disabled")
        self.undo_button.configure(state="normal" if loaded and self.state.history_length else "disabled")
        for panel in self.operation_panels:
            panel.set_enabled(loaded)

    def _show_visualization(self, kind, data) -> None:
        if kind == "histogram":
            self.visualization.show_histogram(data)
        elif kind == "spectrum":
            self.visualization.show_spectrum(data)
        elif kind is None:
            self.visualization.clear()

    def _render_current(self) -> None:
        current = self.state.current
        if current is not None:
            self.processed_view.show(current)

    def _refresh_history(self) -> None:
        texts = [text for text, _undoable in self._history_entries]
        self.history.set("\n".join(texts[-4:]) if texts else "No operations yet.")

    def _record_history(self, request, elapsed, policy=None, *, changed_image=True, note=None) -> None:
        parameters = ", ".join(f"{key}={value}" for key, value in request["parameters"].items()) or "no parameters"
        entry = f"{request['operation']} ({parameters}) — {elapsed * 1000:.3f} ms"
        if note:
            entry += f" — {note}"
        if policy:
            entry += " — signed display mapping"
        if not changed_image:
            entry += " — view only"
        # Only entries that changed the image correspond to an undo snapshot.
        self._history_entries.append((entry, changed_image))
        self._refresh_history()

    def _execute_request(self, request) -> None:
        """Run one validated operation atomically against the current image."""
        self._set_busy(True, "Processing operation…")
        try:
            current = self.state.current
            if current is None:
                raise RuntimeError("Load an image before applying an operation.")
            outcome = self._run_in_background(lambda: dispatch_operation(request, current))
            if outcome.image is not None:
                self.state.apply_result(outcome.image)
                self._render_current()
            self._show_visualization(outcome.visualization, outcome.visualization_data)
            self.last_signed_result = None if outcome.signed_result is None else outcome.signed_result.copy()
            self.last_processing_seconds = outcome.elapsed_seconds
            self._record_history(
                request, outcome.elapsed_seconds, outcome.display_policy,
                changed_image=outcome.image is not None, note=outcome.note,
            )
            message = f"Completed {request['operation']} in {outcome.elapsed_seconds * 1000:.3f} ms."
            if outcome.note:
                message += f" ({outcome.note})"
            self.status.set(message)
        except Exception as exc:
            self.status.set(f"{request['operation']} failed: {exc}")
            raise
        finally:
            self._set_busy(False)
            self._finish_pending_close()

    def run_controlled(self, callback) -> None:
        """Run a callback while the window shows its busy state."""
        self._set_busy(True, "Working…")
        try:
            callback()
            self.status.set("Controlled callback completed.")
        except Exception as exc:
            self.status.set(f"Controlled callback failed: {exc}")
            raise
        finally:
            self._set_busy(False)

    def open_image(self) -> None:
        path = self.dialogs.askopenfilename(title="Open Image", filetypes=(("Supported images", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")))
        if not path:
            self.status.set("Open cancelled.")
            return
        self._set_busy(True, "Loading image…")
        try:
            image = self.state.load(path)
            self.original_view.show(image)
            self.processed_view.show(image)
            self._history_entries.clear()
            self.history.set("New image loaded; no operations yet.")
            self.visualization.clear()
            self.last_signed_result = None
            self.last_processing_seconds = None
            self.status.set(f"Loaded {Path(path).name} — {image.shape[1]}×{image.shape[0]}.")
        except Exception as exc:
            self.messages.showerror("Open Image", str(exc), parent=self.root)
            self.status.set("Image could not be opened; the previous session was preserved.")
        finally:
            self._set_busy(False)

    def save_as(self) -> None:
        path = self.dialogs.asksaveasfilename(title="Save Processed Image As", defaultextension=".png", filetypes=(("PNG image", "*.png"), ("JPEG image", "*.jpg *.jpeg"), ("Bitmap", "*.bmp")))
        if not path:
            self.status.set("Save cancelled.")
            return
        try:
            saved = self.state.save_current(path, overwrite=False)
            self.status.set(f"Saved {saved.name}.")
        except FileExistsError:
            self.messages.showerror("Save Image", "The destination already exists. Choose a new filename.", parent=self.root)
            self.status.set("Save stopped to prevent an overwrite.")
        except Exception as exc:
            self.messages.showerror("Save Image", str(exc), parent=self.root)
            self.status.set("Image could not be saved.")

    def undo(self) -> None:
        try:
            self.processed_view.show(self.state.undo())
            # Drop view-only entries recorded after the last image change, then
            # the entry of the change that was just undone.
            while self._history_entries and not self._history_entries[-1][1]:
                self._history_entries.pop()
            if self._history_entries:
                self._history_entries.pop()
            self._refresh_history()
            self.visualization.clear()
            self.last_signed_result = None
            self.status.set("Last processed state restored.")
        except RuntimeError as exc:
            self.status.set(str(exc))
        self._update_actions()

    def reset(self) -> None:
        try:
            self.processed_view.show(self.state.reset())
            self._history_entries.append(("reset to original", True))
            self.history.set("Reset to original image.")
            self.visualization.clear()
            self.last_signed_result = None
            self.status.set("Processed preview reset to the original.")
        except RuntimeError as exc:
            self.status.set(str(exc))
        self._update_actions()

    def _finish_pending_close(self) -> None:
        if self._close_requested:
            self._close_requested = False
            self.close()

    def close(self) -> None:
        if self._busy:
            # Closing mid-operation would destroy widgets the result is about
            # to update; close as soon as the operation finishes instead.
            self._close_requested = True
            self.status.set("Closing after the current operation finishes…")
            return
        self.visualization.close()
        self.root.destroy()


def create_studio_window() -> tuple[tk.Tk, StudioApplication]:
    root = tk.Tk()
    return root, StudioApplication(root)


def create_foundation_window() -> tk.Tk:
    """Backward-compatible entry point retained for earlier tests."""
    root, _application = create_studio_window()
    return root
