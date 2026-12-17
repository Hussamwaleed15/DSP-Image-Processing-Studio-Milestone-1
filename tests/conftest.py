"""Shared test setup.

On Windows CI runners, creating several ``tk.Tk()`` roots in one process
occasionally fails with a transient ``TclError`` ("Can't find a usable
init.tcl ... couldn't read file ...: No error") even though Tcl is installed
correctly.  The next attempt succeeds, so every GUI fixture creates its root
through ``new_tk_root`` which retries that specific error a few times.
"""

import time
import tkinter as tk

import pytest

_TRANSIENT_MARKERS = ("init.tcl", "Tcl wasn't installed properly")


def _create_root(attempts=5, delay=0.2):
    last_error = None
    for attempt in range(attempts):
        try:
            return tk.Tk()
        except tk.TclError as exc:
            if not any(marker in str(exc) for marker in _TRANSIENT_MARKERS):
                raise
            last_error = exc
            time.sleep(delay * (attempt + 1))
    raise last_error


@pytest.fixture(scope="session")
def new_tk_root():
    """Return a factory that creates a Tk root, retrying transient Tcl init errors."""
    return _create_root
