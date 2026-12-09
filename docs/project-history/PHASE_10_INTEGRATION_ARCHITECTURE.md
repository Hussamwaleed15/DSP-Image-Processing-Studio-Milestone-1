# Phase 10 Integration Architecture

Phase 10 connects five approved categories through `ui/integration.py`. `OperationPanel` produces a validated request; `StudioApplication` takes an independent copy of the current canonical image; the dispatcher calls exactly one approved Core function; only a completely calculated canonical `uint8` result is committed through `ImageStateManager.apply_result`. Display-only histogram and spectrum requests never create undo states.

The state lifecycle is: load creates independent original/current arrays; each successful mutating operation consumes current and pushes the prior current image; Undo restores the previous image; Reset pushes current and restores original; a new load clears history, signed metadata, and visualization. Preview resizing uses copies and never affects processing dimensions.

Mathematical and display results are distinct for high-pass filtering. The signed `float64` reconstruction is retained in `last_signed_result`; `signed_frequency_display` creates the canonical/display image with zero at 128. This policy is labeled in history. Complex spectra are retained only while calculating the embedded magnitude visualization.

The five algorithm categories and their equations remain the approved academic Core. Dispatch, transactions, UI lifecycle, timing, file dialogs, and history labels are additional software-engineering knowledge needed to turn those algorithms into an application; they do not change the course mathematics or claim FFT coverage.

