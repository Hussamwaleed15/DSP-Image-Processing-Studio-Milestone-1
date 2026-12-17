# TASK-015 Verification Record

## Verified results

- Full Windows graphical regression: `481 passed`.
- Previously skipped GUI module: `6 passed` when executed directly in the live Windows desktop session.
- Source self-test: 23/23 named checks passed.
- Frozen executable self-test: 23/23 named checks passed with exit code 0.
- Dependency check: no broken requirements.
- Python bytecode compilation: passed for `main.py`, `self_test.py`, `core`, `ui`, and `tests`.

The 23 executable checks cover all 21 advertised operations (six point, six
spatial, three histogram, three frequency-domain, and three geometric), one
PNG save/load round trip, and the GUI registry containing all 21 operations.

## Media recovery findings

At the time of this verification, the recovered `improvements` branch
contained two commits on top of the approved release. Neither commit
contained the original demo video or the six named sample images, so the
recovered binary-safe Git diff could not restore those files.

The original media were not available in the inspected project, patch,
attachment cache, Downloads, Desktop, or OneDrive. The owner had reported
uploading the video elsewhere, but its original bytes were not available
to the verification environment.

This is a historical recovery record. The repository now includes a
replacement walkthrough in `demo/` and six reproducible synthetic samples
documented in `samples/README.md`. These do not establish recovery of the
original media.

## Clean Windows limitation

This host has no Windows Sandbox executable, registered VirtualBox VM, or
Windows container engine. Running with Python removed from `PATH` is useful
packaging evidence but is not represented as a genuinely clean-Windows test.
That requirement remains pending a separate clean Windows VM without Python or
external packages.
