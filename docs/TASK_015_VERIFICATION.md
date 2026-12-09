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

Claude's recovered `improvements` branch contains two commits on top of the
approved release. Neither commit contains the demo video or any of the six
named sample images. The recovered binary-safe Git diff therefore could not
restore files that were never tracked in that branch.

Not found in the project, recovered patch, local Claude data, Codex attachment
cache, Downloads, Desktop, or OneDrive:

- `DSP-Image-Processing-Studio-demo.mp4`
- `coffee.png`
- `cat.png`
- `low_contrast.png`
- `salt_pepper_noise.png`
- `hubble_512.png`
- `small_rocket.png`

The owner reports that the video was uploaded to a ChatGPT conversation, but
that conversation's binary attachment is not exposed to this Codex chat or its
attachment API. Reattaching the original file to this chat is the minimum
manual action needed to include and review it. The six sample images likewise
need their original bytes or authoritative download sources; substitutes were
not fabricated.

## Clean Windows limitation

This host has no Windows Sandbox executable, registered VirtualBox VM, or
Windows container engine. Running with Python removed from `PATH` is useful
packaging evidence but is not represented as a genuinely clean-Windows test.
That requirement remains pending a separate clean Windows VM without Python or
external packages.
