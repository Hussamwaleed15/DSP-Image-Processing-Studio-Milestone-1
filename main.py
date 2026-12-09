"""Launch or self-test the DSP Image Processing Studio application."""

import argparse

from ui.main_window import create_studio_window


def parse_args() -> argparse.Namespace:
    """Parse the small command-line surface shared by source and executable builds."""
    parser = argparse.ArgumentParser(description="DSP Image Processing Studio")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run a deterministic packaged-runtime check without opening the GUI",
    )
    return parser.parse_args()


def main() -> None:
    """Run the packaged self-test or enter Tkinter's event loop."""
    if parse_args().self_test:
        from self_test import run_self_test

        run_self_test()
        return
    window, _application = create_studio_window()
    window.mainloop()


if __name__ == "__main__":
    main()
