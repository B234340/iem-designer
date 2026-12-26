"""Allow running the app via `python -m iem_designer`."""

from .ui.app import main

if __name__ == "__main__":
    raise SystemExit(main())
