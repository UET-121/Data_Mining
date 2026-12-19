"""Download and verify Track A raw data into data/raw/ (never committed to Git)."""

from __future__ import annotations

import sys

from data_mining.download import main

if __name__ == "__main__":
    sys.exit(main("track_a"))
