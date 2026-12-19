"""Download and verify Track B1 raw data into data/raw/ (never committed to Git)."""

from __future__ import annotations

import sys

from data_mining.download import main

if __name__ == "__main__":
    sys.exit(main("track_b1"))
