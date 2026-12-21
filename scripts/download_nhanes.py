"""Download and verify CDC/NCHS NHANES diabetes XPT files into data/raw/nhanes/."""

from __future__ import annotations

import sys

from data_mining.download import main_nhanes

if __name__ == "__main__":
    sys.exit(main_nhanes())
