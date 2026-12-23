"""Download and verify CDC/NCHS NHIS Sample Adult CSV files (2019–2024)."""

from __future__ import annotations

import sys

from data_mining.download import main_nhis

if __name__ == "__main__":
    sys.exit(main_nhis())
