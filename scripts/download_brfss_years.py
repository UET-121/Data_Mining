"""Download and verify extended CDC BRFSS annual XPT files into data/raw/brfss/."""

from __future__ import annotations

import sys

from data_mining.download import main_brfss_years

if __name__ == "__main__":
    sys.exit(main_brfss_years())
