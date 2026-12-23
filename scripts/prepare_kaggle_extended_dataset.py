"""Package staged multi-year BRFSS (2011, 2013, 2017, 2019, 2023) & NHANES Parquet files
into a compact private Kaggle dataset (datuet/brfss-v2-extended-parquet).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

from data_mining.config import DATA_PROCESSED_DIR, PROJECT_ROOT, REPORTS_DIR

KAGGLE_USERNAME = "datuet"
DATASET_SLUG = "brfss-v2-extended-parquet"
OUT_DIR = PROJECT_ROOT / "kaggle_kernels" / "extended_dataset_bundle"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def build_extended_bundle() -> Path:
    staging_dir = DATA_PROCESSED_DIR / "brfss_staging"
    nhanes_pq = DATA_PROCESSED_DIR / "nhanes" / "nhanes_adults_clean.parquet"
    ext_pq = staging_dir / "brfss_extended_clean.parquet"
    y2015_pq = staging_dir / "brfss_2015.parquet"
    audit_json = REPORTS_DIR / "v2" / "brfss_staging_audit.json"

    required = [ext_pq, y2015_pq, audit_json]
    for req in required:
        if not req.is_file():
            raise FileNotFoundError(
                f"Missing staged artifact: {req}. Run scripts/build_brfss_staging.py first."
            )

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    copied: dict[str, dict[str, object]] = {}
    files_to_pack = [ext_pq, y2015_pq, audit_json]
    if nhanes_pq.is_file():
        files_to_pack.append(nhanes_pq)
    # Also include Spark/Python Gold temporal PSI audit if present
    psi_csv = REPORTS_DIR / "v2" / "spark" / "temporal_psi.csv"
    if psi_csv.is_file():
        files_to_pack.append(psi_csv)

    for src in files_to_pack:
        dst = OUT_DIR / src.name
        shutil.copy2(src, dst)
        copied[src.name] = {
            "size_bytes": dst.stat().st_size,
            "sha256_prefix": _sha256_file(dst)[:16],
        }

    manifest = {
        "schema_version": "2.0.0",
        "title": "BRFSS V2 Extended Multi-Year (2011-2023) & NHANES Clean Parquet",
        "excluded_overlap_years_in_extended": [2015, 2021],
        "files": copied,
    }
    (OUT_DIR / "extended_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    metadata = {
        "title": "BRFSS V2 Extended Clean Parquet",
        "id": f"{KAGGLE_USERNAME}/{DATASET_SLUG}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (OUT_DIR / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    total_mb = sum(p.stat().st_size for p in OUT_DIR.iterdir()) / (1024 * 1024)
    print(f"[ext_bundle] Built at {OUT_DIR} ({total_mb:.1f} MB total)")
    print(json.dumps(manifest, indent=2))
    return OUT_DIR


if __name__ == "__main__":
    build_extended_bundle()
    sys.exit(0)
