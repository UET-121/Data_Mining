"""Download missing CDC/NCHS NHANES clinical XPT modules (2005–2023) and record assay specs.

Reuses existing raw XPTs in ``data/raw/nhanes/<cycle>/`` and writes:
- ``data/manifests/nhanes_clinical_v3.json`` (SHA-256 + byte sizes of all clinical V3 XPTs)
- ``data/manifests/nhanes_assay_equations_v3.json`` (verbatim CDC bridging equations + sources)
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from data_mining.config import DATA_RAW_DIR, PROJECT_ROOT
from data_mining.download import (
    DownloadError,
    http_fetch_urls,
    sha256_file,
    verify_xpt_file,
)

MANIFEST_DIR: Path = PROJECT_ROOT / "data" / "manifests"
CLINICAL_MANIFEST_PATH: Path = MANIFEST_DIR / "nhanes_clinical_v3.json"
EQUATIONS_MANIFEST_PATH: Path = MANIFEST_DIR / "nhanes_assay_equations_v3.json"

NHANES_CLINICAL_V3_FILES: dict[str, tuple[str, tuple[str, ...]]] = {
    "2005-2006": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles",
        (
            "BPX_D.xpt",
            "TCHOL_D.xpt",
            "HDL_D.xpt",
            "TRIGLY_D.xpt",
            "BIOPRO_D.xpt",
            "CBC_D.xpt",
            "SMQ_D.xpt",
            "SLQ_D.xpt",
        ),
    ),
    "2007-2008": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles",
        (
            "BPX_E.xpt",
            "TCHOL_E.xpt",
            "HDL_E.xpt",
            "TRIGLY_E.xpt",
            "BIOPRO_E.xpt",
            "CBC_E.xpt",
            "SMQ_E.xpt",
            "SLQ_E.xpt",
        ),
    ),
    "2009-2010": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles",
        (
            "BPX_F.xpt",
            "TCHOL_F.xpt",
            "HDL_F.xpt",
            "TRIGLY_F.xpt",
            "BIOPRO_F.xpt",
            "CBC_F.xpt",
            "SMQ_F.xpt",
            "SLQ_F.xpt",
        ),
    ),
    "2011-2012": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles",
        (
            "BPX_G.xpt",
            "TCHOL_G.xpt",
            "HDL_G.xpt",
            "TRIGLY_G.xpt",
            "BIOPRO_G.xpt",
            "CBC_G.xpt",
            "SMQ_G.xpt",
            "SLQ_G.xpt",
        ),
    ),
    "2013-2014": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles",
        (
            "BPX_H.xpt",
            "TCHOL_H.xpt",
            "HDL_H.xpt",
            "TRIGLY_H.xpt",
            "INS_H.xpt",
            "BIOPRO_H.xpt",
            "CBC_H.xpt",
            "SMQ_H.xpt",
            "SLQ_H.xpt",
            "FASTQX_H.xpt",
        ),
    ),
    "2015-2016": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles",
        (
            "BPX_I.xpt",
            "TCHOL_I.xpt",
            "HDL_I.xpt",
            "TRIGLY_I.xpt",
            "INS_I.xpt",
            "BIOPRO_I.xpt",
            "CBC_I.xpt",
            "SMQ_I.xpt",
            "SLQ_I.xpt",
            "FASTQX_I.xpt",
        ),
    ),
    "2017-2020": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles",
        (
            "P_BPXO.xpt",
            "P_TCHOL.xpt",
            "P_HDL.xpt",
            "P_TRIGLY.xpt",
            "P_INS.xpt",
            "P_BIOPRO.xpt",
            "P_CBC.xpt",
            "P_SMQ.xpt",
            "P_SLQ.xpt",
            "P_FASTQX.xpt",
        ),
    ),
    "2021-2023": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles",
        (
            "BPXO_L.xpt",
            "TCHOL_L.xpt",
            "HDL_L.xpt",
            "TRIGLY_L.xpt",
            "INS_L.xpt",
            "BIOPRO_L.xpt",
            "CBC_L.xpt",
            "SMQ_L.xpt",
            "SLQ_L.xpt",
            "FASTQX_L.xpt",
        ),
    ),
}

ASSAY_EQUATIONS_V3: dict[str, Any] = {
    "schema_version": "1.0.0",
    "verified_against_cdc_htm": True,
    "analytes": {
        "LBXGH": {
            "units": "%",
            "target_era": "unadjusted_raw_label",
            "adjustment": "none",
            "note": (
                "GHB_L (2021-2023) switched mid-cycle from Tosoh G8 to Bio-Rad D-100 "
                "(Tosoh ~2.3% higher, r=0.999, unadjusted by CDC, no per-row analyzer flag); "
                "2007-2008 also had rightward shift. Keep raw label and report 3-part sensitivity."
            ),
            "sensitivity_cutpoints": {
                "standard": [5.7, 6.5],
                "symmetric_minus_0_1": [5.6, 6.4],
                "symmetric_plus_0_1": [5.8, 6.6],
                "biorad_asymmetric": [5.57, 6.35],
                "boundary_bands": [[5.6, 5.8], [6.4, 6.6]],
            },
        },
        "LBXGLU": {
            "units": "mg/dL",
            "target_era": "Cobas_C311_C503_2015_2023",
            "sources": ["GLU_E.htm", "GLU_I.htm"],
            "equations": {
                "2005-2006": "x_modp = x + 1.148; y = 1.023 * x_modp - 0.5108",
                "2007-2012": "y = 1.023 * x - 0.5108",
                "2013-2014": "y = 1.023 * x - 0.5108  # No ModP->C501 CDC eq; run 2015+ sensitivity",
                "2015-2023": "native",
            },
        },
        "LBXGLT": {
            "units": "mg/dL",
            "target_era": "Cobas_C311_2015_2016",
            "sources": ["OGTT_E.htm", "OGTT_I.htm"],
            "equations": {
                "2005-2006": "x_modp = x + 1.148; y = 1.023 * x_modp - 0.5108",
                "2007-2014": "y = 1.023 * x - 0.5108",
                "2015-2016": "native",
            },
        },
        "LBXIN": {
            "units": "uU/mL",
            "target_era": "Tosoh_AIA900_2013_2023",
            "sources": ["GLU_F.htm", "GLU_G.htm", "INS_H.htm"],
            "equations": {
                "2005-2010": (
                    "x_roche = 0.8868 * x + 0.0011 * x**2 - 0.0744; "
                    "y = 10 ** (1.024 * log10(clip(x_roche, 1e-3, None)) - 0.0802)"
                ),
                "2011-2012": "y = 10 ** (1.024 * log10(clip(x, 1e-3, None)) - 0.0802)",
                "2013-2023": "native",
            },
        },
        "TRIGLY": {
            "units": "mg/dL",
            "units_verified_in_htm": "TRIGLY_L.htm (weighted Deming regression, mg/dL, r=0.999)",
            "target_era": "Cobas_8000_non_glycerol_blanked_2021_2023",
            "sources": ["TRIGLY_L.htm"],
            "equations": {
                "2005-2020": "LBXTLG = 12.45 + 1.022 * LBXTR",
                "2021-2023": "native (LBXTLG)",
            },
        },
        "BIOPRO": {
            "target_era": "Cobas_6000_8000_2017_2023",
            "sources": ["BIOPRO_D.htm", "P_BIOPRO.htm"],
            "equations": {
                "LBXSCR": {
                    "units": "mg/dL",
                    "2005-2006": "x_idms = -0.016 + 0.978 * x; y = 0.9515 * x_idms + 0.06608",
                    "2007-2016": "y = 0.9515 * x + 0.06608",
                    "2017-2023": "native",
                },
                "LBXSAL": {
                    "units": "g/dL",
                    "2005-2016": "y = 0.9581 * x - 0.0108",
                    "2017-2023": "native",
                },
                "LBXSASSI": {
                    "units": "U/L",
                    "2005-2016": "y = clip(0.9822 * x - 3.695, 1.0, None)",
                    "2017-2023": "native",
                },
                "LBXSATSI": {
                    "units": "U/L",
                    "2005-2016": "y = clip(0.9869 * x - 2.653, 1.0, None)",
                    "2017-2023": "native",
                },
                "LBXSBU": {
                    "units": "mg/dL",
                    "2005-2016": "y = clip(0.9992 * x - 0.4484, 1.0, None)",
                    "2017-2023": "native",
                },
                "LBXSGTSI": {
                    "units": "U/L",
                    "2005-2016": "y = clip(1.243 * x - 2.938, 1.0, None)",
                    "2017-2023": "native",
                },
                "LBXSUA": {
                    "units": "mg/dL",
                    "2005-2016": "y = clip(1.073 * x - 0.2495, 0.1, None)",
                    "2017-2023": "native",
                },
                "no_adjustment": [
                    "LBXSC3SI",
                    "LBXSCA",
                    "LBXSCLSI",
                    "LBXSKSI",
                    "LBXSNASI",
                    "LBXSPH",
                    "LBXSTB",
                    "LBXSTP",
                    "LBXSGB",
                ],
            },
        },
        "BPX_BPXO": {
            "units": "mmHg",
            "target_era": "drop_reading_1_consistent_policy",
            "note": (
                "Mercury (2005-2016) vs oscillometric Omron (2017-2023); drop reading 1 when >=2 "
                "valid readings exist and apply CDC DBP==0 rule. Residual device shift noted."
            ),
        },
    },
}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _fetch_one(cycle: str, base_url: str, filename: str, dest_root: Path) -> tuple[str, str, dict]:
    cycle_dir = dest_root / cycle
    cycle_dir.mkdir(parents=True, exist_ok=True)
    final = cycle_dir / filename
    stem = Path(filename).stem
    urls = (f"{base_url}/{stem}.xpt", f"{base_url}/{stem}.XPT")

    if final.exists() and not verify_xpt_file(final):
        status = "skipped_valid"
        source_url = urls[0]
    else:
        tmp = final.with_name(final.name + ".tmp")
        part = final.with_name(final.name + ".part")
        try:
            source_url = http_fetch_urls(urls, tmp)
            part.write_bytes(tmp.read_bytes())
            problems = verify_xpt_file(part)
            if problems:
                raise DownloadError(f"{cycle}/{filename}: " + "; ".join(problems))
            os.replace(part, final)
            status = "downloaded"
        finally:
            tmp.unlink(missing_ok=True)
            part.unlink(missing_ok=True)

    meta = {
        "file": f"{cycle}/{filename}",
        "source_url": source_url,
        "size": final.stat().st_size,
        "sha256": sha256_file(final),
        "status": status,
    }
    return cycle, filename, meta


def main() -> int:
    dest_root = DATA_RAW_DIR / "nhanes"
    tasks = [
        (cycle, base_url, filename)
        for cycle, (base_url, files) in NHANES_CLINICAL_V3_FILES.items()
        for filename in files
    ]
    print(f"[nhanes_v3] checking/downloading {len(tasks)} clinical XPT files across 8 cycles")
    cycles_out: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in NHANES_CLINICAL_V3_FILES}
    n_dl = 0
    n_skip = 0
    failures: list[str] = []

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(_fetch_one, cycle, base_url, fn, dest_root): (cycle, fn)
            for cycle, base_url, fn in tasks
        }
        for fut in as_completed(futs):
            cycle, fn = futs[fut]
            try:
                c_out, fn_out, meta = fut.result()
                st = meta.pop("status")
                cycles_out[c_out][fn_out] = meta
                if st == "downloaded":
                    n_dl += 1
                else:
                    n_skip += 1
            except (DownloadError, OSError) as exc:
                failures.append(f"{cycle}/{fn}: {exc}")

    if failures:
        for f in sorted(failures):
            print(f"ERROR: {f}", file=sys.stderr)
        return 2

    manifest = {
        "source": "nhanes_clinical_v3",
        "title": "CDC/NCHS NHANES additional clinical/lab XPT files for V3 (2005-2023)",
        "cycles": {c: dict(sorted(v.items())) for c, v in cycles_out.items()},
    }
    _write_json_atomic(CLINICAL_MANIFEST_PATH, manifest)
    _write_json_atomic(EQUATIONS_MANIFEST_PATH, ASSAY_EQUATIONS_V3)
    print(
        f"[nhanes_v3] OK: downloaded={n_dl}, skipped_valid={n_skip} -> "
        f"{CLINICAL_MANIFEST_PATH.name}, {EQUATIONS_MANIFEST_PATH.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
