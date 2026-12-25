# Three-Class Diabetes Prediction (BRFSS, NHIS & NHANES — V1 → V2 → V3 → Selective Triage)

End-to-end data mining pipeline investigating three-class diabetes prediction (`0 = No Diabetes`, `1 = Prediabetes`, `2 = Diabetes`) across **self-reported surveys** (CDC BRFSS 2015–2023 up to `2.29M` rows, NHIS 2019–2024 `182,548` rows) and **ADA lab ground-truth cohorts** (NHANES 2005–2023, `54,133` adults incl. `HbA1c`, `FPG`, and `OGTT`). Includes severe class-imbalance modeling, unsupervised clustering, association rules, probability-space SHAP explainability, fairness auditing, **selective prediction / boundary triage**, cross-platform path portability (Windows + Linux), and the **GlucoLens** interactive Streamlit app.

> **Start Here — Final Synthesis:** Read the comprehensive Vietnamese report at [docs/FINAL_SYNTHESIS_REPORT.md](docs/FINAL_SYNTHESIS_REPORT.md), the compiled academic LaTeX PDF at [docs/latex/bao_cao_tieu_duong.pdf](docs/latex/bao_cao_tieu_duong.pdf) (source: [bao_cao_tieu_duong.tex](docs/latex/bao_cao_tieu_duong.tex)), and quantitative diagnostics at [docs/data_diagnostics_and_model_selection.md](docs/data_diagnostics_and_model_selection.md).

> **Medical Disclaimer:** This application is for educational and research purposes only and does not replace professional medical diagnosis.

---

## Project Structure

```text
Data_Mining/
├── .streamlit/
│   └── config.toml                   # Healthcare teal theme & top-nav configuration
├── app/
│   ├── assets/                       # GlucoLens SVG logo & page icon
│   ├── ui/                           # Modular design system (theme, content, state, components, charts, views)
│   │   └── v3_clinical.py            # V3-C clinical tab (mg/dL <-> mmol/L VN conversion, derived labs, HF auto-download)
│   └── streamlit_app.py              # GlucoLens multi-page Streamlit entrypoint
├── data/
│   ├── manifests/                    # Committable sizes + SHA-256 manifests (Tracks A/B1/B2, BRFSS, NHANES, NHIS, frozen V1/V2)
│   ├── raw/                          # Raw CSV/XPT (excluded from git)
│   └── processed/                    # Splits, BRFSS staging/Spark Gold, NHANES & NHIS Parquets (excluded from git)
├── docs/
│   ├── FINAL_SYNTHESIS_REPORT.md     # End-to-end synthesis report (V1 -> V2 -> V3 -> Selective Triage)
│   ├── HF_MODEL_CARD_V3_C.md         # Hugging Face Model Card for GlucoLens V3-C bundle (schema 3.0.0)
│   ├── latex/                        # XeLaTeX academic report (bao_cao_tieu_duong.tex / .pdf, 29 pages)
│   ├── data_diagnostics_and_model_selection.md # Cross-dataset diagnostics, model probe & Option 1 triage
│   ├── PLAN.md                       # Master 5-member project specification (v1)
│   ├── PLAN_v2.md                    # Authoritative V2 Revision 2 specification
│   ├── PLAN_v3.md                    # Clinical V3 specification (locked holdouts & serving gates)
│   ├── v2_pipeline_guide.md          # V2 guide: multi-source preprocessing, analysis process & models
│   ├── extended_data_sources.md      # Survey of non-overlapping extended data sources
│   ├── research_notes.md             # Literature review & preprocessing governance
│   └── technical_notes_unsupervised_app.md
├── scripts/                          # Reproducible CLI scripts (download, ETL, validation, diagnostics, triage, V3)
│   ├── download_track_{a,b1,b2}.py   # Track A/B1/B2 Kaggle downloaders & manifest verifiers
│   ├── download_brfss_years.py       # CDC BRFSS extended annual XPT verifier/downloader
│   ├── download_nhanes.py            # CDC/NCHS NHANES 2005-2023 XPT downloader (8 cycles + OGTT)
│   ├── download_nhis.py              # CDC/NCHS NHIS 2019-2024 Sample Adult downloader
│   ├── build_brfss_staging.py        # Chunk-streaming XPT/CSV -> clean Zstd Parquet harmonizer
│   ├── spark_brfss_etl.py            # PySpark 4.1.1 / Pure Python ETL, PSI audits, Gold Parquet & clustering
│   ├── run_nhanes_validation.py      # NHANES 8-cycle self-report vs ADA lab audit & signal-ceiling CV
│   ├── run_nhis_validation.py        # NHIS 2019-2024 harmonization, HHX overlap audit & GroupKFold probe
│   ├── analyze_parquet_eda.py        # Pre-modeling deep EDA across all Parquet datasets
│   ├── analyze_data_structure_and_models.py # Cross-dataset label/distance/corr audit & 8-model probe
│   ├── run_selective_triage_experiment.py   # Option 1 nested OOF risk-coverage & 5-policy comparison
│   ├── generate_final_summary_figures.py    # Generates the 3 final synthesis PNG figures
│   ├── generate_v3_evaluation_figures.py    # Generates the 4 V3 evaluation PNG figures
│   ├── download_models_hf.py         # Zero-extra-dependency V1/V2 model downloader from Hugging Face Hub
│   ├── push_models_hf.py             # V1/V2 Hugging Face Hub publisher
│   ├── hf_v3_bundle.py               # V3-C pure-GBDT bundle upload/download + SHA-256 verification CLI
│   ├── build_nhanes_clinical_v3.py / build_nhis_v3.py # V3 clinical & NHIS schema builders
│   └── run_v3_locked_holdout.py / benchmark_latency_v3.py # V3 locked holdout & SHAP latency benchmarks
├── models/                           # Serialized joblib/V3 bundle artifacts (binaries excluded from git)
│   ├── cluster_model.joblib
│   ├── final_model_bundle.joblib
│   └── v3/v3_c_bundle/bundle_manifest.json
├── notebooks/
│   ├── 01_eda.ipynb                  # EDA, duplicate impact, Chi2/ANOVA/Kruskal-Wallis tests
│   ├── 02_preprocessing.ipynb        # Split verification, feature engineering, MI/Chi2/RFE
│   ├── 03_baseline.ipynb             # 8 baselines, dedup comparison, 10 imbalance strategies
│   ├── 04_clustering.ipynb           # K-Means, K-Prototypes, Ward Agglomerative, PCA 2D
│   ├── 05_association.ipynb          # Discretization, FP-Growth vs Apriori (Classes 1 & 2)
│   ├── 06_advanced_models.ipynb      # Ensembles, GBDTs, Optuna, Flat/Hier/Ordinal/OvR, thresholds
│   └── 07_explainability.ipynb       # Single final test eval, SHAP, error & fairness analysis
├── reports/
│   ├── figures/                      # Saved v1 plots for EDA, modeling, clustering, rules, SHAP
│   ├── experiments.csv               # Unified v1 experiment registry
│   ├── *.csv / *.json                # v1 statistical tests, feature rankings, profiles, fairness, error
│   ├── v2/                           # V2 audits, diagnostics & figures (eda/, spark/, nhanes/, nhis/, selective_triage/, figures/)
│   └── v3/                           # V3 locked holdout results, calibration parity & SHAP latency audits
├── src/data_mining/
│   ├── config.py                     # Paths, seed (42), feature schemas, disclaimer
│   ├── paths.py                      # Cross-platform Windows + Linux relative POSIX path & URI helpers
│   ├── data.py                       # Track A loading, validation, leakage-free stratified splits
│   ├── download.py                   # Unified downloaders & manifest verifiers (Kaggle + CDC BRFSS/NHANES/NHIS)
│   ├── brfss_raw.py                  # Chunk-streaming multi-year CDC BRFSS harmonizer (2011-2023)
│   ├── nhanes.py                     # NHANES 8-cycle ADA lab labeling, discordance audit & signal-ceiling CV
│   ├── nhis.py                       # NHIS 2019-2024 harmonization, HHX overlap audit & GroupKFold probe
│   ├── selective_triage.py           # Option 1 selective prediction, 5 abstention policies & fairness audit
│   ├── features.py / features_v2.py  # Domain features, scaling, ColumnTransformer schemas
│   ├── imbalance.py                  # Leak-free imblearn pipelines & SampleWeightClassifier
│   ├── models.py                     # Model factories, SoftVotingClassifier, Optuna HPO
│   ├── hierarchical.py / decision_v2.py # Threshold/Ordinal/Hierarchical/OvR & multi-DOF decision rules
│   ├── distributional_v3.py / antibias_v3.py / training_v3.py / bundle_v3.py # V3 clinical pipeline
│   ├── nhanes_clinical_v3.py / nhis_v3.py # V3 NHANES & NHIS harmonization
│   ├── evaluate.py                   # Metrics, Stratified 5-Fold CV, nested threshold tuning
│   ├── clustering.py                 # Unsupervised clustering & HealthProfileClusterer
│   ├── rules.py                      # Boolean discretization & FP-Growth/Apriori mining
│   └── explain.py                    # Probability-space TreeSHAP & local waterfall helper
├── tests/                            # Unit, anti-leakage, portability, triage, and V1/V2/V3 tests
└── pyproject.toml
```

---

## Setup & Reproduction

### 1. Install Dependencies via `uv`

```bash
uv sync
```

Verify core tests pass:

```bash
uv run pytest -v
```

### 2. Download & Prepare Data Splits

```bash
uv run python -c "from data_mining.data import download_dataset, load_raw_data, split_and_save; df = load_raw_data(download_dataset()); split_and_save(df, deduplicate=False); split_and_save(df, deduplicate=True, suffix='_dedup')"
```

### 3. Execute Notebooks in Order (Weeks 1–5)

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/03_baseline.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04_clustering.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/05_association.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/06_advanced_models.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/07_explainability.ipynb
```

### 4. Pre-trained Models via Hugging Face Hub (`Dante1802/GlucoLens`)

Pre-trained model binaries are excluded from Git and distributed with SHA-256 verification on Hugging Face Hub ([docs/HF_MODEL_CARD_V3_C.md](docs/HF_MODEL_CARD_V3_C.md)):

```bash
# V1 / V2 bundles (zero extra dependencies; set HF_TOKEN if repo is private)
uv run python scripts/download_models_hf.py --version all

# V3-C pure-GBDT clinical bundle (~90.2 MB, 110 files, 48 CPU boosters, schema 3.0.0)
uv run python scripts/hf_v3_bundle.py download --repo-id Dante1802/GlucoLens
# Optional flags: --anonymous, --force, --revision <rev>

# Publish verified local V3-C bundle + Model Card (requires `hf auth login`)
uv run python scripts/hf_v3_bundle.py upload --repo-id Dante1802/GlucoLens --public
```

When running the **GlucoLens** Streamlit app, the **V3-C clinical tab** automatically downloads `models/v3/v3_c_bundle/` on first use and verifies every SHA-256 checksum fail-fast. Configure via environment variables:
- `GLUCOLENS_V3_AUTO_DOWNLOAD=0` — disable auto-download for strictly offline execution.
- `GLUCOLENS_V3_HF_REPO_ID` — override the default `Dante1802/GlucoLens` repository ID.
- `GLUCOLENS_V3_HF_REVISION` — pin a specific Hugging Face branch, tag, or commit hash.

### 5. Launch Streamlit Demo App

```bash
uv run streamlit run app/streamlit_app.py
```

---

## Data Download Script Guidelines (Quy cách Push Script Download Data)

Raw datasets, processed splits, trained binaries, and credentials are **never** committed to Git (see `.gitignore`). Members share **reproducible download scripts** instead.

### 1. What to Push vs. What NOT to Push

| DO push to Git | DO NOT push to Git |
|---|---|
| `src/data_mining/data.py` (reusable download/load/split helpers) | `data/raw/*`, `data/processed/*` (except `.gitkeep`) |
| `scripts/download_<source>.py` (thin CLI wrapper per data source) | `*.csv`, `*.parquet`, `*.zip`, `*.xpt`, `*.joblib`, `*.cbm`, `*.ubj` |
| Lightweight manifests (schema JSON, SHA-256 checksums, column notes) | `kaggle.json`, `.env`, API keys, browser cookies, session tokens |
| Unit tests with tiny synthetic fixtures (`tests/`) | Hardcoded personal paths (e.g., `/home/<user>/...`, `C:\Users\<user>\...`) |

### 2. Standard Conventions for Download Scripts

Every new script placed in `scripts/download_<source>.py` must follow these rules:

1. **Reuse project paths & helpers:** Read target paths from `data_mining.config` (e.g., `DATA_RAW_DIR`) and call shared logic from `src/data_mining/`.
2. **Idempotent & configurable CLI:** Support `--dest-dir` and `--force`; skip re-downloading when the target file already exists and passes size/checksum checks.
3. **Atomic write & verification:** Download to `<file>.tmp`, verify archive validity (`zipfile.is_zipfile`), expected filename/schema, and SHA-256 checksum, then rename atomically with `os.replace()`. Clean up `.tmp` on failure.
4. **Zero hardcoded secrets:** Read authentication only from standard locations (`~/.kaggle/kaggle.json` or environment variables like `KAGGLE_USERNAME` / `KAGGLE_KEY` / `KAGGLE_API_TOKEN`). Never read, print, or log secret file contents.
5. **Actionable failure messages:** On HTTP `401`/`403`, non-archive HTML payloads, or timeouts, exit with a clear message pointing to the manual fallback instructions below.
6. **Syntax/lint check before pushing:** Run `uv run ruff check scripts/ src/` and `uv run pytest -v`.

### 3. Data Source Registry (Target Local Paths)

| Track | Source | Expected File in `data/raw/` | Verification |
|---|---|---|---|
| **Track A** | Kaggle: [`alexteboul/diabetes-health-indicators-dataset`](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) | `diabetes_012_health_indicators_BRFSS2015.csv` | `22,738,151` bytes, `sha256[:16] = a971809d0786d2d7`, `253,680 × 22` |
| **Track B1** | Kaggle: [`cdc/behavioral-risk-factor-surveillance-system`](https://www.kaggle.com/datasets/cdc/behavioral-risk-factor-surveillance-system) | `2015.csv` + `2015_formats.json` | Schema & SHA-256 recorded in `reports/v2/track_b1_split_manifest.json` |
| **Track B2** | Kaggle: [`julnazz/diabetes-health-indicators-dataset`](https://www.kaggle.com/datasets/julnazz/diabetes-health-indicators-dataset) | `diabetes_012_health_indicators_BRFSS2021.csv` | `16,968,928` bytes, 4-layer schema audit in `track_b2_provenance.json` |
| **BRFSS Extended** | CDC public: [BRFSS Annual Survey Data](https://www.cdc.gov/brfss/annual_data/annual_data.htm) | `brfss/<year>/LLCP<year>.XPT` (`2011, 2013, 2017, 2019, 2023`) | XPT header + SHA-256 in `data/manifests/brfss_years.json` (excludes `2015`/`2021`) |
| **NHANES (8 cycles)** | CDC/NCHS public: [Continuous NHANES 2005–2023](https://wwwn.cdc.gov/nchs/nhanes/) | `nhanes/<cycle>/*.xpt` (`2005-2006`..`2021-2023`, incl. `OGTT_D..I`) | 42+ XPT files + SHA-256 in `data/manifests/nhanes.json` (`54,133` adults; `11,112` lab Class-1; `406` OGTT-only) |
| **NHIS (6 years)** | CDC/NCHS public: [NHIS Sample Adult 2019–2024](https://www.cdc.gov/nchs/nhis/) | `nhis/<year>/adult<yy>.csv` (`2019`–`2024`) | CSV schema + SHA-256 in `data/manifests/nhis.json` (`182,548` valid; `16,886` Class-1; `14,393` 2020 `HHX` re-interviews flagged) |

All three Kaggle datasets derive from the CDC BRFSS survey. Direct file URLs for BRFSS Extended, NHANES, and NHIS are stored as `source_url` in their manifests.

#### Candidate Sources (Surveyed, Not Yet Integrated)

These sources have **no download script, manifest, or data in this repo yet**. Class-1 (prediabetes) counts, label rules, and limitations are in [docs/extended_data_sources.md](docs/extended_data_sources.md).

| Source | Provider | Label Type | Access | Intended Role |
|---|---|---|---|---|
| [BRFSS even years 2012-2024](https://www.cdc.gov/brfss/annual_data/annual_data.htm) | CDC | Self-reported | Public | Separate experiments only (at least 5 of the 21 core features are missing) |
| [KNHANES](https://knhanes.kdca.go.kr) | KDCA (South Korea) | Lab | KDCA portal; terms to be confirmed | Validation on an Asian population |
| [WHO STEPS Viet Nam 2015](https://extranet.who.int/ncdsmicrodata/index.php/catalog/590) | WHO | Lab (fasting glucose) | Login; non-commercial use only | Vietnamese context |
| [UK Biobank](https://www.ukbiobank.ac.uk/) | UK Biobank | Lab (HbA1c) | Application required | Reference only |
| [Prediabetes and Health](https://data.mendeley.com/datasets/7xb9dhvbcn) | Mendeley Data (KNHANES subset) | Not yet checked | Browser download, CC BY 4.0 | Reference only; do not combine with KNHANES |
| [Biomarker Dataset for Prediabetes](https://data.mendeley.com/datasets/x8z62gkhhw) | Mendeley Data | Lab (fasting glucose) | Browser download, CC BY 4.0 | Reference only (604 participants) |

#### Excluded Sources

| Source | Reason |
|---|---|
| Kaggle `vanthieu/.../cdc_brfss_diabetes_2023.csv` (full URL not recorded in the project docs) | Only 18 columns and a binary target, so it does not match the three-class label |
| [Multiclass Diabetes Dataset](https://data.mendeley.com/datasets/jpp8bsjgrm) (Mendeley Data) | Only 40 prediabetes cases after deduplication |

### 4. Running the Download Scripts

```bash
uv run python scripts/download_track_a.py       # Track A
uv run python scripts/download_track_b1.py      # Track B1 (~541 MB)
uv run python scripts/download_track_b2.py      # Track B2
uv run python scripts/download_nhanes.py        # NHANES 2005-2023 (8 cycles + OGTT lab ground truth)
uv run python scripts/download_nhis.py          # NHIS Sample Adult 2019-2024 (external survey validation)
uv run python scripts/download_brfss_years.py   # CDC BRFSS 2011/2013/2017/2019/2023 (~5.5-6 GB XPT)
```

Each script skips files that already exist and pass verification, so a file downloaded manually (Option B below) is simply verified. Add `--write-manifest` once to create/update `data/manifests/<source>.json` (sizes + SHA-256, no data) and commit it; later runs verify against it. Use `--force` to re-download, `--dest-dir` to change the target folder, `--years` on `download_brfss_years.py`, and `--cycles` on `download_nhanes.py`.

### 5. V2 Data Pipeline: Staging, PySpark/Hadoop ETL, NHANES & Parquet EDA

Run in exact order after downloading/verifying raw sources (Steps 4 above):

```bash
# 1. Bronze — Stream raw BRFSS XPT/CSV (2011, 2013, 2015, 2017, 2019, 2023) -> clean Zstd Parquet
uv run python scripts/build_brfss_staging.py

# 2. Silver/Gold + Unsupervised Discovery (supports BOTH Pure Python & PySpark/Hadoop)

#    Option A — Pure Python (NO Spark, Java, or Hadoop required — Windows/macOS/Linux):
uv run python scripts/spark_brfss_etl.py --backend python
#    (or omit --backend: default `--backend auto` falls back to Python automatically if Spark/Java is missing)

#    Option B — PySpark 4.1.1 local[*] (for machines with Spark + Java 21):
SPARK_LOCAL_IP=127.0.0.1 \
PYSPARK_PYTHON=.venv/bin/python \
PYSPARK_DRIVER_PYTHON=.venv/bin/python \
spark-submit --master "local[*]" --driver-memory 8g scripts/spark_brfss_etl.py --backend spark

#    Option C — PySpark + Hadoop HDFS (requires --backend spark for hdfs:// URIs):
#    hdfs dfs -mkdir -p /data/brfss/bronze
#    hdfs dfs -put data/processed/brfss_staging/brfss_*.parquet /data/brfss/bronze/
#    spark-submit --master "local[*]" --driver-memory 8g scripts/spark_brfss_etl.py \
#      --backend spark \
#      --input-dir hdfs://localhost:9000/data/brfss/bronze \
#      --output-dir hdfs://localhost:9000/data/brfss/gold

# 3. NHANES 8-cycle lab-validated audit (self-report vs HbA1c/FPG/OGTT) & signal-ceiling CV
uv run python scripts/run_nhanes_validation.py

# 4. NHIS 2019-2024 harmonization, HHX re-interview audit & StratifiedGroupKFold probe
uv run python scripts/run_nhis_validation.py

# 5. Pre-modeling deep EDA across all processed Parquet datasets
uv run python scripts/analyze_parquet_eda.py
```

### 6. Reproducing Diagnostics, Selective Triage & Final Summary Figures

```bash
# Cross-dataset label/distance/correlation audit & 8-model family probe
uv run python scripts/analyze_data_structure_and_models.py

# Option 1: Nested OOF selective prediction / boundary triage (5 cohorts + 5 policies on NHANES-B2)
uv run python scripts/run_selective_triage_experiment.py

# Generate the 4 V3 evaluation figures & 3 final synthesis figures from verified JSON/CSV reports
uv run python scripts/generate_v3_evaluation_figures.py
uv run python scripts/generate_final_summary_figures.py

# Compile the Vietnamese XeLaTeX report (requires xelatex + DejaVu fonts)
cd docs/latex && xelatex -interaction=nonstopmode bao_cao_tieu_duong.tex && xelatex -interaction=nonstopmode bao_cao_tieu_duong.tex
```

> **Cross-Platform Path Portability (Windows + Linux):** All committed JSON reports, manifests, and documentation use repo-relative POSIX paths (preserving `hdfs://`/`https://` URIs) via `src/data_mining/paths.py`, guarded by `tests/test_paths_portability.py`.

Outputs are isolated under `reports/v2/` (`brfss_staging_audit.json`, `spark/`, `nhanes/`, `nhis/`, `eda/`, `selective_triage/`, and `figures/`) while `reports/figures/`, v1 artifacts, and locked `reports/v3/holdout_*` JSONs remain untouched.

---

## Pulling Data When Sources Block Automatic `curl` / `wget`

Some sources return HTTP `401`/`403`, redirect to a login page, or serve an HTML challenge instead of a CSV/ZIP. Use one of the sanctioned methods below (do **not** commit cookies or attempt to bypass anti-bot/CAPTCHA checks).

### Option A — Official Kaggle CLI (Recommended for Kaggle Datasets)

1. Go to Kaggle → **Account / Settings** → **API** → **Create New Token** to download `kaggle.json`.
2. Place `kaggle.json` in the standard user config path (never inside this repo):
   - **Linux / macOS:**
     ```bash
     mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json && chmod 600 ~/.kaggle/kaggle.json
     ```
   - **Windows (PowerShell):**
     ```powershell
     New-Item -ItemType Directory -Force "$env:USERPROFILE\.kaggle" | Out-Null
     Move-Item "$env:USERPROFILE\Downloads\kaggle.json" "$env:USERPROFILE\.kaggle\kaggle.json" -Force
     ```
3. Download and extract into `data/raw/`:
   ```bash
   # Track A (BRFSS 2015 - 21 features)
   kaggle datasets download -d alexteboul/diabetes-health-indicators-dataset -p data/raw --unzip

   # Track B1 (CDC BRFSS 2015 full raw, ~541 MB)
   kaggle datasets download -d cdc/behavioral-risk-factor-surveillance-system -f 2015.csv -p data/raw --unzip
   kaggle datasets download -d cdc/behavioral-risk-factor-surveillance-system -f 2015_formats.json -p data/raw --unzip

   # Track B2 (BRFSS 2021 temporal validation)
   kaggle datasets download -d julnazz/diabetes-health-indicators-dataset -p data/raw --unzip
   ```
   *(If running inside a **Kaggle Notebook** with `enable_internet: false`, attach datasets via `dataset_sources` in `kernel-metadata.json` and read them from `/kaggle/input/<slug>/`.)*

### Option B — Manual Browser Download (Login / Terms / Anti-Bot Firewall)

1. Open the dataset URL in your web browser, sign in / accept the dataset terms, and download the archive manually.
2. Extract only the required file(s) and place them at the exact path listed in the **Data Source Registry** above (e.g., `data/raw/diabetes_012_health_indicators_BRFSS2015.csv`).
3. Verify the file checksum and generate processed splits locally:
   ```bash
   sha256sum data/raw/diabetes_012_health_indicators_BRFSS2015.csv
   uv run python -c "from data_mining.data import load_raw_data, split_and_save; df = load_raw_data(); split_and_save(df, deduplicate=False); split_and_save(df, deduplicate=True, suffix='_dedup')"
   ```

### Option C — Team Internal Mirror

If a team member shares an approved copy (Private Kaggle Dataset, shared Google Drive, or GitHub Release asset for small files):
1. Download the file into `data/raw/`.
2. Verify integrity against the published checksum file before running any notebook:
   ```bash
   sha256sum -c CHECKSUMS.sha256
   ```

---

## GitHub Branching Workflow (Cách Làm Việc trên GitHub bằng Branch)

### 1. Branching Model

- **`main`:** Always stable and reviewed. **Never commit or push directly to `main`.**
- **Work branches:** Create a short-lived branch per task (`feat/<topic>`, `fix/<topic>`, `docs/<topic>`, `exp/<topic>`) or work on your personal integration branch (e.g., `leduc`, `dat`) and merge into `main` via **Pull Request (PR)**.

### 2. Step-by-Step Workflow

```bash
# 1. Sync main before starting new work
git checkout main
git pull origin main

# 2. Create and switch to a new branch
git checkout -b docs/v2-pipeline-guide

# 3. Make changes, then verify locally (lint + tests)
uv run ruff check src app tests
uv run pytest -v

# 4. Double-check that NO data, models, or secrets are staged
git status -s

# 5. Stage specific files and commit using Conventional Commits
#    Prefixes: feat:, fix:, docs:, refactor:, test:, chore:
git add README.md docs/v2_pipeline_guide.md
git commit -m "docs: add V2 pipeline guide and data/git workflows"

# 6. Sync latest main before pushing to avoid PR conflicts
git fetch origin
git rebase origin/main        # or: git merge origin/main

# 7. Push branch to GitHub (first push sets upstream)
git push -u origin docs/v2-pipeline-guide
```

After pushing:
1. Open a **Pull Request** on GitHub targeting `main`, summarizing *what changed*, *how it was tested*, and *any metric deltas*.
2. Request peer review, resolve feedback via new commits on the same branch (avoid force-pushing after review starts unless coordinated), then merge.
3. Clean up the merged branch locally:
   ```bash
   git checkout main
   git pull origin main
   git branch -d docs/v2-pipeline-guide
   ```

### 3. Conflict-Avoidance Tips for Data Mining Projects

- **Notebooks (`.ipynb`):** Put reusable logic in `src/data_mining/*.py` instead of long notebook cells. Avoid two members editing the same `.ipynb` simultaneously; coordinate via branch/PR and clear noisy outputs if unnecessary.
- **Experiment CSVs (`reports/*.csv`):** Keep raw per-run logs separate (e.g., per-kernel or per-branch) and merge deterministically into the canonical registry (`reports/v2/experiments_v2.csv`) rather than editing shared summary CSVs manually.
- **Never commit large artifacts:** Always check `git status -s` and `git diff --stat` before `git commit` so datasets, `models/*.joblib`, or `kaggle.json` never enter Git history.

---

## Key Verified Results Summary

For the complete narrative, statistical tests, fairness caveats, and embedded visualizations, see **[docs/FINAL_SYNTHESIS_REPORT.md](docs/FINAL_SYNTHESIS_REPORT.md)**.

| Stage / Track | Label Type | Eval $N$ | 3-Class Macro-F1 | Class-1 (Pre) F1 | OvR ROC-AUC | PR-AUC (C1) | S2 Triage F1 (`Cov`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **V1 Track A** (Flat SoftVoting) | Self-report | 50,736 | 0.4656 | 0.0524 | 0.7840 | 0.0356 | — |
| **V2 Track A** (Blend GBDT+Deep) | Self-report | CV 5-fold | 0.4680 | 0.0533 | 0.7893 | 0.0366 | — |
| **V2 Track B1** (CDC 2015, 45 feat) | Self-report | CV 5-fold | 0.4754 | 0.0646 | 0.8062 | 0.0400 | — |
| **V2 Track B2** (2021 zero-shot) | Self-report | 236,378 | 0.4641 | 0.0578 | 0.7740 | 0.0464 | — |
| **V2 BRFSS Ext** (2.29M → 2023) | Self-report | Temporal | 0.4782 | 0.0955 | 0.7932 | 0.0572 | — |
| **V3-A** (NHIS 2024 Holdout) | Self-report | 32,282 | 0.5130 | 0.2519 | 0.7990 | 0.2341 | 0.5212 (`85.6%`) |
| **V3-B1a** (Clinical, no Gluc) | Lab HbA1c | 5,943 | 0.6156 | 0.5304 | 0.8384 | 0.4957 | 0.6817 (`69.9%`) |
| **V3-B1b** (Fasting cohort) | Lab HbA1c | 3,059 | 0.6197 | 0.5319 | 0.8337 | 0.4693 | 0.6749 (`71.0%`) |
| **V3-C** (Never-Told + `FPG`) | Lab HbA1c | 2,159 | 0.6579 | 0.5453 | 0.8777 | 0.5113 | 0.7048 (`71.1%`) |
| **V3-C-OGTT** (`+ FPG + OGTT`) | Lab HbA1c | 1,516 | 0.7045 | **0.6179** | 0.8790 | **0.5945** | 0.7438 (`72.1%`) |
| **V3-B2** (Full Clinical + `FPG`) | Lab HbA1c | 3,059 | **0.7242** | 0.5897 | **0.8884** | 0.5546 | **0.7914 (`69.8%`)** |
| **Option 1** (`NHANES-B2` Tuned, 16 feat) | Lab HbA1c | 23,083 | — | 0.6124 (`@45%`) | — | — | **0.7976 (`45.0%`)** |

- **Core Takeaway:** 9× more survey rows add only `+0.013` Macro-F1, whereas ADA lab labels + fasting glucose/OGTT jump `+0.259` Macro-F1 (and lift Class-1 F1 more than 11×). Under **selective triage**, `V3-B2 S2` reaches `0.7914 @ 69.8% coverage` and `per_class_equal_q` preserves minority Class-1 recall while cutting age-group deferral gap in half vs raw MSP (`64.8 → 30.3 pp`).
- **Final Synthesis Figures:** [final_synthesis_progression.png](reports/v2/figures/final_synthesis_progression.png) · [final_synthesis_data_vs_signal.png](reports/v2/figures/final_synthesis_data_vs_signal.png) · [final_synthesis_triage_frontier.png](reports/v2/figures/final_synthesis_triage_frontier.png).
- **Serving, Distribution & Explainability:** V2 serves interactive probability-space SHAP at `p95 = 101.4 ms`. V3-C ([HF Model Card](docs/HF_MODEL_CARD_V3_C.md), `48` native CPU boosters, `~90.2 MB`, auto-downloaded from `Dante1802/GlucoLens` with fail-fast SHA-256 verification) achieves **Survey-Weighted Jackknife Macro-F1 = `0.6723`** (`95% CI [0.6061, 0.7385]`), paired lift **`+0.0753`** vs calibrated FPG-only (`+0.0853` vs ADA FPG cutoffs), `predict_only p95 = 10.6 ms`, and SHAP additivity error `5.55e-17` (`e2e SHAP p95 = 895.3 ms` → marked `RESEARCH_ONLY`).
- **Unsupervised Discovery:** `k = 6` clustering (fitted strictly without `Diabetes_012`) uncovered profiles ranging from `2.08%` at-risk (*Cluster 2: Younger Adults Active & Healthy*) up to `32.72%` at-risk (*Cluster 1: Poor Physical Health & Mobility Limits*); FP-Growth highlights `GenHlth_Poor & HighBP=1 & HighChol=1 -> Diabetes=2` (`lift = 3.23`) and `Age_Middle_40_64 & GenHlth_Poor & HighChol=1 -> Diabetes=1` (`lift = 2.28`).
