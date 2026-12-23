# Three-Class Diabetes Prediction Using BRFSS 2015 Dataset

End-to-end data mining pipeline (Weeks 1–5) investigating three-class diabetes prediction (`0 = No Diabetes`, `1 = Prediabetes`, `2 = Diabetes`), severe class imbalance, three-class decomposition architectures, unsupervised health-profile clustering, association rule discovery, SHAP explainability, fairness auditing, and an interactive Streamlit demonstration app on the CDC BRFSS 2015 dataset (`253,680` respondents × `22` columns).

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
│   └── streamlit_app.py              # GlucoLens multi-page Streamlit entrypoint
├── data/
│   ├── manifests/                    # Committable sizes + SHA-256 manifests (Tracks A/B1/B2, BRFSS, NHANES)
│   ├── raw/                          # Raw CSV/XPT (excluded from git)
│   └── processed/                    # Splits, BRFSS staging/Spark Gold & NHANES Parquets (excluded from git)
├── docs/
│   ├── PLAN.md                       # Master 5-member project specification (v1)
│   ├── PLAN_v2.md                    # Authoritative V2 Revision 2 specification
│   ├── v2_pipeline_guide.md          # V2 guide: multi-source preprocessing, analysis process & models
│   ├── extended_data_sources.md      # Survey of non-overlapping extended data sources (BRFSS, NHANES, NHIS, prediabetes sources)
│   ├── research_notes.md             # Literature review & preprocessing governance
│   └── technical_notes_unsupervised_app.md
├── scripts/                          # Reproducible CLI scripts (download, staging, Spark ETL, NHANES, Parquet EDA)
│   ├── download_track_{a,b1,b2}.py   # Track A/B1/B2 Kaggle downloaders & manifest verifiers
│   ├── download_brfss_years.py       # CDC BRFSS extended annual XPT verifier/downloader
│   ├── download_nhanes.py            # CDC/NCHS NHANES XPT downloader
│   ├── build_brfss_staging.py        # Chunk-streaming XPT/CSV -> clean Zstd Parquet harmonizer
│   ├── spark_brfss_etl.py            # PySpark 4.1.1 ETL, PSI/audits, Gold Parquet & MLlib (local[*] / hdfs://)
│   ├── run_nhanes_validation.py      # NHANES self-report vs ADA lab audit & signal-ceiling CV
│   └── analyze_parquet_eda.py        # Pre-modeling deep EDA across all Parquet datasets
├── models/                           # Serialized joblib artifacts (excluded from git)
│   ├── cluster_model.joblib
│   └── final_model_bundle.joblib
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
│   └── v2/                           # Isolated V2 audits & plots (eda/, spark/, nhanes/, figures/)
├── src/data_mining/
│   ├── config.py                     # Paths, seed (42), feature schemas, disclaimer
│   ├── data.py                       # Track A loading, validation, leakage-free stratified splits
│   ├── download.py                   # Unified downloaders & manifest verifiers (Kaggle + CDC BRFSS/NHANES)
│   ├── brfss_raw.py                  # Chunk-streaming multi-year CDC BRFSS harmonizer (2011-2023)
│   ├── nhanes.py                     # NHANES ADA lab labeling, discordance audit & signal-ceiling CV
│   ├── features.py                   # BMI clipping [12, 70], domain features, ColumnTransformer
│   ├── imbalance.py                  # Leak-free imblearn pipelines & SampleWeightClassifier
│   ├── models.py                     # Model factories, SoftVotingClassifier, Optuna HPO
│   ├── hierarchical.py               # ThresholdAdjusted, Hierarchical, Ordinal, OvR classifiers
│   ├── evaluate.py                   # Metrics, Stratified 5-Fold CV, nested threshold tuning
│   ├── clustering.py                 # Unsupervised clustering & HealthProfileClusterer
│   ├── rules.py                      # Boolean discretization & FP-Growth/Apriori mining
│   └── explain.py                    # Probability-space TreeSHAP & local waterfall helper
├── tests/                            # Unit, anti-leakage, serialization, and artifact tests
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

### 4. Launch Streamlit Demo App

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
| **NHANES** | CDC/NCHS public: [2017-2020](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2017-2020), [2021-2023](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2021-2023) | `nhanes/<cycle>/*.xpt` (`2017-2020`, `2021-2023`: `DEMO`, `DIQ`, `GHB`, `GLU`, `BMX`, `BPQ`) | XPT header + SHA-256 in `data/manifests/nhanes.json` |

All three Kaggle datasets derive from the CDC BRFSS survey. Direct file URLs for BRFSS Extended and NHANES are stored as `source_url` in their manifests.

#### Candidate Sources (Surveyed, Not Yet Integrated)

These sources have **no download script, manifest, or data in this repo yet**. Class-1 (prediabetes) counts, label rules, and limitations are in [docs/extended_data_sources.md](docs/extended_data_sources.md).

| Source | Provider | Label Type | Access | Intended Role |
|---|---|---|---|---|
| [NHANES 2005-2016](https://wwwn.cdc.gov/nchs/nhanes/) (6 cycles) | CDC/NCHS | Lab (HbA1c, fasting glucose, OGTT) | Public | Extend the NHANES track (first priority) |
| [NHIS Sample Adult 2019-2024](https://www.cdc.gov/nchs/nhis/) | CDC/NCHS | Self-reported | Public | External validation |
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
uv run python scripts/download_nhanes.py        # NHANES 2017-2020 & 2021-2023 (lab ground truth)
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

# 3. NHANES lab-validated audit (self-report vs HbA1c/FPG) & signal-ceiling 5-fold CV
uv run python scripts/run_nhanes_validation.py

# 4. Pre-modeling deep EDA across all processed Parquet datasets
uv run python scripts/analyze_parquet_eda.py
```

Outputs are isolated under `reports/v2/` (`brfss_staging_audit.json`, `spark/`, `nhanes/`, `eda/`, and `figures/`) while `reports/figures/` and v1 artifacts remain untouched.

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

- **Dataset Validation:** `253,680` rows × `22` columns (`0` missing values); class distribution: `0 = 213,703` (`84.24%`), `1 = 4,631` (`1.83%`), `2 = 35,346` (`13.93%`); `23,899` full duplicates (`98.95%` in Class 0) and `1,834` identical-feature groups with conflicting labels (`6,120` rows). Retaining raw rows outperformed pre-split deduplication on Stratified 5-Fold CV (`Macro-F1`: `0.4266` vs `0.4217` LR; `0.4212` vs `0.4186` LightGBM).
- **Selected Model (Strict CV Selection):** `OrdinalDiabetesClassifier` (Frank & Hall, 2001) with Optuna-tuned unweighted `LGBMClassifier` binary tasks (`y > 0` and `y > 1`) + nested-CV class multipliers `[1.0, 14.4636, 2.5257]`:
  - **Nested 5-Fold CV (`n = 202,944`):** `Macro-F1 = 0.4672 ± 0.0027`, `Balanced Accuracy = 0.4819`, `Recall (0 / 1 / 2) = 0.8666 / 0.0686 / 0.5106`, `ROC-AUC OvR = 0.7798`.
  - **Single Held-Out Test Evaluation (`n = 50,736`):** `Macro-F1 = 0.4683`, `Balanced Accuracy = 0.4833`, `Recall (0 / 1 / 2) = 0.8671 / 0.0724 / 0.5104`, `Precision (0 / 1 / 2) = 0.9111 / 0.0486 / 0.4157`, `ROC-AUC OvR = 0.7797`, `PR-AUC OvR = 0.4765`, `PR-AUC (Class 1) = 0.0365`, `Weighted Kappa = 0.3819`, `Accuracy = 0.8029` (reference only).
- **Explainability & Why Prediabetes Is Difficult:** Top global SHAP & Permutation features are `GenHlth`, `BMI`, `CardioRiskScore`, and `Age`. Of `926` held-out Class-1 cases, `58.96%` (`546`) are misclassified as Class 0 (milder clinical profile) and `33.80%` (`313`) as Class 2 (high cardiometabolic burden matching overt diabetes), leaving no clean intermediate feature manifold.
- **Unsupervised Discovery:** `k = 6` clustering (fitted strictly without `Diabetes_012`) uncovered profiles ranging from `2.08%` at-risk (`Cluster 2: Younger Adults Active & Healthy`) up to `32.72%` at-risk (`Cluster 1: Poor Physical Health & Mobility Limits`). FP-Growth rules highlight `GenHlth_Poor + HighBP=1 + HighChol=1 -> Diabetes=2` (`lift = 3.23`) and `Age_Middle_40_64 + GenHlth_Poor + HighChol=1 -> Diabetes=1` (`lift = 2.28`).
