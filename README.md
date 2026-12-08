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
│   ├── raw/                          # Raw CSV (excluded from git)
│   └── processed/                    # Stratified 80/20 splits & row indices (excluded from git)
├── docs/
│   ├── PLAN.md                       # Master 5-member project specification
│   ├── research_notes.md             # Literature review & preprocessing governance
│   └── technical_notes_unsupervised_app.md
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
│   ├── figures/                      # Saved plots for EDA, modeling, clustering, rules, SHAP
│   ├── experiments.csv               # Unified experiment registry (82 CV rows + 1 final test row)
│   └── *.csv / *.json                # Statistical tests, feature rankings, profiles, fairness, error
├── src/data_mining/
│   ├── config.py                     # Paths, seed (42), feature schemas, disclaimer
│   ├── data.py                       # Kaggle download, validation, leakage-free stratified splits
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

## Key Verified Results Summary

- **Dataset Validation:** `253,680` rows × `22` columns (`0` missing values); class distribution: `0 = 213,703` (`84.24%`), `1 = 4,631` (`1.83%`), `2 = 35,346` (`13.93%`); `23,899` full duplicates (`98.95%` in Class 0) and `1,834` identical-feature groups with conflicting labels (`6,120` rows). Retaining raw rows outperformed pre-split deduplication on Stratified 5-Fold CV (`Macro-F1`: `0.4266` vs `0.4217` LR; `0.4212` vs `0.4186` LightGBM).
- **Selected Model (Strict CV Selection):** `OrdinalDiabetesClassifier` (Frank & Hall, 2001) with Optuna-tuned unweighted `LGBMClassifier` binary tasks (`y > 0` and `y > 1`) + nested-CV class multipliers `[1.0, 14.4636, 2.5257]`:
  - **Nested 5-Fold CV (`n = 202,944`):** `Macro-F1 = 0.4672 ± 0.0027`, `Balanced Accuracy = 0.4819`, `Recall (0 / 1 / 2) = 0.8666 / 0.0686 / 0.5106`, `ROC-AUC OvR = 0.7798`.
  - **Single Held-Out Test Evaluation (`n = 50,736`):** `Macro-F1 = 0.4683`, `Balanced Accuracy = 0.4833`, `Recall (0 / 1 / 2) = 0.8671 / 0.0724 / 0.5104`, `Precision (0 / 1 / 2) = 0.9111 / 0.0486 / 0.4157`, `ROC-AUC OvR = 0.7797`, `PR-AUC OvR = 0.4765`, `PR-AUC (Class 1) = 0.0365`, `Weighted Kappa = 0.3819`, `Accuracy = 0.8029` (reference only).
- **Explainability & Why Prediabetes Is Difficult:** Top global SHAP & Permutation features are `GenHlth`, `BMI`, `CardioRiskScore`, and `Age`. Of `926` held-out Class-1 cases, `58.96%` (`546`) are misclassified as Class 0 (milder clinical profile) and `33.80%` (`313`) as Class 2 (high cardiometabolic burden matching overt diabetes), leaving no clean intermediate feature manifold.
- **Unsupervised Discovery:** `k = 6` clustering (fitted strictly without `Diabetes_012`) uncovered profiles ranging from `2.08%` at-risk (`Cluster 2: Younger Adults Active & Healthy`) up to `32.72%` at-risk (`Cluster 1: Poor Physical Health & Mobility Limits`). FP-Growth rules highlight `GenHlth_Poor + HighBP=1 + HighChol=1 -> Diabetes=2` (`lift = 3.23`) and `Age_Middle_40_64 + GenHlth_Poor + HighChol=1 -> Diabetes=1` (`lift = 2.28`).
