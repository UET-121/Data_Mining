# Research Notes & Week 1–2 Methodology Decisions

> **Project:** Three-Class Diabetes Prediction Using BRFSS 2015 Dataset  
> **Scope:** Literature Review (5+ Core References) & Week 1 Data Governance Decisions  
> **Reproducibility Seed:** `RANDOM_STATE = 42` (`src/data_mining/config.py`)

---

## 1. Literature Review & Technical Context

### 1.1 CDC BRFSS 2015 & Kaggle Diabetes Health Indicators Dataset
- **Reference:** Centers for Disease Control and Prevention (CDC), *Behavioral Risk Factor Surveillance System (BRFSS) 2015*; curated by Alex Teboul, *"Diabetes Health Indicators Dataset"*, Kaggle (`diabetes_012_health_indicators_BRFSS2015.csv`).
- **Dataset Scope:** `253,680` cleaned U.S. telephone-survey responses and `22` columns (`Diabetes_012` target + `21` self-reported health indicators spanning cardiovascular risk, BMI, lifestyle habits, healthcare access, self-rated physical/mental health, and demographics).
- **Key Challenge:** Severe three-class ordinal imbalance verified in `reports/data_validation.json`:
  - Class `0` (*No Diabetes* / pregnancy-only): `213,703` (`84.2412%`)
  - Class `1` (*Prediabetes*): `4,631` (`1.8255%`) — `46.15:1` imbalance vs. Class 0
  - Class `2` (*Diabetes*): `35,346` (`13.9333%`)
- **Relevance to Project:** Establishes why overall **Accuracy** is misleading (a majority-class dummy classifier achieves `84.24%` accuracy with `0.00` recall on Classes 1 and 2) and motivates **Macro-F1**, **Class 1 Recall**, **Balanced Accuracy**, **One-vs-Rest ROC-AUC/PR-AUC**, and **weighted Cohen's Kappa** as primary evaluation metrics (`docs/PLAN.md`).

### 1.2 Survey-Based Type 2 Diabetes Prediction on BRFSS
- **Reference:** Xie, Z., Nikolayeva, O., Luo, J., & Li, D. (2019). *"Building Risk Prediction Models for Type 2 Diabetes Using Machine Learning Techniques."* *Preventing Chronic Disease*, CDC, 16:E130 (DOI: `10.5888/pcd16.190109`).
- **Summary:** Evaluated 8 statistical and machine learning models (univariable/multivariable Logistic Regression, Support Vector Machine, Decision Tree, Random Forest, Neural Network, Gaussian Naive Bayes) on `138,146` participants (`20,467` with Type 2 diabetes) from the CDC 2014 BRFSS survey.
- **Key Verified Findings:**
  - Across models, AUC values ranged from `0.7182` to `0.7949`.
  - Neural Network achieved the highest overall discrimination (`AUC = 0.7949`, `accuracy = 82.4%`, `specificity = 90.2%`), while Decision Tree achieved the highest screening `sensitivity = 51.6%`.
- **Relevance to Project:** Demonstrates that non-invasive BRFSS questionnaire indicators (without laboratory HbA1c or fasting glucose) can meaningfully stratify diabetes risk, while exposing the core trade-off between overall accuracy/specificity and minority-class sensitivity—especially critical when extending from binary to three-class (`0 / 1 / 2`) prediction.

### 1.3 Class Imbalance & Leakage-Free Resampling on Mixed Survey Data
- **Reference:** Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *"SMOTE: Synthetic Minority Over-sampling Technique."* *Journal of Artificial Intelligence Research (JAIR)*, 16, 321–357 (DOI: `10.1613/jair.953`).
- **Summary:** Proposed generating synthetic minority examples by interpolating along $k$-nearest-neighbor segments in feature space rather than replicating existing minority rows, avoiding overfitting decision boundaries and improving minority-class ROC performance when paired with majority undersampling.
- **Modern Mixed-Survey & Leakage Considerations:**
  - Standard Euclidean SMOTE is designed for continuous features; BRFSS 2015 mixes `14` binary indicators, `4` ordinal variables (`GenHlth`, `Age`, `Education`, `Income`), and `3` integer-coded count/continuous features (`BMI`, `MentHlth`, `PhysHlth`). On mixed or categorical spaces, **SMOTE-NC / SMOTE-N** and hybrid boundary-cleaning schemes such as **SMOTE-ENN** (SMOTE + Edited Nearest Neighbors) are better suited to remove noisy overlapping majority/minority borders—particularly important because `1,834` identical survey feature profiles span multiple `Diabetes_012` labels.
  - **Strict Leakage Prevention:** All resampling (`SMOTE`, `SMOTE-ENN`, `SMOTE-Tomek`, random undersampling) and scaling must be encapsulated inside `imblearn.pipeline.Pipeline` and applied **strictly within training folds** during Stratified 5-Fold Cross-Validation, never before train/test splitting or prior to CV fold assignment.

### 1.4 Ordinal Decomposition for Progressive Clinical Stages
- **Reference:** Frank, E., & Hall, M. (2001). *"A Simple Approach to Ordinal Classification."* *Proceedings of the 12th European Conference on Machine Learning (ECML)*, Lecture Notes in Computer Science, Springer.
- **Summary:** Decomposes an $N$-class ordinal target ($g_1 < g_2 < \dots < g_N$) into $N - 1$ binary classification problems predicting exceedance probabilities $P(y > g_i)$, then algebraically recovers per-class probabilities without assuming equal metric intervals between classes.
- **Relevance to Project:** `Diabetes_012` reflects an ordered metabolic continuum (`0: No Diabetes < 1: Prediabetes < 2: Diabetes`). Frank & Hall ordinal decomposition yields two clinically interpretable binary sub-tasks—`P(y > 0)` (at-risk vs. healthy) and `P(y > 1)` (clinical diabetes vs. non-diabetes/prediabetes)—allowing direct Week 4 comparison against flat multiclass softmax models, hierarchical two-stage models (`0` vs. `{1, 2}`, then `1` vs. `2`), and One-vs-Rest threshold tuning.

### 1.5 Unified Game-Theoretic Model Interpretability (SHAP)
- **Reference:** Lundberg, S. M., & Lee, S.-I. (2017). *"A Unified Approach to Interpreting Model Predictions."* *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
- **Summary:** Introduced **SHAP (SHapley Additive exPlanations)**, proving that Shapley values from cooperative game theory provide the unique additive feature attribution satisfying *local accuracy*, *missingness*, and *consistency*, while unifying LIME, DeepLIFT, and Shapley sampling/regression approaches.
- **Relevance to Project:** Using `shap.TreeExplainer` on gradient-boosted ensembles (LightGBM, XGBoost, CatBoost) enables **per-class global explanations** (identifying which features drive Class 1 *Prediabetes* vs. Class 2 *Diabetes*) and **local waterfall explanations** for individual risk profiles and misclassified cases, complementing statistical tests, feature selection rankings, and association rules.

### 1.6 BRFSS Multi-Class & Imbalanced Diabetes ML Context
- **Ullah, Z., Saleem, F., Jamjoom, M. J. A.-A., et al. (2022).** *"Detecting High-Risk Factors and Early Diagnosis of Diabetes Using Machine Learning Methods."* *Computational Intelligence and Neuroscience* (DOI: `10.1155/2022/2557795`). Investigated BRFSS survey data with severe class imbalance, integrating **SMOTE-ENN** to rebalance training distributions and identifying high-risk clinical/demographic markers including obesity, age, and hypertension.
- **Alsayed, A. O., Ismail, N. A., Hasan, L., Binsawad, M., & Embarak, F. (2025).** *"Leveraging a hybrid convolutional gated recursive diabetes prediction and severity grading model through a mobile app."* *PeerJ Computer Science* (DOI: `10.7717/peerj-cs.2642`). Demonstrates multi-stage diabetes prediction and severity grading on BRFSS 2015 health indicators integrated into a user-facing clinical decision-support application.
- **Project Benchmark Expectations (`docs/PLAN.md`):** Prior BRFSS three-class literature and overlapping self-reported profiles indicate Class 1 (*Prediabetes*) is intrinsically hard to isolate; achieving **Macro-F1 around `0.40–0.50`** with meaningful Class 1 recall is a realistic target, requiring honest error analysis alongside binary/hierarchical comparisons.

---

## 2. Week 1 Team Decisions on Data Quality & Preprocessing

### 2.1 Duplicate Handling Strategy (Retain Primary + Parallel Pre-Split Deduplication)
Verified exact diagnostics from `load_raw_data()` and `reports/data_validation.json` (`253,680` rows, `22` columns, `0` missing values):
- **Full exact duplicates (all 22 columns):** `23,899` rows (`9.4209%` of raw dataset), leaving `229,781` unique rows.
  - Class `0` (*No Diabetes*): `23,648` duplicates (`98.95%` of all duplicate rows; `11.07%` of Class 0).
  - Class `1` (*Prediabetes*): `2` duplicates (`0.04%` of Class 1).
  - Class `2` (*Diabetes*): `249` duplicates (`0.70%` of Class 2).
- **Feature-only duplicates (21 features):** `25,772` rows.
- **Conflicting-label feature groups:** `1,834` unique feature profiles spanning `6,120` rows carry **multiple distinct labels** (`1,497` groups with `{0, 2}`, `268` with `{0, 1}`, `39` with `{0, 1, 2}`, and `30` with `{1, 2}`).

**Team Decision:**
1. **Primary Dataset (`train.parquet` / `test.parquet`):** **Retain** all `253,680` rows in the primary modeling pipeline (`stratified 80/20 split`, `RANDOM_STATE = 42`). Because BRFSS features are predominantly binary/coarse ordinal self-reports, identical low-risk profiles (e.g., healthy non-smokers without hypertension or high cholesterol) legitimately recur across independent respondents. Removing them distorts true population prevalence (`84.24% / 1.83% / 13.93%` $\rightarrow$ `82.71% / 2.01% / 15.27%`) and inflates apparent baseline minority density.
2. **Parallel Deduplicated Benchmark (`train_dedup.parquet` / `test_dedup.parquet`):** Maintain a secondary deduplicated track via `split_and_save(df, deduplicate=True, suffix="_dedup")` (`src/data_mining/data.py`), where `drop_duplicates(keep="first")` is executed **strictly before** the stratified 80/20 split (`229,781` total unique rows). Running models on both tracks prevents cross-split duplicate memorization leakage in the dedup benchmark while empirically quantifying how duplicate removal affects generalization, calibration, and Class 1 recall.
3. **Conflicting Labels:** Conflicting-label rows are retained rather than arbitrarily relabeled or dropped because they represent authentic epistemic uncertainty (unobserved clinical biomarkers such as fasting glucose/HbA1c) in survey data.

### 2.2 BMI Outlier Inspection & Clipping (`BMI > 70`)
Verified distribution diagnostics from `load_raw_data()` and `reports/data_validation.json`:
- **Observed raw `BMI` range:** `[12, 98]` (`0` rows `< 12`; `584` rows `> 70`, representing `0.2302%` of all rows).
- **Quantile jump:** `P25 = 24`, `Median = 27`, `P75 = 31`, `P95 = 40`, `P99 = 50`, `P99.5 = 55`, jumping sharply to `P99.9 = 81` and `Max = 98`.
- **Class mix above 70:** Among the `584` rows with `BMI > 70`, `496` (`84.93%`) are Class 0, `12` (`2.05%`) are Class 1, and `76` (`13.01%`) are Class 2—closely matching the global baseline (`84.24% / 1.83% / 13.93%`) rather than extreme clinical obesity risk, strongly indicating self-reported height/weight entry or unit-conversion artifacts in BRFSS interviews.

**Team Decision:**
- **Clip `BMI` to `[12.0, 70.0]` inside `DiabetesFeatureEngineer(clip_bmi=True, bmi_min=12.0, bmi_max=70.0)`** (`src/data_mining/features.py`).
- **Rationale:**
  1. **Zero Data Leakage:** Clipping uses fixed physiological/domain bounds (`[12, 70]`) row-wise and statelessly rather than dataset-level quantile/IQR thresholds, so it is safe inside any `Pipeline`.
  2. **Stabilizes Scaling & Distance-Based Models:** Prevents `BMI` values up to `98` from inflating `StandardScaler` variance and distorting Logistic Regression, KNN, and K-Means/K-Prototypes distances.
  3. **Preserves WHO Clinical Categorization:** Every clipped value at `70.0` remains firmly in WHO Obesity Class III (`BMI >= 40`, `BMI_Category = 5`), preserving clinically severe obesity signal without losing any records.

---

## 3. Summary of Discretization Scheme for Association Rules & Unsupervised Analysis
Documented in `notebooks/02_preprocessing.ipynb` and aligned with `docs/PLAN.md` (Section 5.6) and `src/data_mining/features.py`:
- **`BMI` $\rightarrow$ WHO 6-Tier (`BMI_Category`):** `<18.5` (Underweight), `18.5–24.9` (Normal), `25.0–29.9` (Overweight), `30.0–34.9` (Obesity I), `35.0–39.9` (Obesity II), `>=40.0` (Obesity III). *(Note: integer-coded `BMI` in BRFSS makes `19–24` Normal, `25–29` Overweight, `30–34` Obesity I, `35–39` Obesity II, `>=40` Obesity III, `<=18` Underweight.)*
- **`Age` (codes 1–13) $\rightarrow$ 3 Life-Stage Tiers (`Age_Group`):** `1–4` (`18–39`, Young Adult), `5–9` (`40–64`, Middle-Aged), `10–13` (`65+`, Older Adult).
- **`GenHlth` (codes 1–5) $\rightarrow$ 3 Health Tiers:** `1–2` (Excellent/Very Good), `3` (Good), `4–5` (Fair/Poor).
- **`MentHlth` & `PhysHlth` (0–30 days) $\rightarrow$ 3 CDC Frequent-Distress Tiers:** `0` days (None), `1–13` days (Mild/Moderate), `14–30` days (Frequent Mental/Physical Distress).

---

*Note: All modeling conclusions and prototype risk tools carry the required project disclaimer: "This application is for educational and research purposes only and does not replace professional medical diagnosis."*

---

## 4. V2 Upgrade Reference

For the Revision 2 upgrade spanning multi-source preprocessing (**Track A**, **Track B1** CDC BRFSS 2015 full raw data, and **Track B2** BRFSS 2021 temporal external validation), True Nested Cross-Fitting (`5 Outer × 4 Inner`), model architecture selection (`CatBoost`, `XGBoost`, `LightGBM`, Deep Tabular, `Spline LR`), and honest 3-tier SHAP governance, see:
- [v2_pipeline_guide.md](v2_pipeline_guide.md) — distilled implementation guide for preprocessing, analysis process, and recommended models.
- [PLAN_v2.md](../PLAN_v2.md) — full authoritative Revision 2 specification and adversarial review log.
