# Technical Notes: Unsupervised Learning & Application Design (Agent 5)

> **Project:** Three-Class Diabetes Prediction Using BRFSS 2015 Dataset  
> **Scope:** Clustering (`src/data_mining/clustering.py`), Association Rule Mining (`src/data_mining/rules.py`), and Streamlit Demo Architecture (`app/streamlit_app.py`)  
> **Data Policy:** All unsupervised discovery operates **strictly on the training split** (`load_train_data(deduplicated=False)`, $n = 202{,}944$ rows, 21 input features `RAW_FEATURE_COLS`). `test.parquet` is never accessed during clustering or association rule mining.

---

## 1. Dataset & Leakage-Prevention Constraints

From `reports/data_validation.json` and `src/data_mining/data.py`:
- **Full BRFSS 2015 dataset:** 253,680 rows $\times$ 22 columns (0 missing values; 23,899 exact duplicate rows = 9.4209%; 584 rows with `BMI > 70`, max 98).
- **Training split (`train.parquet`):** 202,944 rows (stratified 80/20 split, `RANDOM_STATE = 42`) with severe class imbalance:
  - Class `0` (*No Diabetes*): 170,962 rows (~84.24%)
  - Class `1` (*Prediabetes*): 3,705 rows (~1.83%)
  - Class `2` (*Diabetes*): 28,277 rows (~13.93%)
- **21 Mixed-Type Input Features (`RAW_FEATURE_COLS`):**
  - **Continuous (3):** `BMI`, `MentHlth`, `PhysHlth`
  - **Ordinal (4):** `GenHlth` (1–5), `Age` (1–13), `Education` (1–6), `Income` (1–8)
  - **Binary `{0, 1}` (14):** `HighBP`, `HighChol`, `CholCheck`, `Smoker`, `Stroke`, `HeartDiseaseorAttack`, `PhysActivity`, `Fruits`, `Veggies`, `HvyAlcoholConsump`, `AnyHealthcare`, `NoDocbcCost`, `DiffWalk`, `Sex`
- **Strict Unsupervised Isolation:** `_validate_clustering_input()` explicitly rejects any DataFrame containing `Diabetes_012` (`TARGET_COL`), guaranteeing that cluster centroids and assignments are learned exclusively from health and demographic profiles. `Diabetes_012` is only cross-tabulated **post-hoc** in `build_cluster_profiles()`.

---

## 2. Clustering Architecture & Trade-Offs

### 2.1 Feature Preprocessing (`prepare_clustering_features`)
Raw `BMI` exhibits extreme right-tail outliers up to 98 (584 rows > 70 across the dataset). Following `src/data_mining/features.py`:
1. `BMI` is clipped to $[12.0, 70.0]$.
2. Continuous and ordinal columns (`NUMERIC_CLUSTERING_COLS = ["BMI", "MentHlth", "PhysHlth", "GenHlth", "Age", "Education", "Income"]`) are standardized via `StandardScaler` ($\mu = 0, \sigma = 1$).
3. Binary indicators (`BINARY_COLS`, 14 columns) are retained in $\{0, 1\}$ rather than z-scored, preserving interpretable prevalence scales ($[0, 1]$ variance $\le 0.25$) and directly matching the mixed-type categorical indices `[7..20]` expected by K-Prototypes.

### 2.2 Algorithm Comparison: K-Prototypes vs. K-Means vs. Agglomerative Clustering

| Dimension | K-Prototypes (`kmodes`) | K-Means (`scikit-learn`) | Ward Agglomerative (`scikit-learn`) |
|---|---|---|---|
| **Distance / Objective** | Squared Euclidean on numeric + $\gamma \cdot$ matching dissimilarity on binary | Squared Euclidean on mixed $[z\text{-numeric}, \{0,1\}\text{-binary}]$ | Minimum within-cluster variance increase (Ward linkage) |
| **Time Complexity** | $O(n \cdot k \cdot d \cdot I)$ in pure Python/NumPy loops | $O(n \cdot k \cdot d \cdot I)$ in vectorized C/Cython + OpenMP | $O(n^2)$ memory and $O(n^2)$–$O(n^3)$ time |
| **Memory Complexity** | $O(n \cdot d)$ | $O(n \cdot d)$ | $O(n^2)$ pairwise dissimilarity matrix |
| **Scalability to $n=202{,}944$** | Slow on full 202k rows; practical on subsamples | Scales easily to full 202,944 rows in seconds | Infeasible on 202k rows ($\approx 329\text{ GB}$ float64 matrix) |
| **Single-Row Inference** | Supported via `.predict()`, slower Python loop | Instant $O(k \cdot d)$ NumPy centroid dot product (<2 ms/row) | No native `.predict()` for out-of-sample rows |
| **Role in Pipeline** | Mixed-type validation sweep (`k=2..6`, $n=12{,}000$) | Primary sweep (`k=2..8`, $n=50{,}000$) & production `HealthProfileClusterer` | Structural hierarchy sanity check ($n=4{,}000$ subset) |

### 2.3 Computational Complexity, Subsampling & Metric Choices
1. **Sweep Subsampling:**
   - **K-Means sweep (`run_kmeans_sweep`):** $n = 50{,}000$ rows across $k \in \{2, \dots, 8\}$ with `n_init=10`, `max_iter=300`. Using 50k rows (~25% of training data) captures stable global centroids while keeping 7-value sweeps fast.
   - **K-Prototypes sweep (`run_kprototypes_sweep`):** $n = 12{,}000$ rows across $k \in \{2, \dots, 6\}$ with `init="Huang"`, `n_init=2`, `max_iter=25`, **`n_jobs=1`**. Setting `n_jobs=1` avoids Windows `multiprocessing` spawn/pickling overhead, keeping each $k$ fit around ~15 seconds and the 5-value sweep under ~90 seconds.
   - **Agglomerative check (`run_agglomerative_subset`):** $n = 4{,}000$ rows stratified by `GenHlth` (using no label information from `Diabetes_012`). $4{,}000^2 \times 8\text{ B} = 128\text{ MB}$ pairwise matrix fits comfortably in RAM and executes in <1 second.
2. **Cluster Quality Metrics:**
   - **Silhouette Score:** $O(n_{\text{sil}}^2 \cdot d)$ pairwise distances. Evaluated on stratified/random subsamples (`sil_sample=10,000` for K-Means, `6,000` for K-Prototypes, `4,000` for Agglomerative) to avoid $O(202{,}944^2)$ quadratic blowup.
   - **Davies-Bouldin Index:** $O(n \cdot k \cdot d)$ using cluster centroids and intra-cluster dispersions; evaluated on the full sweep subset. Lower values indicate tighter, better-separated clusters.
   - **Final Selection Criterion:** Optimal $k$ is selected jointly from the Elbow (marginal inertia/cost reduction), Silhouette peak/plateau, Davies-Bouldin minimum, and **clinical interpretability** (non-trivial cluster sizes with distinct, non-redundant health phenotypes).

### 2.4 Production Wrapper (`HealthProfileClusterer`)
- Top-level picklable class in `src/data_mining/clustering.py`, persisted to `models/cluster_model.joblib`.
- Fits `StandardScaler` + `KMeans(n_clusters=best_k, init="k-means++", n_init=10)` on the full `X_train` (202,944 rows), then computes post-hoc `profiles_df_` (`build_cluster_profiles`) and data-driven metadata `cluster_metadata_` (`assign_cluster_names`).
- `predict_profile(X_raw_df)` accepts either a single-row `dict` (fast NumPy path bypassing DataFrame construction for Streamlit) or a `pd.DataFrame`, returning `{cluster_id, cluster_name, risk_tier, description, diabetes_rates, profile_summary}` in **<20 ms** per row.

---

## 3. Association Rule Mining Design & Trade-Offs

### 3.1 Domain Discretization (`discretize_for_rules`)
Association rule mining requires discrete boolean items (`dtype=bool` strictly enforced by `mlxtend` 0.25.0). Following `PLAN.md` §5.6, the 21 continuous, ordinal, and binary features are mapped to 37 clinical/demographic items (plus 3 optional target items `Diabetes=0`, `Diabetes=1`, `Diabetes=2`):
- **WHO BMI tiers (6):** `BMI_Underweight` (<18.5), `BMI_Normal` (18.5–24.9), `BMI_Overweight` (25–29.9), `BMI_Obese_I` (30–34.9), `BMI_Obese_II` (35–39.9), `BMI_Obese_III` ($\ge 40$, after clipping `[12, 70]`).
- **Age tiers (3):** `Age_Young_18_39` (1–4), `Age_Middle_40_64` (5–9), `Age_Senior_65plus` (10–13).
- **Self-rated & recent health (9):** `GenHlth_{Good(1-2), Fair(3), Poor(4-5)}`, `MentHlth_{0d, 1_13d, 14plus}`, `PhysHlth_{0d, 1_13d, 14plus}`.
- **Socioeconomic (5):** `Income_{Low(1-3), Mid(4-6), High(7-8)}`, `Edu_{HighSchoolOrLess(1-4), College(5-6)}`.
- **Binary risk indicators (14):** `HighBP=1`, `HighChol=1`, `Smoker=1`, `Stroke=1`, `HeartDisease=1`, `NoPhysActivity`, `NoFruits`, `NoVeggies`, `HvyAlcohol=1`, `DiffWalk=1`, `NoHealthcare`, `NoDocbcCost=1`, `Male`, `Female`. (`CholCheck=1` is omitted because >96% prevalence generates trivial tautological itemsets.)

### 3.2 FP-Growth vs. Apriori
- **Apriori:** Generates candidate itemsets level-by-level ($C_k$ from $L_{k-1} \bowtie L_{k-1}$) and scans the transaction matrix per level. Worst-case complexity is $O(2^{|I|} \cdot n)$ when `min_support` is low, causing severe memory and runtime bottlenecks.
- **FP-Growth:** Builds a compressed **FP-Tree** in only 2 dataset passes (1st pass counts item frequencies and prunes below `min_support`; 2nd pass inserts sorted frequent items into prefix paths), then mines conditional pattern bases recursively without candidate generation.
- **Equivalence & Benchmark:** Both algorithms are exact and return **identical** frequent itemsets and rule counts for identical thresholds (`50` rules at `min_support=0.03, max_len=3`; `880` at `0.01, max_len=4`; `1,846` at `0.005, max_len=4` on 30,000 stratified training rows). Interestingly, on our 40-item boolean matrix at `n=30,000` and `min_support >= 0.005`, `mlxtend`'s `apriori(..., low_memory=False)` uses vectorized NumPy matrix intersections and ran faster (`0.509s` vs `2.511s` at `0.03`; `3.798s` vs `9.458s` at `0.005`), though its runtime grows sharply ($0.509\text{s} \to 3.655\text{s}$) as `max_len` rises and `min_support` drops, whereas FP-Growth avoids large candidate matrix materialization on the full 202,944-row training set (`9.42s` for `Diabetes=2`, `35.46s` for `min_support=0.002` `Diabetes=1`).

### 3.3 Low-Support & Conditional Mining for Rare Class 1 (`Prediabetes`)
For any rule $A \Rightarrow C$, rule support is bounded above by the consequent's marginal support:
$$\text{support}(A \Rightarrow \text{Diabetes=1}) \le \text{support}(\text{Diabetes=1}) = \frac{3{,}705}{202{,}944} \approx 0.01826\ (1.83\%)$$
Consequently, a typical threshold like `min_support = 0.02` yields **zero rules** for `Diabetes=1`. To discover meaningful prediabetes patterns without combinatorial noise:
1. **Full-Train Low-Support Mining:** `min_support = 0.002` ($\ge 406$ prediabetes co-occurrences), `min_confidence = 0.025` (at least $1.37\times$ the 1.83% baseline), `min_lift = 1.15`, `max_len = 4`.
2. **At-Risk Conditional Subset (`y in {1, 2}`):** Restricting to the 31,982 respondents already in the Prediabetes/Diabetes spectrum raises Class 1 base rate from **1.83% to 11.58%**, isolating which risk profiles distinguish Prediabetes (`1`) from established Diabetes (`2`) using `min_support = 0.015`, `min_confidence = 0.12`, `min_lift = 1.05`, `max_len = 4`.

---

## 4. Streamlit Demo Integration Design (`app/streamlit_app.py` — Stage 4)

The Stage 4 application will integrate supervised prediction, SHAP explainability, unsupervised clustering, and association rules via clean cached loaders (`@st.cache_resource` / `@st.cache_data`):

1. **Mandatory Clinical Disclaimer:** Displays `MEDICAL_DISCLAIMER` verbatim (`"This application is for educational and research purposes only and does not replace professional medical diagnosis."`) in a prominent banner at the top of the UI and in the sidebar.
2. **Artifact Contracts:**
   - **Supervised Model Bundle (`models/final_model_bundle.joblib`, Stage 3):** Provides the calibrated 3-class classifier pipeline, tuned threshold multipliers $[w_0, w_1, w_2]$, and SHAP `TreeExplainer` inputs.
   - **Cluster Model (`models/cluster_model.joblib`, Stage 2):** Loaded `HealthProfileClusterer` exposing `.predict_profile(user_row_dict)` (<20 ms latency) to assign the user to their health-profile cluster, display cohort diabetes/prediabetes rates (`cluster_metadata_`), and compare the user against cluster centroids.
   - **Rule Tables (`reports/rules_diabetes_2.csv`, `reports/rules_diabetes_1.csv`, `reports/rules_at_risk_diabetes_1.csv`):** Converted to active item sets per rule (`antecedents_str.split(" & ")`) and matched in real time against `discretize_for_rules(user_df)` (`True` items) so users see which clinically validated risk combinations apply directly to their profile.
3. **Interactive Tabs / Layout:**
   - **Risk Input Form:** Grouped into Demographics, Body Metrics (BMI calculator/slider), Cardiometabolic History, Lifestyle, and Self-Rated Health using exact `config.py` label mappings (`AGE_CODE_LABELS`, `GENHLTH_LABELS`, `EDUCATION_LABELS`, `INCOME_LABELS`).
   - **Prediction & Explanation Panel:** 3-class probability bar chart, threshold-adjusted risk alert (especially flagging Class 1 Prediabetes / At-Risk), and local SHAP waterfall explanation.
   - **Health Profile Cluster & Matched Risk Rules:** Shows assigned cluster persona, cohort comparison chart, and top matched association rules ranked by Lift and Confidence.
