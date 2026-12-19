"""Unsupervised health-profile clustering and Streamlit-ready cluster inference."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from kmodes.kprototypes import KPrototypes
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from data_mining.config import (
    AGE_CODE_LABELS,
    BINARY_COLS,
    CONTINUOUS_COLS,
    ORDINAL_COLS,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
    TARGET_COL,
)

NUMERIC_CLUSTERING_COLS: list[str] = [*CONTINUOUS_COLS, *ORDINAL_COLS]
BMI_CLIP_MIN: float = 12.0
BMI_CLIP_MAX: float = 70.0


def _validate_clustering_input(X_df: pd.DataFrame | dict[str, Any]) -> pd.DataFrame:
    """Validate feature-only clustering input and explicitly block target leakage."""
    if isinstance(X_df, dict):
        df = pd.DataFrame([X_df])
    elif isinstance(X_df, pd.DataFrame):
        df = X_df
    else:
        raise TypeError(f"Expected pd.DataFrame or dict, got {type(X_df).__name__}.")

    if TARGET_COL in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' must NEVER be included in clustering features."
        )

    missing = [col for col in RAW_FEATURE_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required clustering columns: {missing}")

    work = df[RAW_FEATURE_COLS].copy()
    work["BMI"] = work["BMI"].astype(np.float64).clip(lower=BMI_CLIP_MIN, upper=BMI_CLIP_MAX)
    return work


def prepare_clustering_features(
    X_df: pd.DataFrame | dict[str, Any],
    scaler: StandardScaler | None = None,
    return_scaler: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, StandardScaler]:
    """Scale continuous/ordinal features while preserving binary {0, 1} indicators.

    Strictly operates on the 21 RAW_FEATURE_COLS without Diabetes_012.
    """
    work = _validate_clustering_input(X_df)

    num_values = work[NUMERIC_CLUSTERING_COLS].to_numpy(dtype=np.float64)
    if scaler is None:
        fitted_scaler = StandardScaler()
        num_scaled = fitted_scaler.fit_transform(num_values)
    else:
        fitted_scaler = scaler
        num_scaled = fitted_scaler.transform(num_values)

    scaled_df = pd.DataFrame(
        num_scaled,
        columns=NUMERIC_CLUSTERING_COLS,
        index=work.index,
    )
    for col in BINARY_COLS:
        col_vals = np.round(work[col].to_numpy(dtype=np.float64)).astype(np.int8)
        scaled_df[col] = np.clip(col_vals, 0, 1)

    if return_scaler:
        return scaled_df, fitted_scaler
    return scaled_df


def _subsample_features(
    X_train: pd.DataFrame,
    sample_size: int | None,
    random_state: int,
    stratify_col: str | None = None,
) -> pd.DataFrame:
    """Subsample rows reproducibly without ever referencing Diabetes_012."""
    if sample_size is None or len(X_train) <= sample_size:
        return X_train
    if stratify_col is not None and stratify_col in X_train.columns:
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            train_size=sample_size,
            random_state=random_state,
        )
        idx, _ = next(splitter.split(X_train, X_train[stratify_col]))
        return X_train.iloc[idx]
    return X_train.sample(n=sample_size, random_state=random_state)


def run_kmeans_sweep(
    X_train: pd.DataFrame,
    k_range: range | list[int] = range(2, 9),
    sample_size: int = 50_000,
    sil_sample: int = 10_000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate K-Means across k values using Inertia, Silhouette, and Davies-Bouldin."""
    X_sub = _subsample_features(X_train, sample_size=sample_size, random_state=random_state)
    X_prep = prepare_clustering_features(X_sub)
    X_mat = X_prep.to_numpy(dtype=np.float64)

    rows: list[dict[str, float | int]] = []
    for k in k_range:
        t0 = time.perf_counter()
        km = KMeans(
            n_clusters=int(k),
            init="k-means++",
            n_init=10,
            max_iter=300,
            random_state=random_state,
        )
        labels = km.fit_predict(X_mat)
        elapsed = time.perf_counter() - t0

        sil = float(
            silhouette_score(
                X_mat,
                labels,
                sample_size=min(sil_sample, len(X_mat)),
                random_state=random_state,
            )
        )
        db = float(davies_bouldin_score(X_mat, labels))
        rows.append(
            {
                "k": int(k),
                "inertia": float(km.inertia_),
                "silhouette": sil,
                "davies_bouldin": db,
                "fit_time_sec": round(elapsed, 3),
            }
        )

    return pd.DataFrame(rows)


def run_kprototypes_sweep(
    X_train: pd.DataFrame,
    k_range: range | list[int] = range(2, 7),
    sample_size: int = 12_000,
    sil_sample: int = 6_000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate K-Prototypes across k values on mixed numeric/ordinal + binary features."""
    X_sub = _subsample_features(X_train, sample_size=sample_size, random_state=random_state)
    X_prep = prepare_clustering_features(X_sub)
    cat_indices = list(range(len(NUMERIC_CLUSTERING_COLS), X_prep.shape[1]))
    X_mat = X_prep.to_numpy(dtype=np.float64)

    rows: list[dict[str, float | int]] = []
    for k in k_range:
        t0 = time.perf_counter()
        kp = KPrototypes(
            n_clusters=int(k),
            init="Huang",
            n_init=2,
            max_iter=25,
            n_jobs=1,
            random_state=random_state,
        )
        labels = kp.fit_predict(X_mat, categorical=cat_indices)
        elapsed = time.perf_counter() - t0

        if len(np.unique(labels)) > 1:
            sil = float(
                silhouette_score(
                    X_mat,
                    labels,
                    sample_size=min(sil_sample, len(X_mat)),
                    random_state=random_state,
                )
            )
            db = float(davies_bouldin_score(X_mat, labels))
        else:
            sil = float("nan")
            db = float("nan")

        rows.append(
            {
                "k": int(k),
                "cost": float(kp.cost_),
                "silhouette": sil,
                "davies_bouldin": db,
                "fit_time_sec": round(elapsed, 3),
            }
        )

    return pd.DataFrame(rows)


def run_agglomerative_subset(
    X_train: pd.DataFrame,
    n_clusters: int,
    sample_size: int = 4_000,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run Ward AgglomerativeClustering on a 4,000-row GenHlth-stratified feature subset."""
    X_sub = _subsample_features(
        X_train,
        sample_size=sample_size,
        random_state=random_state,
        stratify_col="GenHlth",
    )
    X_prep = prepare_clustering_features(X_sub)
    X_mat = X_prep.to_numpy(dtype=np.float64)

    t0 = time.perf_counter()
    agg = AgglomerativeClustering(n_clusters=int(n_clusters), linkage="ward")
    labels = agg.fit_predict(X_mat)
    elapsed = time.perf_counter() - t0

    sil = float(silhouette_score(X_mat, labels))
    db = float(davies_bouldin_score(X_mat, labels))

    return {
        "n_clusters": int(n_clusters),
        "labels": labels,
        "silhouette": sil,
        "davies_bouldin": db,
        "sample_indices": X_sub.index.to_numpy(),
        "fit_time_sec": round(elapsed, 3),
    }


def build_cluster_profiles(
    X_df: pd.DataFrame,
    labels: np.ndarray | pd.Series,
    y_series: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """Build post-hoc demographic, clinical, and diabetes-rate profiles per cluster."""
    work = _validate_clustering_input(X_df)
    labels_arr = np.asarray(labels, dtype=int)
    y_arr = np.asarray(y_series, dtype=int)

    if not (len(work) == len(labels_arr) == len(y_arr)):
        raise ValueError(
            f"Length mismatch: X={len(work)}, labels={len(labels_arr)}, y={len(y_arr)}."
        )

    work["cluster_id"] = labels_arr
    work["_y"] = y_arr

    total_n = len(work)
    overall_at_risk = float(np.mean(np.isin(y_arr, [1, 2])) * 100.0)

    binary_summary_cols = [
        "HighBP",
        "HighChol",
        "HeartDiseaseorAttack",
        "Smoker",
        "PhysActivity",
        "DiffWalk",
        "Stroke",
        "Sex",
    ]

    rows: list[dict[str, float | int]] = []
    for cid in sorted(np.unique(labels_arr).tolist()):
        sub = work[work["cluster_id"] == cid]
        n_c = len(sub)
        y_c = sub["_y"].to_numpy()

        pct_no = float(np.mean(y_c == 0) * 100.0)
        pct_pre = float(np.mean(y_c == 1) * 100.0)
        pct_diab = float(np.mean(y_c == 2) * 100.0)
        pct_risk = pct_pre + pct_diab

        row: dict[str, float | int] = {
            "cluster_id": int(cid),
            "size": int(n_c),
            "pct_total": round(100.0 * n_c / total_n, 2),
            "mean_BMI": round(float(sub["BMI"].mean()), 2),
            "mean_Age": round(float(sub["Age"].mean()), 2),
            "mean_GenHlth": round(float(sub["GenHlth"].mean()), 2),
            "mean_PhysHlth": round(float(sub["PhysHlth"].mean()), 2),
            "mean_MentHlth": round(float(sub["MentHlth"].mean()), 2),
            "mean_Income": round(float(sub["Income"].mean()), 2),
            "mean_Education": round(float(sub["Education"].mean()), 2),
        }
        for col in binary_summary_cols:
            out_col = "pct_Male" if col == "Sex" else f"pct_{col}"
            row[out_col] = round(float(sub[col].mean() * 100.0), 2)

        row["pct_no_diabetes"] = round(pct_no, 2)
        row["pct_prediabetes"] = round(pct_pre, 2)
        row["pct_diabetes"] = round(pct_diab, 2)
        row["pct_at_risk"] = round(pct_risk, 2)
        row["risk_ratio_vs_train"] = round(pct_risk / max(overall_at_risk, 1e-6), 2)
        rows.append(row)

    return pd.DataFrame(rows)


def _weighted_cohort_means(profiles_df: pd.DataFrame) -> dict[str, float]:
    """Compute size-weighted population baselines across cluster profile columns."""
    weights = profiles_df["size"].to_numpy(dtype=np.float64)
    total_w = float(weights.sum())
    numeric_cols = [
        c
        for c in profiles_df.columns
        if c not in {"cluster_id", "size", "pct_total"}
        and pd.api.types.is_numeric_dtype(profiles_df[c])
    ]
    return {
        col: float(np.sum(profiles_df[col].to_numpy(dtype=np.float64) * weights) / total_w)
        for col in numeric_cols
    }


def _approximate_age_bracket(mean_age_code: float) -> str:
    """Map continuous mean BRFSS Age code (1-13) to its nearest bracket label."""
    code = int(np.clip(round(mean_age_code), 1, 13))
    return AGE_CODE_LABELS[code]


def assign_cluster_names(profiles_df: pd.DataFrame) -> dict[int, dict[str, Any]]:
    """Assign accurate, data-driven names and descriptions strictly from cluster statistics."""
    cohort = _weighted_cohort_means(profiles_df)
    used_names: set[str] = set()
    metadata: dict[int, dict[str, Any]] = {}

    for _, row in profiles_df.sort_values("cluster_id").iterrows():
        cid = int(row["cluster_id"])
        mean_age = float(row["mean_Age"])
        mean_bmi = float(row["mean_BMI"])
        mean_gen = float(row["mean_GenHlth"])
        mean_phys = float(row["mean_PhysHlth"])
        mean_ment = float(row["mean_MentHlth"])
        mean_inc = float(row["mean_Income"])
        pct_bp = float(row["pct_HighBP"])
        pct_chol = float(row["pct_HighChol"])
        pct_hd = float(row["pct_HeartDiseaseorAttack"])
        pct_smoke = float(row["pct_Smoker"])
        pct_act = float(row["pct_PhysActivity"])
        pct_walk = float(row["pct_DiffWalk"])
        pct_at_risk = float(row["pct_at_risk"])
        risk_ratio = float(
            row.get("risk_ratio_vs_train", pct_at_risk / max(cohort["pct_at_risk"], 1e-6))
        )

        # 1. Age tier descriptor
        if mean_age >= 9.5:
            age_tag = "Older Adults"
        elif mean_age >= 6.5:
            age_tag = "Middle-Aged"
        else:
            age_tag = "Younger Adults"

        # 2. Rank salient clinical/behavioral deviations relative to cohort baseline
        trait_candidates: list[tuple[float, str]] = []
        if mean_phys - cohort["mean_PhysHlth"] >= 4.0 or pct_walk - cohort["pct_DiffWalk"] >= 15.0:
            trait_candidates.append(
                (
                    max(
                        mean_phys - cohort["mean_PhysHlth"],
                        (pct_walk - cohort["pct_DiffWalk"]) / 3.0,
                    ),
                    "Poor Physical Health & Mobility Limits",
                )
            )
        if mean_ment - cohort["mean_MentHlth"] >= 3.5:
            trait_candidates.append((mean_ment - cohort["mean_MentHlth"], "High Mental Distress"))
        if pct_bp - cohort["pct_HighBP"] >= 12.0 or pct_chol - cohort["pct_HighChol"] >= 12.0:
            trait_candidates.append(
                (
                    (pct_bp - cohort["pct_HighBP"] + pct_chol - cohort["pct_HighChol"]) / 5.0,
                    "Cardiometabolic Burden",
                )
            )
        if pct_hd - cohort["pct_HeartDiseaseorAttack"] >= 8.0:
            trait_candidates.append(
                ((pct_hd - cohort["pct_HeartDiseaseorAttack"]) / 2.0, "Elevated Heart Disease")
            )
        if mean_bmi >= 31.0 or mean_bmi - cohort["mean_BMI"] >= 2.5:
            trait_candidates.append(
                (max(mean_bmi - cohort["mean_BMI"], 1.5), "Elevated BMI / Obesity")
            )
        if pct_smoke - cohort["pct_Smoker"] >= 10.0:
            trait_candidates.append(
                ((pct_smoke - cohort["pct_Smoker"]) / 4.0, "Higher Smoking Rate")
            )
        if cohort["mean_Income"] - mean_inc >= 1.2:
            trait_candidates.append(
                ((cohort["mean_Income"] - mean_inc) * 2.5, "Lower Socioeconomic Status")
            )
        if (
            pct_act - cohort["pct_PhysActivity"] >= 5.0
            and mean_gen <= 2.4
            and pct_bp < cohort["pct_HighBP"]
        ):
            trait_candidates.append((5.0, "Active & Low Cardiometabolic Risk"))
        if mean_inc - cohort["mean_Income"] >= 0.8 and mean_gen <= 2.3:
            trait_candidates.append(
                ((mean_inc - cohort["mean_Income"]) * 2.0, "Higher-Income Healthy")
            )

        trait_candidates.sort(key=lambda item: item[0], reverse=True)
        chosen_traits = [label for _, label in trait_candidates[:2]]
        if not chosen_traits:
            if mean_bmi >= 27.5:
                chosen_traits.append("Overweight Moderate-Risk")
            else:
                chosen_traits.append("General Population Baseline")

        short_name = f"{age_tag}: {' & '.join(chosen_traits)}"
        if short_name in used_names:
            short_name = f"{short_name} (Cluster {cid})"
        used_names.add(short_name)

        # 3. Data-driven risk tier from relative at-risk rate
        if risk_ratio >= 1.55:
            risk_tier = "Very High Risk"
        elif risk_ratio >= 1.15:
            risk_tier = "Elevated Risk"
        elif risk_ratio >= 0.50:
            risk_tier = "Moderate Risk"
        else:
            risk_tier = "Low Risk"

        age_bracket = _approximate_age_bracket(mean_age)
        description = (
            f"Accounts for {row['pct_total']:.1f}% of training respondents (n={int(row['size']):,}). "
            f"Typical profile: mean Age code {mean_age:.1f} (~{age_bracket} bracket), "
            f"mean BMI {mean_bmi:.1f}, GenHlth {mean_gen:.2f}/5, "
            f"PhysHlth {mean_phys:.1f}d/mo, MentHlth {mean_ment:.1f}d/mo, "
            f"Income {mean_inc:.1f}/8. "
            f"Prevalences: HighBP {pct_bp:.1f}%, HighChol {pct_chol:.1f}%, "
            f"HeartDisease {pct_hd:.1f}%, DiffWalk {pct_walk:.1f}%, "
            f"Smoker {pct_smoke:.1f}%, PhysActivity {pct_act:.1f}%. "
            f"Post-hoc diabetes burden ({risk_tier}, {risk_ratio:.2f}x cohort average): "
            f"{row['pct_diabetes']:.2f}% Diabetes, {row['pct_prediabetes']:.2f}% Prediabetes "
            f"({pct_at_risk:.2f}% combined At-Risk)."
        )

        profile_summary = {
            "size": int(row["size"]),
            "pct_total": float(row["pct_total"]),
            "mean_BMI": mean_bmi,
            "mean_Age": mean_age,
            "mean_GenHlth": mean_gen,
            "mean_PhysHlth": mean_phys,
            "mean_MentHlth": mean_ment,
            "mean_Income": mean_inc,
            "mean_Education": float(row["mean_Education"]),
            "pct_HighBP": pct_bp,
            "pct_HighChol": pct_chol,
            "pct_HeartDiseaseorAttack": pct_hd,
            "pct_Smoker": pct_smoke,
            "pct_PhysActivity": pct_act,
            "pct_DiffWalk": pct_walk,
        }

        metadata[cid] = {
            "cluster_id": cid,
            "cluster_name": short_name,
            "risk_tier": risk_tier,
            "description": description,
            "diabetes_rates": {
                "no_diabetes_pct": float(row["pct_no_diabetes"]),
                "prediabetes_pct": float(row["pct_prediabetes"]),
                "diabetes_pct": float(row["pct_diabetes"]),
                "at_risk_pct": pct_at_risk,
            },
            "profile_summary": profile_summary,
        }

    return metadata


class HealthProfileClusterer:
    """Top-level picklable K-Means health-profile clusterer for batch and Streamlit inference."""

    def __init__(
        self,
        n_clusters: int = 5,
        n_init: int = 10,
        max_iter: int = 300,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

        self.scaler_: StandardScaler | None = None
        self.kmeans_: KMeans | None = None
        self.feature_names_: list[str] = [*NUMERIC_CLUSTERING_COLS, *BINARY_COLS]
        self.profiles_df_: pd.DataFrame | None = None
        self.cluster_metadata_: dict[int, dict[str, Any]] = {}

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray | None = None,
    ) -> HealthProfileClusterer:
        """Fit StandardScaler + KMeans strictly on X_train; attach post-hoc profiles if y given."""
        X_prep, scaler = prepare_clustering_features(X_train, return_scaler=True)
        X_mat = X_prep.to_numpy(dtype=np.float64)

        km = KMeans(
            n_clusters=self.n_clusters,
            init="k-means++",
            n_init=self.n_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        labels = km.fit_predict(X_mat)

        self.scaler_ = scaler
        self.kmeans_ = km
        self.feature_names_ = list(X_prep.columns)

        if y_train is not None:
            self.profiles_df_ = build_cluster_profiles(X_train, labels, y_train)
            self.cluster_metadata_ = assign_cluster_names(self.profiles_df_)
        else:
            self.profiles_df_ = None
            self.cluster_metadata_ = {
                int(cid): {
                    "cluster_id": int(cid),
                    "cluster_name": f"Health Profile Cluster {cid}",
                    "risk_tier": "Unknown",
                    "description": "Cluster fitted without post-hoc label profiling.",
                    "diabetes_rates": {},
                    "profile_summary": {},
                }
                for cid in range(self.n_clusters)
            }
        return self

    def _transform_to_matrix(self, X_raw_df: pd.DataFrame | dict[str, Any]) -> np.ndarray:
        """Fast feature preparation path for single-row Streamlit and batch inference."""
        if self.scaler_ is None or self.kmeans_ is None:
            raise RuntimeError("HealthProfileClusterer must be fitted before prediction.")

        if isinstance(X_raw_df, dict):
            if TARGET_COL in X_raw_df:
                raise ValueError(f"Target column '{TARGET_COL}' is not allowed.")
            num_arr = np.array(
                [
                    [
                        float(np.clip(X_raw_df["BMI"], BMI_CLIP_MIN, BMI_CLIP_MAX))
                        if col == "BMI"
                        else float(X_raw_df[col])
                        for col in NUMERIC_CLUSTERING_COLS
                    ]
                ],
                dtype=np.float64,
            )
            bin_arr = np.array(
                [[round(float(X_raw_df[col])) for col in BINARY_COLS]],
                dtype=np.float64,
            )
            num_scaled = self.scaler_.transform(num_arr)
            return np.hstack([num_scaled, np.clip(bin_arr, 0.0, 1.0)])

        X_prep = prepare_clustering_features(X_raw_df, scaler=self.scaler_, return_scaler=False)
        return X_prep.to_numpy(dtype=np.float64)

    def predict(self, X_raw_df: pd.DataFrame | dict[str, Any]) -> np.ndarray:
        """Predict cluster IDs for raw 21-feature input rows."""
        X_mat = self._transform_to_matrix(X_raw_df)
        return self.kmeans_.predict(X_mat).astype(int)

    def predict_profile(
        self,
        X_raw_df: pd.DataFrame | dict[str, Any],
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Return rich cluster metadata for Streamlit single-row or batch inference."""
        cluster_ids = self.predict(X_raw_df)
        results = [dict(self.cluster_metadata_[int(cid)]) for cid in cluster_ids]
        if isinstance(X_raw_df, dict) or len(results) == 1:
            return results[0]
        return results
