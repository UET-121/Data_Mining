"""V2 preprocessing contract (PreprocessorV2) and cross-fitted target encoding.

Preserves v1 `src/data_mining/features.py` untouched while implementing the Track A
multi-schema preprocessing spec from docs/PLAN_v2.md (Section 4.2).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from data_mining.config import (
    ENGINEERED_COLS,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
)
from data_mining.features import (
    DiabetesFeatureEngineer,
    _bmi_to_who_category,
)

SCHEMA_VERSION: str = "2.0.0"
MISSING_TOKEN: str = "__MISSING__"
UNKNOWN_TOKEN: str = "__UNKNOWN__"

SchemaName = Literal["tree_numeric", "tree_catboost_cat", "neural_linear"]
FeatureGroupName = Literal["G0", "G1", "G2", "G3"]

G0_COLS: list[str] = [*RAW_FEATURE_COLS, *ENGINEERED_COLS]
G1_COLS: list[str] = ["BP_Chol_State", "PhysShareOfUnhealthy"]
G2_COLS: list[str] = [
    "BMI_x_Age",
    "BMI_x_GenHlth",
    "CardioRisk_x_Age",
    "GenHlth_per_Lifestyle",
    "CholCheck_x_Age",
    "HasUnmetNeed",
    "NoDocbcCost_x_LowIncome",
]
LOG1P_COLS: list[str] = [
    "log1p_PhysHlth",
    "log1p_MentHlth",
    "log1p_TotalUnhealthyDays",
]

TE_PAIRS_V2: tuple[tuple[str, str], ...] = (
    ("Age_Group", "BMI_Category"),
    ("GenHlth", "BMI_Category"),
    ("BP_Chol_State", "Age_Group"),
    ("BP_Chol_State", "DiffWalk"),
    ("Income", "GenHlth"),
    ("Age", "GenHlth"),
)
TE_CLASSES_V2: tuple[int, int] = (1, 2)

CATBOOST_CAT_BASE_COLS: tuple[str, ...] = (
    "GenHlth",
    "Age",
    "Education",
    "Income",
    "BMI_Category",
    "Age_Group",
    "BP_Chol_State",
)
CATBOOST_CAT_COLS: list[str] = [f"{col}_cat" for col in CATBOOST_CAT_BASE_COLS]

VALID_FEATURE_GROUPS: tuple[FeatureGroupName, ...] = ("G0", "G1", "G2", "G3")

MODEL_SCHEMAS_V2: dict[str, dict[str, Any]] = {
    "tree_numeric": {
        "allow_target_encoding": True,
        "add_cat_copies": False,
        "add_log1p": False,
        "scale_numeric": False,
        "cat_cols": [],
    },
    "tree_catboost_cat": {
        "allow_target_encoding": False,
        "add_cat_copies": True,
        "add_log1p": False,
        "scale_numeric": False,
        "cat_cols": list(CATBOOST_CAT_COLS),
    },
    "neural_linear": {
        "allow_target_encoding": False,
        "add_cat_copies": False,
        "add_log1p": True,
        "scale_numeric": True,
        "cat_cols": [],
    },
}

SPLINE_CANDIDATE_COLS: tuple[str, ...] = (
    "BMI",
    "PhysHlth",
    "MentHlth",
    "Age",
    "GenHlth",
    "Education",
    "Income",
)


def te_pair_key(pair: tuple[str, str]) -> str:
    """Return canonical string key for a 2D target-encoding feature pair."""
    return f"{pair[0]}__{pair[1]}"


def te_output_cols(
    pairs: tuple[tuple[str, str], ...] = TE_PAIRS_V2,
    classes: tuple[int, ...] = TE_CLASSES_V2,
) -> list[str]:
    """Return ordered output column names produced by CrossFittedTargetEncoderV2."""
    return [f"TE_c{cls}_{pair[0]}__{pair[1]}" for pair in pairs for cls in classes]


def _format_discrete_series(series: pd.Series) -> pd.Series:
    """Normalize discrete values to canonical strings, mapping missing values to MISSING_TOKEN."""
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    out = np.full(len(arr), MISSING_TOKEN, dtype=object)
    finite_mask = np.isfinite(arr)
    if finite_mask.any():
        rounded = np.rint(arr[finite_mask])
        int_mask = np.isclose(arr[finite_mask], rounded, rtol=0.0, atol=1e-9)
        vals = arr[finite_mask]
        formatted = np.empty(len(vals), dtype=object)
        if int_mask.any():
            formatted[int_mask] = [str(int(v)) for v in rounded[int_mask]]
        if (~int_mask).any():
            formatted[~int_mask] = [f"{v:.6g}" for v in vals[~int_mask]]
        out[finite_mask] = formatted
    return pd.Series(out, index=series.index, dtype=object)


def _build_key_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build discrete key DataFrame, integerizing float BMI via np.rint() before binning."""
    keys = df.copy()
    if "BMI" in keys.columns:
        bmi_vals = pd.to_numeric(keys["BMI"], errors="coerce").to_numpy(dtype=np.float64)
        bmi_cat = np.full(len(bmi_vals), np.nan, dtype=np.float64)
        finite_mask = np.isfinite(bmi_vals)
        if finite_mask.any():
            bmi_rounded = np.rint(np.clip(bmi_vals[finite_mask], 12.0, 70.0))
            bmi_cat[finite_mask] = _bmi_to_who_category(bmi_rounded).astype(np.float64)
        keys["BMI_Category"] = bmi_cat
    return keys


def _combine_pair_keys(df_keys: pd.DataFrame, col_a: str, col_b: str) -> pd.Series:
    """Combine two discrete columns into canonical composite string keys."""
    sa = _format_discrete_series(df_keys[col_a])
    sb = _format_discrete_series(df_keys[col_b])
    return sa + "__" + sb


def compute_feature_group_hashes(
    X: pd.DataFrame,
    cols: list[str] | None = None,
) -> np.ndarray:
    """Compute deterministic uint64 hashes over raw feature profiles for group CV/bootstrap."""
    use_cols = RAW_FEATURE_COLS if cols is None else cols
    missing = [c for c in use_cols if c not in X.columns]
    if missing:
        raise ValueError(f"Missing columns for profile hashing: {missing}")
    sub = X[use_cols].copy()
    for col in use_cols:
        arr = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=np.float64)
        sub[col] = np.where(np.isfinite(arr), np.round(arr, 6), np.nan)
    return pd.util.hash_pandas_object(sub, index=False).to_numpy(dtype=np.uint64)


class CrossFittedTargetEncoderV2(BaseEstimator, TransformerMixin):
    """Out-of-fold m-smoothed multi-class target encoder for 2D categorical pairs.

    Formula for class c in target_classes on fit set S:
        TE_c^(S)(g) = (count_{S}(g, y=c) + m * pi_c^(S)) / (count_{S}(g) + m)

    Leakage rules:
    - fit_transform(X, y): computes stratified K-fold sub-OOF values so no row ever sees
      its own label; also stores the full-fit lookup map for transform(X_val_or_serving).
    - transform(X): looks up the frozen full-fit map and falls back to frozen priors pi_c
      for unseen or missing composite keys. Never recomputes statistics from X.
    """

    def __init__(
        self,
        pairs: tuple[tuple[str, str], ...] = TE_PAIRS_V2,
        target_classes: tuple[int, ...] = TE_CLASSES_V2,
        smoothing: float = 100.0,
        n_splits: int = 4,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.pairs = tuple(pairs)
        self.target_classes = tuple(int(c) for c in target_classes)
        self.smoothing = float(smoothing)
        self.n_splits = int(n_splits)
        self.random_state = int(random_state)

    def _fit_mapping(
        self,
        key_df: pd.DataFrame,
        y_arr: np.ndarray,
    ) -> tuple[dict[str, float], dict[str, dict[str, list[float]]]]:
        priors: dict[str, float] = {}
        for cls in self.target_classes:
            priors[str(cls)] = float(np.mean(y_arr == cls))

        prior_vec = [priors[str(cls)] for cls in self.target_classes]
        mappings: dict[str, dict[str, list[float]]] = {}
        for pair in self.pairs:
            p_key = te_pair_key(pair)
            comp = _combine_pair_keys(key_df, pair[0], pair[1])
            tmp = pd.DataFrame({"key": comp.to_numpy(), "y": y_arr})
            counts = tmp.groupby("key", sort=True)["y"].size()
            pair_map: dict[str, list[float]] = {}
            cls_pos = {
                cls: tmp.groupby("key", sort=True)["y"].apply(
                    lambda s, c=cls: float((s == c).sum())
                )
                for cls in self.target_classes
            }
            for k_val, cnt in counts.items():
                denom = float(cnt) + self.smoothing
                vals = [
                    float((cls_pos[cls].loc[k_val] + self.smoothing * prior_vec[idx]) / denom)
                    for idx, cls in enumerate(self.target_classes)
                ]
                pair_map[str(k_val)] = vals
            mappings[p_key] = pair_map
        return priors, mappings

    def _apply_mapping(
        self,
        key_df: pd.DataFrame,
        priors: dict[str, float],
        mappings: dict[str, dict[str, list[float]]],
    ) -> pd.DataFrame:
        n_rows = len(key_df)
        out: dict[str, np.ndarray] = {}
        prior_list = [float(priors[str(cls)]) for cls in self.target_classes]
        for pair in self.pairs:
            p_key = te_pair_key(pair)
            pair_map = mappings[p_key]
            comp = _combine_pair_keys(key_df, pair[0], pair[1])
            comp_vals = comp.to_numpy()
            for idx, cls in enumerate(self.target_classes):
                col_name = f"TE_c{cls}_{p_key}"
                default_val = prior_list[idx]
                encoded = np.fromiter(
                    (pair_map[k][idx] if k in pair_map else default_val for k in comp_vals),
                    dtype=np.float64,
                    count=n_rows,
                )
                out[col_name] = encoded
        return pd.DataFrame(out, index=key_df.index)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
    ) -> CrossFittedTargetEncoderV2:
        """Fit full-dataset lookup table and priors for transform()."""
        if y is None:
            raise ValueError("Target y is required to fit CrossFittedTargetEncoderV2.")
        y_arr = np.asarray(y, dtype=np.int64)
        if len(X) != len(y_arr):
            raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y_arr)}.")
        key_df = _build_key_frame(X)
        priors, mappings = self._fit_mapping(key_df, y_arr)
        self.priors_: dict[str, float] = priors
        self.mappings_: dict[str, dict[str, list[float]]] = mappings
        self.output_cols_: list[str] = te_output_cols(self.pairs, self.target_classes)
        return self

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
        **fit_params: Any,
    ) -> pd.DataFrame:
        """Return strictly out-of-fold TE features while storing full-fit serving tables."""
        del fit_params
        if y is None:
            raise ValueError("Target y is required for fit_transform().")
        y_arr = np.asarray(y, dtype=np.int64)
        self.fit(X, y_arr)
        key_df = _build_key_frame(X)

        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )
        oof_df = pd.DataFrame(
            np.nan,
            index=X.index,
            columns=self.output_cols_,
            dtype=np.float64,
        )
        for tr_pos, va_pos in skf.split(key_df, y_arr):
            fold_priors, fold_map = self._fit_mapping(
                key_df.iloc[tr_pos],
                y_arr[tr_pos],
            )
            oof_df.iloc[va_pos] = self._apply_mapping(
                key_df.iloc[va_pos],
                fold_priors,
                fold_map,
            ).to_numpy()
        return oof_df

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform validation/serving rows using the frozen full-fit lookup map."""
        if not hasattr(self, "mappings_"):
            raise RuntimeError("CrossFittedTargetEncoderV2 must be fitted before transform().")
        key_df = _build_key_frame(X)
        return self._apply_mapping(key_df, self.priors_, self.mappings_)

    def to_spec(self) -> dict[str, Any]:
        """Serialize encoder parameters and lookup tables to a pure JSON-compatible dict."""
        if not hasattr(self, "mappings_"):
            raise RuntimeError("CrossFittedTargetEncoderV2 must be fitted before to_spec().")
        return {
            "pairs": [list(p) for p in self.pairs],
            "target_classes": list(self.target_classes),
            "smoothing": self.smoothing,
            "n_splits": self.n_splits,
            "random_state": self.random_state,
            "priors": dict(self.priors_),
            "mappings": self.mappings_,
        }

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> CrossFittedTargetEncoderV2:
        """Reconstruct a fitted encoder deterministically from a JSON spec dict."""
        pairs = tuple((str(p[0]), str(p[1])) for p in spec["pairs"])
        target_classes = tuple(int(c) for c in spec["target_classes"])
        enc = cls(
            pairs=pairs,
            target_classes=target_classes,
            smoothing=float(spec["smoothing"]),
            n_splits=int(spec["n_splits"]),
            random_state=int(spec["random_state"]),
        )
        enc.priors_ = {str(k): float(v) for k, v in spec["priors"].items()}
        enc.mappings_ = {
            str(pk): {str(k): [float(x) for x in vals] for k, vals in pmap.items()}
            for pk, pmap in spec["mappings"].items()
        }
        enc.output_cols_ = te_output_cols(pairs, target_classes)
        return enc


class PreprocessorV2(BaseEstimator, TransformerMixin):
    """Single-source-of-truth V2 preprocessor shared across training, serving, and SHAP.

    Supports three registered schemas (`tree_numeric`, `tree_catboost_cat`, `neural_linear`)
    and pre-registered feature groups `G0..G3`, with pure JSON spec serialization for
    exact train-vs-serving parity verification.
    """

    def __init__(
        self,
        schema: SchemaName = "tree_numeric",
        feature_groups: tuple[FeatureGroupName, ...] = ("G0", "G1", "G2"),
        te_smoothing: float = 100.0,
        te_n_splits: int = 4,
        random_state: int = RANDOM_STATE,
        clip_bmi: bool = True,
        bmi_min: float = 12.0,
        bmi_max: float = 70.0,
    ) -> None:
        self.schema = schema
        self.feature_groups = tuple(feature_groups)
        self.te_smoothing = float(te_smoothing)
        self.te_n_splits = int(te_n_splits)
        self.random_state = int(random_state)
        self.clip_bmi = bool(clip_bmi)
        self.bmi_min = float(bmi_min)
        self.bmi_max = float(bmi_max)

    def _validate_config(self) -> dict[str, Any]:
        if self.schema not in MODEL_SCHEMAS_V2:
            raise ValueError(
                f"Unknown schema {self.schema!r}. Expected one of {sorted(MODEL_SCHEMAS_V2)}."
            )
        unknown_groups = [g for g in self.feature_groups if g not in VALID_FEATURE_GROUPS]
        if unknown_groups:
            raise ValueError(
                f"Unknown feature groups: {unknown_groups}. Allowed: {VALID_FEATURE_GROUPS}."
            )
        if "G0" not in self.feature_groups:
            raise ValueError("Feature group 'G0' (26 v1 columns) is required in PreprocessorV2.")
        cfg = MODEL_SCHEMAS_V2[self.schema]
        if "G3" in self.feature_groups and not cfg["allow_target_encoding"]:
            raise ValueError(
                f"Schema {self.schema!r} forbids G3 target encoding to prevent double encoding "
                "or leakage across pipeline stages."
            )
        return cfg

    @staticmethod
    def _coerce_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            missing = [c for c in RAW_FEATURE_COLS if c not in X.columns]
            if missing:
                raise ValueError(f"Missing required raw columns: {missing}")
            return X[RAW_FEATURE_COLS].copy()
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(RAW_FEATURE_COLS):
            raise ValueError(
                f"Expected 2D input with {len(RAW_FEATURE_COLS)} columns, got shape {arr.shape}."
            )
        return pd.DataFrame(arr, columns=RAW_FEATURE_COLS)

    def _build_base_features(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        df_raw = self._coerce_dataframe(X)
        eng = DiabetesFeatureEngineer(
            clip_bmi=self.clip_bmi,
            bmi_min=self.bmi_min,
            bmi_max=self.bmi_max,
            add_engineered=True,
        )
        # Preserve v1 G0 column values verbatim when no NaN values are present.
        has_na = bool(df_raw.isna().any().any())
        if not has_na:
            out = eng.fit_transform(df_raw).copy()
        else:
            out = df_raw.copy()
            if self.clip_bmi:
                out["BMI"] = out["BMI"].clip(lower=self.bmi_min, upper=self.bmi_max)
            bmi_vals = out["BMI"].to_numpy(dtype=np.float64)
            bmi_cat = np.full(len(bmi_vals), np.nan, dtype=np.float64)
            m_bmi = np.isfinite(bmi_vals)
            if m_bmi.any():
                bmi_cat[m_bmi] = _bmi_to_who_category(bmi_vals[m_bmi]).astype(np.float64)
            out["BMI_Category"] = bmi_cat

            age_vals = out["Age"].to_numpy(dtype=np.float64)
            age_grp = np.full(len(age_vals), np.nan, dtype=np.float64)
            m_age = np.isfinite(age_vals)
            if m_age.any():
                grp = np.ones(int(m_age.sum()), dtype=np.float64)
                grp[age_vals[m_age] <= 4] = 0.0
                grp[age_vals[m_age] >= 10] = 2.0
                age_grp[m_age] = grp
            out["Age_Group"] = age_grp
            out["CardioRiskScore"] = (
                out["HighBP"] + out["HighChol"] + out["HeartDiseaseorAttack"] + out["Stroke"]
            )
            out["LifestyleScore"] = (
                out["PhysActivity"]
                + out["Fruits"]
                + out["Veggies"]
                + (1.0 - out["Smoker"])
                + (1.0 - out["HvyAlcoholConsump"])
            )
            out["TotalUnhealthyDays"] = out["MentHlth"] + out["PhysHlth"]

        for col in G0_COLS:
            out[col] = out[col].astype(np.float64)

        need_bp_chol = (
            "G1" in self.feature_groups
            or "G3" in self.feature_groups
            or MODEL_SCHEMAS_V2[self.schema]["add_cat_copies"]
        )
        if need_bp_chol:
            out["BP_Chol_State"] = (2.0 * out["HighBP"] + out["HighChol"]).astype(np.float64)

        if "G1" in self.feature_groups:
            out["PhysShareOfUnhealthy"] = (
                out["PhysHlth"] / (out["PhysHlth"] + out["MentHlth"] + 1.0)
            ).astype(np.float64)

        if "G2" in self.feature_groups:
            out["BMI_x_Age"] = (out["BMI"] * out["Age"]).astype(np.float64)
            out["BMI_x_GenHlth"] = (out["BMI"] * out["GenHlth"]).astype(np.float64)
            out["CardioRisk_x_Age"] = (out["CardioRiskScore"] * out["Age"]).astype(np.float64)
            out["GenHlth_per_Lifestyle"] = (out["GenHlth"] / (out["LifestyleScore"] + 1.0)).astype(
                np.float64
            )
            out["CholCheck_x_Age"] = (out["CholCheck"] * out["Age"]).astype(np.float64)
            out["HasUnmetNeed"] = (out["NoDocbcCost"] * (1.0 - out["AnyHealthcare"])).astype(
                np.float64
            )
            out["NoDocbcCost_x_LowIncome"] = (
                out["NoDocbcCost"] * (out["Income"] <= 3.0).astype(np.float64)
            ).astype(np.float64)

        return out

    def _numeric_feature_list(self, cfg: dict[str, Any]) -> list[str]:
        cols = list(G0_COLS)
        if "G1" in self.feature_groups:
            cols.extend(G1_COLS)
        if "G2" in self.feature_groups:
            cols.extend(G2_COLS)
        if cfg["add_log1p"]:
            cols.extend(LOG1P_COLS)
        return cols

    def _add_log1p_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["log1p_PhysHlth"] = np.log1p(
            np.clip(out["PhysHlth"].to_numpy(dtype=np.float64), 0.0, None)
        )
        out["log1p_MentHlth"] = np.log1p(
            np.clip(out["MentHlth"].to_numpy(dtype=np.float64), 0.0, None)
        )
        out["log1p_TotalUnhealthyDays"] = np.log1p(
            np.clip(out["TotalUnhealthyDays"].to_numpy(dtype=np.float64), 0.0, None)
        )
        return out

    def _build_cat_copies(
        self,
        df: pd.DataFrame,
        fit_vocab: bool,
    ) -> pd.DataFrame:
        key_df = _build_key_frame(df)
        out: dict[str, pd.Series] = {}
        if fit_vocab:
            self.frozen_vocab_: dict[str, list[str]] = {}
        for base_col in CATBOOST_CAT_BASE_COLS:
            cat_col = f"{base_col}_cat"
            tokens = _format_discrete_series(key_df[base_col])
            if fit_vocab:
                uniq = sorted({t for t in tokens.unique() if t != MISSING_TOKEN})
                self.frozen_vocab_[cat_col] = uniq
            allowed = set(self.frozen_vocab_[cat_col])
            mapped = tokens.where(
                tokens.isin(allowed) | (tokens == MISSING_TOKEN),
                UNKNOWN_TOKEN,
            )
            out[cat_col] = mapped.astype(str)
        return pd.DataFrame(out, index=df.index)

    def _finalize_frame(
        self,
        base_df: pd.DataFrame,
        cfg: dict[str, Any],
        te_df: pd.DataFrame | None,
        fit_state: bool,
    ) -> pd.DataFrame:
        num_cols = self._numeric_feature_list(cfg)
        work_df = self._add_log1p_cols(base_df) if cfg["add_log1p"] else base_df
        num_df = work_df[num_cols].astype(np.float64).copy()

        if cfg["scale_numeric"]:
            if fit_state:
                scaler = StandardScaler()
                scaled = scaler.fit_transform(num_df.to_numpy(dtype=np.float64))
                self.scaler_mean_ = [float(v) for v in scaler.mean_]
                self.scaler_scale_ = [float(v) for v in scaler.scale_]
            else:
                mean = np.asarray(self.scaler_mean_, dtype=np.float64)
                scale = np.asarray(self.scaler_scale_, dtype=np.float64)
                scaled = (num_df.to_numpy(dtype=np.float64) - mean) / scale
            num_df = pd.DataFrame(scaled, index=num_df.index, columns=num_cols, dtype=np.float64)
        elif fit_state:
            self.scaler_mean_ = None
            self.scaler_scale_ = None

        parts = [num_df]
        if te_df is not None:
            parts.append(te_df.astype(np.float64))
        if cfg["add_cat_copies"]:
            parts.append(self._build_cat_copies(base_df, fit_vocab=fit_state))
        elif fit_state:
            self.frozen_vocab_ = {}

        result = pd.concat(parts, axis=1)
        if fit_state:
            self.numeric_cols_ = list(num_cols)
            self.te_cols_ = list(te_df.columns) if te_df is not None else []
            self.cat_cols_ = list(cfg["cat_cols"])
            self.feature_names_out_ = list(result.columns)
            self.feature_schema_hash_ = self._compute_schema_hash(self.feature_names_out_)
        return result[self.feature_names_out_]

    @staticmethod
    def _compute_schema_hash(feature_names: list[str]) -> str:
        payload = json.dumps(
            {"schema_version": SCHEMA_VERSION, "feature_names": feature_names},
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray | None = None,
    ) -> PreprocessorV2:
        """Fit preprocessor state (TE full-fit tables, scaler stats, frozen vocab)."""
        cfg = self._validate_config()
        base_df = self._build_base_features(X)
        te_df: pd.DataFrame | None = None
        if "G3" in self.feature_groups:
            if y is None:
                raise ValueError("Target y is required when feature group 'G3' is enabled.")
            self.te_encoder_ = CrossFittedTargetEncoderV2(
                pairs=TE_PAIRS_V2,
                target_classes=TE_CLASSES_V2,
                smoothing=self.te_smoothing,
                n_splits=self.te_n_splits,
                random_state=self.random_state,
            )
            self.te_encoder_.fit(base_df, y)
            te_df = self.te_encoder_.transform(base_df)
        else:
            self.te_encoder_ = None
        self._finalize_frame(base_df, cfg, te_df, fit_state=True)
        return self

    def fit_transform(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray | None = None,
        **fit_params: Any,
    ) -> pd.DataFrame:
        """Fit preprocessor and return training features with strictly OOF target encoding."""
        del fit_params
        cfg = self._validate_config()
        base_df = self._build_base_features(X)
        te_df: pd.DataFrame | None = None
        if "G3" in self.feature_groups:
            if y is None:
                raise ValueError("Target y is required when feature group 'G3' is enabled.")
            self.te_encoder_ = CrossFittedTargetEncoderV2(
                pairs=TE_PAIRS_V2,
                target_classes=TE_CLASSES_V2,
                smoothing=self.te_smoothing,
                n_splits=self.te_n_splits,
                random_state=self.random_state,
            )
            te_df = self.te_encoder_.fit_transform(base_df, y)
        else:
            self.te_encoder_ = None
        return self._finalize_frame(base_df, cfg, te_df, fit_state=True)

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Transform validation/serving rows deterministically using fitted state."""
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("PreprocessorV2 must be fitted before transform().")
        cfg = MODEL_SCHEMAS_V2[self.schema]
        base_df = self._build_base_features(X)
        te_df = self.te_encoder_.transform(base_df) if self.te_encoder_ is not None else None
        return self._finalize_frame(base_df, cfg, te_df, fit_state=False)

    def get_feature_names_out(
        self,
        input_features: list[str] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Return ordered output feature names."""
        del input_features
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("PreprocessorV2 must be fitted before get_feature_names_out().")
        return np.asarray(self.feature_names_out_, dtype=object)

    def get_cat_feature_names(self) -> list[str]:
        """Return string categorical column names (non-empty only for tree_catboost_cat)."""
        if not hasattr(self, "cat_cols_"):
            raise RuntimeError("PreprocessorV2 must be fitted before get_cat_feature_names().")
        return list(self.cat_cols_)

    def to_spec(self) -> dict[str, Any]:
        """Serialize full transform state to a pure JSON-compatible dict."""
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("PreprocessorV2 must be fitted before to_spec().")
        return {
            "schema_version": SCHEMA_VERSION,
            "schema": self.schema,
            "feature_groups": list(self.feature_groups),
            "te_smoothing": self.te_smoothing,
            "te_n_splits": self.te_n_splits,
            "random_state": self.random_state,
            "clip_bmi": self.clip_bmi,
            "bmi_min": self.bmi_min,
            "bmi_max": self.bmi_max,
            "numeric_cols": list(self.numeric_cols_),
            "te_cols": list(self.te_cols_),
            "cat_cols": list(self.cat_cols_),
            "feature_names_out": list(self.feature_names_out_),
            "feature_schema_hash": self.feature_schema_hash_,
            "scaler_mean": self.scaler_mean_,
            "scaler_scale": self.scaler_scale_,
            "frozen_vocab": self.frozen_vocab_,
            "te_encoder": self.te_encoder_.to_spec() if self.te_encoder_ is not None else None,
        }

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> PreprocessorV2:
        """Reconstruct a fitted PreprocessorV2 from a JSON spec dict."""
        if spec.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version: {spec.get('schema_version')!r} "
                f"(expected {SCHEMA_VERSION!r})."
            )
        prep = cls(
            schema=spec["schema"],
            feature_groups=tuple(spec["feature_groups"]),
            te_smoothing=float(spec["te_smoothing"]),
            te_n_splits=int(spec["te_n_splits"]),
            random_state=int(spec["random_state"]),
            clip_bmi=bool(spec["clip_bmi"]),
            bmi_min=float(spec["bmi_min"]),
            bmi_max=float(spec["bmi_max"]),
        )
        prep.numeric_cols_ = list(spec["numeric_cols"])
        prep.te_cols_ = list(spec["te_cols"])
        prep.cat_cols_ = list(spec["cat_cols"])
        prep.feature_names_out_ = list(spec["feature_names_out"])
        prep.feature_schema_hash_ = str(spec["feature_schema_hash"])
        prep.scaler_mean_ = (
            [float(v) for v in spec["scaler_mean"]] if spec["scaler_mean"] is not None else None
        )
        prep.scaler_scale_ = (
            [float(v) for v in spec["scaler_scale"]] if spec["scaler_scale"] is not None else None
        )
        prep.frozen_vocab_ = {
            str(k): [str(x) for x in vals] for k, vals in spec["frozen_vocab"].items()
        }
        prep.te_encoder_ = (
            CrossFittedTargetEncoderV2.from_spec(spec["te_encoder"])
            if spec["te_encoder"] is not None
            else None
        )
        return prep
