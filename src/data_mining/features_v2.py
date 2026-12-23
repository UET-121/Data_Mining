"""V2 single-source-of-truth preprocessing, schema registry, and cross-fitted target encoding.

Preserves all 26 v1 feature columns (compatible with GlucoLens KPIs and v1 tests) while adding
pre-registered V2 feature groups (G0..G3), frozen categorical vocabularies for CatBoost CPU CTR,
non-binary spline/log1p features for neural/linear models, and leakage-proof 5-context
``CrossFittedTargetEncoderV2``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler

from data_mining.config import (
    BINARY_COLS,
    CONTINUOUS_COLS,
    ORDINAL_COLS,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
)
from data_mining.features import DiabetesFeatureEngineer

SCHEMA_VERSION_V2: str = "2.0.0"

MODEL_SCHEMAS_V2: tuple[str, ...] = (
    "tree_numeric",
    "tree_catboost_cat",
    "neural_linear",
)

ALL_GROUPS_V2: tuple[str, ...] = ("G0", "G1", "G2", "G3")

CATBOOST_CAT_SOURCE_COLS: tuple[str, ...] = (
    "GenHlth",
    "Age",
    "Education",
    "Income",
    "BMI_Category",
    "Age_Group",
    "BP_Chol_State",
)
CATBOOST_CAT_COLS: tuple[str, ...] = tuple(f"{c}_cat" for c in CATBOOST_CAT_SOURCE_COLS)

SPLINE_SOURCE_COLS: tuple[str, ...] = tuple(CONTINUOUS_COLS + ORDINAL_COLS)

TE_PAIR_SPECS: tuple[tuple[str, str], ...] = (
    ("Age_Group", "BMI_Category"),
    ("GenHlth", "BMI_Category"),
    ("BP_Chol_State", "Age_Group"),
    ("BP_Chol_State", "DiffWalk"),
    ("Income", "GenHlth"),
    ("Age", "GenHlth"),
)

MISSING_TOKEN: str = "__MISSING__"
UNKNOWN_TOKEN: str = "__UNKNOWN__"


def _canonical_token(val: Any) -> str:
    """Convert scalar value to a canonical integer/string token safe for composite TE/cat keys."""
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
        return MISSING_TOKEN
    if pd.isna(val):
        return MISSING_TOKEN
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return str(int(np.rint(float(val))))
    s = str(val).strip()
    return s if s else MISSING_TOKEN


def _pair_key_series(df: pd.DataFrame, col_a: str, col_b: str) -> np.ndarray:
    vals_a = df[col_a].to_numpy()
    vals_b = df[col_b].to_numpy()
    return np.fromiter(
        (f"{_canonical_token(a)}__{_canonical_token(b)}" for a, b in zip(vals_a, vals_b)),
        dtype=object,
        count=len(df),
    )


def compute_profile_groups(df: pd.DataFrame) -> np.ndarray:
    """Compute deterministic 64-bit group IDs from the 21 raw features for duplicate auditing."""
    sub = df[RAW_FEATURE_COLS].copy()
    for col in RAW_FEATURE_COLS:
        arr = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=np.float64)
        sub[col] = np.where(np.isnan(arr), -999999.0, np.rint(arr)).astype(np.int64)
    hashed = pd.util.hash_pandas_object(sub, index=False).to_numpy(dtype=np.uint64)
    # Convert to signed int64 stably for sklearn group splitters
    return hashed.view(np.int64)


def make_group_kfold_splits(
    X: pd.DataFrame,
    y: np.ndarray | pd.Series,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build StratifiedGroupKFold splits grouped by exact 21-feature profile hash."""
    groups = compute_profile_groups(X)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(sgkf.split(X, np.asarray(y, dtype=int), groups=groups))


class CrossFittedTargetEncoderV2(BaseEstimator, TransformerMixin):
    """Leakage-proof 5-context m-smoothed Target Encoder for classes c in {1, 2}.

    Formula on split S:
        TE_c^(S)(g) = (sum_{i in S, g_i=g} I(y_i = c) + m * pi_c^(S)) / (count_S(g) + m)

    - ``fit_transform_oof(df, y)`` computes nested sub-fold OOF encodings so no row's own label
      enters its training feature, while simultaneously fitting the full-split lookup map used
      for validation/serving transforms.
    - Unseen or missing keys deterministically fall back to the fitted training prior ``pi_c^(S)``.
    """

    def __init__(
        self,
        pair_specs: Sequence[tuple[str, str]] = TE_PAIR_SPECS,
        m: float = 100.0,
        n_splits: int = 4,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.pair_specs = tuple((str(a), str(b)) for a, b in pair_specs)
        self.m = float(m)
        self.n_splits = int(n_splits)
        self.random_state = int(random_state)

    @property
    def output_columns_(self) -> list[str]:
        cols: list[str] = []
        for a, b in self.pair_specs:
            cols.append(f"te_{a}__{b}_c1")
            cols.append(f"te_{a}__{b}_c2")
        return cols

    def _fit_mapping(
        self, df: pd.DataFrame, y_arr: np.ndarray
    ) -> tuple[dict[int, float], dict[str, dict[str, tuple[float, float]]]]:
        priors = {
            1: float(np.mean(y_arr == 1)),
            2: float(np.mean(y_arr == 2)),
        }
        y1 = (y_arr == 1).astype(np.float64)
        y2 = (y_arr == 2).astype(np.float64)
        maps: dict[str, dict[str, tuple[float, float]]] = {}

        for a, b in self.pair_specs:
            pair_name = f"{a}__{b}"
            keys = _pair_key_series(df, a, b)
            tmp = pd.DataFrame({"k": keys, "y1": y1, "y2": y2})
            agg = tmp.groupby("k", sort=False).agg(
                cnt=("y1", "size"), s1=("y1", "sum"), s2=("y2", "sum")
            )
            denom = agg["cnt"].to_numpy(dtype=np.float64) + self.m
            te1 = (agg["s1"].to_numpy(dtype=np.float64) + self.m * priors[1]) / denom
            te2 = (agg["s2"].to_numpy(dtype=np.float64) + self.m * priors[2]) / denom
            maps[pair_name] = {
                str(k): (float(v1), float(v2)) for k, v1, v2 in zip(agg.index.to_numpy(), te1, te2)
            }
        return priors, maps

    def _apply_mapping(
        self,
        df: pd.DataFrame,
        priors: dict[int, float],
        maps: dict[str, dict[str, tuple[float, float]]],
    ) -> pd.DataFrame:
        p1, p2 = priors[1], priors[2]
        out: dict[str, np.ndarray] = {}
        for a, b in self.pair_specs:
            pair_name = f"{a}__{b}"
            lookup = maps[pair_name]
            keys = _pair_key_series(df, a, b)
            c1 = np.empty(len(df), dtype=np.float32)
            c2 = np.empty(len(df), dtype=np.float32)
            for idx, key in enumerate(keys):
                vals = lookup.get(key)
                if vals is None:
                    c1[idx] = p1
                    c2[idx] = p2
                else:
                    c1[idx] = vals[0]
                    c2[idx] = vals[1]
            out[f"te_{pair_name}_c1"] = c1
            out[f"te_{pair_name}_c2"] = c2
        return pd.DataFrame(out, index=df.index)

    def fit(self, df: pd.DataFrame, y: np.ndarray | pd.Series) -> CrossFittedTargetEncoderV2:
        """Fit full-split lookup map (used strictly for validation/serving transforms)."""
        y_arr = np.asarray(y, dtype=int)
        if len(df) != len(y_arr):
            raise ValueError(f"Length mismatch: df={len(df)}, y={len(y_arr)}")
        self.priors_, self.maps_ = self._fit_mapping(df, y_arr)
        self.fit_row_count_ = len(df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform validation/serving rows using the frozen training lookup map."""
        if not hasattr(self, "maps_"):
            raise RuntimeError("CrossFittedTargetEncoderV2 must be fitted before transform().")
        return self._apply_mapping(df, self.priors_, self.maps_)

    def fit_transform_oof(
        self,
        df: pd.DataFrame,
        y: np.ndarray | pd.Series,
        n_splits: int | None = None,
    ) -> pd.DataFrame:
        """Fit full serving map AND return leak-free sub-fold OOF encodings for training rows."""
        y_arr = np.asarray(y, dtype=int)
        self.fit(df, y_arr)

        k = int(n_splits if n_splits is not None else self.n_splits)
        min_class_count = int(min(np.sum(y_arr == c) for c in (0, 1, 2) if np.any(y_arr == c)))
        eff_splits = max(2, min(k, min_class_count))
        skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=self.random_state)

        oof_df = pd.DataFrame(index=df.index, columns=self.output_columns_, dtype=np.float32)
        for tr_idx, va_idx in skf.split(df, y_arr):
            sub_priors, sub_maps = self._fit_mapping(df.iloc[tr_idx], y_arr[tr_idx])
            val_encoded = self._apply_mapping(df.iloc[va_idx], sub_priors, sub_maps)
            oof_df.iloc[va_idx] = val_encoded.to_numpy(dtype=np.float32)
        return oof_df

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "pair_specs": [list(p) for p in self.pair_specs],
            "m": self.m,
            "n_splits": self.n_splits,
            "random_state": self.random_state,
            "fit_row_count": getattr(self, "fit_row_count_", 0),
            "priors": {"1": self.priors_[1], "2": self.priors_[2]},
            "maps": {
                pair: {k: [v[0], v[1]] for k, v in mapping.items()}
                for pair, mapping in self.maps_.items()
            },
        }

    @classmethod
    def from_json_dict(cls, payload: dict[str, Any]) -> CrossFittedTargetEncoderV2:
        obj = cls(
            pair_specs=[tuple(p) for p in payload["pair_specs"]],
            m=float(payload["m"]),
            n_splits=int(payload["n_splits"]),
            random_state=int(payload["random_state"]),
        )
        obj.fit_row_count_ = int(payload.get("fit_row_count", 0))
        obj.priors_ = {1: float(payload["priors"]["1"]), 2: float(payload["priors"]["2"])}
        obj.maps_ = {
            pair: {k: (float(v[0]), float(v[1])) for k, v in mapping.items()}
            for pair, mapping in payload["maps"].items()
        }
        return obj


class PreprocessorV2(BaseEstimator, TransformerMixin):
    """Single authoritative versioned feature pipeline shared across Kaggle, local refit & UI."""

    schema_version: str = SCHEMA_VERSION_V2

    def __init__(
        self,
        schema: str = "tree_numeric",
        groups: Sequence[str] = ("G0", "G1", "G2", "G3"),
        te_m: float = 100.0,
        te_n_splits: int = 4,
        spline_n_knots: int = 5,
        spline_degree: int = 3,
        random_state: int = RANDOM_STATE,
    ) -> None:
        if schema not in MODEL_SCHEMAS_V2:
            raise ValueError(f"Unknown schema '{schema}'. Expected one of {MODEL_SCHEMAS_V2}.")
        unknown_groups = [g for g in groups if g not in ALL_GROUPS_V2]
        if unknown_groups:
            raise ValueError(f"Unknown feature groups {unknown_groups}. Valid: {ALL_GROUPS_V2}")

        self.schema = schema
        # Enforce contract: tree_catboost_cat disables G3 TE to prevent double target encoding;
        # neural_linear excludes G3 by default unless explicitly enabled (keep clean G0/G1/G2).
        effective = list(dict.fromkeys(groups))
        if "G0" not in effective:
            effective.insert(0, "G0")
        if schema == "tree_catboost_cat" and "G3" in effective:
            effective.remove("G3")
        if schema == "neural_linear" and "G3" in effective:
            effective.remove("G3")
        self.groups = tuple(effective)
        self.te_m = float(te_m)
        self.te_n_splits = int(te_n_splits)
        self.spline_n_knots = int(spline_n_knots)
        self.spline_degree = int(spline_degree)
        self.random_state = int(random_state)

    def _compute_deterministic_features(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            raw = X[RAW_FEATURE_COLS].copy()
        else:
            arr = np.asarray(X)
            if arr.ndim != 2 or arr.shape[1] != len(RAW_FEATURE_COLS):
                raise ValueError(
                    f"Expected 2D input with {len(RAW_FEATURE_COLS)} columns, got {arr.shape}."
                )
            raw = pd.DataFrame(arr, columns=RAW_FEATURE_COLS)

        # Ensure numeric float64 cleanly before v1 engineering; handle BRFSS 2021 float BMI
        for col in RAW_FEATURE_COLS:
            raw[col] = pd.to_numeric(raw[col], errors="coerce").astype(np.float64)

        # Keep float BMI clipped [12, 70], but compute WHO BMI_Category via np.rint(BMI) for parity
        raw_clipped = raw.copy()
        raw_clipped["BMI"] = raw_clipped["BMI"].clip(lower=12.0, upper=70.0)
        bmi_for_v1 = raw_clipped.copy()
        bmi_for_v1["BMI"] = np.rint(bmi_for_v1["BMI"])

        v1_df = DiabetesFeatureEngineer(clip_bmi=True, add_engineered=True).fit_transform(
            bmi_for_v1
        )
        # Restore continuous float BMI (clipped) for tree/neural splits while keeping integerized BMI_Category
        v1_df["BMI"] = raw_clipped["BMI"].astype(np.float32)

        df = v1_df.copy()

        # Always compute BP_Chol_State if G1, G3, or tree_catboost_cat needs it
        need_g1 = "G1" in self.groups or "G3" in self.groups or self.schema == "tree_catboost_cat"
        if need_g1:
            bp = df["HighBP"].to_numpy(dtype=np.float64)
            chol = df["HighChol"].to_numpy(dtype=np.float64)
            df["BP_Chol_State"] = (2.0 * bp + chol).astype(np.int8)

            phys = df["PhysHlth"].to_numpy(dtype=np.float64)
            ment = df["MentHlth"].to_numpy(dtype=np.float64)
            df["PhysShareOfUnhealthy"] = (phys / (phys + ment + 1.0)).astype(np.float32)

        if "G2" in self.groups:
            bmi = df["BMI"].to_numpy(dtype=np.float64)
            age = df["Age"].to_numpy(dtype=np.float64)
            gen = df["GenHlth"].to_numpy(dtype=np.float64)
            cardio = df["CardioRiskScore"].to_numpy(dtype=np.float64)
            life = df["LifestyleScore"].to_numpy(dtype=np.float64)
            chol_chk = df["CholCheck"].to_numpy(dtype=np.float64)
            no_doc = df["NoDocbcCost"].to_numpy(dtype=np.float64)
            any_hc = df["AnyHealthcare"].to_numpy(dtype=np.float64)
            inc = df["Income"].to_numpy(dtype=np.float64)

            df["BMI_x_Age"] = (bmi * age).astype(np.float32)
            df["BMI_x_GenHlth"] = (bmi * gen).astype(np.float32)
            df["CardioRisk_x_Age"] = (cardio * age).astype(np.float32)
            df["GenHlth_per_Lifestyle"] = (gen / (life + 1.0)).astype(np.float32)
            df["CholCheck_x_Age"] = (chol_chk * age).astype(np.float32)
            df["HasUnmetNeed"] = (no_doc * (1.0 - any_hc)).astype(np.float32)
            df["NoDocbcCost_x_LowIncome"] = (no_doc * (inc <= 3.0).astype(np.float64)).astype(
                np.float32
            )

        if self.schema == "neural_linear":
            df["log1p_PhysHlth"] = np.log1p(
                np.clip(df["PhysHlth"].to_numpy(dtype=np.float64), 0.0, None)
            ).astype(np.float32)
            df["log1p_MentHlth"] = np.log1p(
                np.clip(df["MentHlth"].to_numpy(dtype=np.float64), 0.0, None)
            ).astype(np.float32)
            df["log1p_TotalUnhealthyDays"] = np.log1p(
                np.clip(df["TotalUnhealthyDays"].to_numpy(dtype=np.float64), 0.0, None)
            ).astype(np.float32)

        # Drop G1 helper columns if G1 was not explicitly requested (only needed transiently for G3)
        if "G1" not in self.groups and self.schema != "tree_catboost_cat":
            # Keep BP_Chol_State only until TE finishes; handled in assemble step
            pass

        return df

    def _fit_neural_transformers(self, base_df: pd.DataFrame) -> pd.DataFrame:
        num_cols = [c for c in base_df.columns if c not in BINARY_COLS]
        self.neural_num_cols_ = num_cols
        self.neural_bin_cols_ = [c for c in BINARY_COLS if c in base_df.columns]

        self.medians_: dict[str, float] = {
            c: float(np.nanmedian(base_df[c].to_numpy(dtype=np.float64))) for c in base_df.columns
        }
        filled = base_df.copy()
        for c, med in self.medians_.items():
            filled[c] = filled[c].fillna(med)

        self.scaler_ = StandardScaler()
        scaled_num = self.scaler_.fit_transform(filled[num_cols].to_numpy(dtype=np.float64))

        self.spline_ = SplineTransformer(
            n_knots=self.spline_n_knots,
            degree=self.spline_degree,
            include_bias=False,
        )
        spline_arr = self.spline_.fit_transform(
            filled[list(SPLINE_SOURCE_COLS)].to_numpy(dtype=np.float64)
        )
        self.spline_cols_ = [f"spline_{i}" for i in range(spline_arr.shape[1])]

        return self._combine_neural_arrays(filled, scaled_num, spline_arr)

    def _transform_neural(self, base_df: pd.DataFrame) -> pd.DataFrame:
        filled = base_df.copy()
        for c, med in self.medians_.items():
            filled[c] = filled[c].fillna(med)
        scaled_num = self.scaler_.transform(
            filled[self.neural_num_cols_].to_numpy(dtype=np.float64)
        )
        spline_arr = self.spline_.transform(
            filled[list(SPLINE_SOURCE_COLS)].to_numpy(dtype=np.float64)
        )
        return self._combine_neural_arrays(filled, scaled_num, spline_arr)

    def _combine_neural_arrays(
        self, filled: pd.DataFrame, scaled_num: np.ndarray, spline_arr: np.ndarray
    ) -> pd.DataFrame:
        out_num = pd.DataFrame(
            scaled_num.astype(np.float32), columns=self.neural_num_cols_, index=filled.index
        )
        out_bin = filled[self.neural_bin_cols_].astype(np.float32)
        out_spline = pd.DataFrame(
            spline_arr.astype(np.float32), columns=self.spline_cols_, index=filled.index
        )
        return pd.concat([out_num, out_bin, out_spline], axis=1)

    def _fit_catboost_vocab(self, base_df: pd.DataFrame) -> None:
        self.frozen_vocab_: dict[str, list[str]] = {}
        for src in CATBOOST_CAT_SOURCE_COLS:
            tokens = sorted({_canonical_token(v) for v in base_df[src].to_numpy()})
            self.frozen_vocab_[src] = tokens

    def _apply_catboost_cats(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for src in CATBOOST_CAT_SOURCE_COLS:
            vocab = set(self.frozen_vocab_[src])
            raw_vals = out[src].to_numpy()
            mapped = [
                MISSING_TOKEN
                if (tok := _canonical_token(v)) == MISSING_TOKEN
                else (tok if tok in vocab else UNKNOWN_TOKEN)
                for v in raw_vals
            ]
            out[f"{src}_cat"] = pd.Series(mapped, index=out.index, dtype=object)
        return out

    def _finalize_tree_columns(
        self, base_df: pd.DataFrame, te_df: pd.DataFrame | None
    ) -> pd.DataFrame:
        df = base_df.copy()
        if "G1" not in self.groups and self.schema != "tree_catboost_cat":
            df = df.drop(
                columns=[c for c in ("BP_Chol_State", "PhysShareOfUnhealthy") if c in df.columns]
            )
        if te_df is not None:
            df = pd.concat([df, te_df], axis=1)
        if self.schema == "tree_catboost_cat":
            df = self._apply_catboost_cats(df)
        for col in df.columns:
            if col not in CATBOOST_CAT_COLS:
                df[col] = df[col].astype(np.float32)
        return df

    def _record_fitted_metadata(self, out_df: pd.DataFrame, n_rows: int) -> None:
        self.feature_names_out_: list[str] = list(out_df.columns)
        self.fit_row_count_: int = int(n_rows)
        sig = json.dumps(
            {
                "schema_version": self.schema_version,
                "schema": self.schema,
                "groups": list(self.groups),
                "columns": self.feature_names_out_,
            },
            sort_keys=True,
        ).encode("utf-8")
        self.feature_schema_hash_: str = hashlib.sha256(sig).hexdigest()[:16]

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: np.ndarray | pd.Series | None = None
    ) -> PreprocessorV2:
        """Fit full-split encoders/scalers (use ``fit_transform_oof`` when training with G3 TE)."""
        base_df = self._compute_deterministic_features(X)
        te_df: pd.DataFrame | None = None

        if "G3" in self.groups:
            if y is None:
                raise ValueError(
                    "Target y is required when group 'G3' (Target Encoding) is active."
                )
            self.te_encoder_ = CrossFittedTargetEncoderV2(
                pair_specs=TE_PAIR_SPECS,
                m=self.te_m,
                n_splits=self.te_n_splits,
                random_state=self.random_state,
            )
            self.te_encoder_.fit(base_df, y)
            te_df = self.te_encoder_.transform(base_df)
        else:
            self.te_encoder_ = None

        if self.schema == "tree_catboost_cat":
            self._fit_catboost_vocab(base_df)
            out_df = self._finalize_tree_columns(base_df, None)
        elif self.schema == "neural_linear":
            out_df = self._fit_neural_transformers(base_df)
        else:
            out_df = self._finalize_tree_columns(base_df, te_df)

        self._record_fitted_metadata(out_df, len(base_df))
        return self

    def fit_transform_oof(
        self,
        X: pd.DataFrame | np.ndarray,
        y: np.ndarray | pd.Series,
        n_splits: int | None = None,
    ) -> pd.DataFrame:
        """Fit full serving encoders AND return leak-free OOF training features."""
        base_df = self._compute_deterministic_features(X)
        te_df: pd.DataFrame | None = None

        if "G3" in self.groups:
            self.te_encoder_ = CrossFittedTargetEncoderV2(
                pair_specs=TE_PAIR_SPECS,
                m=self.te_m,
                n_splits=int(n_splits if n_splits is not None else self.te_n_splits),
                random_state=self.random_state,
            )
            te_df = self.te_encoder_.fit_transform_oof(base_df, y, n_splits=n_splits)
        else:
            self.te_encoder_ = None

        if self.schema == "tree_catboost_cat":
            self._fit_catboost_vocab(base_df)
            out_df = self._finalize_tree_columns(base_df, None)
        elif self.schema == "neural_linear":
            out_df = self._fit_neural_transformers(base_df)
        else:
            out_df = self._finalize_tree_columns(base_df, te_df)

        self._record_fitted_metadata(out_df, len(base_df))
        return out_df

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Transform validation or serving rows using strictly frozen training statistics."""
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("PreprocessorV2 must be fitted before transform().")

        base_df = self._compute_deterministic_features(X)
        if self.schema == "neural_linear":
            out_df = self._transform_neural(base_df)
        else:
            te_df = self.te_encoder_.transform(base_df) if self.te_encoder_ is not None else None
            out_df = self._finalize_tree_columns(base_df, te_df)
        return out_df[self.feature_names_out_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)

    def to_json_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "schema": self.schema,
            "groups": list(self.groups),
            "te_m": self.te_m,
            "te_n_splits": self.te_n_splits,
            "spline_n_knots": self.spline_n_knots,
            "spline_degree": self.spline_degree,
            "random_state": self.random_state,
            "feature_names_out": list(self.feature_names_out_),
            "feature_schema_hash": self.feature_schema_hash_,
            "fit_row_count": self.fit_row_count_,
            "te_encoder": self.te_encoder_.to_json_dict() if self.te_encoder_ is not None else None,
        }
        if self.schema == "tree_catboost_cat":
            payload["frozen_vocab"] = self.frozen_vocab_
        if self.schema == "neural_linear":
            payload["neural_state"] = {
                "num_cols": self.neural_num_cols_,
                "bin_cols": self.neural_bin_cols_,
                "medians": self.medians_,
                "scaler_mean": self.scaler_.mean_.tolist(),
                "scaler_scale": self.scaler_.scale_.tolist(),
                "scaler_var": self.scaler_.var_.tolist(),
                "spline_cols": self.spline_cols_,
                "spline_bsplines_t": [bs.t.tolist() for bs in self.spline_.bsplines_],
                "spline_bsplines_c": [bs.c.tolist() for bs in self.spline_.bsplines_],
                "spline_bsplines_k": [int(bs.k) for bs in self.spline_.bsplines_],
            }
        return payload

    @classmethod
    def from_json_dict(cls, payload: dict[str, Any]) -> PreprocessorV2:
        if payload.get("schema_version") != SCHEMA_VERSION_V2:
            raise ValueError(
                f"Incompatible PreprocessorV2 schema_version: {payload.get('schema_version')}"
            )
        obj = cls(
            schema=str(payload["schema"]),
            groups=payload["groups"],
            te_m=float(payload["te_m"]),
            te_n_splits=int(payload["te_n_splits"]),
            spline_n_knots=int(payload["spline_n_knots"]),
            spline_degree=int(payload["spline_degree"]),
            random_state=int(payload["random_state"]),
        )
        obj.feature_names_out_ = list(payload["feature_names_out"])
        obj.feature_schema_hash_ = str(payload["feature_schema_hash"])
        obj.fit_row_count_ = int(payload.get("fit_row_count", 0))
        obj.te_encoder_ = (
            CrossFittedTargetEncoderV2.from_json_dict(payload["te_encoder"])
            if payload.get("te_encoder") is not None
            else None
        )
        if obj.schema == "tree_catboost_cat":
            obj.frozen_vocab_ = {k: list(v) for k, v in payload["frozen_vocab"].items()}
        if obj.schema == "neural_linear":
            from scipy.interpolate import BSpline

            ns = payload["neural_state"]
            obj.neural_num_cols_ = list(ns["num_cols"])
            obj.neural_bin_cols_ = list(ns["bin_cols"])
            obj.medians_ = {k: float(v) for k, v in ns["medians"].items()}
            obj.scaler_ = StandardScaler()
            obj.scaler_.mean_ = np.asarray(ns["scaler_mean"], dtype=np.float64)
            obj.scaler_.scale_ = np.asarray(ns["scaler_scale"], dtype=np.float64)
            obj.scaler_.var_ = np.asarray(ns["scaler_var"], dtype=np.float64)
            obj.scaler_.n_features_in_ = len(obj.neural_num_cols_)
            obj.spline_ = SplineTransformer(
                n_knots=obj.spline_n_knots,
                degree=obj.spline_degree,
                include_bias=False,
            )
            obj.spline_.bsplines_ = [
                BSpline(
                    np.asarray(t, dtype=np.float64),
                    np.asarray(c, dtype=np.float64),
                    int(k),
                )
                for t, c, k in zip(
                    ns["spline_bsplines_t"], ns["spline_bsplines_c"], ns["spline_bsplines_k"]
                )
            ]
            obj.spline_.n_features_in_ = len(SPLINE_SOURCE_COLS)
            obj.spline_.n_features_out_ = len(ns["spline_cols"])
            obj.spline_cols_ = list(ns["spline_cols"])
        return obj
