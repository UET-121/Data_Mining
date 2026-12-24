"""True Nested 5x4 training engine, native artifact loaders & Optuna HPO for PLAN_v3 (Rev 4).

Strict guarantees:
- ZERO top-level ``torch``, ``onnxruntime``, or ``cleanlab`` imports (lazy GPU-only import).
- Strict per-track feature allowlist checks (bypassed ONLY for 1–2 feature FPG/OGTT comparators).
- Unweighted AB-0 guard on all continuous distributional regressors (``cb_dist``, ``lgbm_q13``,
  ``student_t_dist``).
- 3-level Kish ESS skip-and-log inside every training fold (never crashes batch grids).
- Inner 4-fold cross-fitting with internal 88/12 early stopping so ``P_in^(k)`` is untouched
  by early stopping and outer validation ``D_k`` is strictly held out.
- Unified ``predict_native_model`` loader shared by Job 1 parity checks and Job 3 locked holdout.
"""

from __future__ import annotations

import hashlib
import json
import time
import zipfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostError
from lightgbm import Booster, LGBMClassifier, LGBMRegressor, early_stopping
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import label_binarize

from data_mining.antibias_v3 import (
    build_disjoint_class0_bags,
    compute_combined_sample_weights,
)
from data_mining.distributional_v3 import (
    DEFAULT_CUTPOINTS_EMPIRICAL,
    DEFAULT_CUTPOINTS_MIDPOINT,
    CatBoostDistributionalHbA1c,
    LGBMQuantile13HbA1c,
    compute_calibration_metrics,
    compute_tail_calibration_audit,
    gaussian_or_lognormal_class_probs,
    invert_13_quantiles_to_cdf,
    optimize_2dof_multipliers,
    select_cutpoints_on_inner_oof,
    student_t_class_probs,
)
from data_mining.nhanes_clinical_v3 import assert_valid_nhanes_v3_features
from data_mining.nhis_v3 import assert_valid_nhis_v3_features

FAIRNESS_PAIRS_V3: tuple[tuple[str, str], ...] = (
    ("Age_Group", "Sex"),
    ("Age_Group", "PIR_Tier"),
    ("Race", "Sex"),
)

DISTRIBUTIONAL_FAMILIES: frozenset[str] = frozenset({"cb_dist", "lgbm_q13", "student_t_dist"})
PYTORCH_FAMILIES: frozenset[str] = frozenset({"tabm_cls", "student_t_dist"})
ALLOWED_COMPARATOR_SETS: tuple[frozenset[str], ...] = (
    frozenset({"FPG_bridged"}),
    frozenset({"FPG_bridged", "OGTT_bridged"}),
)

REQUIRED_COLUMNS_V3: list[str] = [
    "experiment_id",
    "stage",
    "track",
    "candidate_id",
    "model_family",
    "ab_strategy",
    "alpha",
    "gamma",
    "tau",
    "bag_k",
    "log_target",
    "n_features",
    "n_rows",
    "n_outer_folds",
    "n_inner_folds",
    "n_seeds",
    "status",
    "actual_device",
    "macro_f1_default",
    "macro_f1_2dof",
    "f1_c0",
    "f1_c1",
    "f1_c2",
    "recall_c0",
    "recall_c1",
    "recall_c2",
    "roc_auc_ovr",
    "pr_auc_c1",
    "pr_auc_c2",
    "logloss",
    "multiclass_brier",
    "adaptive_ece_10",
    "ess_global",
    "ess_min_class",
    "ess_min_subgroup",
    "ess_warnings",
    "selected_cutpoints",
    "fit_time_sec",
    "source_kernel",
    "timestamp_utc",
    "notes",
]


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def _bin_age(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    out = pd.Series("Missing", index=series.index, dtype=object)
    out.loc[vals.notna() & (vals < 40)] = "18-39"
    out.loc[vals.notna() & (vals >= 40) & (vals < 60)] = "40-59"
    out.loc[vals.notna() & (vals >= 60)] = "60+"
    return out


def _bin_pir(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    out = pd.Series("Missing", index=series.index, dtype=object)
    out.loc[vals.notna() & (vals < 1.3)] = "low_lt1.3"
    out.loc[vals.notna() & (vals >= 1.3) & (vals < 3.5)] = "mid_1.3_3.5"
    out.loc[vals.notna() & (vals >= 3.5)] = "high_ge3.5"
    return out


def build_fairness_group_df(df: pd.DataFrame, domain: str) -> pd.DataFrame:
    """Construct standardized Age_Group / Sex / PIR_Tier / Race columns for fairness weighting."""
    if domain == "nhanes":
        age = _bin_age(df["RIDAGEYR"])
        sex_num = pd.to_numeric(df["RIAGENDR"], errors="coerce")
        sex = pd.Series("Missing", index=df.index, dtype=object)
        sex.loc[sex_num == 1] = "Male"
        sex.loc[sex_num == 2] = "Female"
        pir = _bin_pir(df["INDFMPIR"])
        race_num = pd.to_numeric(df["RIDRETH1"], errors="coerce")
        race_map = {1: "MexAm", 2: "OtherHisp", 3: "NHWhite", 4: "NHBlack", 5: "OtherMulti"}
        race = race_num.map(race_map).fillna("Missing").astype(object)
    elif domain == "nhis":
        age = _bin_age(df["Age"])
        sex_num = pd.to_numeric(df["Sex"], errors="coerce")
        sex = pd.Series("Missing", index=df.index, dtype=object)
        sex.loc[sex_num == 1] = "Male"
        sex.loc[sex_num == 0] = "Female"
        pir = _bin_pir(df["IncomePIR"])
        race = (
            df["RaceHisp"]
            .astype(object)
            .where(df["RaceHisp"].notna(), "Missing")
            .apply(lambda v: f"R{int(v)}" if isinstance(v, (int, float, np.number)) else str(v))
        )
    else:
        raise ValueError(f"Unsupported domain: {domain!r}")
    return pd.DataFrame(
        {"Age_Group": age, "Sex": sex, "PIR_Tier": pir, "Race": race},
        index=df.index,
    )


def _strata_labels_for_domain(df: pd.DataFrame, y: np.ndarray, domain: str, n_splits: int) -> Any:
    cycle_col = "cycle" if domain == "nhanes" else "survey_year"
    if cycle_col in df.columns:
        cand = df[cycle_col].astype(str).to_numpy() + "_" + np.asarray(y, dtype=int).astype(str)
        vc = pd.Series(cand).value_counts()
        if int(vc.min()) >= n_splits:
            return cand
    return np.asarray(y, dtype=int)


def make_outer_splits(
    df: pd.DataFrame,
    y: np.ndarray,
    domain: str,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create reproducible outer CV folds (cycle x class for NHANES; HH-grouped for NHIS)."""
    y_arr = np.asarray(y, dtype=int)
    strata = _strata_labels_for_domain(df, y_arr, domain, n_splits)
    if domain == "nhis" and "record_group_id" in df.columns:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(sgkf.split(df, strata, groups=df["record_group_id"].to_numpy()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(df, strata))


def make_inner_splits(
    df_sub: pd.DataFrame,
    y_sub: np.ndarray,
    domain: str,
    n_splits: int = 4,
    seed: int = 100,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create reproducible inner cross-fitting folds strictly inside D_{-k}."""
    return make_outer_splits(df_sub, y_sub, domain=domain, n_splits=n_splits, seed=seed)


def evaluate_ada_fpg_rule(fpg_bridged: np.ndarray) -> np.ndarray:
    """Standard ADA fasting plasma glucose rule: <100 -> 0, 100..<126 -> 1, >=126 -> 2."""
    x = np.asarray(fpg_bridged, dtype=np.float64)
    return np.where(x >= 126.0, 2, np.where(x >= 100.0, 1, 0)).astype(int)


def _validate_features(
    feature_cols: Sequence[str],
    domain: str,
    track: str,
    allow_comparator_features: bool,
    allow_teacher: bool,
    allow_partial: bool,
) -> None:
    if allow_comparator_features and frozenset(feature_cols) in ALLOWED_COMPARATOR_SETS:
        return
    if domain == "nhanes":
        norm_track = track
        for prefix in ("V3-C-Era", "V3-C-RawTG"):
            if track.startswith(prefix):
                norm_track = "V3-C"
        if track == "V3-B2-NoMed":
            norm_track = "V3-B2"
        elif track == "V3-B1b-NeverTold":
            norm_track = "V3-B1b"
        assert_valid_nhanes_v3_features(feature_cols, track=norm_track)
    elif domain == "nhis":
        assert_valid_nhis_v3_features(
            feature_cols, allow_teacher=allow_teacher, allow_partial=allow_partial
        )
    else:
        raise ValueError(f"Unsupported domain: {domain!r}")


def _split_es(
    X: pd.DataFrame,
    y_cls: np.ndarray,
    val_frac: float = 0.12,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    vc = pd.Series(y_cls).value_counts()
    if len(X) < 30 or int(vc.min()) < 2:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X))
        cut = max(1, round(len(X) * (1.0 - val_frac)))
        return perm[:cut], perm[cut:]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    return next(sss.split(X, y_cls))


def _default_params(family: str, max_iterations: int, use_gpu: bool) -> dict[str, Any]:
    if family == "lgbm_cls":
        return {
            "n_estimators": max_iterations,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 30,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        }
    if family == "xgb_cls":
        return {
            "n_estimators": max_iterations,
            "learning_rate": 0.03,
            "max_depth": 6,
            "min_child_weight": 5.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0,
            "device": "cuda" if use_gpu else "cpu",
        }
    if family == "cb_cls":
        return {
            "iterations": max_iterations,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 4.0,
            "task_type": "GPU" if use_gpu else "CPU",
        }
    if family == "cb_dist":
        return {
            "iterations": max_iterations,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 4.0,
            "rsm": 0.9,
            "task_type": "GPU" if use_gpu else "CPU",
        }
    if family == "lgbm_q13":
        return {
            "n_estimators": max_iterations,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 30,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        }
    if family in PYTORCH_FAMILIES:
        return {"hidden_dim": 128, "dropout": 0.15, "lr": 1e-3, "weight_decay": 1e-4}
    raise ValueError(f"Unknown model family: {family!r}")


def _save_meta(out_dir: Path, payload: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _fit_single_classifier(
    family: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    sw_tr: np.ndarray | None,
    X_es: pd.DataFrame | None,
    y_es: np.ndarray | None,
    params: dict[str, Any],
    n_iters_override: int | None,
    early_stopping_rounds: int,
    seed: int,
    save_dir: Path | None,
    X_eval_list: list[pd.DataFrame],
    tau: float = 0.0,
    max_epochs: int = 60,
    patience: int = 10,
    batch_size: int = 512,
) -> tuple[list[np.ndarray], int, str]:
    """Fit one classifier fold; returns (list of predicted probs, best_iter, actual_device)."""
    feature_cols = list(X_tr.columns)
    device_used = "CPU"
    if family == "lgbm_cls":
        n_est = int(n_iters_override if n_iters_override is not None else params["n_estimators"])
        clf = LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=n_est,
            learning_rate=float(params["learning_rate"]),
            num_leaves=int(params["num_leaves"]),
            min_child_samples=int(params["min_child_samples"]),
            subsample=float(params.get("subsample", 0.8)),
            subsample_freq=1,
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            reg_lambda=float(params.get("reg_lambda", 1.0)),
            n_jobs=4,
            random_state=seed,
            verbose=-1,
        )
        kw: dict[str, Any] = {}
        if sw_tr is not None:
            kw["sample_weight"] = sw_tr
        if X_es is not None and y_es is not None and n_iters_override is None:
            kw["eval_set"] = [(X_es, y_es)]
            kw["callbacks"] = [early_stopping(early_stopping_rounds, verbose=False)]
        clf.fit(X_tr, y_tr, **kw)
        bi = clf.best_iteration_
        best_iter = int(bi) if bi is not None and bi > 0 else n_est
        preds = [_normalize_probs(clf.predict_proba(xe)) for xe in X_eval_list]
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            clf.booster_.save_model(str(save_dir / "model.txt"))
            _save_meta(
                save_dir,
                {
                    "model_type": "lgbm_cls",
                    "feature_cols": feature_cols,
                    "best_iteration": best_iter,
                    "seed": seed,
                },
            )
        return preds, best_iter, "CPU"

    if family == "xgb_cls":
        n_est = int(n_iters_override if n_iters_override is not None else params["n_estimators"])
        dev = str(params.get("device", "cpu"))
        device_used = dev.upper()
        clf = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            tree_method="hist",
            device=dev,
            n_estimators=n_est,
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            min_child_weight=float(params.get("min_child_weight", 5.0)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            reg_lambda=float(params.get("reg_lambda", 2.0)),
            early_stopping_rounds=(
                early_stopping_rounds
                if (X_es is not None and y_es is not None and n_iters_override is None)
                else None
            ),
            random_state=seed,
            n_jobs=4,
            verbosity=0,
        )
        kw = {}
        if sw_tr is not None:
            kw["sample_weight"] = sw_tr
        if X_es is not None and y_es is not None and n_iters_override is None:
            kw["eval_set"] = [(X_es, y_es)]
            kw["verbose"] = False
        clf.fit(X_tr, y_tr, **kw)
        bi = getattr(clf, "best_iteration", None)
        best_iter = int(bi) + 1 if bi is not None and bi >= 0 else n_est
        preds = [_normalize_probs(clf.predict_proba(xe)) for xe in X_eval_list]
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            clf.get_booster().save_model(str(save_dir / "model.ubj"))
            _save_meta(
                save_dir,
                {
                    "model_type": "xgb_cls",
                    "feature_cols": feature_cols,
                    "best_iteration": best_iter,
                    "seed": seed,
                },
            )
        return preds, best_iter, device_used

    if family == "cb_cls":
        n_est = int(n_iters_override if n_iters_override is not None else params["iterations"])
        req_task = str(params.get("task_type", "CPU")).upper()
        for attempt_task in (req_task, "CPU") if req_task == "GPU" else ("CPU",):
            try:
                clf = CatBoostClassifier(
                    loss_function="MultiClass",
                    iterations=n_est,
                    learning_rate=float(params["learning_rate"]),
                    depth=int(params["depth"]),
                    l2_leaf_reg=float(params.get("l2_leaf_reg", 4.0)),
                    task_type=attempt_task,
                    random_seed=seed,
                    thread_count=4,
                    verbose=0,
                )
                kw = {}
                if sw_tr is not None:
                    kw["sample_weight"] = sw_tr
                if X_es is not None and y_es is not None and n_iters_override is None:
                    kw["eval_set"] = (X_es, y_es)
                    kw["early_stopping_rounds"] = early_stopping_rounds
                clf.fit(X_tr, y_tr, **kw)
                device_used = attempt_task if attempt_task == req_task else "CPU_fallback"
                bi = clf.get_best_iteration()
                best_iter = int(bi) + 1 if bi is not None and bi >= 0 else n_est
                preds = [_normalize_probs(clf.predict_proba(xe)) for xe in X_eval_list]
                if save_dir is not None:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    clf.save_model(str(save_dir / "model.cbm"))
                    _save_meta(
                        save_dir,
                        {
                            "model_type": "cb_cls",
                            "feature_cols": feature_cols,
                            "best_iteration": best_iter,
                            "seed": seed,
                        },
                    )
                return preds, best_iter, device_used
            except CatBoostError:
                if attempt_task == "CPU":
                    raise
        raise RuntimeError("CatBoost classifier failed unexpectedly")

    if family == "tabm_cls":
        from common.torch_v3 import train_tabm_fold

        X_ev0 = X_eval_list[0] if X_eval_list else None
        res = train_tabm_fold(
            X_tr=X_tr,
            y_tr=y_tr,
            X_va=X_es,
            y_va=y_es,
            X_eval=X_ev0,
            sample_weight_tr=sw_tr,
            tau=tau,
            max_epochs=max_epochs,
            fixed_epochs=n_iters_override,
            patience=patience,
            batch_size=batch_size,
            lr=float(params.get("lr", 1e-3)),
            weight_decay=float(params.get("weight_decay", 1e-4)),
            hidden_dim=int(params.get("hidden_dim", 128)),
            dropout=float(params.get("dropout", 0.15)),
            seed=seed,
            save_dir=save_dir,
        )
        if save_dir is not None:
            meta_p = save_dir / "meta.json"
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            m["feature_cols"] = feature_cols
            meta_p.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        out_p = _normalize_probs(res["eval_probs"] if X_ev0 is not None else res["val_probs"])
        return [out_p], int(res["best_epoch"]), "CUDA_or_CPU"

    raise ValueError(f"Unsupported classifier family: {family!r}")


def _fit_single_distributional(
    family: str,
    X_tr: pd.DataFrame,
    y_hba1c_tr: np.ndarray,
    X_es: pd.DataFrame | None,
    y_hba1c_es: np.ndarray | None,
    params: dict[str, Any],
    n_iters_override: int | None,
    early_stopping_rounds: int,
    log_target: bool,
    seed: int,
    save_dir: Path | None,
    X_eval_list: list[pd.DataFrame],
    max_epochs: int = 60,
    patience: int = 10,
    batch_size: int = 512,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[np.ndarray | None], int, str]:
    """Fit one unweighted AB-0 distributional HbA1c regressor.

    Returns ``(list of (probs_midpoint, probs_empirical), list of q_preds_or_None, best_iter, device)``.
    """
    if family == "cb_dist":
        n_est = int(n_iters_override if n_iters_override is not None else params["iterations"])
        req_task = str(params.get("task_type", "CPU")).upper()
        for attempt_task in (req_task, "CPU") if req_task == "GPU" else ("CPU",):
            try:
                reg = CatBoostDistributionalHbA1c(
                    iterations=n_est,
                    depth=int(params["depth"]),
                    learning_rate=float(params["learning_rate"]),
                    l2_leaf_reg=float(params.get("l2_leaf_reg", 4.0)),
                    rsm=float(params.get("rsm", 0.9)),
                    random_state=seed,
                    log_target=log_target,
                    cutpoints=DEFAULT_CUTPOINTS_MIDPOINT,
                    task_type=attempt_task,
                )
                es_arg = (
                    (X_es, y_hba1c_es)
                    if (X_es is not None and y_hba1c_es is not None and n_iters_override is None)
                    else None
                )
                reg.fit(
                    X_tr,
                    y_hba1c_tr,
                    eval_set=es_arg,
                    early_stopping_rounds=early_stopping_rounds if es_arg is not None else None,
                )
                if save_dir is not None:
                    reg.save_native(save_dir)
                pair_list = []
                for xe in X_eval_list:
                    mu, sd = reg.predict_params(xe)
                    pm = gaussian_or_lognormal_class_probs(
                        mu, sd, DEFAULT_CUTPOINTS_MIDPOINT, log_target=log_target
                    )
                    pe = gaussian_or_lognormal_class_probs(
                        mu, sd, DEFAULT_CUTPOINTS_EMPIRICAL, log_target=log_target
                    )
                    pair_list.append((pm, pe))
                dev = attempt_task if attempt_task == req_task else "CPU_fallback"
                return pair_list, [None] * len(X_eval_list), int(reg.best_iteration_), dev
            except CatBoostError:
                if attempt_task == "CPU":
                    raise
        raise RuntimeError("CatBoostDistributionalHbA1c failed unexpectedly")

    if family == "lgbm_q13":
        n_est = int(n_iters_override if n_iters_override is not None else params["n_estimators"])
        reg = LGBMQuantile13HbA1c(
            n_estimators=n_est,
            num_leaves=int(params["num_leaves"]),
            learning_rate=float(params["learning_rate"]),
            min_child_samples=int(params["min_child_samples"]),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            reg_lambda=float(params.get("reg_lambda", 1.0)),
            n_jobs=4,
            random_state=seed,
            log_target=log_target,
            cutpoints=DEFAULT_CUTPOINTS_MIDPOINT,
        )
        es_arg = (
            (X_es, y_hba1c_es)
            if (X_es is not None and y_hba1c_es is not None and n_iters_override is None)
            else None
        )
        reg.fit(
            X_tr,
            y_hba1c_tr,
            eval_set=es_arg,
            early_stopping_rounds=early_stopping_rounds if es_arg is not None else None,
        )
        if save_dir is not None:
            reg.save_native(save_dir)
        pair_list = []
        q_list: list[np.ndarray | None] = []
        for xe in X_eval_list:
            qp = reg.predict_quantiles(xe)
            pm = invert_13_quantiles_to_cdf(
                qp, cutpoints=DEFAULT_CUTPOINTS_MIDPOINT, log_target=log_target
            )
            pe = invert_13_quantiles_to_cdf(
                qp, cutpoints=DEFAULT_CUTPOINTS_EMPIRICAL, log_target=log_target
            )
            pair_list.append((pm, pe))
            q_list.append(qp)
        best_iter = round(float(np.median(reg.best_iterations_)))
        return pair_list, q_list, best_iter, "CPU"

    if family == "student_t_dist":
        from common.torch_v3 import train_student_t_fold

        X_ev0 = X_eval_list[0] if X_eval_list else None
        res = train_student_t_fold(
            X_tr=X_tr,
            y_hba1c_tr=y_hba1c_tr,
            X_va=X_es,
            y_hba1c_va=y_hba1c_es,
            X_eval=X_ev0,
            max_epochs=max_epochs,
            fixed_epochs=n_iters_override,
            patience=patience,
            batch_size=batch_size,
            lr=float(params.get("lr", 1e-3)),
            weight_decay=float(params.get("weight_decay", 1e-4)),
            hidden_dim=int(params.get("hidden_dim", 128)),
            dropout=float(params.get("dropout", 0.15)),
            log_target=log_target,
            cutpoints=DEFAULT_CUTPOINTS_MIDPOINT,
            seed=seed,
            save_dir=save_dir,
        )
        if save_dir is not None:
            meta_p = save_dir / "meta.json"
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            m["feature_cols"] = list(X_tr.columns)
            meta_p.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        pr = res["eval_params"] if X_ev0 is not None else res["val_params"]
        pm = student_t_class_probs(
            pr["loc"], pr["scale"], pr["df"], DEFAULT_CUTPOINTS_MIDPOINT, log_target=log_target
        )
        pe = student_t_class_probs(
            pr["loc"], pr["scale"], pr["df"], DEFAULT_CUTPOINTS_EMPIRICAL, log_target=log_target
        )
        return [(pm, pe)], [None], int(res["best_epoch"]), "CUDA_or_CPU"

    raise ValueError(f"Unsupported distributional family: {family!r}")


def _update_cutpoints_in_saved_dir(model_dir: Path, cutpoints: list[float]) -> None:
    meta_p = model_dir / "meta.json"
    if not meta_p.is_file():
        return
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if meta.get("model_type") in ("seed_ensemble", "bag_ensemble"):
        meta["cutpoints"] = cutpoints
        meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        members_dir = model_dir / "members"
        if members_dir.is_dir():
            for child in sorted(members_dir.iterdir()):
                if child.is_dir():
                    _update_cutpoints_in_saved_dir(child, cutpoints)
        return
    meta["cutpoints"] = cutpoints
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def predict_native_model(model_dir: Path, X: pd.DataFrame) -> np.ndarray:
    """Load any V3 native artifact directory and return calibrated/raw (N, 3) probabilities."""
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    mtype = meta["model_type"]

    if mtype in ("seed_ensemble", "bag_ensemble"):
        member_dirs = sorted(p for p in (model_dir / "members").iterdir() if p.is_dir())
        if not member_dirs:
            raise RuntimeError(f"Empty ensemble members directory: {model_dir / 'members'}")
        preds = [predict_native_model(md, X) for md in member_dirs]
        return _normalize_probs(np.mean(np.stack(preds, axis=0), axis=0))

    feat_cols = list(meta.get("feature_cols", []))
    X_in = X[feat_cols] if feat_cols else X

    if mtype == "lgbm_cls":
        bst = Booster(model_file=str(model_dir / "model.txt"))
        return _normalize_probs(np.asarray(bst.predict(X_in), dtype=np.float64))
    if mtype == "xgb_cls":
        bst = xgb.Booster()
        bst.load_model(str(model_dir / "model.ubj"))
        dm = xgb.DMatrix(X_in)
        return _normalize_probs(np.asarray(bst.predict(dm), dtype=np.float64))
    if mtype == "cb_cls":
        clf = CatBoostClassifier()
        clf.load_model(str(model_dir / "model.cbm"))
        return _normalize_probs(np.asarray(clf.predict_proba(X_in), dtype=np.float64))
    if mtype == "cb_dist":
        return _normalize_probs(
            CatBoostDistributionalHbA1c.load_native(model_dir).predict_proba(X_in)
        )
    if mtype == "lgbm_q13":
        return _normalize_probs(LGBMQuantile13HbA1c.load_native(model_dir).predict_proba(X_in))
    if mtype == "tabm_cls":
        from common.torch_v3 import predict_tabm_native

        return _normalize_probs(predict_tabm_native(model_dir, X_in))
    if mtype == "student_t_dist":
        from common.torch_v3 import predict_student_t_native

        pr = predict_student_t_native(model_dir, X_in)
        cuts = (float(meta["cutpoints"][0]), float(meta["cutpoints"][1]))
        return _normalize_probs(
            student_t_class_probs(
                pr["loc"],
                pr["scale"],
                pr["df"],
                cuts,
                log_target=bool(meta.get("log_target", False)),
            )
        )
    raise ValueError(f"Unknown native model_type: {mtype!r}")


def run_optuna_hpo_inside_fold(
    X_outer_tr: pd.DataFrame,
    y_outer_tr: np.ndarray,
    y_hba1c_outer_tr: np.ndarray | None,
    family: str,
    fold_k: int,
    n_trials: int = 15,
    use_gpu: bool = False,
    log_target: bool = False,
    seed: int = 42,
    max_iterations: int = 1000,
) -> dict[str, Any]:
    """Non-overlapping 70% hpo_fit / 10% hpo_es / 20% hpo_val Optuna TPE strictly inside D_{-k}."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + fold_k)
    fit_es_idx, val_idx = next(sss_val.split(X_outer_tr, y_outer_tr))
    X_fe = X_outer_tr.iloc[fit_es_idx]
    y_fe = y_outer_tr[fit_es_idx]
    sss_es = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=seed + 100 + fold_k)
    fit_rel, es_rel = next(sss_es.split(X_fe, y_fe))
    fit_idx = fit_es_idx[fit_rel]
    es_idx = fit_es_idx[es_rel]

    X_fit, y_fit = X_outer_tr.iloc[fit_idx], y_outer_tr[fit_idx]
    X_es, y_es = X_outer_tr.iloc[es_idx], y_outer_tr[es_idx]
    X_val, y_val = X_outer_tr.iloc[val_idx], y_outer_tr[val_idx]

    yh_fit = y_hba1c_outer_tr[fit_idx] if y_hba1c_outer_tr is not None else None
    yh_es = y_hba1c_outer_tr[es_idx] if y_hba1c_outer_tr is not None else None
    yh_val = y_hba1c_outer_tr[val_idx] if y_hba1c_outer_tr is not None else None

    def _objective(trial: optuna.Trial) -> float:
        if family == "lgbm_cls":
            p = {
                "n_estimators": max_iterations,
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 0.95),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.3, 10.0, log=True),
            }
            preds, _, _ = _fit_single_classifier(
                "lgbm_cls",
                X_fit,
                y_fit,
                None,
                X_es,
                y_es,
                p,
                None,
                60,
                seed + fold_k,
                None,
                [X_val],
            )
            return float(log_loss(y_val, preds[0], labels=[0, 1, 2]))

        if family == "xgb_cls":
            p = {
                "n_estimators": max_iterations,
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 0.95),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 15.0, log=True),
                "device": "cuda" if use_gpu else "cpu",
            }
            preds, _, _ = _fit_single_classifier(
                "xgb_cls", X_fit, y_fit, None, X_es, y_es, p, None, 60, seed + fold_k, None, [X_val]
            )
            return float(log_loss(y_val, preds[0], labels=[0, 1, 2]))

        if family == "cb_cls":
            p = {
                "iterations": max_iterations,
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
                "depth": trial.suggest_int("depth", 4, 8),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
                "task_type": "GPU" if use_gpu else "CPU",
            }
            preds, _, _ = _fit_single_classifier(
                "cb_cls", X_fit, y_fit, None, X_es, y_es, p, None, 60, seed + fold_k, None, [X_val]
            )
            return float(log_loss(y_val, preds[0], labels=[0, 1, 2]))

        if family == "cb_dist":
            assert yh_fit is not None and yh_es is not None
            p = {
                "iterations": max_iterations,
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
                "depth": trial.suggest_int("depth", 4, 8),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
                "rsm": trial.suggest_float("rsm", 0.65, 1.0),
                "task_type": "GPU" if use_gpu else "CPU",
            }
            pairs, _, _, _ = _fit_single_distributional(
                "cb_dist",
                X_fit,
                yh_fit,
                X_es,
                yh_es,
                p,
                None,
                60,
                log_target,
                seed + fold_k,
                None,
                [X_val],
            )
            return float(log_loss(y_val, pairs[0][0], labels=[0, 1, 2]))

        if family == "lgbm_q13":
            assert yh_fit is not None and yh_es is not None and yh_val is not None
            p = {
                "n_estimators": max_iterations,
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 0.95),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.3, 10.0, log=True),
            }
            # 5-knot pinball loss proxy for fast HPO inside D_{-k}
            yf = np.log(np.maximum(yh_fit, 1e-3)) if log_target else yh_fit
            ye = np.log(np.maximum(yh_es, 1e-3)) if log_target else yh_es
            yv = np.log(np.maximum(yh_val, 1e-3)) if log_target else yh_val
            losses = []
            for q_t in (0.10, 0.50, 0.90, 0.95, 0.98):
                reg = LGBMRegressor(
                    objective="quantile",
                    alpha=q_t,
                    n_estimators=max_iterations,
                    num_leaves=p["num_leaves"],
                    learning_rate=p["learning_rate"],
                    min_child_samples=p["min_child_samples"],
                    subsample=p["subsample"],
                    subsample_freq=1,
                    colsample_bytree=p["colsample_bytree"],
                    reg_lambda=p["reg_lambda"],
                    random_state=seed + fold_k,
                    n_jobs=4,
                    verbose=-1,
                )
                reg.fit(
                    X_fit, yf, eval_set=[(X_es, ye)], callbacks=[early_stopping(50, verbose=False)]
                )
                err = yv - np.asarray(reg.predict(X_val), dtype=np.float64)
                losses.append(float(np.mean(np.maximum(q_t * err, (q_t - 1.0) * err))))
            return float(np.mean(losses))

        raise ValueError(f"HPO not defined for family={family!r}")

    sampler = optuna.samplers.TPESampler(seed=seed + fold_k)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    defaults = _default_params(family, max_iterations=max_iterations, use_gpu=use_gpu)
    defaults.update(best)
    return defaults


def _leak_free_2dof_oof_f1(y: np.ndarray, outer_oof: np.ndarray, fold_ids: np.ndarray) -> float:
    preds = np.zeros(len(y), dtype=int)
    for k in sorted(np.unique(fold_ids)):
        tr = fold_ids != k
        va = fold_ids == k
        lam = optimize_2dof_multipliers(y[tr], outer_oof[tr])
        preds[va] = (outer_oof[va] * lam[None, :]).argmax(axis=1)
    return float(f1_score(y, preds, average="macro", zero_division=0))


def compute_dev_candidate_log_row(
    *,
    track: str,
    candidate_id: str,
    family: str,
    ab_strategy: str,
    alpha: float,
    gamma: float,
    tau: float,
    bag_k: int,
    log_target: bool,
    n_features: int,
    n_rows: int,
    n_outer_folds: int,
    n_inner_folds: int,
    n_seeds: int,
    status: str,
    actual_device: str,
    y_true: np.ndarray | None,
    outer_oof: np.ndarray | None,
    fold_ids: np.ndarray | None,
    ess_global: float | None,
    ess_min_class: float | None,
    ess_min_subgroup: float | None,
    ess_warnings: Sequence[str],
    selected_cutpoints: str,
    fit_time_sec: float,
    source_kernel: str,
    notes: str = "",
) -> dict[str, Any]:
    """Emit a standardized REQUIRED_COLUMNS_V3 registry row."""
    row: dict[str, Any] = {col: "" for col in REQUIRED_COLUMNS_V3}
    row.update(
        {
            "experiment_id": f"{track}__{candidate_id}",
            "stage": "dev_nested_cv",
            "track": track,
            "candidate_id": candidate_id,
            "model_family": family,
            "ab_strategy": ab_strategy,
            "alpha": alpha,
            "gamma": gamma,
            "tau": tau,
            "bag_k": bag_k,
            "log_target": bool(log_target),
            "n_features": int(n_features),
            "n_rows": int(n_rows),
            "n_outer_folds": int(n_outer_folds),
            "n_inner_folds": int(n_inner_folds),
            "n_seeds": int(n_seeds),
            "status": status,
            "actual_device": actual_device,
            "ess_global": ess_global if ess_global is not None else "",
            "ess_min_class": ess_min_class if ess_min_class is not None else "",
            "ess_min_subgroup": ess_min_subgroup if ess_min_subgroup is not None else "",
            "ess_warnings": ";".join(ess_warnings),
            "selected_cutpoints": selected_cutpoints,
            "fit_time_sec": round(float(fit_time_sec), 2),
            "source_kernel": source_kernel,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "notes": notes,
        }
    )
    if status == "ok" and y_true is not None and outer_oof is not None and fold_ids is not None:
        p = _normalize_probs(outer_oof)
        yp = p.argmax(axis=1)
        f1s = f1_score(y_true, yp, average=None, labels=[0, 1, 2], zero_division=0)
        recs = [
            float(np.mean(yp[y_true == c] == c)) if (y_true == c).any() else 0.0 for c in (0, 1, 2)
        ]
        y_bin = label_binarize(y_true, classes=[0, 1, 2])
        cal = compute_calibration_metrics(y_true, p)
        row.update(
            {
                "macro_f1_default": round(float(np.mean(f1s)), 6),
                "macro_f1_2dof": round(_leak_free_2dof_oof_f1(y_true, p, fold_ids), 6),
                "f1_c0": round(float(f1s[0]), 6),
                "f1_c1": round(float(f1s[1]), 6),
                "f1_c2": round(float(f1s[2]), 6),
                "recall_c0": round(recs[0], 6),
                "recall_c1": round(recs[1], 6),
                "recall_c2": round(recs[2], 6),
                "roc_auc_ovr": round(
                    float(roc_auc_score(y_true, p, multi_class="ovr", average="macro")), 6
                ),
                "pr_auc_c1": round(float(average_precision_score(y_bin[:, 1], p[:, 1])), 6),
                "pr_auc_c2": round(float(average_precision_score(y_bin[:, 2], p[:, 2])), 6),
                "logloss": cal["logloss"],
                "multiclass_brier": cal["multiclass_brier"],
                "adaptive_ece_10": cal["adaptive_ece_10"],
            }
        )
    return row


def run_nested_candidate(
    *,
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    domain: str,
    track: str,
    candidate_id: str,
    family: str,
    artifacts_root: Path,
    oof_root: Path,
    hba1c_col: str = "HbA1c_pct",
    alpha: float = 0.0,
    gamma: float = 0.0,
    tau: float = 0.0,
    bag_k: int = 0,
    log_target: bool = False,
    seeds: Sequence[int] = (42,),
    params: dict[str, Any] | None = None,
    hpo_trials: int = 0,
    n_outer: int = 5,
    n_inner: int = 4,
    max_iterations: int = 1500,
    early_stopping_rounds: int = 100,
    use_gpu: bool = False,
    allow_comparator_features: bool = False,
    allow_teacher: bool = False,
    allow_partial: bool = False,
    outer_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
    max_epochs: int = 60,
    patience: int = 10,
    batch_size: int = 512,
    source_kernel: str = "local",
    notes: str = "",
    run_ess_check: bool = True,
    ess_global_min: float = 0.70,
    ess_class_min: float = 0.50,
    ess_subgroup_min: float = 0.40,
) -> dict[str, Any]:
    """Run one leak-free True Nested 5x4 candidate and persist native artifacts + OOF arrays."""
    t0 = time.perf_counter()
    feat_list = list(feature_cols)
    _validate_features(
        feat_list, domain, track, allow_comparator_features, allow_teacher, allow_partial
    )
    if family in DISTRIBUTIONAL_FAMILIES and (alpha != 0.0 or gamma != 0.0 or bag_k != 0):
        raise ValueError(
            f"Continuous distributional regressor {family!r} forbids label-dependent anti-bias "
            f"(alpha={alpha}, gamma={gamma}, bag_k={bag_k}). Use unweighted AB-0 only."
        )

    ab_label = (
        f"AB-2_K{bag_k}"
        if bag_k > 0
        else f"AB-1b_tau{tau}"
        if tau > 0.0
        else f"AB-1a_a{alpha}"
        if alpha > 0.0
        else "AB-0"
    )
    if gamma > 0.0:
        ab_label += f"_g{gamma}"

    y_all = df[target_col].to_numpy(dtype=int)
    X_all = df[feat_list].reset_index(drop=True)
    y_hba1c_all = (
        df[hba1c_col].to_numpy(dtype=np.float64) if family in DISTRIBUTIONAL_FAMILIES else None
    )
    group_df = build_fairness_group_df(df.reset_index(drop=True), domain=domain)
    df_reset = df.reset_index(drop=True)

    # Pre-check 3-level Kish ESS before spending compute (skip-and-log!)
    ess_g_val: float | None = 1.0
    ess_min_c: float | None = 1.0
    ess_min_s: float | None = 1.0
    ess_warns: list[str] = []
    if run_ess_check and (alpha > 0.0 or gamma > 0.0) and family not in DISTRIBUTIONAL_FAMILIES:
        full_sw = compute_combined_sample_weights(
            y_all,
            group_df,
            FAIRNESS_PAIRS_V3,
            alpha=alpha,
            gamma=gamma,
            ess_global_min=ess_global_min,
            ess_class_min=ess_class_min,
            ess_subgroup_min=ess_subgroup_min,
        )
        ess_g_val = full_sw.ess_global
        ess_min_c = min(full_sw.ess_per_class.values()) if full_sw.ess_per_class else 1.0
        ess_min_s = full_sw.min_subgroup_ess
        ess_warns.extend(full_sw.ess_warnings)
        if full_sw.status != "ok":
            row = compute_dev_candidate_log_row(
                track=track,
                candidate_id=candidate_id,
                family=family,
                ab_strategy=ab_label,
                alpha=alpha,
                gamma=gamma,
                tau=tau,
                bag_k=bag_k,
                log_target=log_target,
                n_features=len(feat_list),
                n_rows=len(y_all),
                n_outer_folds=n_outer,
                n_inner_folds=n_inner,
                n_seeds=len(seeds),
                status=full_sw.status,
                actual_device="SKIPPED",
                y_true=None,
                outer_oof=None,
                fold_ids=None,
                ess_global=ess_g_val,
                ess_min_class=ess_min_c,
                ess_min_subgroup=ess_min_s,
                ess_warnings=ess_warns,
                selected_cutpoints="",
                fit_time_sec=time.perf_counter() - t0,
                source_kernel=source_kernel,
                notes=notes,
            )
            return {"status": full_sw.status, "log_row": row}

    splits = (
        outer_splits
        if outer_splits is not None
        else make_outer_splits(df_reset, y_all, domain=domain, n_splits=n_outer, seed=42)
    )
    cand_art_dir = artifacts_root / track / candidate_id
    cand_oof_dir = oof_root / track / candidate_id
    cand_oof_dir.mkdir(parents=True, exist_ok=True)

    outer_oof = np.zeros((len(y_all), 3), dtype=np.float64)
    fold_ids = np.full(len(y_all), -1, dtype=int)
    inner_oof_dict: dict[str, np.ndarray] = {}
    chosen_cutpoints: list[str] = []
    tail_audits: list[dict[str, Any]] = []
    devices_seen: list[str] = []
    hpo_best_per_fold: list[dict[str, Any]] = []

    base_params = (
        dict(params)
        if params is not None
        else _default_params(family, max_iterations=max_iterations, use_gpu=use_gpu)
    )

    for k, (tr_idx, va_idx) in enumerate(splits):
        fold_ids[va_idx] = k
        X_tr_o = X_all.iloc[tr_idx].reset_index(drop=True)
        y_tr_o = y_all[tr_idx]
        X_va_o = X_all.iloc[va_idx].reset_index(drop=True)
        yh_tr_o = y_hba1c_all[tr_idx] if y_hba1c_all is not None else None
        g_tr_o = group_df.iloc[tr_idx].reset_index(drop=True)
        df_tr_o = df_reset.iloc[tr_idx].reset_index(drop=True)

        # Fold-level ESS check (skip-and-log if any outer fold violates ESS floor)
        sw_outer_full: np.ndarray | None = None
        if (alpha > 0.0 or gamma > 0.0) and family not in DISTRIBUTIONAL_FAMILIES:
            sw_res = compute_combined_sample_weights(
                y_tr_o,
                g_tr_o,
                FAIRNESS_PAIRS_V3,
                alpha=alpha,
                gamma=gamma,
                ess_global_min=ess_global_min,
                ess_class_min=ess_class_min,
                ess_subgroup_min=ess_subgroup_min,
            )
            ess_g_val = min(ess_g_val or 1.0, sw_res.ess_global)
            ess_min_c = min(
                ess_min_c or 1.0,
                min(sw_res.ess_per_class.values()) if sw_res.ess_per_class else 1.0,
            )
            ess_min_s = min(ess_min_s or 1.0, sw_res.min_subgroup_ess)
            ess_warns.extend(sw_res.ess_warnings)
            if run_ess_check and sw_res.status != "ok":
                row = compute_dev_candidate_log_row(
                    track=track,
                    candidate_id=candidate_id,
                    family=family,
                    ab_strategy=ab_label,
                    alpha=alpha,
                    gamma=gamma,
                    tau=tau,
                    bag_k=bag_k,
                    log_target=log_target,
                    n_features=len(feat_list),
                    n_rows=len(y_all),
                    n_outer_folds=n_outer,
                    n_inner_folds=n_inner,
                    n_seeds=len(seeds),
                    status=sw_res.status,
                    actual_device="SKIPPED",
                    y_true=None,
                    outer_oof=None,
                    fold_ids=None,
                    ess_global=ess_g_val,
                    ess_min_class=ess_min_c,
                    ess_min_subgroup=ess_min_s,
                    ess_warnings=sorted(set(ess_warns)),
                    selected_cutpoints="",
                    fit_time_sec=time.perf_counter() - t0,
                    source_kernel=source_kernel,
                    notes=f"{notes} fold={k}".strip(),
                )
                return {"status": sw_res.status, "log_row": row}
            sw_outer_full = sw_res.weights

        fold_params = (
            run_optuna_hpo_inside_fold(
                X_tr_o,
                y_tr_o,
                yh_tr_o,
                family=family,
                fold_k=k,
                n_trials=hpo_trials,
                use_gpu=use_gpu,
                log_target=log_target,
                seed=42,
                max_iterations=max_iterations,
            )
            if hpo_trials > 0 and family not in PYTORCH_FAMILIES
            else dict(base_params)
        )
        if hpo_trials > 0:
            hpo_best_per_fold.append(fold_params)

        # Inner cross-fitting strictly inside D_{-k} (88/12 internal ES -> untouched P_in^(k))
        in_splits = make_inner_splits(
            df_tr_o, y_tr_o, domain=domain, n_splits=n_inner, seed=100 + k * 17
        )
        p_in_mid = np.zeros((len(y_tr_o), 3), dtype=np.float64)
        p_in_emp = np.zeros((len(y_tr_o), 3), dtype=np.float64)
        inner_iters: list[int] = []

        for j, (itr, iva) in enumerate(in_splits):
            X_itr = X_tr_o.iloc[itr].reset_index(drop=True)
            y_itr = y_tr_o[itr]
            X_iva = X_tr_o.iloc[iva].reset_index(drop=True)
            es_tr_rel, es_va_rel = _split_es(X_itr, y_itr, val_frac=0.12, seed=42 + k * 10 + j)
            X_ifit = X_itr.iloc[es_tr_rel].reset_index(drop=True)
            y_ifit = y_itr[es_tr_rel]
            X_ies = X_itr.iloc[es_va_rel].reset_index(drop=True)
            y_ies = y_itr[es_va_rel]

            if family in DISTRIBUTIONAL_FAMILIES:
                assert yh_tr_o is not None
                yh_itr = yh_tr_o[itr]
                pairs, _, bi, dev = _fit_single_distributional(
                    family,
                    X_ifit,
                    yh_itr[es_tr_rel],
                    X_ies,
                    yh_itr[es_va_rel],
                    fold_params,
                    None,
                    early_stopping_rounds,
                    log_target,
                    42 + k * 10 + j,
                    None,
                    [X_iva],
                    max_epochs=max_epochs,
                    patience=patience,
                    batch_size=batch_size,
                )
                p_in_mid[iva] = pairs[0][0]
                p_in_emp[iva] = pairs[0][1]
                inner_iters.append(bi)
                devices_seen.append(dev)
            elif bag_k > 0:
                bags = build_disjoint_class0_bags(
                    y_ifit, k_bags=bag_k, random_state=42 + k * 10 + j
                )
                bag_preds = []
                bag_iters = []
                for bi_idx, b_rows in enumerate(bags):
                    sw_b = (
                        compute_combined_sample_weights(
                            y_ifit[b_rows],
                            g_tr_o.iloc[itr].iloc[es_tr_rel].iloc[b_rows].reset_index(drop=True),
                            FAIRNESS_PAIRS_V3,
                            alpha=0.0,
                            gamma=gamma,
                            ess_global_min=0.0,
                            ess_class_min=0.0,
                            ess_subgroup_min=0.0,
                        ).weights
                        if gamma > 0.0
                        else None
                    )
                    pr_b, iter_b, dev = _fit_single_classifier(
                        family,
                        X_ifit.iloc[b_rows],
                        y_ifit[b_rows],
                        sw_b,
                        X_ies,
                        y_ies,
                        fold_params,
                        None,
                        early_stopping_rounds,
                        42 + k * 100 + j * 10 + bi_idx,
                        None,
                        [X_iva],
                        tau=tau,
                        max_epochs=max_epochs,
                        patience=patience,
                        batch_size=batch_size,
                    )
                    bag_preds.append(pr_b[0])
                    bag_iters.append(iter_b)
                    devices_seen.append(dev)
                p_in_mid[iva] = _normalize_probs(np.mean(np.stack(bag_preds, axis=0), axis=0))
                inner_iters.append(round(float(np.median(bag_iters))))
            else:
                sw_ifit = (
                    compute_combined_sample_weights(
                        y_ifit,
                        g_tr_o.iloc[itr].iloc[es_tr_rel].reset_index(drop=True),
                        FAIRNESS_PAIRS_V3,
                        alpha=alpha,
                        gamma=gamma,
                        ess_global_min=0.0,
                        ess_class_min=0.0,
                        ess_subgroup_min=0.0,
                    ).weights
                    if (alpha > 0.0 or gamma > 0.0)
                    else None
                )
                pr_l, bi, dev = _fit_single_classifier(
                    family,
                    X_ifit,
                    y_ifit,
                    sw_ifit,
                    X_ies,
                    y_ies,
                    fold_params,
                    None,
                    early_stopping_rounds,
                    42 + k * 10 + j,
                    None,
                    [X_iva],
                    tau=tau,
                    max_epochs=max_epochs,
                    patience=patience,
                    batch_size=batch_size,
                )
                p_in_mid[iva] = pr_l[0]
                inner_iters.append(bi)
                devices_seen.append(dev)

        min_iter = 3 if family in PYTORCH_FAMILIES else min(50, max_iterations)
        t_k = max(min_iter, round(float(np.median(inner_iters))))

        # Outer refit on 100% of D_{-k} at deterministic iteration/epoch count T_k
        fold_dir = cand_art_dir / f"fold_{k}"
        if family in DISTRIBUTIONAL_FAMILIES:
            assert yh_tr_o is not None
            cut_choice = select_cutpoints_on_inner_oof(y_tr_o, p_in_mid, p_in_emp)
            sel_cuts = tuple(float(c) for c in cut_choice["selected_cutpoints"])
            chosen_cutpoints.append(cut_choice["selected_name"])
            p_in_selected = (
                p_in_mid if cut_choice["selected_name"].startswith("midpoint") else p_in_emp
            )
            inner_oof_dict[f"fold_{k}"] = p_in_selected.astype(np.float32)
            inner_oof_dict[f"idx_{k}"] = tr_idx.astype(np.int32)

            if len(seeds) == 1:
                pairs, q_list, _, dev = _fit_single_distributional(
                    family,
                    X_tr_o,
                    yh_tr_o,
                    None,
                    None,
                    fold_params,
                    t_k,
                    early_stopping_rounds,
                    log_target,
                    int(seeds[0]) + k,
                    fold_dir,
                    [X_va_o],
                    max_epochs=max_epochs,
                    patience=patience,
                    batch_size=batch_size,
                )
                _update_cutpoints_in_saved_dir(fold_dir, list(sel_cuts))
                pm_o, pe_o = pairs[0]
                outer_oof[va_idx] = (
                    pm_o if cut_choice["selected_name"].startswith("midpoint") else pe_o
                )
                devices_seen.append(dev)
                if family == "lgbm_q13" and q_list[0] is not None and y_hba1c_all is not None:
                    tail_audits.append(
                        compute_tail_calibration_audit(
                            y_hba1c_all[va_idx],
                            q_list[0],
                            outer_oof[va_idx],
                            log_target=log_target,
                        )
                    )
            else:
                seed_probs = []
                for sd in seeds:
                    sd_dir = fold_dir / "members" / f"seed_{sd}"
                    pairs, _, _, dev = _fit_single_distributional(
                        family,
                        X_tr_o,
                        yh_tr_o,
                        None,
                        None,
                        fold_params,
                        t_k,
                        early_stopping_rounds,
                        log_target,
                        int(sd) + k,
                        sd_dir,
                        [X_va_o],
                        max_epochs=max_epochs,
                        patience=patience,
                        batch_size=batch_size,
                    )
                    _update_cutpoints_in_saved_dir(sd_dir, list(sel_cuts))
                    pm_o, pe_o = pairs[0]
                    seed_probs.append(
                        pm_o if cut_choice["selected_name"].startswith("midpoint") else pe_o
                    )
                    devices_seen.append(dev)
                _save_meta(
                    fold_dir,
                    {
                        "model_type": "seed_ensemble",
                        "cutpoints": list(sel_cuts),
                        "seeds": list(seeds),
                    },
                )
                outer_oof[va_idx] = _normalize_probs(np.mean(np.stack(seed_probs, axis=0), axis=0))
        else:
            inner_oof_dict[f"fold_{k}"] = p_in_mid.astype(np.float32)
            inner_oof_dict[f"idx_{k}"] = tr_idx.astype(np.int32)
            if bag_k > 0:
                bags = build_disjoint_class0_bags(
                    y_tr_o, k_bags=bag_k, random_state=int(seeds[0]) + k
                )
                bag_preds = []
                for bi_idx, b_rows in enumerate(bags):
                    sw_b = (
                        compute_combined_sample_weights(
                            y_tr_o[b_rows],
                            g_tr_o.iloc[b_rows].reset_index(drop=True),
                            FAIRNESS_PAIRS_V3,
                            alpha=0.0,
                            gamma=gamma,
                            ess_global_min=0.0,
                            ess_class_min=0.0,
                            ess_subgroup_min=0.0,
                        ).weights
                        if gamma > 0.0
                        else None
                    )
                    b_dir = fold_dir / "members" / f"bag_{bi_idx:02d}"
                    pr_b, _, dev = _fit_single_classifier(
                        family,
                        X_tr_o.iloc[b_rows],
                        y_tr_o[b_rows],
                        sw_b,
                        None,
                        None,
                        fold_params,
                        t_k,
                        early_stopping_rounds,
                        int(seeds[0]) + k * 100 + bi_idx,
                        b_dir,
                        [X_va_o],
                        tau=tau,
                        max_epochs=max_epochs,
                        patience=patience,
                        batch_size=batch_size,
                    )
                    bag_preds.append(pr_b[0])
                    devices_seen.append(dev)
                _save_meta(fold_dir, {"model_type": "bag_ensemble", "bag_k": bag_k})
                outer_oof[va_idx] = _normalize_probs(np.mean(np.stack(bag_preds, axis=0), axis=0))
            elif len(seeds) == 1:
                pr_l, _, dev = _fit_single_classifier(
                    family,
                    X_tr_o,
                    y_tr_o,
                    sw_outer_full,
                    None,
                    None,
                    fold_params,
                    t_k,
                    early_stopping_rounds,
                    int(seeds[0]) + k,
                    fold_dir,
                    [X_va_o],
                    tau=tau,
                    max_epochs=max_epochs,
                    patience=patience,
                    batch_size=batch_size,
                )
                outer_oof[va_idx] = pr_l[0]
                devices_seen.append(dev)
            else:
                seed_preds = []
                for sd in seeds:
                    sd_dir = fold_dir / "members" / f"seed_{sd}"
                    pr_l, _, dev = _fit_single_classifier(
                        family,
                        X_tr_o,
                        y_tr_o,
                        sw_outer_full,
                        None,
                        None,
                        fold_params,
                        t_k,
                        early_stopping_rounds,
                        int(sd) + k,
                        sd_dir,
                        [X_va_o],
                        tau=tau,
                        max_epochs=max_epochs,
                        patience=patience,
                        batch_size=batch_size,
                    )
                    seed_preds.append(pr_l[0])
                    devices_seen.append(dev)
                _save_meta(fold_dir, {"model_type": "seed_ensemble", "seeds": list(seeds)})
                outer_oof[va_idx] = _normalize_probs(np.mean(np.stack(seed_preds, axis=0), axis=0))

    np.save(cand_oof_dir / "outer_oof.npy", outer_oof.astype(np.float32))
    np.save(cand_oof_dir / "outer_fold_ids.npy", fold_ids.astype(np.int32))
    np.savez_compressed(cand_oof_dir / "inner_oof_folds.npz", **inner_oof_dict)
    cand_meta = {
        "track": track,
        "candidate_id": candidate_id,
        "family": family,
        "ab_strategy": ab_label,
        "feature_cols": feat_list,
        "log_target": log_target,
        "seeds": list(seeds),
        "has_torch_artifacts": family in PYTORCH_FAMILIES,
        "chosen_cutpoints": chosen_cutpoints,
        "hpo_best_per_fold": hpo_best_per_fold,
        "tail_calibration_audits": tail_audits,
        "devices_seen": sorted(set(devices_seen)),
    }
    (cand_oof_dir / "candidate_meta.json").write_text(
        json.dumps(cand_meta, indent=2) + "\n", encoding="utf-8"
    )

    cut_summary = ",".join(sorted(set(chosen_cutpoints))) if chosen_cutpoints else ""
    actual_dev = ",".join(sorted(set(devices_seen))) if devices_seen else "CPU"
    row = compute_dev_candidate_log_row(
        track=track,
        candidate_id=candidate_id,
        family=family,
        ab_strategy=ab_label,
        alpha=alpha,
        gamma=gamma,
        tau=tau,
        bag_k=bag_k,
        log_target=log_target,
        n_features=len(feat_list),
        n_rows=len(y_all),
        n_outer_folds=n_outer,
        n_inner_folds=n_inner,
        n_seeds=len(seeds),
        status="ok",
        actual_device=actual_dev,
        y_true=y_all,
        outer_oof=outer_oof,
        fold_ids=fold_ids,
        ess_global=ess_g_val,
        ess_min_class=ess_min_c,
        ess_min_subgroup=ess_min_s,
        ess_warnings=sorted(set(ess_warns)),
        selected_cutpoints=cut_summary,
        fit_time_sec=time.perf_counter() - t0,
        source_kernel=source_kernel,
        notes=notes,
    )
    return {
        "status": "ok",
        "outer_oof": outer_oof,
        "fold_ids": fold_ids,
        "log_row": row,
        "meta": cand_meta,
    }


def pack_track_artifacts_zip(
    artifacts_dir: Path,
    out_zip: Path,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Zip native artifacts directory and record SHA-256 checksums for every packed file."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(artifacts_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(artifacts_dir).as_posix()
            zf.write(p, arcname=rel)
            file_hashes[rel] = {
                "sha256": _sha256_file(p),
                "size_bytes": p.stat().st_size,
            }
    manifest = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "zip_filename": out_zip.name,
        "zip_sha256": _sha256_file(out_zip),
        "zip_size_bytes": out_zip.stat().st_size,
        "n_files": len(file_hashes),
        "files": file_hashes,
        **(extra_meta or {}),
    }
    return manifest
