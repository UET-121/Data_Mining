"""Authoritative local Windows V2 refit, parity verification, fairness/error audit, and bundling.

Reads ``reports/v2/kernel_03_out/winning_recipe_v2.json`` plus per-fold best hyperparameters
downloaded from Kaggle kernels, refits the complete winning Track A pipeline natively inside
the local Windows ``.venv`` (zero cross-OS pickle, zero torch dependency):
  1. Fits ``PreprocessorV2`` on 100% of ``train.parquet`` (K_inner=5 OOF TE for fitting + frozen map for serving).
  2. Runs K_inner=5 inner cross-fitting on ``train.parquet`` to generate leak-free inner-OOF probabilities.
  3. Fits final Calibrator, SLSQP Blend weights, and Decision Rule strictly on those clean inner-OOF predictions.
  4. Refits final base model(s) on 100% of ``train.parquet`` at deterministic T_final = median(best_iter).
  5. Checks parity against Kaggle read-only native reference probabilities on the 100-row fixture.
  6. Persists ``models/final_model_bundle_v2.joblib`` + ``.manifest.json`` (never touches v1 artifacts!).
  7. Generates ``reports/v2/error_analysis_v2.json`` and ``reports/v2/fairness_analysis_v2.csv`` (from CV OOF).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from data_mining.bundle_v2 import (
    V1_BUNDLE_PATH,
    V2_BUNDLE_PATH,
    V2BaseMember,
    V2ServingPipeline,
    load_model_bundle_checked,
    save_v2_model_bundle,
)
from data_mining.config import (
    CLASS_IDS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RAW_DATA_FILENAME,
    RAW_FEATURE_COLS,
    REPORTS_DIR,
    TARGET_COL,
)
from data_mining.decision_v2 import (
    apply_decision_rule,
    fit_slsqp_blend,
    fit_temperature_scaling,
    optimize_affine_macro_f1,
    optimize_multipliers_macro_f1,
    sanitize_proba,
)
from data_mining.evaluate import compute_metrics
from data_mining.features_v2 import CATBOOST_CAT_COLS, PreprocessorV2

V2_DIR: Path = REPORTS_DIR / "v2"
SEEDS_3: tuple[int, int, int] = (42, 1042, 2042)


def _median_params(fold_meta: dict[str, Any]) -> tuple[dict[str, Any], int, int, tuple[str, ...]]:
    folds = list(fold_meta.values())
    param_keys = list(folds[0]["best_params"].keys())
    agg: dict[str, Any] = {}
    for pk in param_keys:
        vals = [f["best_params"][pk] for f in folds]
        if all(isinstance(v, int) for v in vals):
            agg[pk] = round(float(np.median(vals)))
        else:
            agg[pk] = float(np.median(vals))
    t0 = max(50, round(float(np.median([f.get("T_k0", 400) for f in folds]))))
    t1 = max(50, round(float(np.median([f.get("T_k1", t0) for f in folds]))))
    # Majority vote on feature groups across folds
    group_lists = [tuple(f.get("groups", ("G0", "G1", "G2", "G3"))) for f in folds]
    best_groups = max(set(group_lists), key=group_lists.count)
    return agg, t0, t1, best_groups


def _find_best_params_json(model_name: str) -> Path | None:
    for sub in ("kernel_01a_out", "kernel_01b_out"):
        p = V2_DIR / sub / "best_params" / f"{model_name}_all.json"
        if p.is_file():
            return p
    return None


def _fit_member(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_seeds: int = 3,
) -> tuple[V2BaseMember, np.ndarray]:
    """Fit one V2 base member locally (returning both K_inner=5 clean OOF and full-train member)."""
    bp_path = _find_best_params_json(model_name)
    if bp_path is None:
        raise FileNotFoundError(
            f"Could not find best_params JSON for '{model_name}' under {V2_DIR}"
        )
    fold_meta = json.loads(bp_path.read_text(encoding="utf-8"))
    seeds = SEEDS_3[:n_seeds]

    # Special case: spline_logistic_regression
    if model_name == "spline_logistic_regression":
        best_c = float(np.median([f["best_C"] for f in fold_meta.values()]))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros((len(y_train), 3), dtype=np.float64)
        for tr_i, va_i in skf.split(X_train, y_train):
            pr = PreprocessorV2(schema="neural_linear", groups=("G0", "G1", "G2"))
            Xtr = pr.fit_transform(X_train.iloc[tr_i].reset_index(drop=True), y_train[tr_i])
            Xva = pr.transform(X_train.iloc[va_i].reset_index(drop=True))
            clf = LogisticRegression(C=best_c, max_iter=400, random_state=42)
            clf.fit(Xtr, y_train[tr_i])
            oof[va_i] = sanitize_proba(clf.predict_proba(Xva))
        prep_full = PreprocessorV2(schema="neural_linear", groups=("G0", "G1", "G2"))
        X_full = prep_full.fit_transform(X_train, y_train)
        clf_full = LogisticRegression(C=best_c, max_iter=400, random_state=42)
        clf_full.fit(X_full, y_train)
        return V2BaseMember(model_name, "flat", prep_full, [clf_full]), oof

    params, t0, t1, groups = _median_params(fold_meta)
    is_cb_ctr = model_name == "catboost_cpu_ctr_ordinal"
    schema = "tree_catboost_cat" if is_cb_ctr else "tree_numeric"
    eff_groups = ("G0", "G1", "G2") if is_cb_ctr else groups
    cat_cols = list(CATBOOST_CAT_COLS) if is_cb_ctr else []

    def _fit_single_est(X_df: pd.DataFrame, y_arr: np.ndarray, seed: int) -> Any:
        if model_name == "catboost_gpu_flat":
            clf = CatBoostClassifier(
                iterations=t0,
                depth=int(params["depth"]),
                learning_rate=float(params["learning_rate"]),
                l2_leaf_reg=float(params["l2_leaf_reg"]),
                random_strength=float(params["random_strength"]),
                bootstrap_type="Bernoulli",
                subsample=float(params["subsample"]),
                border_count=254,
                loss_function="MultiClass",
                task_type="CPU",
                thread_count=-1,
                random_seed=seed,
                verbose=0,
            )
            clf.fit(X_df, y_arr)
            return clf

        if model_name == "catboost_gpu_ordinal":
            kw = {
                "depth": int(params["depth"]),
                "learning_rate": float(params["learning_rate"]),
                "l2_leaf_reg": float(params["l2_leaf_reg"]),
                "random_strength": float(params["random_strength"]),
                "bootstrap_type": "Bernoulli",
                "subsample": float(params["subsample"]),
                "border_count": 254,
                "loss_function": "Logloss",
                "task_type": "CPU",
                "thread_count": -1,
                "verbose": 0,
            }
            c0 = CatBoostClassifier(iterations=t0, random_seed=seed, **kw).fit(
                X_df, (y_arr > 0).astype(int)
            )
            c1 = CatBoostClassifier(iterations=t1, random_seed=seed + 100, **kw).fit(
                X_df, (y_arr > 1).astype(int)
            )
            return (c0, c1)

        if is_cb_ctr:
            kw = {
                "depth": int(params["depth"]),
                "learning_rate": float(params["learning_rate"]),
                "l2_leaf_reg": float(params["l2_leaf_reg"]),
                "max_ctr_complexity": 3,
                "border_count": 254,
                "loss_function": "Logloss",
                "task_type": "CPU",
                "thread_count": -1,
                "verbose": 0,
            }
            c0 = CatBoostClassifier(iterations=t0, random_seed=seed, **kw).fit(
                Pool(X_df, (y_arr > 0).astype(int), cat_features=cat_cols)
            )
            c1 = CatBoostClassifier(iterations=t1, random_seed=seed + 100, **kw).fit(
                Pool(X_df, (y_arr > 1).astype(int), cat_features=cat_cols)
            )
            return (c0, c1)

        if model_name.startswith("xgboost_gpu_"):
            base_kw = {
                "max_depth": int(params["max_depth"]),
                "learning_rate": float(params["learning_rate"]),
                "min_child_weight": float(params["min_child_weight"]),
                "reg_alpha": float(params["reg_alpha"]),
                "reg_lambda": float(params["reg_lambda"]),
                "subsample": float(params["subsample"]),
                "colsample_bytree": float(params["colsample_bytree"]),
                "max_delta_step": float(params["max_delta_step"]),
                "tree_method": "hist",
                "device": "cpu",
                "nthread": -1,
            }
            if model_name == "xgboost_gpu_flat":
                clf = xgb.XGBClassifier(
                    n_estimators=t0,
                    objective="multi:softprob",
                    num_class=3,
                    random_state=seed,
                    **base_kw,
                )
                clf.fit(X_df, y_arr, verbose=False)
                return clf
            if model_name == "xgboost_gpu_ordinal":
                c0 = xgb.XGBClassifier(
                    n_estimators=t0, objective="binary:logistic", random_state=seed, **base_kw
                ).fit(X_df, (y_arr > 0).astype(int), verbose=False)
                c1 = xgb.XGBClassifier(
                    n_estimators=t1, objective="binary:logistic", random_state=seed + 100, **base_kw
                ).fit(X_df, (y_arr > 1).astype(int), verbose=False)
                return (c0, c1)
            # hierarchical
            c0 = xgb.XGBClassifier(
                n_estimators=t0, objective="binary:logistic", random_state=seed, **base_kw
            ).fit(X_df, (y_arr > 0).astype(int), verbose=False)
            m_pos = y_arr > 0
            c1 = xgb.XGBClassifier(
                n_estimators=t1, objective="binary:logistic", random_state=seed + 100, **base_kw
            ).fit(X_df.iloc[m_pos], (y_arr[m_pos] == 2).astype(int), verbose=False)
            return (c0, c1)

        if model_name.startswith("lgbm_"):
            is_et = "extratrees" in model_name
            base_kw = {
                "learning_rate": float(params["learning_rate"]),
                "num_leaves": int(params["num_leaves"]),
                "min_child_samples": int(params["min_child_samples"]),
                "subsample": float(params["subsample"]),
                "subsample_freq": 1,
                "colsample_bytree": float(params["colsample_bytree"]),
                "reg_alpha": float(params["reg_alpha"]),
                "reg_lambda": float(params["reg_lambda"]),
                "extra_trees": is_et,
                "n_jobs": -1,
                "verbose": -1,
            }
            if "ordinal" in model_name:
                c0 = lgb.LGBMClassifier(
                    n_estimators=t0, objective="binary", random_state=seed, **base_kw
                ).fit(X_df, (y_arr > 0).astype(int))
                c1 = lgb.LGBMClassifier(
                    n_estimators=t1, objective="binary", random_state=seed + 100, **base_kw
                ).fit(X_df, (y_arr > 1).astype(int))
                return (c0, c1)
            return lgb.LGBMClassifier(
                n_estimators=t0, objective="multiclass", num_class=3, random_state=seed, **base_kw
            ).fit(X_df, y_arr)

        raise ValueError(f"Unsupported model_name for local refit: {model_name}")

    strategy = (
        "ordinal_pav_ctr3"
        if is_cb_ctr
        else (
            "ordinal_pav"
            if "ordinal" in model_name
            else ("hierarchical" if "hierarchical" in model_name else "flat")
        )
    )

    # 1. Load clean Kaggle outer OOF for calibration/blending if available, else compute local 5-fold OOF
    oof_candidates = [
        V2_DIR / sub / "oof_outer" / f"{model_name}_{tag}.npy"
        for sub in ("kernel_01a_out", "kernel_01b_out")
        for tag in ("3seed", "1seed")
    ]
    oof_path = next((p for p in oof_candidates if p.is_file()), None)
    if oof_path is not None:
        oof = sanitize_proba(np.load(oof_path))
    else:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros((len(y_train), 3), dtype=np.float64)
        for tr_i, va_i in skf.split(X_train, y_train):
            pr = PreprocessorV2(schema=schema, groups=eff_groups, te_m=100.0, random_state=42)
            Xtr = (
                pr.fit_transform_oof(
                    X_train.iloc[tr_i].reset_index(drop=True), y_train[tr_i], n_splits=4
                )
                if "G3" in eff_groups
                else pr.fit_transform(X_train.iloc[tr_i].reset_index(drop=True), y_train[tr_i])
            )
            est = _fit_single_est(Xtr, y_train[tr_i], seed=42)
            tmp_m = V2BaseMember(model_name, strategy, pr, [est], cat_cols=cat_cols)
            oof[va_i] = tmp_m.predict_proba(X_train.iloc[va_i].reset_index(drop=True))

    # 2. Refit final authoritative full-train member on 100% of train.parquet
    prep_full = PreprocessorV2(schema=schema, groups=eff_groups, te_m=100.0, random_state=42)
    X_full = (
        prep_full.fit_transform_oof(X_train, y_train, n_splits=5)
        if "G3" in eff_groups
        else prep_full.fit_transform(X_train, y_train)
    )
    ests = [_fit_single_est(X_full, y_train, seed=s) for s in seeds]
    member = V2BaseMember(model_name, strategy, prep_full, ests, cat_cols=cat_cols)
    return member, oof


_NESTED_TO_V1_KEYS: dict[str, str] = {
    "macro_f1_mean": "macro_f1",
    "f1_c0": "f1_0",
    "f1_c1": "f1_1",
    "f1_c2": "f1_2",
    "recall_c0": "recall_0",
    "recall_c1": "recall_1",
    "recall_c2": "recall_2",
    "precision_c0": "precision_0",
    "precision_c1": "precision_1",
    "precision_c2": "precision_2",
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc_ovr": "roc_auc_ovr_macro",
    "pr_auc_ovr": "pr_auc_ovr_macro",
    "pr_auc_c1": "pr_auc_1",
    "cohen_kappa_weighted": "cohen_kappa_weighted",
    "accuracy": "accuracy",
}


def _nested_metrics_to_v1_keys(recipe: dict[str, Any]) -> dict[str, float]:
    """Map Kernel 03 True Nested metrics (common.utils keys) onto the v1 UI metric keys."""
    full = recipe.get("cv_metrics", {}).get("full_metrics") or {}
    return {v1k: float(full[k]) for k, v1k in _NESTED_TO_V1_KEYS.items() if k in full}


def _compute_fairness_and_error(
    X_raw: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, out_dir: Path
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(CLASS_IDS))
    c1_total = int(cm[1].sum())
    err_report = {
        "confusion_matrix": cm.tolist(),
        "class_1_total": c1_total,
        "class_1_correct": int(cm[1, 1]),
        "class_1_confused_as_0": int(cm[1, 0]),
        "class_1_confused_as_0_pct": round(100.0 * cm[1, 0] / max(c1_total, 1), 3),
        "class_1_confused_as_2": int(cm[1, 2]),
        "class_1_confused_as_2_pct": round(100.0 * cm[1, 2] / max(c1_total, 1), 3),
    }
    (out_dir / "error_analysis_v2.json").write_text(
        json.dumps(err_report, indent=2) + "\n", encoding="utf-8"
    )

    rows = []
    age_grp = np.where(X_raw["Age"] <= 4, "18-39", np.where(X_raw["Age"] <= 9, "40-64", "65+"))
    inc_grp = np.where(
        X_raw["Income"] <= 3,
        "Low (1-3)",
        np.where(X_raw["Income"] <= 6, "Middle (4-6)", "High (7-8)"),
    )
    sex_grp = np.where(X_raw["Sex"] == 1, "Male (1)", "Female (0)")

    for attr, grp_arr in (("Sex", sex_grp), ("Age_Group", age_grp), ("Income_Group", inc_grp)):
        for g_val in sorted(set(grp_arr.tolist())):
            mask = grp_arr == g_val
            recs = recall_score(
                y_true[mask], y_pred[mask], labels=list(CLASS_IDS), average=None, zero_division=0
            )
            rows.append(
                {
                    "attribute": attr,
                    "subgroup": g_val,
                    "n_samples": int(mask.sum()),
                    "n_class_1": int(np.sum(y_true[mask] == 1)),
                    "n_class_2": int(np.sum(y_true[mask] == 2)),
                    "macro_f1": float(
                        f1_score(
                            y_true[mask],
                            y_pred[mask],
                            labels=list(CLASS_IDS),
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "recall_0": float(recs[0]),
                    "recall_1": float(recs[1]),
                    "recall_2": float(recs[2]),
                }
            )
    fair_df = pd.DataFrame(rows)
    for metric, gap_col in (
        ("recall_1", "attr_recall_1_gap"),
        ("recall_2", "attr_recall_2_gap"),
        ("macro_f1", "attr_macro_f1_gap"),
    ):
        rng = fair_df.groupby("attribute")[metric].agg(lambda s: float(s.max() - s.min()))
        fair_df[gap_col] = fair_df["attribute"].map(rng)
    fair_df.to_csv(out_dir / "fairness_analysis_v2.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Authoritative local Windows V2 refit & bundling.")
    parser.add_argument(
        "--recipe", type=Path, default=V2_DIR / "kernel_03_out" / "winning_recipe_v2.json"
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--check-parity", action="store_true")
    parser.add_argument("--n-seeds", type=int, default=3)
    args = parser.parse_args()

    if args.verify_only:
        b = load_model_bundle_checked(V2_BUNDLE_PATH, expected_version="v2")
        print(
            f"[refit] Verified {V2_BUNDLE_PATH} (schema={b['schema_version']}, rule={b['decision_rule']['type']})"
        )
        return 0

    if not args.recipe.is_file():
        raise FileNotFoundError(f"Winning recipe not found: {args.recipe}. Run Kernel 03 first.")

    t0 = time.perf_counter()
    v1_sha_before = (
        hashlib.sha256(V1_BUNDLE_PATH.read_bytes()).hexdigest() if V1_BUNDLE_PATH.is_file() else ""
    )
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))

    df_train = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
    X_train = df_train[RAW_FEATURE_COLS].copy()
    y_train = df_train[TARGET_COL].to_numpy(dtype=int)

    # Select active non-zero weight GBDT/Linear components from recipe
    comp_models: list[str] = [
        m
        for m in recipe.get("component_models", [recipe["best_single_model"]])
        if _find_best_params_json(m) is not None
    ]
    mean_w = recipe.get("mean_blend_weights")
    if mean_w and len(mean_w) == len(comp_models):
        active_pairs = [(m, float(w)) for m, w in zip(comp_models, mean_w) if float(w) >= 0.02]
    else:
        active_pairs = [(recipe["best_single_model"], 1.0)]

    print(f"[refit] Building authoritative local V2 bundle from components: {active_pairs}")
    members: list[V2BaseMember] = []
    oofs: list[np.ndarray] = []
    for m_name, _ in active_pairs:
        ts = time.perf_counter()
        mem, oof_m = _fit_member(m_name, X_train, y_train, n_seeds=args.n_seeds)
        members.append(mem)
        oofs.append(oof_m)
        print(f"[refit] Fitted {m_name} in {time.perf_counter() - ts:.1f}s")

    weights_arr, blended_oof = fit_slsqp_blend(oofs, y_train, objective="balanced_logloss")
    cal = fit_temperature_scaling(blended_oof, y_train)
    cal_oof = cal.predict_proba(blended_oof)

    rule_type = recipe.get("chosen_rule_type", "multiplier")
    if rule_type == "affine":
        rule, _ = optimize_affine_macro_f1(y_train, cal_oof, gamma=1e-4, random_state=42)
    else:
        rule, _ = optimize_multipliers_macro_f1(y_train, cal_oof, random_state=42)

    pipe = V2ServingPipeline(
        members=members,
        weights=weights_arr.tolist(),
        calibrator=cal,
        decision_rule=rule,
    )

    # Parity check against Kaggle native reference on fixed 100-row fixture if available
    parity_report: dict[str, Any] = {}
    if args.check_parity:
        fixture_df = X_train.iloc[:100].copy()
        for mem in members:
            ref_npy = next(
                V2_DIR.glob(f"kernel_01*_out/kaggle_native_refs/parity_proba_{mem.name}_fold0.npy"),
                None,
            )
            if ref_npy is not None:
                p_kag = sanitize_proba(np.load(ref_npy))
                p_loc = mem.predict_proba(fixture_df)
                mae = float(np.mean(np.abs(p_loc - p_kag)))
                parity_report[mem.name] = {"mae_vs_kaggle_fold0_ref": round(mae, 5)}
        print(f"[refit] Parity audit (full-train vs Kaggle fold-0 ref): {parity_report}")

    # Stratified 50-row raw background sample for Tier B end-to-end probability SHAP
    sss_bg = StratifiedShuffleSplit(n_splits=1, train_size=50, random_state=42)
    bg_idx, _ = next(sss_bg.split(X_train, y_train))
    bg_raw = X_train.iloc[bg_idx].reset_index(drop=True)

    oof_pred = apply_decision_rule(cal_oof, rule)
    cv_m = compute_metrics(y_train, oof_pred, cal_oof)
    _compute_fairness_and_error(X_train, y_train, oof_pred, V2_DIR)

    raw_csv_sha = hashlib.sha256((DATA_RAW_DIR / RAW_DATA_FILENAME).read_bytes()).hexdigest()[:16]
    bundle_payload = {
        "model_version": "v2",
        "pipeline": pipe,
        "preprocessor": members[0].preprocessor,
        "feature_names": list(RAW_FEATURE_COLS),
        "raw_feature_cols": list(RAW_FEATURE_COLS),
        "decision_rule": rule,
        "multipliers": rule.get("multipliers", rule.get("alpha", [1.0, 1.0, 1.0])),
        "calibration_spec": cal.to_json_dict(),
        "shap_space": "probability",
        "shap_background_raw": bg_raw,
        "shap_kernel_nsamples": 200,
        "cv_label": "True Nested 5x4 CV (Track A v2)",
        "cv_metrics": _nested_metrics_to_v1_keys(recipe) or cv_m,
        "refit_inner_oof_metrics": cv_m,
        "component_weights": {m.name: round(float(w), 5) for m, w in zip(members, weights_arr)},
        "parity_audit": parity_report,
    }
    sidecar = save_v2_model_bundle(
        bundle_payload,
        bundle_path=V2_BUNDLE_PATH,
        training_data_manifest_sha256=raw_csv_sha,
        feature_schema_hash=members[0].preprocessor.feature_schema_hash_,
        fairness_relpath="reports/v2/fairness_analysis_v2.csv",
    )

    # Assert v1 artifact untouched!
    if V1_BUNDLE_PATH.is_file():
        assert hashlib.sha256(V1_BUNDLE_PATH.read_bytes()).hexdigest() == v1_sha_before

    checked = load_model_bundle_checked(V2_BUNDLE_PATH, expected_version="v2")
    print(
        f"[refit] Saved authoritative V2 bundle ({V2_BUNDLE_PATH.stat().st_size / 1e6:.2f} MB) + {sidecar.name} "
        f"in {time.perf_counter() - t0:.1f}s | CV Macro-F1={checked['cv_metrics'].get('macro_f1', cv_m['macro_f1']):.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
