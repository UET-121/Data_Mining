"""Distributional HbA1c regression, 13-quantile CDF, PAV calibration & S2 triage (pure CPU).

Implements PLAN_v3 (Rev 4) §5.1–§5.3 with ZERO torch/onnxruntime/cleanlab dependencies:
- ``CatBoostDistributionalHbA1c``: ``RMSEWithUncertainty`` with ``posterior_sampling=False``,
  exact ``RawFormulaVal`` (``log sigma``) / default (``sigma^2``) extraction, LogNormal CDF,
  unweighted AB-0 guard, and native ``.cbm`` + JSON serialization.
- ``LGBMQuantile13HbA1c``: unified 13-quantile grid, tie-safe right-continuous piecewise-linear
  CDF inversion, shifted-Gaussian tails (``eps=0.05`` linear / ``eps_log=0.008`` log),
  unweighted AB-0 guard, and native 13 ``.txt`` + JSON serialization.
- ``CumulativeLogisticPAVCalibrator``: monotone cumulative logistic calibration + 2-point PAV.
- ``SimplexNormalizedMarginTriage``: S2 selective referral enforcing ``min_coverage >= 0.75``.
- 5-Fold Calibrated Committee + geometric-mean 2-DOF multiplier aggregation.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import Booster, LGBMRegressor, early_stopping
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss

QUANTILE_GRID_13: tuple[float, ...] = (
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
    0.97,
    0.98,
)
DEFAULT_CUTPOINTS_MIDPOINT: tuple[float, float] = (5.65, 6.45)
DEFAULT_CUTPOINTS_EMPIRICAL: tuple[float, float] = (5.70, 6.50)
TAIL_EPS_LINEAR: float = 0.05
TAIL_EPS_LOG: float = 0.008
_Z_05: float = float(norm.ppf(0.05))
_Z_10: float = float(norm.ppf(0.10))
_Z_95: float = float(norm.ppf(0.95))
_Z_98: float = float(norm.ppf(0.98))


def _assert_unweighted_ab0(sample_weight: np.ndarray | None, model_name: str) -> None:
    if sample_weight is None:
        return
    sw = np.asarray(sample_weight, dtype=np.float64)
    if not np.allclose(sw, 1.0, atol=1e-6):
        raise ValueError(
            f"{model_name} is a continuous distributional regressor and forbids label-dependent "
            "sample weights (AB-1a/1b/2). Pass unweighted AB-0 (sample_weight=None)."
        )


def _normalize_simplex(probs: np.ndarray, floor: float = 0.0) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    if floor > 0.0:
        p = np.clip(p, floor, 1.0)
    else:
        p = np.maximum(p, 0.0)
    row_sum = p.sum(axis=1, keepdims=True)
    bad = row_sum[:, 0] <= 0.0
    if bad.any():
        p[bad] = 1.0 / p.shape[1]
        row_sum = p.sum(axis=1, keepdims=True)
    return p / row_sum


def extract_catboost_uncertainty_params(
    model: CatBoostRegressor,
    X: pd.DataFrame | np.ndarray,
    use_raw_formula: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (mu, sigma) from CatBoost RMSEWithUncertainty (verified on catboost 1.2.10)."""
    if use_raw_formula:
        raw = np.asarray(model.predict(X, prediction_type="RawFormulaVal"), dtype=np.float64)
        mu = raw[:, 0]
        sigma = np.exp(np.clip(raw[:, 1], -20.0, 20.0))
    else:
        pred = np.asarray(model.predict(X), dtype=np.float64)
        mu = pred[:, 0]
        sigma = np.sqrt(np.maximum(pred[:, 1], 1e-12))
    return mu, np.maximum(sigma, 1e-6)


def gaussian_or_lognormal_class_probs(
    mu: np.ndarray,
    sigma: np.ndarray,
    cutpoints: tuple[float, float] = DEFAULT_CUTPOINTS_MIDPOINT,
    log_target: bool = False,
) -> np.ndarray:
    """Convert location-scale (mu, sigma) into exact 3-class probabilities via Normal/LogNormal CDF."""
    mu_a = np.asarray(mu, dtype=np.float64)
    sd_a = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-6)
    c1, c2 = (np.log(cutpoints[0]), np.log(cutpoints[1])) if log_target else cutpoints
    f1 = norm.cdf((c1 - mu_a) / sd_a)
    f2 = norm.cdf((c2 - mu_a) / sd_a)
    f2 = np.maximum(f2, f1)
    p = np.column_stack([f1, f2 - f1, 1.0 - f2])
    return _normalize_simplex(p)


def student_t_class_probs(
    loc: np.ndarray,
    scale: np.ndarray,
    df: np.ndarray,
    cutpoints: tuple[float, float] = DEFAULT_CUTPOINTS_MIDPOINT,
    log_target: bool = False,
) -> np.ndarray:
    """Convert Student-t (loc, scale, df) parameters into exact 3-class probabilities."""
    loc_a = np.asarray(loc, dtype=np.float64)
    sc_a = np.maximum(np.asarray(scale, dtype=np.float64), 1e-6)
    df_a = np.maximum(np.asarray(df, dtype=np.float64), 2.01)
    c1, c2 = (np.log(cutpoints[0]), np.log(cutpoints[1])) if log_target else cutpoints
    f1 = student_t.cdf((c1 - loc_a) / sc_a, df=df_a)
    f2 = student_t.cdf((c2 - loc_a) / sc_a, df=df_a)
    f2 = np.maximum(f2, f1)
    p = np.column_stack([f1, f2 - f1, 1.0 - f2])
    return _normalize_simplex(p)


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute LogLoss, Multiclass Brier, Adaptive Equal-Mass ECE (10 bins), and slope/intercept."""
    y = np.asarray(y_true, dtype=int)
    p = _normalize_simplex(probs, floor=1e-6)
    y_oh = np.eye(3, dtype=np.float64)[y]
    ll = float(log_loss(y, p, labels=[0, 1, 2]))
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))

    # Adaptive equal-mass ECE averaged across classes
    class_eces: list[float] = []
    slopes: dict[str, float | None] = {}
    intercepts: dict[str, float | None] = {}
    n = len(y)
    for c in range(3):
        pc = p[:, c]
        yc = (y == c).astype(np.float64)
        order = np.argsort(pc)
        bins = np.array_split(order, min(n_bins, max(n, 1)))
        ece_c = 0.0
        for idx in bins:
            if len(idx) == 0:
                continue
            ece_c += (len(idx) / max(n, 1)) * abs(float(np.mean(yc[idx])) - float(np.mean(pc[idx])))
        class_eces.append(ece_c)
        if yc.min() == yc.max() or n < 20:
            slopes[f"slope_c{c}"] = None
            intercepts[f"intercept_c{c}"] = None
        else:
            zc = _logit(pc).reshape(-1, 1)
            lr = LogisticRegression(C=100.0).fit(zc, yc.astype(int))
            slopes[f"slope_c{c}"] = round(float(lr.coef_[0, 0]), 5)
            intercepts[f"intercept_c{c}"] = round(float(lr.intercept_[0]), 5)

    return {
        "n_rows": n,
        "logloss": round(ll, 6),
        "multiclass_brier": round(brier, 6),
        "adaptive_ece_10": round(float(np.mean(class_eces)), 6),
        **slopes,
        **intercepts,
    }


class CatBoostDistributionalHbA1c:
    """CatBoost RMSEWithUncertainty regressor (AB-0 only) with native .cbm + JSON persistence."""

    def __init__(
        self,
        iterations: int = 1500,
        depth: int = 6,
        learning_rate: float = 0.03,
        random_state: int = 42,
        log_target: bool = False,
        cutpoints: tuple[float, float] = DEFAULT_CUTPOINTS_MIDPOINT,
        task_type: str = "CPU",
        l2_leaf_reg: float = 3.0,
        rsm: float = 1.0,
        thread_count: int = 4,
    ) -> None:
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.log_target = log_target
        self.cutpoints = (float(cutpoints[0]), float(cutpoints[1]))
        self.task_type = task_type
        self.l2_leaf_reg = float(l2_leaf_reg)
        self.rsm = float(rsm)
        self.thread_count = int(thread_count)
        self.model_: CatBoostRegressor | None = None
        self.feature_cols_: list[str] = []
        self.best_iteration_: int = iterations

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y_hba1c: np.ndarray,
        sample_weight: np.ndarray | None = None,
        eval_set: tuple[pd.DataFrame | np.ndarray, np.ndarray] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> CatBoostDistributionalHbA1c:
        _assert_unweighted_ab0(sample_weight, "CatBoostDistributionalHbA1c")
        y_raw = np.asarray(y_hba1c, dtype=np.float64)
        y_fit = np.log(np.maximum(y_raw, 1e-3)) if self.log_target else y_raw
        self.feature_cols_ = list(X.columns) if isinstance(X, pd.DataFrame) else []
        cb_kwargs: dict[str, Any] = {
            "loss_function": "RMSEWithUncertainty",
            "posterior_sampling": False,
            "iterations": self.iterations,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
            "l2_leaf_reg": self.l2_leaf_reg,
            "random_seed": self.random_state,
            "task_type": self.task_type,
            "thread_count": self.thread_count,
            "verbose": 0,
        }
        if self.task_type.upper() == "CPU":
            cb_kwargs["rsm"] = self.rsm
        self.model_ = CatBoostRegressor(**cb_kwargs)
        fit_kwargs: dict[str, Any] = {}
        if eval_set is not None:
            xe, ye_raw = eval_set
            ye = (
                np.log(np.maximum(np.asarray(ye_raw, dtype=np.float64), 1e-3))
                if self.log_target
                else ye_raw
            )
            fit_kwargs["eval_set"] = (xe, ye)
            if early_stopping_rounds is not None:
                fit_kwargs["early_stopping_rounds"] = early_stopping_rounds
        self.model_.fit(X, y_fit, **fit_kwargs)
        bi = self.model_.get_best_iteration()
        self.best_iteration_ = int(bi) + 1 if bi is not None and bi >= 0 else self.iterations
        return self

    def predict_params(self, X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model_ is None:
            raise RuntimeError("CatBoostDistributionalHbA1c must be fitted before prediction.")
        return extract_catboost_uncertainty_params(self.model_, X, use_raw_formula=True)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        mu, sigma = self.predict_params(X)
        return gaussian_or_lognormal_class_probs(
            mu, sigma, cutpoints=self.cutpoints, log_target=self.log_target
        )

    def save_native(self, out_dir: Path) -> None:
        if self.model_ is None:
            raise RuntimeError("Cannot save unfitted CatBoostDistributionalHbA1c.")
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model_.save_model(str(out_dir / "model.cbm"))
        meta = {
            "model_type": "cb_dist",
            "iterations": self.iterations,
            "best_iteration": self.best_iteration_,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
            "l2_leaf_reg": self.l2_leaf_reg,
            "rsm": self.rsm,
            "thread_count": self.thread_count,
            "random_state": self.random_state,
            "log_target": self.log_target,
            "cutpoints": list(self.cutpoints),
            "feature_cols": self.feature_cols_,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_native(cls, model_dir: Path) -> CatBoostDistributionalHbA1c:
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        inst = cls(
            iterations=meta["iterations"],
            depth=meta["depth"],
            learning_rate=meta["learning_rate"],
            random_state=meta["random_state"],
            log_target=bool(meta["log_target"]),
            cutpoints=(float(meta["cutpoints"][0]), float(meta["cutpoints"][1])),
            l2_leaf_reg=float(meta.get("l2_leaf_reg", 3.0)),
            rsm=float(meta.get("rsm", 1.0)),
            thread_count=int(meta.get("thread_count", 4)),
        )
        inst.best_iteration_ = int(meta.get("best_iteration", meta["iterations"]))
        inst.feature_cols_ = list(meta.get("feature_cols", []))
        reg = CatBoostRegressor()
        reg.load_model(str(model_dir / "model.cbm"))
        inst.model_ = reg
        return inst


def _eval_row_cdf_tie_safe(
    q_row: np.ndarray,
    t: float,
    quantiles: np.ndarray,
    eps: float,
) -> float:
    """Right-continuous piecewise-linear CDF inversion with shifted-Gaussian tail extrapolation."""
    q0, q1, q_prev_hi, q_hi = float(q_row[0]), float(q_row[1]), float(q_row[-3]), float(q_row[-1])
    if t < q0:
        sigma_lo = max((q1 - q0) / (_Z_10 - _Z_05), eps)
        return float(norm.cdf(_Z_05 + (t - q0) / sigma_lo))
    if t > q_hi:
        # Upper tail uses q_0.98 and q_0.95 (indices -1 and -3 in the 13-knot grid).
        sigma_hi = max((q_hi - q_prev_hi) / (_Z_98 - _Z_95), eps)
        return float(norm.cdf(_Z_98 + (t - q_hi) / sigma_hi))

    # Interior: right-continuous step at ties so P(Y <= t) never crashes on duplicate knots.
    idx = int(np.searchsorted(q_row, t, side="right")) - 1
    idx = max(0, min(idx, len(q_row) - 1))
    if idx == len(q_row) - 1 or q_row[idx] == t:
        return float(quantiles[idx])
    q_lo = float(q_row[idx])
    q_up = float(q_row[idx + 1])
    span = q_up - q_lo
    if span <= 1e-12:
        return float(quantiles[idx + 1])
    frac = (t - q_lo) / span
    return float(quantiles[idx] + frac * (quantiles[idx + 1] - quantiles[idx]))


def invert_13_quantiles_to_cdf(
    q_preds: np.ndarray,
    cutpoints: tuple[float, float] = DEFAULT_CUTPOINTS_MIDPOINT,
    quantiles: Sequence[float] = QUANTILE_GRID_13,
    log_target: bool = False,
    eps: float | None = None,
) -> np.ndarray:
    """Enforce monotonicity across 13 quantile knots and invert cleanly to 3-class probabilities."""
    q_arr = np.asarray(q_preds, dtype=np.float64)
    qs = np.asarray(quantiles, dtype=np.float64)
    if q_arr.ndim != 2 or q_arr.shape[1] != 13 or len(qs) != 13:
        raise ValueError(f"Expected 13-quantile matrix (N, 13), got {q_arr.shape}")

    q_mono = np.maximum.accumulate(q_arr, axis=1)
    eff_eps = (TAIL_EPS_LOG if log_target else TAIL_EPS_LINEAR) if eps is None else float(eps)
    t1, t2 = (np.log(cutpoints[0]), np.log(cutpoints[1])) if log_target else cutpoints

    n = q_mono.shape[0]
    p = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        f1 = _eval_row_cdf_tie_safe(q_mono[i], float(t1), qs, eff_eps)
        f2 = max(_eval_row_cdf_tie_safe(q_mono[i], float(t2), qs, eff_eps), f1)
        p[i, 0] = f1
        p[i, 1] = f2 - f1
        p[i, 2] = 1.0 - f2
    return _normalize_simplex(p)


class LGBMQuantile13HbA1c:
    """13-knot unweighted LightGBM quantile regressor (AB-0 only) with native .txt persistence."""

    def __init__(
        self,
        n_estimators: int = 1500,
        num_leaves: int = 31,
        learning_rate: float = 0.03,
        min_child_samples: int = 30,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        n_jobs: int = 4,
        random_state: int = 42,
        log_target: bool = False,
        cutpoints: tuple[float, float] = DEFAULT_CUTPOINTS_MIDPOINT,
        quantiles: tuple[float, ...] = QUANTILE_GRID_13,
    ) -> None:
        if len(quantiles) != 13:
            raise ValueError(
                f"LGBMQuantile13HbA1c requires exactly 13 quantiles, got {len(quantiles)}"
            )
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.min_child_samples = min_child_samples
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_lambda = float(reg_lambda)
        self.n_jobs = int(n_jobs)
        self.random_state = random_state
        self.log_target = log_target
        self.cutpoints = (float(cutpoints[0]), float(cutpoints[1]))
        self.quantiles = quantiles
        self.boosters_: list[Booster] = []
        self.best_iterations_: list[int] = []
        self.feature_cols_: list[str] = []

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y_hba1c: np.ndarray,
        sample_weight: np.ndarray | None = None,
        eval_set: tuple[pd.DataFrame | np.ndarray, np.ndarray] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> LGBMQuantile13HbA1c:
        _assert_unweighted_ab0(sample_weight, "LGBMQuantile13HbA1c")
        y_raw = np.asarray(y_hba1c, dtype=np.float64)
        y_fit = np.log(np.maximum(y_raw, 1e-3)) if self.log_target else y_raw
        self.feature_cols_ = list(X.columns) if isinstance(X, pd.DataFrame) else []
        self.boosters_ = []
        self.best_iterations_ = []
        fit_kwargs: dict[str, Any] = {}
        if eval_set is not None:
            xe, ye_raw = eval_set
            ye = (
                np.log(np.maximum(np.asarray(ye_raw, dtype=np.float64), 1e-3))
                if self.log_target
                else np.asarray(ye_raw, dtype=np.float64)
            )
            fit_kwargs["eval_set"] = [(xe, ye)]
            if early_stopping_rounds is not None:
                fit_kwargs["callbacks"] = [early_stopping(early_stopping_rounds, verbose=False)]
        for idx, alpha in enumerate(self.quantiles):
            reg = LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=self.n_estimators,
                num_leaves=self.num_leaves,
                learning_rate=self.learning_rate,
                min_child_samples=self.min_child_samples,
                subsample=self.subsample,
                subsample_freq=1 if self.subsample < 1.0 else 0,
                colsample_bytree=self.colsample_bytree,
                reg_lambda=self.reg_lambda,
                random_state=self.random_state + idx,
                n_jobs=self.n_jobs,
                verbose=-1,
            )
            reg.fit(X, y_fit, **fit_kwargs)
            self.boosters_.append(reg.booster_)
            bi = reg.best_iteration_
            self.best_iterations_.append(
                int(bi) if bi is not None and bi > 0 else self.n_estimators
            )
        return self

    def predict_quantiles(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if len(self.boosters_) != 13:
            raise RuntimeError("LGBMQuantile13HbA1c must be fitted before prediction.")
        cols = [np.asarray(b.predict(X), dtype=np.float64) for b in self.boosters_]
        return np.maximum.accumulate(np.column_stack(cols), axis=1)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        q_preds = self.predict_quantiles(X)
        return invert_13_quantiles_to_cdf(
            q_preds,
            cutpoints=self.cutpoints,
            quantiles=self.quantiles,
            log_target=self.log_target,
        )

    def save_native(self, out_dir: Path) -> None:
        if len(self.boosters_) != 13:
            raise RuntimeError("Cannot save unfitted LGBMQuantile13HbA1c.")
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, b in enumerate(self.boosters_):
            b.save_model(str(out_dir / f"q_{idx:02d}.txt"))
        meta = {
            "model_type": "lgbm_q13",
            "n_estimators": self.n_estimators,
            "best_iterations": self.best_iterations_,
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_lambda": self.reg_lambda,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
            "log_target": self.log_target,
            "cutpoints": list(self.cutpoints),
            "quantiles": list(self.quantiles),
            "feature_cols": self.feature_cols_,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_native(cls, model_dir: Path) -> LGBMQuantile13HbA1c:
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        inst = cls(
            n_estimators=meta["n_estimators"],
            num_leaves=meta["num_leaves"],
            learning_rate=meta["learning_rate"],
            min_child_samples=meta["min_child_samples"],
            subsample=float(meta.get("subsample", 0.8)),
            colsample_bytree=float(meta.get("colsample_bytree", 0.8)),
            reg_lambda=float(meta.get("reg_lambda", 1.0)),
            n_jobs=int(meta.get("n_jobs", 4)),
            random_state=meta["random_state"],
            log_target=bool(meta["log_target"]),
            cutpoints=(float(meta["cutpoints"][0]), float(meta["cutpoints"][1])),
            quantiles=tuple(float(q) for q in meta["quantiles"]),
        )
        inst.best_iterations_ = list(meta.get("best_iterations", [meta["n_estimators"]] * 13))
        inst.feature_cols_ = list(meta.get("feature_cols", []))
        inst.boosters_ = [Booster(model_file=str(model_dir / f"q_{i:02d}.txt")) for i in range(13)]
        return inst


def compute_tail_calibration_audit(
    y_hba1c: np.ndarray,
    q_preds: np.ndarray,
    probs: np.ndarray,
    quantiles: Sequence[float] = QUANTILE_GRID_13,
    log_target: bool = False,
) -> dict[str, Any]:
    """Audit upper-tail calibration (>=6.5%, >=7.0%, Class-2 Brier, upper-knot pinball & coverage)."""
    y_raw = np.asarray(y_hba1c, dtype=np.float64)
    y_eval = np.log(np.maximum(y_raw, 1e-3)) if log_target else y_raw
    p_ge_65 = probs[:, 2]
    t_70 = np.log(7.0) if log_target else 7.0
    p_ge_70_arr = 1.0 - invert_13_quantiles_to_cdf(
        q_preds,
        cutpoints=(6.45, 7.0),
        quantiles=quantiles,
        log_target=log_target,
    )[:, :2].sum(axis=1)

    y_ge_65 = (y_raw >= 6.5).astype(np.float64)
    y_ge_70 = (y_raw >= 7.0).astype(np.float64)
    _ = t_70
    q_mono = np.maximum.accumulate(np.asarray(q_preds, dtype=np.float64), axis=1)

    pinball: dict[str, float] = {}
    coverage: dict[str, float] = {}
    for q_target in (0.95, 0.97, 0.98):
        idx = list(quantiles).index(q_target)
        err = y_eval - q_mono[:, idx]
        loss = np.maximum(q_target * err, (q_target - 1.0) * err)
        pinball[str(q_target)] = round(float(np.mean(loss)), 6)
        coverage[str(q_target)] = round(float(np.mean(y_eval <= q_mono[:, idx])), 5)

    return {
        "n_rows": len(y_raw),
        "obs_ge_6_5": round(float(np.mean(y_ge_65)), 5),
        "pred_ge_6_5": round(float(np.mean(p_ge_65)), 5),
        "obs_ge_7_0": round(float(np.mean(y_ge_70)), 5),
        "pred_ge_7_0": round(float(np.mean(p_ge_70_arr)), 5),
        "tail_brier_c2": round(float(np.mean((p_ge_65 - y_ge_65) ** 2)), 6),
        "upper_knot_pinball": pinball,
        "upper_knot_coverage": coverage,
    }


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


class CumulativeLogisticPAVCalibrator:
    """Two monotone cumulative logistic calibrators P(Y<=0), P(Y<=1) + 2-point PAV projection."""

    def __init__(self) -> None:
        self.coef_0_: float = 1.0
        self.intercept_0_: float = 0.0
        self.coef_1_: float = 1.0
        self.intercept_1_: float = 0.0

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> CumulativeLogisticPAVCalibrator:
        p = _normalize_simplex(probs, floor=1e-6)
        y = np.asarray(y_true, dtype=int)
        z0 = _logit(p[:, 0]).reshape(-1, 1)
        z1 = _logit(p[:, 0] + p[:, 1]).reshape(-1, 1)

        lr0 = LogisticRegression(C=10.0).fit(z0, (y <= 0).astype(int))
        lr1 = LogisticRegression(C=10.0).fit(z1, (y <= 1).astype(int))
        self.coef_0_ = max(float(lr0.coef_[0, 0]), 1e-4)
        self.intercept_0_ = float(lr0.intercept_[0])
        self.coef_1_ = max(float(lr1.coef_[0, 0]), 1e-4)
        self.intercept_1_ = float(lr1.intercept_[0])
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p = _normalize_simplex(probs, floor=1e-6)
        f0 = expit(self.coef_0_ * _logit(p[:, 0]) + self.intercept_0_)
        f1 = expit(self.coef_1_ * _logit(p[:, 0] + p[:, 1]) + self.intercept_1_)
        # Exact 2-point Pool Adjacent Violators projection enforcing 0 <= f0 <= f1 <= 1
        viol = f0 > f1
        if viol.any():
            avg = 0.5 * (f0[viol] + f1[viol])
            f0[viol] = avg
            f1[viol] = avg
        out = np.column_stack([f0, f1 - f0, 1.0 - f1])
        return _normalize_simplex(out, floor=1e-6)

    def to_dict(self) -> dict[str, float]:
        return {
            "coef_0": self.coef_0_,
            "intercept_0": self.intercept_0_,
            "coef_1": self.coef_1_,
            "intercept_1": self.intercept_1_,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, float]) -> CumulativeLogisticPAVCalibrator:
        inst = cls()
        inst.coef_0_ = float(payload["coef_0"])
        inst.intercept_0_ = float(payload["intercept_0"])
        inst.coef_1_ = float(payload["coef_1"])
        inst.intercept_1_ = float(payload["intercept_1"])
        return inst


def select_cutpoints_on_inner_oof(
    y_true: np.ndarray,
    probs_midpoint: np.ndarray,
    probs_empirical: np.ndarray,
) -> dict[str, Any]:
    """Select between midpoint (5.65/6.45) and empirical (5.70/6.50) via inner-OOF LogLoss & Brier."""
    y = np.asarray(y_true, dtype=int)
    y_oh = np.eye(3, dtype=np.float64)[y]

    def _score(p_raw: np.ndarray) -> tuple[float, float]:
        p = _normalize_simplex(p_raw, floor=1e-6)
        ll = float(log_loss(y, p, labels=[0, 1, 2]))
        brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))
        return ll, brier

    ll_m, br_m = _score(probs_midpoint)
    ll_e, br_e = _score(probs_empirical)
    use_mid = (ll_m, br_m) <= (ll_e, br_e)
    return {
        "selected_name": "midpoint_5.65_6.45" if use_mid else "empirical_5.70_6.50",
        "selected_cutpoints": list(
            DEFAULT_CUTPOINTS_MIDPOINT if use_mid else DEFAULT_CUTPOINTS_EMPIRICAL
        ),
        "midpoint_logloss": round(ll_m, 6),
        "midpoint_brier": round(br_m, 6),
        "empirical_logloss": round(ll_e, 6),
        "empirical_brier": round(br_e, 6),
    }


def _simplex_margin(probs: np.ndarray, multipliers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p_tilde = _normalize_simplex(probs * multipliers[None, :], floor=1e-9)
    part = np.sort(p_tilde, axis=1)
    score = np.log(np.maximum(part[:, -1], 1e-9) / np.maximum(part[:, -2], 1e-9))
    pred = p_tilde.argmax(axis=1)
    return score, pred


class SimplexNormalizedMarginTriage:
    """Secondary S2 selective referral using s(x) = log(p_tilde_(1) / p_tilde_(2))."""

    def __init__(self, min_coverage: float = 0.75) -> None:
        if not (0.50 <= min_coverage <= 1.0):
            raise ValueError(f"min_coverage must be in [0.5, 1.0], got {min_coverage}")
        self.min_coverage = float(min_coverage)
        self.tau_ref_: float = 0.0

    def fit(
        self,
        y_true: np.ndarray,
        probs: np.ndarray,
        multipliers: np.ndarray,
    ) -> SimplexNormalizedMarginTriage:
        y = np.asarray(y_true, dtype=int)
        scores, pred = _simplex_margin(probs, np.asarray(multipliers, dtype=np.float64))
        max_tau = float(np.quantile(scores, 1.0 - self.min_coverage))
        best_tau = 0.0
        best_f1 = -1.0
        for tau in np.unique(np.linspace(0.0, max(max_tau, 0.0), 41)):
            auto = scores >= tau
            if float(np.mean(auto)) < self.min_coverage:
                continue
            f1_a = float(f1_score(y[auto], pred[auto], average="macro", zero_division=0))
            if f1_a > best_f1:
                best_f1 = f1_a
                best_tau = float(tau)
        self.tau_ref_ = best_tau
        return self

    def evaluate(
        self,
        y_true: np.ndarray,
        probs: np.ndarray,
        multipliers: np.ndarray,
        subgroup_series: pd.Series | None = None,
    ) -> dict[str, Any]:
        y = np.asarray(y_true, dtype=int)
        scores, pred = _simplex_margin(probs, np.asarray(multipliers, dtype=np.float64))
        auto = scores >= self.tau_ref_
        cov = float(np.mean(auto))
        full_f1 = float(f1_score(y, pred, average="macro", zero_division=0))
        auto_f1 = (
            float(f1_score(y[auto], pred[auto], average="macro", zero_division=0))
            if auto.any()
            else 0.0
        )
        retention = {
            str(c): round(float(np.mean(auto[y == c])), 5) if (y == c).any() else None
            for c in (0, 1, 2)
        }

        def _rec(cls: int) -> float | None:
            cm = auto & (y == cls)
            return round(float(np.mean(pred[cm] == cls)), 5) if cm.any() else None

        r1 = _rec(1)
        r2 = _rec(2)
        gap = None
        if subgroup_series is not None:
            g_vals = (
                subgroup_series.astype(object).where(subgroup_series.notna(), "Missing").astype(str)
            )
            rates = [
                float(np.mean(~auto[g_vals == g]))
                for g in sorted(g_vals.unique().tolist())
                if (g_vals == g).any()
            ]
            if len(rates) >= 2:
                gap = round(max(rates) - min(rates), 5)

        return {
            "tau_ref": round(self.tau_ref_, 6),
            "full_cohort_macro_f1": round(full_f1, 6),
            "auto_only_macro_f1": round(auto_f1, 6),
            "coverage": round(cov, 5),
            "refer_rate": round(1.0 - cov, 5),
            "retention_per_class": retention,
            "recall_1_auto": r1,
            "fnr_1_auto": round(1.0 - r1, 5) if r1 is not None else None,
            "recall_2_auto": r2,
            "fnr_2_auto": round(1.0 - r2, 5) if r2 is not None else None,
            "subgroup_refer_rate_gap": gap,
        }


def aggregate_5fold_committee_probs(fold_cal_probs: Sequence[np.ndarray]) -> np.ndarray:
    """Exact 5-Fold Calibrated Committee probability average."""
    if not fold_cal_probs:
        raise ValueError("fold_cal_probs must be non-empty")
    stacked = np.stack([_normalize_simplex(p) for p in fold_cal_probs], axis=0)
    return _normalize_simplex(np.mean(stacked, axis=0))


def aggregate_2dof_multipliers(
    fold_lambdas: Sequence[Sequence[float]],
    fold_tau_refs: Sequence[float] | None = None,
) -> tuple[np.ndarray, float | None]:
    """Aggregate fold 2-DOF multipliers by geometric mean (lambda_0 = 1) and median tau_ref."""
    arr = np.asarray(fold_lambdas, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected (K, 3) fold multipliers, got {arr.shape}")
    # Normalize each fold relative to lambda_0 first.
    normed = arr / np.maximum(arr[:, [0]], 1e-12)
    geom = np.exp(np.mean(np.log(np.maximum(normed, 1e-12)), axis=0))
    geom[0] = 1.0
    tau = (
        float(np.median(np.asarray(fold_tau_refs, dtype=np.float64)))
        if fold_tau_refs is not None
        else None
    )
    return geom, tau


def optimize_2dof_multipliers(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Fast grid-init + Powell 2-DOF multiplier optimizer maximizing unweighted 3C Macro-F1."""
    y = np.asarray(y_true, dtype=int)
    p = _normalize_simplex(probs, floor=1e-7)

    def _neg_f1(log_lam: np.ndarray) -> float:
        mult = np.array([1.0, np.exp(log_lam[0]), np.exp(log_lam[1])])
        return -float(
            f1_score(y, (p * mult[None, :]).argmax(axis=1), average="macro", zero_division=0)
        )

    best_x = np.array([0.0, 0.0])
    best_val = _neg_f1(best_x)
    for l1 in (0.0, 0.6, 1.2, 1.8, 2.4):
        for l2 in (0.0, 0.6, 1.2, 1.8, 2.4):
            val = _neg_f1(np.array([l1, l2]))
            if val < best_val:
                best_val = val
                best_x = np.array([l1, l2])
    opt = minimize(_neg_f1, best_x, method="Powell", options={"maxiter": 60})
    return np.array([1.0, float(np.exp(opt.x[0])), float(np.exp(opt.x[1]))], dtype=np.float64)
