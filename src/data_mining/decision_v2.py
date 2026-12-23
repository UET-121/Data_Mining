"""V2 probability sanitization, calibration, SLSQP blending, candidate affine Macro-F1
decision optimization, cluster-aware paired bootstrap, and Saerens EM prior adjustment.

All functions operate on 3-class probabilities with fixed class ordering ``[0, 1, 2]``
(0 = No Diabetes, 1 = Prediabetes, 2 = Diabetes).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import f1_score

from data_mining.config import CLASS_IDS, RANDOM_STATE

EXPECTED_CLASS_ORDER: tuple[int, int, int] = CLASS_IDS


def sanitize_proba(proba: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Deterministically validate, clip to ``[eps, 1.0]``, then row-normalize to sum to 1.0.

    Post-invariants guaranteed:
    - shape ``(n, 3)``, dtype ``float64``, all finite
    - every entry >= ``eps / (1 + 3 * eps)`` and <= ``1.0``
    - every row sum equals ``1.0`` within ``1e-12``
    """
    arr = np.asarray(proba, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected probability array with shape (n, 3), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probability array contains non-finite (NaN/Inf) entries.")
    if np.any(arr < -1e-12):
        raise ValueError(f"Probability array contains negative entries (min={arr.min():.3e}).")

    clipped = np.clip(arr, float(eps), 1.0)
    row_sums = clipped.sum(axis=1, keepdims=True)
    return clipped / row_sums


def project_ordinal_probabilities(
    p_gt0: np.ndarray,
    p_gt1: np.ndarray,
    method: str = "pav",
    eps: float = 1e-6,
) -> np.ndarray:
    """Recover monotonic 3-class probabilities from binary ordinal heads P(y>0), P(y>1)."""
    g0 = np.clip(np.asarray(p_gt0, dtype=np.float64), 0.0, 1.0)
    g1 = np.clip(np.asarray(p_gt1, dtype=np.float64), 0.0, 1.0)
    if method == "pav":
        mid = 0.5 * (g0 + g1)
        g0_iso = np.where(g0 >= g1, g0, mid)
        g1_iso = np.where(g0 >= g1, g1, mid)
        p0 = 1.0 - g0_iso
        p1 = g0_iso - g1_iso
        p2 = g1_iso
    elif method == "clip":
        p0 = 1.0 - g0
        p1 = np.maximum(0.0, g0 - g1)
        p2 = g1
    else:
        raise ValueError(f"Unknown ordinal projection method '{method}'. Use 'pav' or 'clip'.")
    return sanitize_proba(np.column_stack([p0, p1, p2]), eps=eps)


def multiclass_log_loss(y_true: np.ndarray, proba: np.ndarray, eps: float = 1e-6) -> float:
    """Unweighted 3-class negative log-likelihood."""
    y = np.asarray(y_true, dtype=int)
    p = sanitize_proba(proba, eps=eps)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def class_balanced_log_loss(y_true: np.ndarray, proba: np.ndarray, eps: float = 1e-6) -> float:
    """Macro-averaged per-class negative log-likelihood (equal weight across classes 0, 1, 2)."""
    y = np.asarray(y_true, dtype=int)
    p = sanitize_proba(proba, eps=eps)
    nll = -np.log(p[np.arange(len(y)), y])
    losses = [float(np.mean(nll[y == c])) for c in EXPECTED_CLASS_ORDER if np.any(y == c)]
    return float(np.mean(losses))


def compute_ece(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    """Top-label Expected Calibration Error (ECE) on sanitized 3-class probabilities."""
    y = np.asarray(y_true, dtype=int)
    p = sanitize_proba(proba)
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    acc = (pred == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in itertools.pairwise(edges):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def apply_decision_rule(proba: np.ndarray, rule: dict[str, Any]) -> np.ndarray:
    """Apply polymorphic 3-class decision rule ('multiplier', 'affine', or 'utility')."""
    if "class_order" in rule:
        order = tuple(int(c) for c in rule["class_order"])
        if order != EXPECTED_CLASS_ORDER:
            raise ValueError(
                f"Invalid class_order {list(order)}; expected {list(EXPECTED_CLASS_ORDER)}."
            )

    p = sanitize_proba(proba)
    rule_type = str(rule.get("type", "multiplier"))

    if rule_type == "multiplier":
        w = np.asarray(rule["multipliers"], dtype=np.float64).reshape(1, 3)
        scores = p * w
    elif rule_type == "affine":
        alpha = np.asarray(rule["alpha"], dtype=np.float64).reshape(1, 3)
        beta = np.asarray(rule["beta"], dtype=np.float64).reshape(1, 3)
        scores = p * alpha - beta
    elif rule_type == "utility":
        u_mat = np.asarray(rule["utility_matrix"], dtype=np.float64)
        if u_mat.shape != (3, 3):
            raise ValueError(f"Expected 3x3 utility_matrix, got {u_mat.shape}.")
        # scores[i, pred_c] = sum_true_k p[i, k] * U[k, pred_c]
        scores = p @ u_mat
    else:
        raise ValueError(f"Unsupported decision rule type: '{rule_type}'.")

    return np.argmax(scores, axis=1).astype(int)


# --------------------------------------------------------------------------- probability calibrators
@dataclass
class ProbabilityCalibrator:
    """Portable JSON-serializable 3-class probability calibrator."""

    method: str
    params: dict[str, Any]

    def predict_proba(self, proba: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        p = sanitize_proba(proba, eps=eps)
        if self.method == "identity":
            return p
        log_p = np.log(p)
        if self.method == "temperature":
            t = max(float(self.params["temperature"]), 1e-3)
            return sanitize_proba(softmax(log_p / t, axis=1), eps=eps)
        if self.method == "vector":
            a = np.asarray(self.params["scale"], dtype=np.float64).reshape(1, 3)
            b = np.asarray(self.params["bias"], dtype=np.float64).reshape(1, 3)
            return sanitize_proba(softmax(log_p * a + b, axis=1), eps=eps)
        if self.method == "dirichlet":
            w = np.asarray(self.params["W"], dtype=np.float64).reshape(3, 3)
            b = np.asarray(self.params["b"], dtype=np.float64).reshape(1, 3)
            return sanitize_proba(softmax(log_p @ w + b, axis=1), eps=eps)
        raise ValueError(f"Unknown calibration method: {self.method}")

    def to_json_dict(self) -> dict[str, Any]:
        return {"method": self.method, "params": self.params}

    @classmethod
    def from_json_dict(cls, payload: dict[str, Any]) -> ProbabilityCalibrator:
        return cls(method=str(payload["method"]), params=dict(payload["params"]))


def fit_temperature_scaling(proba: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
    """Fit 1-parameter temperature scaling minimizing multiclass NLL."""
    p = sanitize_proba(proba)
    y = np.asarray(y_true, dtype=int)
    log_p = np.log(p)
    rows = np.arange(len(y))

    def _loss(x: np.ndarray) -> float:
        t = float(np.exp(x[0]))
        q = softmax(log_p / t, axis=1)
        return float(-np.mean(np.log(np.clip(q[rows, y], 1e-12, 1.0))))

    res = minimize(_loss, x0=np.array([0.0]), method="BFGS")
    temp = float(np.clip(np.exp(res.x[0]), 0.05, 20.0))
    return ProbabilityCalibrator(method="temperature", params={"temperature": temp})


def fit_vector_scaling(
    proba: np.ndarray, y_true: np.ndarray, reg_lambda: float = 1e-3
) -> ProbabilityCalibrator:
    """Fit 6-parameter vector scaling with mild L2 shrinkage toward identity."""
    p = sanitize_proba(proba)
    y = np.asarray(y_true, dtype=int)
    log_p = np.log(p)
    rows = np.arange(len(y))

    def _loss(x: np.ndarray) -> float:
        a = x[:3]
        b = x[3:]
        q = softmax(log_p * a + b, axis=1)
        nll = float(-np.mean(np.log(np.clip(q[rows, y], 1e-12, 1.0))))
        reg = reg_lambda * (float(np.sum((a - 1.0) ** 2)) + float(np.sum(b**2)))
        return nll + reg

    res = minimize(_loss, x0=np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), method="BFGS")
    return ProbabilityCalibrator(
        method="vector",
        params={"scale": res.x[:3].tolist(), "bias": res.x[3:].tolist()},
    )


def fit_dirichlet_calibration(
    proba: np.ndarray, y_true: np.ndarray, reg_lambda: float = 1e-2
) -> ProbabilityCalibrator:
    """Fit L2-regularized Dirichlet calibration (Kull et al., 2019) on log-probabilities."""
    p = sanitize_proba(proba)
    y = np.asarray(y_true, dtype=int)
    log_p = np.log(p)
    rows = np.arange(len(y))
    eye = np.eye(3, dtype=np.float64)

    def _loss(x: np.ndarray) -> float:
        w = x[:9].reshape(3, 3)
        b = x[9:12]
        q = softmax(log_p @ w + b, axis=1)
        nll = float(-np.mean(np.log(np.clip(q[rows, y], 1e-12, 1.0))))
        # ODIR-style regularization shrinking off-diagonals toward 0 and diagonal toward 1
        reg = reg_lambda * (float(np.sum((w - eye) ** 2)) + float(np.sum(b**2)))
        return nll + reg

    x0 = np.concatenate([eye.ravel(), np.zeros(3)])
    res = minimize(_loss, x0=x0, method="L-BFGS-B")
    return ProbabilityCalibrator(
        method="dirichlet",
        params={"W": res.x[:9].reshape(3, 3).tolist(), "b": res.x[9:12].tolist()},
    )


def fit_slsqp_blend(
    proba_list: Sequence[np.ndarray],
    y_true: np.ndarray,
    objective: str = "logloss",
) -> tuple[np.ndarray, np.ndarray]:
    """Fit simplex-constrained non-negative SLSQP ensemble weights."""
    models = [sanitize_proba(p) for p in proba_list]
    m = len(models)
    if m == 0:
        raise ValueError("proba_list must be non-empty.")
    if m == 1:
        return np.array([1.0], dtype=np.float64), models[0]

    y = np.asarray(y_true, dtype=int)
    stacked = np.stack(models, axis=0)  # (M, N, 3)
    loss_fn = class_balanced_log_loss if objective == "balanced_logloss" else multiclass_log_loss

    def _obj(w: np.ndarray) -> float:
        w_pos = np.maximum(w, 0.0)
        s = w_pos.sum()
        w_norm = w_pos / s if s > 0 else np.full(m, 1.0 / m)
        blended = np.tensordot(w_norm, stacked, axes=(0, 0))
        return loss_fn(y, blended)

    w0 = np.full(m, 1.0 / m, dtype=np.float64)
    res = minimize(
        _obj,
        x0=w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"maxiter": 200, "ftol": 1e-7},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = w / w.sum() if w.sum() > 0 else w0
    blended = sanitize_proba(np.tensordot(w, stacked, axes=(0, 0)))
    return w, blended


# --------------------------------------------------------------------------- Macro-F1 decision rules
def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(
        f1_score(
            y_true, y_pred, labels=list(EXPECTED_CLASS_ORDER), average="macro", zero_division=0
        )
    )


def optimize_multipliers_macro_f1(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_restarts: int = 12,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Optimize 2-DOF class probability multipliers [1.0, w1, w2] for Macro-F1."""
    y = np.asarray(y_true, dtype=int)
    p = sanitize_proba(proba)
    rng = np.random.default_rng(random_state)

    def _neg_f1(w1: float, w2: float) -> float:
        if w1 <= 0.0 or w2 <= 0.0:
            return 1.0
        preds = np.argmax(p * np.array([[1.0, w1, w2]]), axis=1)
        return -_macro_f1(y, preds)

    # Coarse log-spaced grid search
    w1_grid = np.geomspace(0.5, 30.0, 20)
    w2_grid = np.geomspace(0.4, 8.0, 16)
    grid_scores: list[tuple[float, float, float]] = []
    for w1 in w1_grid:
        for w2 in w2_grid:
            grid_scores.append((_neg_f1(float(w1), float(w2)), float(w1), float(w2)))
    grid_scores.sort(key=lambda t: t[0])

    starts = [(1.0, 1.0)] + [(w1, w2) for _, w1, w2 in grid_scores[:5]]
    while len(starts) < n_restarts:
        starts.append(
            (
                float(np.exp(rng.uniform(np.log(0.5), np.log(25.0)))),
                float(np.exp(rng.uniform(np.log(0.4), np.log(6.0)))),
            )
        )

    best_obj, best_w1, best_w2 = grid_scores[0]
    for w1_i, w2_i in starts:
        res = minimize(
            lambda x: _neg_f1(float(x[0]), float(x[1])),
            x0=np.array([w1_i, w2_i], dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": 120, "xatol": 1e-3, "fatol": 1e-4},
        )
        if res.fun < best_obj:
            best_obj = float(res.fun)
            best_w1 = float(res.x[0])
            best_w2 = float(res.x[1])

    rule: dict[str, Any] = {
        "type": "multiplier",
        "class_order": list(EXPECTED_CLASS_ORDER),
        "multipliers": [1.0, best_w1, best_w2],
    }
    info = {"macro_f1": float(-best_obj)}
    return rule, info


def optimize_affine_macro_f1(
    y_true: np.ndarray,
    proba: np.ndarray,
    gamma: float = 1e-4,
    max_iter: int = 50,
    tol: float = 1e-4,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Candidate batch-level plug-in Affine Macro-F1 optimizer (gauge-locked alpha_0=1, beta_0=0).

    - Initialized from the best 2-DOF multiplier rule to prevent minority blow-up.
    - Runs damped fixed-point updates (fixed schedule lambda=0.5, halving on objective drop)
      with a deterministic oscillation/divergence guard tracking ``best_theta`` across all iterates.
    - Refines locally with Powell/Nelder-Mead on the regularized empirical objective:
          MacroF1(y, y_hat) - gamma * (log(alpha_1)^2 + log(alpha_2)^2 + beta_1^2 + beta_2^2)
    """
    y = np.asarray(y_true, dtype=int)
    p = sanitize_proba(proba)
    n_c = np.array([max(int(np.sum(y == c)), 1) for c in EXPECTED_CLASS_ORDER], dtype=np.float64)

    mul_rule, mul_info = optimize_multipliers_macro_f1(y, p, random_state=random_state)
    w1_0, w2_0 = float(mul_rule["multipliers"][1]), float(mul_rule["multipliers"][2])

    def _eval_theta(theta: np.ndarray) -> tuple[float, float]:
        a1, a2, b1, b2 = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
        if a1 <= 1e-3 or a2 <= 1e-3 or a1 > 100.0 or a2 > 100.0 or abs(b1) > 5.0 or abs(b2) > 5.0:
            return -1e6, 0.0
        scores = p * np.array([[1.0, a1, a2]]) - np.array([[0.0, b1, b2]])
        preds = np.argmax(scores, axis=1)
        mf1 = _macro_f1(y, preds)
        pen = float(gamma) * (np.log(a1) ** 2 + np.log(a2) ** 2 + b1**2 + b2**2)
        return mf1 - pen, mf1

    theta = np.array([w1_0, w2_0, 0.0, 0.0], dtype=np.float64)
    best_theta = theta.copy()
    best_reg_obj, best_mf1 = _eval_theta(theta)

    # Damped fixed-point plug-in iteration with oscillation guard
    lam = 0.5
    prev_obj = best_reg_obj
    converged = False
    iters_run = 0
    for it in range(1, max_iter + 1):
        iters_run = it
        alpha_cur = np.array([1.0, theta[0], theta[1]], dtype=np.float64)
        beta_cur = np.array([0.0, theta[2], theta[3]], dtype=np.float64)
        preds = np.argmax(p * alpha_cur - beta_cur, axis=1)

        n_hat = np.array([int(np.sum(preds == c)) for c in EXPECTED_CLASS_ORDER], dtype=np.float64)
        f1s = f1_score(y, preds, labels=list(EXPECTED_CLASS_ORDER), average=None, zero_division=0)
        denom = np.maximum(n_c + n_hat, 1.0)
        alpha_raw = 2.0 / denom
        beta_raw = f1s / denom

        # Gauge-fix alpha_0 = 1, beta_0 = 0
        scale0 = max(float(alpha_raw[0]), 1e-12)
        alpha_tgt = np.clip(alpha_raw / scale0, 0.05, 50.0)
        beta_tgt = np.clip((beta_raw - beta_raw[0]) / scale0, -2.0, 2.0)

        cand = np.array(
            [
                (1.0 - lam) * theta[0] + lam * alpha_tgt[1],
                (1.0 - lam) * theta[1] + lam * alpha_tgt[2],
                (1.0 - lam) * theta[2] + lam * beta_tgt[1],
                (1.0 - lam) * theta[3] + lam * beta_tgt[2],
            ],
            dtype=np.float64,
        )
        cand_obj, cand_mf1 = _eval_theta(cand)
        if cand_obj > best_reg_obj:
            best_reg_obj = cand_obj
            best_mf1 = cand_mf1
            best_theta = cand.copy()
        if cand_obj < prev_obj:
            lam = max(0.1, lam * 0.5)
        step_norm = float(np.max(np.abs(cand - theta)))
        theta = cand
        prev_obj = cand_obj
        if step_norm < tol:
            converged = True
            break

    # Local derivative-free refinement from BOTH best multiplier and best fixed-point iterate
    starts = [
        np.array([w1_0, w2_0, 0.0, 0.0], dtype=np.float64),
        best_theta.copy(),
    ]
    for x0 in starts:
        res = minimize(
            lambda x: -_eval_theta(np.asarray(x, dtype=np.float64))[0],
            x0=x0,
            method="Nelder-Mead",
            options={"maxiter": 180, "xatol": 1e-3, "fatol": 1e-4},
        )
        cand_x = np.asarray(res.x, dtype=np.float64)
        cand_obj, cand_mf1 = _eval_theta(cand_x)
        if cand_obj > best_reg_obj:
            best_reg_obj = cand_obj
            best_mf1 = cand_mf1
            best_theta = cand_x.copy()

    # Deterministic fallback guard: never return worse raw Macro-F1 than multiplier start
    if best_mf1 < mul_info["macro_f1"]:
        best_theta = np.array([w1_0, w2_0, 0.0, 0.0], dtype=np.float64)
        best_reg_obj, best_mf1 = _eval_theta(best_theta)

    rule: dict[str, Any] = {
        "type": "affine",
        "class_order": list(EXPECTED_CLASS_ORDER),
        "alpha": [1.0, float(best_theta[0]), float(best_theta[1])],
        "beta": [0.0, float(best_theta[2]), float(best_theta[3])],
    }
    info = {
        "macro_f1": float(best_mf1),
        "regularized_objective": float(best_reg_obj),
        "baseline_multiplier_macro_f1": float(mul_info["macro_f1"]),
        "fixed_point_converged": bool(converged),
        "fixed_point_iters": int(iters_run),
        "gamma": float(gamma),
    }
    return rule, info


# --------------------------------------------------------------------------- statistical & prior shift
def cluster_aware_paired_bootstrap(
    y_true: np.ndarray,
    pred_v1: np.ndarray,
    pred_v2: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
    n_bootstrap: int = 2000,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Paired cluster-aware bootstrap CI for delta Macro-F1 (v2 - v1) stratified by outer fold.

    Resamples whole feature-profile clusters within each outer fold to account for duplicate
    dependence. Reports fold-level deltas alongside the conditional OOF bootstrap 95% CI.
    """
    y = np.asarray(y_true, dtype=int)
    p1 = np.asarray(pred_v1, dtype=int)
    p2 = np.asarray(pred_v2, dtype=int)
    g = np.asarray(groups)
    f = np.asarray(folds, dtype=int)
    if not (len(y) == len(p1) == len(p2) == len(g) == len(f)):
        raise ValueError(
            "All arrays passed to cluster_aware_paired_bootstrap must have equal length."
        )

    point_v1 = _macro_f1(y, p1)
    point_v2 = _macro_f1(y, p2)
    point_delta = point_v2 - point_v1

    unique_folds = sorted(int(k) for k in np.unique(f))
    fold_deltas: list[float] = []
    fold_cluster_counts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    # Pre-aggregate per-cluster confusion-matrix vectors (TP, FP, FN for each class) per fold
    # so 2,000 bootstrap replicates run in milliseconds even on 202,944 rows!
    for fk in unique_folds:
        mask = f == fk
        yk, p1k, p2k, gk = y[mask], p1[mask], p2[mask], g[mask]
        fold_deltas.append(_macro_f1(yk, p2k) - _macro_f1(yk, p1k))

        _, inv = np.unique(gk, return_inverse=True)
        n_clust = int(inv.max()) + 1

        # Shape (n_clust, 3): true_cnt, pred_cnt_1, tp_1, pred_cnt_2, tp_2
        c_true = np.zeros((n_clust, 3), dtype=np.int64)
        c_pred1 = np.zeros((n_clust, 3), dtype=np.int64)
        c_tp1 = np.zeros((n_clust, 3), dtype=np.int64)
        c_pred2 = np.zeros((n_clust, 3), dtype=np.int64)
        c_tp2 = np.zeros((n_clust, 3), dtype=np.int64)

        for c in EXPECTED_CLASS_ORDER:
            np.add.at(c_true[:, c], inv, (yk == c).astype(np.int64))
            np.add.at(c_pred1[:, c], inv, (p1k == c).astype(np.int64))
            np.add.at(c_tp1[:, c], inv, ((yk == c) & (p1k == c)).astype(np.int64))
            np.add.at(c_pred2[:, c], inv, (p2k == c).astype(np.int64))
            np.add.at(c_tp2[:, c], inv, ((yk == c) & (p2k == c)).astype(np.int64))

        # Pack into 2 arrays of shape (n_clust, 9) for fast vector sum
        pack1 = np.hstack([c_true, c_pred1, c_tp1])
        pack2 = np.hstack([c_true, c_pred2, c_tp2])
        fold_cluster_counts.append((pack1, pack2, np.array([n_clust], dtype=np.int64)))

    rng = np.random.default_rng(random_state)
    deltas = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        tot1 = np.zeros(9, dtype=np.int64)
        tot2 = np.zeros(9, dtype=np.int64)
        for pack1, pack2, nc_arr in fold_cluster_counts:
            nc = int(nc_arr[0])
            draw = rng.integers(0, nc, size=nc)
            tot1 += pack1[draw].sum(axis=0)
            tot2 += pack2[draw].sum(axis=0)

        denom1 = tot1[0:3] + tot1[3:6]
        f1_1 = np.where(denom1 > 0, 2.0 * tot1[6:9] / denom1, 0.0).mean()
        denom2 = tot2[0:3] + tot2[3:6]
        f1_2 = np.where(denom2 > 0, 2.0 * tot2[6:9] / denom2, 0.0).mean()
        deltas[b] = float(f1_2 - f1_1)

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    return {
        "macro_f1_v1": float(point_v1),
        "macro_f1_v2": float(point_v2),
        "delta_macro_f1": float(point_delta),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "bootstrap_std": float(np.std(deltas)),
        "fold_deltas": [float(d) for d in fold_deltas],
        "folds_improved": int(sum(d > 0.0 for d in fold_deltas)),
        "n_folds": len(unique_folds),
        "n_bootstrap": int(n_bootstrap),
        "limitation_note": (
            "Conditional OOF cluster-aware bootstrap reflects finite-sample evaluation uncertainty "
            "with duplicate-profile clustering; outer folds share 80% overlapping training data."
        ),
    }


def saerens_em_prior_adjust(
    proba: np.ndarray,
    train_priors: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Saerens et al. (2002) EM prior-shift adjustment (secondary sensitivity analysis only).

    Assumes pure label shift P_target(X|Y) == P_source(X|Y), which is unverified across survey
    years. Always report unadjusted external metrics as primary.
    """
    p = sanitize_proba(proba)
    pi_src = np.asarray(train_priors, dtype=np.float64)
    pi_src = np.clip(pi_src, 1e-6, 1.0)
    pi_src /= pi_src.sum()

    pi_hat = pi_src.copy()
    p_adj = p.copy()
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        ratios = pi_hat / pi_src
        weighted = p * ratios.reshape(1, 3)
        p_adj = weighted / np.maximum(weighted.sum(axis=1, keepdims=True), 1e-12)
        pi_new = np.mean(p_adj, axis=0)
        if float(np.max(np.abs(pi_new - pi_hat))) < tol:
            pi_hat = pi_new
            break
        pi_hat = pi_new

    return sanitize_proba(p_adj), pi_hat, n_iter
