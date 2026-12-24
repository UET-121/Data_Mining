"""Reusable, leakage-proof selective prediction and boundary triage utilities.

This module implements confidence scoring, abstention policies (including per-class
margin rules that prevent minority Class-1 starvation), nested cross-validation
risk-coverage evaluation, and subgroup deferral-gap auditing for 3-class diabetes
screening models.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from data_mining.config import RANDOM_STATE
from data_mining.hierarchical import fast_optimize_thresholds

VALID_POLICIES: tuple[str, ...] = (
    "simplex_margin",
    "max_prob",
    "neg_entropy",
    "per_class_equal_q",
    "per_class_tuned",
)

EPS: float = 1e-9


def _normalize_simplex(probs: np.ndarray, floor: float = EPS) -> np.ndarray:
    """Clip probabilities away from zero and renormalize rows to the probability simplex."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"probs must be 2D with >=2 classes, got shape {arr.shape}")
    clipped = np.clip(arr, floor, None)
    return clipped / clipped.sum(axis=1, keepdims=True)


def _apply_multipliers(probs: np.ndarray, multipliers: np.ndarray | None) -> np.ndarray:
    """Apply optional per-class decision multipliers and renormalize on the simplex."""
    p = _normalize_simplex(probs)
    if multipliers is None:
        return p
    m = np.asarray(multipliers, dtype=np.float64)
    if m.shape != (p.shape[1],):
        raise ValueError(f"multipliers shape {m.shape} does not match n_classes={p.shape[1]}")
    if np.any(m <= 0.0) or not np.all(np.isfinite(m)):
        raise ValueError(f"multipliers must be finite and strictly positive, got {m}")
    return _normalize_simplex(p * m[None, :])


def compute_simplex_margin(
    probs: np.ndarray,
    multipliers: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute S2 simplex-normalized log-ratio margin: log(p_tilde_(1) / p_tilde_(2))."""
    p_tilde = _apply_multipliers(probs, multipliers)
    part = np.sort(p_tilde, axis=1)
    scores = np.log(np.maximum(part[:, -1], EPS) / np.maximum(part[:, -2], EPS))
    preds = p_tilde.argmax(axis=1)
    return scores, preds


def compute_msp_confidence(
    probs: np.ndarray,
    multipliers: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Maximum Softmax Probability (MSP) confidence and predicted class."""
    p_tilde = _apply_multipliers(probs, multipliers)
    scores = p_tilde.max(axis=1)
    preds = p_tilde.argmax(axis=1)
    return scores, preds


def compute_neg_entropy_confidence(
    probs: np.ndarray,
    multipliers: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute negative Shannon entropy confidence (higher means lower uncertainty)."""
    p_tilde = _apply_multipliers(probs, multipliers)
    scores = np.sum(p_tilde * np.log(np.maximum(p_tilde, EPS)), axis=1)
    preds = p_tilde.argmax(axis=1)
    return scores, preds


def compute_confidence_and_preds(
    probs: np.ndarray,
    policy: str,
    multipliers: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch confidence score and predicted labels for the requested policy."""
    if policy == "max_prob":
        return compute_msp_confidence(probs, multipliers)
    if policy == "neg_entropy":
        return compute_neg_entropy_confidence(probs, multipliers)
    if policy in {"simplex_margin", "per_class_equal_q", "per_class_tuned"}:
        return compute_simplex_margin(probs, multipliers)
    raise ValueError(f"Unknown policy '{policy}'. Expected one of {VALID_POLICIES}")


def _macro_f1_3class(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fast 3-class Macro-F1 using bincount for policy tuning."""
    if len(y_true) == 0:
        return 0.0
    cm = np.bincount(y_true * 3 + y_pred, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, denom, out=np.zeros(3, dtype=np.float64), where=denom > 0.0)
    return float(f1.mean())


def _safe_quantile_threshold(scores: np.ndarray, retention_frac: float) -> float:
    """Return threshold τ such that P(score >= τ) ≈ retention_frac."""
    if len(scores) == 0:
        return float("inf")
    q = float(np.clip(1.0 - retention_frac, 0.0, 1.0))
    if retention_frac >= 1.0:
        return float("-inf")
    if retention_frac <= 0.0:
        return float("inf")
    return float(np.quantile(scores, q))


@dataclass
class SelectiveTriagePolicy:
    """Confidence-based abstention policy fit strictly on calibration/train folds."""

    policy: str = "simplex_margin"
    target_coverage: float = 0.75
    min_class_retention: float = 0.35
    n_classes: int = 3
    global_tau_: float = float("-inf")
    class_taus_: dict[int, float] = field(default_factory=dict)
    class_retentions_fit_: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.policy not in VALID_POLICIES:
            raise ValueError(f"Unknown policy '{self.policy}'. Expected one of {VALID_POLICIES}")
        if not (0.05 <= self.target_coverage <= 1.0):
            raise ValueError(f"target_coverage must be in [0.05, 1.0], got {self.target_coverage}")
        if not (0.0 <= self.min_class_retention <= 1.0):
            raise ValueError(
                f"min_class_retention must be in [0.0, 1.0], got {self.min_class_retention}"
            )

    def fit(
        self,
        y_true: np.ndarray,
        probs: np.ndarray,
        multipliers: np.ndarray | None = None,
    ) -> SelectiveTriagePolicy:
        """Fit global or per-class abstention thresholds on labeled fit data only."""
        y = np.asarray(y_true, dtype=int)
        scores, preds = compute_confidence_and_preds(probs, self.policy, multipliers)
        self.n_classes = int(np.asarray(probs).shape[1])

        if self.target_coverage >= 1.0 - 1e-12:
            self.global_tau_ = float("-inf")
            self.class_taus_ = {c: float("-inf") for c in range(self.n_classes)}
            self.class_retentions_fit_ = {c: 1.0 for c in range(self.n_classes)}
            return self

        if self.policy in {"simplex_margin", "max_prob", "neg_entropy"}:
            self.global_tau_ = _safe_quantile_threshold(scores, self.target_coverage)
            self.class_taus_ = {c: self.global_tau_ for c in range(self.n_classes)}
            auto = scores >= self.global_tau_
            self.class_retentions_fit_ = {
                c: float(np.mean(auto[preds == c])) if np.any(preds == c) else 0.0
                for c in range(self.n_classes)
            }
            return self

        if self.policy == "per_class_equal_q":
            self.class_taus_ = {}
            self.class_retentions_fit_ = {}
            for c in range(self.n_classes):
                mask_c = preds == c
                self.class_taus_[c] = _safe_quantile_threshold(
                    scores[mask_c], self.target_coverage
                )
                self.class_retentions_fit_[c] = self.target_coverage if np.any(mask_c) else 0.0
            self.global_tau_ = float("nan")
            return self

        # per_class_tuned: search predicted-class retention fractions (q1, q2) subject to
        # exact overall coverage ≈ target_coverage and each class retained >= min_q.
        n_total = len(y)
        counts = np.array([int(np.sum(preds == c)) for c in range(self.n_classes)], dtype=np.float64)
        min_q = float(min(self.min_class_retention, self.target_coverage))
        if self.n_classes != 3 or np.any(counts == 0):
            # Clean fallback to equal-q when a class has zero predicted samples
            self.class_taus_ = {
                c: _safe_quantile_threshold(scores[preds == c], self.target_coverage)
                for c in range(self.n_classes)
            }
            self.class_retentions_fit_ = {c: self.target_coverage for c in range(self.n_classes)}
            self.global_tau_ = float("nan")
            return self

        # Pre-sort scores per predicted class for fast evaluation
        sorted_scores = [np.sort(scores[preds == c]) for c in range(3)]
        order_idx = [np.argsort(scores[preds == c]) for c in range(3)]
        y_by_c = [y[preds == c][order_idx[c]] for c in range(3)]
        n_target = self.target_coverage * n_total

        q_grid = np.unique(
            np.round(
                np.concatenate(
                    [
                        np.linspace(min_q, 1.0, 14),
                        np.array([self.target_coverage]),
                    ]
                ),
                4,
            )
        )

        # Precompute suffix TP/total counts for each predicted class to evaluate in O(1)
        # cm[true_c, pred_c] when keeping the top k samples of predicted class pred_c.
        suffix_true = []
        for c in range(3):
            yc = y_by_c[c]
            nc = len(yc)
            # pref[true_c, i] = count of true_c among the lowest i samples
            st = np.zeros((3, nc + 1), dtype=np.int64)
            for tc in range(3):
                st[tc, 1:] = np.cumsum((yc == tc).astype(np.int64))
            # suffix counts for keeping top k samples (k in 0..nc)
            suffix_true.append(st[:, nc : nc + 1] - st[:, ::-1])

        best_f1 = -1.0
        best_q = (self.target_coverage, self.target_coverage, self.target_coverage)
        c0_n, c1_n, c2_n = counts[0], counts[1], counts[2]
        c0_min = int(np.ceil(min_q * c0_n))
        c0_max = int(c0_n)

        for q1 in q_grid:
            k1 = int(np.clip(round(q1 * c1_n), 0, int(c1_n)))
            for q2 in q_grid:
                k2 = int(np.clip(round(q2 * c2_n), 0, int(c2_n)))
                k0 = round(n_target - k1 - k2)
                if k0 < c0_min or k0 > c0_max:
                    continue
                col0 = suffix_true[0][:, k0]
                col1 = suffix_true[1][:, k1]
                col2 = suffix_true[2][:, k2]
                tp0, tp1, tp2 = float(col0[0]), float(col1[1]), float(col2[2])
                row0 = float(col0[0] + col1[0] + col2[0])
                row1 = float(col0[1] + col1[1] + col2[1])
                row2 = float(col0[2] + col1[2] + col2[2])
                f0 = (2.0 * tp0 / (row0 + k0)) if (row0 + k0) > 0 else 0.0
                f1 = (2.0 * tp1 / (row1 + k1)) if (row1 + k1) > 0 else 0.0
                f2 = (2.0 * tp2 / (row2 + k2)) if (row2 + k2) > 0 else 0.0
                mf1 = (f0 + f1 + f2) / 3.0
                if mf1 > best_f1:
                    best_f1 = mf1
                    best_q = (k0 / c0_n, k1 / c1_n, k2 / c2_n)

        self.class_taus_ = {}
        self.class_retentions_fit_ = {}
        for c in range(3):
            qc = float(np.clip(best_q[c], 0.0, 1.0))
            self.class_taus_[c] = _safe_quantile_threshold(sorted_scores[c], qc)
            self.class_retentions_fit_[c] = qc
        self.global_tau_ = float("nan")
        return self

    def predict_mask(
        self,
        probs: np.ndarray,
        multipliers: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (auto_mask, preds, scores) using thresholds learned during fit()."""
        scores, preds = compute_confidence_and_preds(probs, self.policy, multipliers)
        if self.policy in {"simplex_margin", "max_prob", "neg_entropy"}:
            auto = scores >= self.global_tau_
        else:
            auto = np.zeros(len(scores), dtype=bool)
            for c, tau in self.class_taus_.items():
                mask_c = preds == c
                if np.any(mask_c):
                    auto[mask_c] = scores[mask_c] >= tau
        return auto, preds, scores


def _bootstrap_macro_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 200,
    random_state: int = RANDOM_STATE,
) -> tuple[float, float]:
    """Compute stratified-free percentile 95% bootstrap CI for 3-class Macro-F1."""
    n = len(y_true)
    if n < 10 or n_bootstrap <= 0:
        f1 = _macro_f1_3class(y_true, y_pred)
        return round(f1, 6), round(f1, 6)
    rng = np.random.default_rng(random_state)
    vals = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        vals[i] = _macro_f1_3class(y_true[idx], y_pred[idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 6), round(float(hi), 6)


def evaluate_selective_operating_point(
    y_true: np.ndarray,
    probs: np.ndarray,
    auto_mask: np.ndarray,
    preds: np.ndarray,
    policy_name: str,
    target_coverage: float,
    subgroup_series: pd.Series | None = None,
    n_bootstrap: int = 200,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Evaluate a single selective prediction operating point with class & fairness metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(preds, dtype=int)
    auto = np.asarray(auto_mask, dtype=bool)
    n_total = len(y)
    n_auto = int(np.sum(auto))
    actual_cov = float(n_auto / n_total) if n_total > 0 else 0.0

    full_macro_f1 = float(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0))
    if n_auto > 0:
        y_a = y[auto]
        p_a = p[auto]
        per_f1 = f1_score(y_a, p_a, labels=[0, 1, 2], average=None, zero_division=0)
        per_rec = recall_score(y_a, p_a, labels=[0, 1, 2], average=None, zero_division=0)
        sel_macro_f1 = float(np.mean(per_f1))
        sel_acc = float(accuracy_score(y_a, p_a))
        ci_lo, ci_hi = _bootstrap_macro_f1_ci(
            y_a, p_a, n_bootstrap=n_bootstrap, random_state=random_state
        )
    else:
        per_f1 = np.zeros(3, dtype=np.float64)
        per_rec = np.zeros(3, dtype=np.float64)
        sel_macro_f1 = 0.0
        sel_acc = 0.0
        ci_lo, ci_hi = 0.0, 0.0

    retention: dict[int, float] = {}
    for c in (0, 1, 2):
        mc = y == c
        retention[c] = float(np.mean(auto[mc])) if np.any(mc) else float("nan")

    subgroup_gap: float | None = None
    if subgroup_series is not None and n_total > 0:
        g_vals = (
            subgroup_series.astype(object).where(subgroup_series.notna(), "Missing").astype(str)
        )
        g_arr = g_vals.to_numpy()
        defer_rates = [
            float(np.mean(~auto[g_arr == g]))
            for g in sorted(set(g_arr.tolist()))
            if np.sum(g_arr == g) >= 20
        ]
        if len(defer_rates) >= 2:
            subgroup_gap = round(max(defer_rates) - min(defer_rates), 6)

    # Guard unused parameter warning while keeping probs available for signature stability
    _ = probs

    return {
        "policy": policy_name,
        "target_coverage": round(float(target_coverage), 4),
        "actual_coverage": round(actual_cov, 6),
        "defer_rate": round(1.0 - actual_cov, 6),
        "n_total": int(n_total),
        "n_auto": n_auto,
        "full_macro_f1": round(full_macro_f1, 6),
        "selective_macro_f1": round(sel_macro_f1, 6),
        "delta_macro_f1": round(sel_macro_f1 - full_macro_f1, 6),
        "selective_f1_c0": round(float(per_f1[0]), 6),
        "selective_f1_c1": round(float(per_f1[1]), 6),
        "selective_f1_c2": round(float(per_f1[2]), 6),
        "selective_recall_c0": round(float(per_rec[0]), 6),
        "selective_recall_c1": round(float(per_rec[1]), 6),
        "selective_recall_c2": round(float(per_rec[2]), 6),
        "retention_c0": round(retention[0], 6) if np.isfinite(retention[0]) else None,
        "retention_c1": round(retention[1], 6) if np.isfinite(retention[1]) else None,
        "retention_c2": round(retention[2], 6) if np.isfinite(retention[2]) else None,
        "selective_accuracy": round(sel_acc, 6),
        "subgroup_defer_gap": subgroup_gap,
        "macro_f1_ci95_low": ci_lo,
        "macro_f1_ci95_high": ci_hi,
    }


def _compute_aurc_macro_f1_error(rows: Sequence[dict[str, Any]]) -> float | None:
    """Normalized area under (1 - selective_macro_f1) vs actual_coverage curve."""
    if len(rows) < 2:
        return None
    pts = sorted(
        [(float(r["actual_coverage"]), 1.0 - float(r["selective_macro_f1"])) for r in rows],
        key=lambda x: x[0],
    )
    covs = np.array([p[0] for p in pts], dtype=np.float64)
    risks = np.array([p[1] for p in pts], dtype=np.float64)
    width = float(covs[-1] - covs[0])
    if width <= 1e-9:
        return None
    return round(float(np.trapezoid(risks, covs) / width), 6)


def nested_cv_risk_coverage(
    y_true: np.ndarray,
    probs: np.ndarray,
    fold_ids: np.ndarray,
    coverages: Sequence[float],
    policy: str = "simplex_margin",
    use_raw_probs: bool = False,
    subgroup_series: pd.Series | None = None,
    min_class_retention: float = 0.35,
    n_restarts: int = 6,
    n_bootstrap: int = 200,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run strictly nested out-of-fold risk-coverage evaluation across target coverages.

    Both decision multipliers and abstention thresholds are fit strictly on ``fold != k``
    and applied to ``fold == k`` before pooling OOF predictions across all folds.
    """
    y = np.asarray(y_true, dtype=int)
    p = _normalize_simplex(probs)
    folds = np.asarray(fold_ids)
    unique_folds = np.unique(folds)
    if len(unique_folds) < 2:
        raise ValueError("fold_ids must contain at least 2 distinct folds")

    n_classes = p.shape[1]
    fold_mults: dict[Any, np.ndarray] = {}
    for idx, f in enumerate(unique_folds):
        fit_mask = folds != f
        if use_raw_probs:
            fold_mults[f] = np.ones(n_classes, dtype=np.float64)
        else:
            mult, _ = fast_optimize_thresholds(
                y[fit_mask],
                p[fit_mask],
                n_restarts=n_restarts,
                random_state=random_state + idx,
            )
            fold_mults[f] = np.asarray(mult, dtype=np.float64)

    curve_rows: list[dict[str, Any]] = []
    policy_label = f"{policy}_raw" if use_raw_probs else policy
    for c_idx, cov in enumerate(sorted((float(c) for c in coverages), reverse=True)):
        oof_auto = np.zeros(len(y), dtype=bool)
        oof_preds = np.zeros(len(y), dtype=int)
        for f in unique_folds:
            fit_mask = folds != f
            eval_mask = folds == f
            mult = fold_mults[f]
            triage = SelectiveTriagePolicy(
                policy=policy,
                target_coverage=cov,
                min_class_retention=min_class_retention,
            ).fit(y[fit_mask], p[fit_mask], multipliers=mult)
            auto_f, pred_f, _ = triage.predict_mask(p[eval_mask], multipliers=mult)
            oof_auto[eval_mask] = auto_f
            oof_preds[eval_mask] = pred_f

        row = evaluate_selective_operating_point(
            y_true=y,
            probs=p,
            auto_mask=oof_auto,
            preds=oof_preds,
            policy_name=policy_label,
            target_coverage=cov,
            subgroup_series=subgroup_series,
            n_bootstrap=n_bootstrap,
            random_state=random_state + 100 + c_idx,
        )
        curve_rows.append(row)

    aurc = _compute_aurc_macro_f1_error(curve_rows)
    reaching_080 = [
        float(r["actual_coverage"]) for r in curve_rows if float(r["selective_macro_f1"]) >= 0.80
    ]
    max_cov_080 = round(max(reaching_080), 6) if reaching_080 else None

    mult_arr = np.stack([fold_mults[f] for f in unique_folds], axis=0)
    return {
        "policy": policy_label,
        "use_raw_probs": bool(use_raw_probs),
        "n_folds": len(unique_folds),
        "mean_multipliers": [round(float(x), 5) for x in mult_arr.mean(axis=0)],
        "std_multipliers": [round(float(x), 5) for x in mult_arr.std(axis=0)],
        "aurc_macro_f1_error": aurc,
        "max_coverage_reaching_080": max_cov_080,
        "curve": curve_rows,
    }
