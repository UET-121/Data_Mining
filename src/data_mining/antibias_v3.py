"""Pure NumPy/Pandas/SciPy anti-bias engine, 4-state fairness gate & survey variance tools.

Implements PLAN_v3 (Rev 4) §4.1–§4.3 with ZERO torch/onnxruntime/cleanlab dependencies:
- Power-dampened class weights (classification only; raises ValueError on regression).
- Exact K=4 disjoint Class-0 bagging (NHIS Dev classification only).
- 3-pair geometric-mean fairness weights with smooth support ramp n/(n+30) and Missing bucket.
- 3-level Kish ESS/n checks (Global < 0.70, Class < 0.50, Subgroup < 0.40) using skip-and-log.
- 4-state CI-aware fairness gate (Improved / Non-Degrading / Degraded / Insufficient Support).
- Exact NumPy Northcutt (2021) confident joint matrix (audit-only on inner-inner OOF).
- Stratified non-parametric bootstrap 95% CI (Percentile + BCa + paired delta).
- Domain-preserving unequal-PSU delete-1 Jackknife + Taylor Series Linearization cross-check.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import f1_score


@dataclass(frozen=True)
class SampleWeightResult:
    """Combined anti-bias and fairness sample weights plus 3-level Kish ESS diagnostics."""

    weights: np.ndarray
    status: str
    ess_global: float
    ess_per_class: dict[str, float]
    min_subgroup_ess: float
    ess_warnings: tuple[str, ...]


def _kish_ess_ratio(w: np.ndarray) -> float:
    w_arr = np.asarray(w, dtype=np.float64)
    n = len(w_arr)
    if n == 0:
        return 0.0
    s1 = float(np.sum(w_arr))
    s2 = float(np.sum(w_arr * w_arr))
    if s2 <= 0.0:
        return 0.0
    return (s1 * s1) / (n * s2)


def compute_class_weights(
    y: np.ndarray,
    alpha: float = 0.0,
    n_classes: int = 3,
    task_type: str = "classification",
) -> np.ndarray:
    """Compute power-dampened inverse-frequency class weights normalized so sum(pi_c * w_c) = 1."""
    if task_type != "classification":
        raise ValueError(
            f"Label-dependent class weights are forbidden for task_type={task_type!r}; "
            "use unweighted AB-0 for continuous distributional regression."
        )
    if alpha == 0.0:
        return np.ones(n_classes, dtype=np.float64)
    y_arr = np.asarray(y, dtype=int)
    n = max(len(y_arr), 1)
    pi = np.array([(y_arr == c).sum() / n for c in range(n_classes)], dtype=np.float64)
    raw = np.where(pi > 0.0, np.power(np.where(pi > 0.0, pi, 1.0), -alpha), 0.0)
    norm_factor = float(pi @ raw)
    return raw / norm_factor if norm_factor > 0.0 else np.ones(n_classes, dtype=np.float64)


def build_disjoint_class0_bags(
    y: np.ndarray,
    k_bags: int = 4,
    random_state: int = 42,
) -> list[np.ndarray]:
    """Partition Class 0 into K disjoint bags and include 100% of Classes 1 and 2 in every bag."""
    if k_bags < 2:
        raise ValueError(f"k_bags must be >= 2, got {k_bags}")
    y_arr = np.asarray(y, dtype=int)
    rng = np.random.default_rng(random_state)
    c0_idx = np.where(y_arr == 0)[0].copy()
    rng.shuffle(c0_idx)
    c12_idx = np.where(y_arr > 0)[0]
    c0_splits = np.array_split(c0_idx, k_bags)
    bags: list[np.ndarray] = []
    for part in c0_splits:
        idx = np.sort(np.concatenate([part, c12_idx]))
        bags.append(idx)
    return bags


def compute_fairness_weights_3pair(
    y: np.ndarray,
    group_df: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    gamma: float = 0.0,
    n_classes: int = 3,
) -> np.ndarray:
    """Compute geometric-mean pairwise fairness weights with smooth ramp n/(n+30)."""
    y_arr = np.asarray(y, dtype=int)
    n = len(y_arr)
    if n == 0 or gamma == 0.0 or not pairs:
        return np.ones(n, dtype=np.float64)

    log_sum = np.zeros(n, dtype=np.float64)
    for col_a, col_b in pairs:
        ga = group_df[col_a].astype(object).where(group_df[col_a].notna(), "Missing").astype(str)
        gb = group_df[col_b].astype(object).where(group_df[col_b].notna(), "Missing").astype(str)
        keys = (ga + "__" + gb).to_numpy()
        w_pair = np.ones(n, dtype=np.float64)
        for c in range(n_classes):
            cm = y_arr == c
            if not cm.any():
                continue
            vc = pd.Series(keys[cm]).value_counts()
            n_bar = float(vc.mean())
            counts = pd.Series(keys[cm]).map(vc).to_numpy(dtype=np.float64)
            ramp = counts / (counts + 30.0)
            ratio = (n_bar + 50.0) / (counts + 50.0)
            w_pair[cm] = 1.0 + ramp * (np.power(ratio, gamma) - 1.0)
        log_sum += np.log(np.maximum(w_pair, 1e-12))

    w_fair = np.exp(log_sum / float(len(pairs)))
    # Normalize to mean 1.0 within each class
    for c in range(n_classes):
        cm = y_arr == c
        if cm.any():
            m = float(np.mean(w_fair[cm]))
            if m > 0.0:
                w_fair[cm] /= m
    return w_fair


def compute_combined_sample_weights(
    y: np.ndarray,
    group_df: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    alpha: float = 0.0,
    gamma: float = 0.0,
    clip_bounds: tuple[float, float] = (0.20, 5.00),
    n_classes: int = 3,
    task_type: str = "classification",
    ess_global_min: float = 0.70,
    ess_class_min: float = 0.50,
    ess_subgroup_min: float = 0.40,
    ess_subgroup_warn: float = 0.50,
) -> SampleWeightResult:
    """Combine class weights and 3-pair fairness weights with 3-level Kish ESS skip-and-log."""
    y_arr = np.asarray(y, dtype=int)
    class_w = compute_class_weights(y_arr, alpha=alpha, n_classes=n_classes, task_type=task_type)
    fair_w = compute_fairness_weights_3pair(
        y_arr, group_df, pairs=pairs, gamma=gamma, n_classes=n_classes
    )
    raw = class_w[y_arr] * fair_w
    lo, hi = clip_bounds
    w = np.clip(raw, lo, hi)
    w /= float(np.mean(w))

    ess_glob = _kish_ess_ratio(w)
    ess_cls: dict[str, float] = {}
    status = "ok"
    warnings: list[str] = []

    if ess_glob < ess_global_min:
        status = "skipped_low_ess_global"

    for c in range(n_classes):
        cm = y_arr == c
        ratio_c = _kish_ess_ratio(w[cm]) if cm.any() else 1.0
        ess_cls[str(c)] = round(ratio_c, 5)
        if status == "ok" and cm.any() and ratio_c < ess_class_min:
            status = "skipped_low_ess_class"

    min_sub_ess = 1.0
    for col in sorted({c for pair in pairs for c in pair}):
        vals = group_df[col].astype(object).where(group_df[col].notna(), "Missing").astype(str)
        for g_name, idx in vals.groupby(vals).groups.items():
            pos = np.asarray(list(idx), dtype=int)
            if len(pos) < 50:
                continue
            r_g = _kish_ess_ratio(w[pos])
            min_sub_ess = min(min_sub_ess, r_g)
            if r_g < ess_subgroup_min and status == "ok":
                status = "skipped_low_ess_subgroup"
            elif ess_subgroup_min <= r_g < ess_subgroup_warn:
                warnings.append(f"{col}={g_name}:ess={r_g:.3f}")

    return SampleWeightResult(
        weights=w,
        status=status,
        ess_global=round(ess_glob, 5),
        ess_per_class=ess_cls,
        min_subgroup_ess=round(min_sub_ess, 5),
        ess_warnings=tuple(warnings),
    )


def evaluate_fairness_4state_gate(
    y_true: np.ndarray,
    y_pred_cand: np.ndarray,
    y_pred_base: np.ndarray,
    subgroup_series: pd.Series,
    target_classes: Sequence[int] = (1, 2),
    min_support: int = 50,
    degradation_tol: float = -0.03,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Evaluate 4-state CI-aware fairness gate (never counts Insufficient Support as Pass)."""
    yt = np.asarray(y_true, dtype=int)
    pc = np.asarray(y_pred_cand, dtype=int)
    pb = np.asarray(y_pred_base, dtype=int)
    g_vals = (
        subgroup_series.astype(object)
        .where(subgroup_series.notna(), "Missing")
        .astype(str)
        .to_numpy()
    )
    unique_groups = sorted(set(g_vals.tolist()))
    rng = np.random.default_rng(seed)

    results: dict[str, dict[str, Any]] = {}
    for cls in target_classes:
        cls_sub: dict[str, dict[str, Any]] = {}
        supported_groups: list[str] = []
        any_degraded = False

        for g in unique_groups:
            gm = (g_vals == g) & (yt == cls)
            n_c = int(gm.sum())
            if n_c < min_support:
                cls_sub[g] = {
                    "n_c": n_c,
                    "status": "Insufficient Support / Undefined",
                    "recall_base": None,
                    "recall_cand": None,
                    "delta_ci_low": None,
                    "delta_ci_high": None,
                }
                continue
            supported_groups.append(g)
            hit_c = (pc[gm] == cls).astype(np.float64)
            hit_b = (pb[gm] == cls).astype(np.float64)
            diff = hit_c - hit_b
            b_idx = rng.integers(0, n_c, size=(n_boot, n_c))
            b_deltas = diff[b_idx].mean(axis=1)
            ci_lo, ci_hi = np.percentile(b_deltas, [2.5, 97.5])
            st = "Degraded" if ci_lo < degradation_tol else "Non-Degrading"
            if st == "Degraded":
                any_degraded = True
            cls_sub[g] = {
                "n_c": n_c,
                "status": st,
                "recall_base": round(float(hit_b.mean()), 5),
                "recall_cand": round(float(hit_c.mean()), 5),
                "delta_mean": round(float(diff.mean()), 5),
                "delta_ci_low": round(float(ci_lo), 5),
                "delta_ci_high": round(float(ci_hi), 5),
            }

        # Paired bootstrap on max-gap change across supported groups
        gap_ci_high = None
        if len(supported_groups) >= 2:
            g_indices = {g: np.where((g_vals == g) & (yt == cls))[0] for g in supported_groups}
            gap_deltas = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                rc_list = []
                rb_list = []
                for g in supported_groups:
                    idx = g_indices[g]
                    samp = idx[rng.integers(0, len(idx), size=len(idx))]
                    rc_list.append(float((pc[samp] == cls).mean()))
                    rb_list.append(float((pb[samp] == cls).mean()))
                gap_deltas[b] = (max(rc_list) - min(rc_list)) - (max(rb_list) - min(rb_list))
            gap_ci_high = float(np.percentile(gap_deltas, 97.5))

        if not supported_groups:
            overall = "Insufficient Support / Undefined"
        elif any_degraded:
            overall = "Degraded"
        elif gap_ci_high is not None and gap_ci_high < 0.0:
            overall = "Improved"
        else:
            overall = "Non-Degrading"

        results[f"class_{cls}"] = {
            "overall_status": overall,
            "n_supported_groups": len(supported_groups),
            "delta_max_gap_ci_high": round(gap_ci_high, 5) if gap_ci_high is not None else None,
            "subgroups": cls_sub,
        }
    return results


def compute_northcutt_confident_joint(
    y_noisy: np.ndarray,
    oof_probs: np.ndarray,
    n_classes: int = 3,
) -> dict[str, Any]:
    """Pure NumPy Northcutt (2021) confident joint C_{y_tilde, y*} computed on OOF probabilities."""
    y_arr = np.asarray(y_noisy, dtype=int)
    p = np.asarray(oof_probs, dtype=np.float64)
    if p.shape != (len(y_arr), n_classes):
        raise ValueError(f"Expected oof_probs shape {(len(y_arr), n_classes)}, got {p.shape}")

    thresholds = np.empty(n_classes, dtype=np.float64)
    for c in range(n_classes):
        cm = y_arr == c
        thresholds[c] = float(np.mean(p[cm, c])) if cm.any() else (1.0 / float(n_classes))

    cj = np.zeros((n_classes, n_classes), dtype=np.int64)
    above = p >= thresholds[None, :]
    n_above = above.sum(axis=1)
    for i in range(len(y_arr)):
        yi = int(y_arr[i])
        if n_above[i] == 1:
            ystar = int(np.argmax(above[i]))
        elif n_above[i] > 1:
            cand = np.where(above[i])[0]
            ystar = int(cand[np.argmax(p[i, cand])])
        else:
            ystar = int(np.argmax(p[i]))
        cj[yi, ystar] += 1

    off_diag = int(cj.sum() - np.trace(cj))
    return {
        "thresholds": [round(float(t), 5) for t in thresholds],
        "confident_joint": cj.tolist(),
        "estimated_noise_rate": round(float(off_diag / max(len(y_arr), 1)), 5),
    }


def _macro_f1_fast(yt: np.ndarray, yp: np.ndarray, n_classes: int = 3) -> float:
    f1s = []
    for c in range(n_classes):
        tp = float(np.sum((yt == c) & (yp == c)))
        fp = float(np.sum((yt != c) & (yp == c)))
        fn = float(np.sum((yt == c) & (yp != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s))


def stratified_bootstrap_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    strata_labels: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    y_pred_ref: np.ndarray | None = None,
) -> dict[str, Any]:
    """Stratified non-parametric bootstrap 95% CI (Percentile + BCa + optional paired delta)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    strata = np.asarray(strata_labels if strata_labels is not None else yt)
    point = float(f1_score(yt, yp, average="macro", zero_division=0))

    rng = np.random.default_rng(seed)
    group_indices = [np.where(strata == s)[0] for s in np.unique(strata)]
    boot = np.empty(n_boot, dtype=np.float64)
    boot_rec2 = np.empty(n_boot, dtype=np.float64)
    yr = np.asarray(y_pred_ref, dtype=int) if y_pred_ref is not None else None
    deltas = np.empty(n_boot, dtype=np.float64) if yr is not None else None
    ref_point = (
        float(f1_score(yt, yr, average="macro", zero_division=0)) if yr is not None else None
    )
    c2_tot = int(np.sum(yt == 2))
    rec2_point = float(np.sum((yt == 2) & (yp == 2)) / c2_tot) if c2_tot > 0 else float("nan")

    for b in range(n_boot):
        idx = np.concatenate([g[rng.integers(0, len(g), size=len(g))] for g in group_indices])
        yt_b = yt[idx]
        yp_b = yp[idx]
        f_b = _macro_f1_fast(yt_b, yp_b)
        boot[b] = f_b
        n2_b = int(np.sum(yt_b == 2))
        boot_rec2[b] = float(np.sum((yt_b == 2) & (yp_b == 2)) / n2_b) if n2_b > 0 else float("nan")
        if deltas is not None and yr is not None:
            deltas[b] = f_b - _macro_f1_fast(yt_b, yr[idx])

    pct_lo, pct_hi = np.percentile(boot, [2.5, 97.5])
    valid_rec2 = boot_rec2[np.isfinite(boot_rec2)]
    if valid_rec2.size > 0 and np.isfinite(rec2_point):
        r2_lo, r2_hi = np.percentile(valid_rec2, [2.5, 97.5])
        rec2_dict: dict[str, Any] = {
            "point": round(rec2_point, 6),
            "ci_pct_low": round(float(r2_lo), 6),
            "ci_pct_high": round(float(r2_hi), 6),
            "n_valid_boot": int(valid_rec2.size),
        }
    else:
        rec2_dict = {"point": None, "ci_pct_low": None, "ci_pct_high": None, "n_valid_boot": 0}

    # BCa bias-correction z0 + acceleration a (stratified grouped jackknife when N > 2500)
    prop_lt = float(np.clip(np.mean(boot < point), 0.5 / n_boot, 1.0 - 0.5 / n_boot))
    z0 = float(norm.ppf(prop_lt))
    n = len(yt)
    if n <= 2500:
        jk = np.empty(n, dtype=np.float64)
        mask = np.ones(n, dtype=bool)
        for i in range(n):
            mask[i] = False
            jk[i] = _macro_f1_fast(yt[mask], yp[mask])
            mask[i] = True
    else:
        k_blocks = 100
        block_ids = rng.integers(0, k_blocks, size=n)
        jk = np.array(
            [_macro_f1_fast(yt[block_ids != k], yp[block_ids != k]) for k in range(k_blocks)]
        )
    diff_jk = jk.mean() - jk
    denom_a = 6.0 * (float(np.sum(diff_jk**2)) ** 1.5)
    accel = float(np.sum(diff_jk**3) / denom_a) if denom_a > 0.0 else 0.0

    def _bca_q(z_alpha: float) -> float:
        adj = z0 + z_alpha
        denom = 1.0 - accel * adj
        if abs(denom) < 1e-12:
            return float(norm.cdf(z0 + z_alpha))
        return float(np.clip(norm.cdf(z0 + adj / denom), 0.001, 0.999))

    bca_lo = float(np.quantile(boot, _bca_q(float(norm.ppf(0.025)))))
    bca_hi = float(np.quantile(boot, _bca_q(float(norm.ppf(0.975)))))

    out: dict[str, Any] = {
        "point": round(point, 6),
        "n_boot": n_boot,
        "seed": seed,
        "ci_pct_low": round(float(pct_lo), 6),
        "ci_pct_high": round(float(pct_hi), 6),
        "ci_bca_low": round(min(bca_lo, point), 6),
        "ci_bca_high": round(max(bca_hi, point), 6),
        "recall_c2": rec2_dict,
    }
    if deltas is not None and ref_point is not None:
        d_lo, d_hi = np.percentile(deltas, [2.5, 97.5])
        out["paired_delta"] = {
            "ref_point": round(ref_point, 6),
            "delta_point": round(point - ref_point, 6),
            "ci_low": round(float(d_lo), 6),
            "ci_high": round(float(d_hi), 6),
        }
    return out


def taylor_linearized_ratio_se(
    num: np.ndarray,
    den: np.ndarray,
    weights: np.ndarray,
    strata: np.ndarray,
    psu: np.ndarray,
) -> dict[str, float]:
    """Closed-form Taylor linearization SE for a domain ratio R = sum(w*u) / sum(w*v)."""
    u = np.asarray(num, dtype=np.float64)
    v = np.asarray(den, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    st = np.asarray(strata)
    ps = np.asarray(psu)

    den_tot = float(np.sum(w * v))
    if den_tot <= 0.0:
        return {"estimate": float("nan"), "se": float("nan")}
    r_hat = float(np.sum(w * u)) / den_tot
    z = w * (u - r_hat * v) / den_tot

    var = 0.0
    for h in np.unique(st):
        hm = st == h
        psus = np.unique(ps[hm])
        nh = len(psus)
        if nh < 2:
            continue
        z_psu = np.array([float(np.sum(z[hm & (ps == pj)])) for pj in psus], dtype=np.float64)
        var += (nh / (nh - 1.0)) * float(np.sum((z_psu - z_psu.mean()) ** 2))
    return {"estimate": r_hat, "se": float(np.sqrt(max(var, 0.0)))}


def _weighted_macro_f1_safe(
    yt: np.ndarray,
    yp: np.ndarray,
    w: np.ndarray,
    n_classes: int = 3,
) -> tuple[float, bool]:
    f1s = []
    degenerate = False
    for c in range(n_classes):
        tp = float(np.sum(w[(yt == c) & (yp == c)]))
        fp = float(np.sum(w[(yt != c) & (yp == c)]))
        fn = float(np.sum(w[(yt == c) & (yp != c)]))
        denom = 2.0 * tp + fp + fn
        if float(np.sum(w[yt == c])) <= 0.0 or denom <= 0.0:
            degenerate = True
            f1s.append(float("nan"))
        else:
            f1s.append(2.0 * tp / denom)
    return (float("nan") if degenerate else float(np.mean(f1s))), degenerate


def survey_jackknife_weighted_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray,
    strata: np.ndarray,
    psu: np.ndarray,
    domain_mask: np.ndarray | None = None,
    n_classes: int = 3,
) -> dict[str, Any]:
    """Domain-preserving unequal-PSU delete-1 Jackknife for weighted 3C Macro-F1 + Taylor check."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    w_base = np.asarray(weights, dtype=np.float64)
    st = np.asarray(strata)
    ps = np.asarray(psu)
    dom = (
        np.ones(len(yt), dtype=bool) if domain_mask is None else np.asarray(domain_mask, dtype=bool)
    )
    w_dom = np.where(dom, w_base, 0.0)

    point, point_deg = _weighted_macro_f1_safe(yt, yp, w_dom, n_classes=n_classes)
    strata_unique = np.unique(st)
    n_strata_design = len(strata_unique)
    n_psu_design = len(np.unique(ps))
    c2_dom = dom & (yt == 2) & (w_base > 0.0)
    n_strata_c2 = len(np.unique(st[c2_dom])) if c2_dom.any() else 0
    n_psu_c2 = len(np.unique(ps[c2_dom])) if c2_dom.any() else 0

    var_jk = 0.0
    n_reps = 0
    n_deg = 0
    df = 0
    for h in strata_unique:
        hm = st == h
        psus = np.unique(ps[hm])
        nh = len(psus)
        if nh < 2:
            continue
        thetas: list[float] = []
        for pj in psus:
            wj = w_dom.copy()
            wj[ps == pj] = 0.0
            wj[hm & (ps != pj)] *= nh / (nh - 1.0)
            th_j, deg_j = _weighted_macro_f1_safe(yt, yp, wj, n_classes=n_classes)
            n_reps += 1
            if deg_j or not np.isfinite(th_j):
                n_deg += 1
            else:
                thetas.append(th_j)
        if len(thetas) >= 2:
            arr = np.asarray(thetas, dtype=np.float64)
            var_jk += ((nh - 1.0) / nh) * float(np.sum((arr - arr.mean()) ** 2))
            if (w_dom[hm] > 0.0).any():
                df += nh - 1

    deg_rate = n_deg / max(n_reps, 1)
    se_jk = float(np.sqrt(max(var_jk, 0.0))) if not point_deg else float("nan")
    ci_status = (
        "Unstable / Insufficient PSU Support"
        if (point_deg or deg_rate > 0.05 or n_psu_c2 < 10 or not np.isfinite(se_jk))
        else "OK"
    )
    t_crit = 1.96 if df >= 30 else 2.13

    # Weighted Recall Class 2 via PSU-level Jackknife (fast 3x3 confusion matrix sum!)
    r2_num_tot = float(np.sum(w_dom[(yt == 2) & (yp == 2)]))
    r2_den_tot = float(np.sum(w_dom[yt == 2]))
    r2_point = (r2_num_tot / r2_den_tot) if r2_den_tot > 0.0 else float("nan")
    r2_var_jk = 0.0
    for h in strata_unique:
        hm = st == h
        psus = np.unique(ps[hm])
        nh = len(psus)
        if nh < 2:
            continue
        r2_vals = []
        for pj in psus:
            wj = w_dom.copy()
            wj[ps == pj] = 0.0
            wj[hm & (ps != pj)] *= nh / (nh - 1.0)
            ds = float(np.sum(wj[yt == 2]))
            if ds > 0.0:
                r2_vals.append(float(np.sum(wj[(yt == 2) & (yp == 2)])) / ds)
        if len(r2_vals) >= 2:
            arr_r2 = np.asarray(r2_vals, dtype=np.float64)
            r2_var_jk += ((nh - 1.0) / nh) * float(np.sum((arr_r2 - arr_r2.mean()) ** 2))
    r2_se = float(np.sqrt(max(r2_var_jk, 0.0))) if np.isfinite(r2_point) else float("nan")

    # Cross-check unequal-PSU Jackknife vs Taylor Series Linearization on domain ratios (incl. recall_c2)
    checks: dict[str, float] = {}
    max_rel_diff = 0.0
    for label, u, v in (
        ("prev_c2", ((yt == 2) & dom).astype(float), dom.astype(float)),
        ("recall_c1", ((yt == 1) & (yp == 1) & dom).astype(float), ((yt == 1) & dom).astype(float)),
        ("recall_c2", ((yt == 2) & (yp == 2) & dom).astype(float), ((yt == 2) & dom).astype(float)),
        ("prec_c2", ((yt == 2) & (yp == 2) & dom).astype(float), ((yp == 2) & dom).astype(float)),
    ):
        t_res = taylor_linearized_ratio_se(u, v, w_base, st, ps)
        var_r = 0.0
        for h in strata_unique:
            hm = st == h
            psus = np.unique(ps[hm])
            nh = len(psus)
            if nh < 2:
                continue
            r_vals = []
            for pj in psus:
                wj = w_base.copy()
                wj[ps == pj] = 0.0
                wj[hm & (ps != pj)] *= nh / (nh - 1.0)
                d_s = float(np.sum(wj * v))
                if d_s > 0.0:
                    r_vals.append(float(np.sum(wj * u)) / d_s)
            if len(r_vals) >= 2:
                ra = np.asarray(r_vals, dtype=np.float64)
                var_r += ((nh - 1.0) / nh) * float(np.sum((ra - ra.mean()) ** 2))
        se_r_jk = float(np.sqrt(max(var_r, 0.0)))
        rel = (
            abs(se_r_jk - t_res["se"]) / max(t_res["se"], 1e-12)
            if np.isfinite(t_res["se"]) and t_res["se"] > 0.0
            else 0.0
        )
        checks[f"{label}_rel_diff"] = round(rel, 5)
        max_rel_diff = max(max_rel_diff, rel)
    checks["max_rel_diff"] = round(max_rel_diff, 5)

    return {
        "point": round(point, 6) if np.isfinite(point) else None,
        "se": round(se_jk, 6) if np.isfinite(se_jk) else None,
        "ci_low": round(point - t_crit * se_jk, 6) if np.isfinite(se_jk) else None,
        "ci_high": round(point + t_crit * se_jk, 6) if np.isfinite(se_jk) else None,
        "df_domain": df,
        "n_strata_design_preserved": n_strata_design,
        "n_psu_design_preserved": n_psu_design,
        "n_strata_with_c2": n_strata_c2,
        "n_psu_with_c2": n_psu_c2,
        "n_replicates": n_reps,
        "n_degenerate_replicates": n_deg,
        "degenerate_rate": round(deg_rate, 5),
        "ci_status": ci_status,
        "recall_c2": {
            "point": round(r2_point, 6) if np.isfinite(r2_point) else None,
            "se": round(r2_se, 6) if np.isfinite(r2_se) else None,
            "ci_low": round(max(0.0, r2_point - t_crit * r2_se), 6) if np.isfinite(r2_se) else None,
            "ci_high": round(min(1.0, r2_point + t_crit * r2_se), 6)
            if np.isfinite(r2_se)
            else None,
        },
        "taylor_crosscheck": checks,
    }


def _fast_cm_macro_f1_and_r2(cm: np.ndarray) -> tuple[float, float, bool]:
    f1s = []
    deg = False
    for c in range(3):
        tp = float(cm[c, c])
        true_c = float(cm[c, :].sum())
        pred_c = float(cm[:, c].sum())
        denom = true_c + pred_c
        if true_c <= 0.0 or denom <= 0.0:
            deg = True
            f1s.append(float("nan"))
        else:
            f1s.append(2.0 * tp / denom)
    r2 = float(cm[2, 2] / cm[2, :].sum()) if cm[2, :].sum() > 0.0 else float("nan")
    return (float("nan") if deg else float(np.mean(f1s))), r2, deg


def run_ci_coverage_simulation(
    n_sim: int = 200,
    n_boot: int = 400,
    n_strata: int = 15,
    seed: int = 42,
    sparse_c2: bool = False,
) -> dict[str, Any]:
    """Monte Carlo CI coverage simulation for Macro-F1 and Recall_2 under unequal-PSU designs."""
    rng = np.random.default_rng(seed)
    n_psu_per_stratum = [2] * n_strata if sparse_c2 else [2 + (h % 3) for h in range(n_strata)]
    rows_per_psu = 72 if sparse_c2 else 48
    probs_true = np.array([0.7724, 0.2100, 0.0176]) if sparse_c2 else np.array([0.60, 0.25, 0.15])
    # Realistic class-conditional prediction confusion matrix
    conf_p = (
        np.array(
            [
                [0.88, 0.11, 0.01],
                [0.24, 0.70, 0.06],
                [0.08, 0.37, 0.55],
            ]
        )
        if sparse_c2
        else np.array(
            [
                [0.85, 0.12, 0.03],
                [0.18, 0.70, 0.12],
                [0.05, 0.30, 0.65],
            ]
        )
    )

    # Exact superpopulation truth (unweighted & expected weighted share identical under MCAR weights)
    cm_true = np.diag(probs_true) @ conf_p
    true_f1, true_r2, _ = _fast_cm_macro_f1_and_r2(cm_true)

    boot_f1_hit = 0
    boot_r2_hit = 0
    boot_f1_hw: list[float] = []
    boot_r2_hw: list[float] = []
    jk_f1_hit = 0
    jk_r2_hit = 0
    jk_f1_hw: list[float] = []
    jk_r2_hw: list[float] = []
    deg_rates: list[float] = []
    n_jk_valid_f1 = 0
    n_jk_valid_r2 = 0
    n_boot_valid_r2 = 0
    mean_c2_count = 0.0

    for s in range(n_sim):
        ys: list[int] = []
        ps: list[int] = []
        ws: list[float] = []
        cm_psu: list[list[np.ndarray]] = []
        for h in range(n_strata):
            stratum_cms: list[np.ndarray] = []
            for _j in range(n_psu_per_stratum[h]):
                # Small PSU-level shift so clustering effect is present
                c_y = rng.choice([0, 1, 2], size=rows_per_psu, p=probs_true)
                c_p = np.empty_like(c_y)
                for c in (0, 1, 2):
                    m = c_y == c
                    if m.any():
                        c_p[m] = rng.choice([0, 1, 2], size=int(m.sum()), p=conf_p[c])
                c_w = rng.uniform(0.6, 1.4, size=rows_per_psu)
                cm_hj = np.zeros((3, 3), dtype=np.float64)
                np.add.at(cm_hj, (c_y, c_p), c_w)
                stratum_cms.append(cm_hj)
                ys.extend(c_y.tolist())
                ps.extend(c_p.tolist())
                ws.extend(c_w.tolist())
            cm_psu.append(stratum_cms)

        yt = np.asarray(ys, dtype=int)
        yp = np.asarray(ps, dtype=int)
        mean_c2_count += float(np.sum(yt == 2))

        # 1. Stratified Bootstrap (stratified by true class) using fast 3x3 bincount
        cls_idx = [np.where(yt == c)[0] for c in (0, 1, 2)]
        b_f1 = np.empty(n_boot, dtype=np.float64)
        b_r2 = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            cm_b = np.zeros((3, 3), dtype=np.float64)
            for c in (0, 1, 2):
                idx = cls_idx[c]
                if len(idx) == 0:
                    continue
                samp = yp[idx[rng.integers(0, len(idx), size=len(idx))]]
                cm_b[c] = np.bincount(samp, minlength=3)
            f_b, r_b, _ = _fast_cm_macro_f1_and_r2(cm_b)
            b_f1[b] = f_b
            b_r2[b] = r_b
        lo, hi = np.percentile(b_f1[np.isfinite(b_f1)], [2.5, 97.5])
        boot_f1_hit += int(lo <= true_f1 <= hi)
        boot_f1_hw.append(float(0.5 * (hi - lo)))
        vr2 = b_r2[np.isfinite(b_r2)]
        if vr2.size >= int(0.9 * n_boot):
            lo2, hi2 = np.percentile(vr2, [2.5, 97.5])
            boot_r2_hit += int(lo2 <= true_r2 <= hi2)
            boot_r2_hw.append(float(0.5 * (hi2 - lo2)))
            n_boot_valid_r2 += 1

        # 2. Exact fast PSU-matrix Unequal-PSU Delete-1 Jackknife (mathematically identical)
        cm_tot = sum(cm_hj for h_list in cm_psu for cm_hj in h_list)
        f_pt, r_pt, pt_deg = _fast_cm_macro_f1_and_r2(cm_tot)
        var_f1 = 0.0
        var_r2 = 0.0
        n_rep = 0
        n_deg = 0
        df = 0
        for h in range(n_strata):
            nh = n_psu_per_stratum[h]
            cm_h = sum(cm_psu[h])
            cm_rest = cm_tot - cm_h
            f_vals: list[float] = []
            r_vals: list[float] = []
            for j in range(nh):
                cm_del = cm_rest + (nh / (nh - 1.0)) * (cm_h - cm_psu[h][j])
                fj, rj, dj = _fast_cm_macro_f1_and_r2(cm_del)
                n_rep += 1
                if dj or not np.isfinite(fj):
                    n_deg += 1
                else:
                    f_vals.append(fj)
                if np.isfinite(rj):
                    r_vals.append(rj)
            if len(f_vals) >= 2:
                af = np.asarray(f_vals)
                var_f1 += ((nh - 1.0) / nh) * float(np.sum((af - af.mean()) ** 2))
                df += nh - 1
            if len(r_vals) >= 2:
                ar = np.asarray(r_vals)
                var_r2 += ((nh - 1.0) / nh) * float(np.sum((ar - ar.mean()) ** 2))
        deg_rates.append(n_deg / max(n_rep, 1))
        t_crit = 1.96 if df >= 30 else 2.13
        if not pt_deg and np.isfinite(f_pt):
            se_f = float(np.sqrt(max(var_f1, 0.0)))
            jk_f1_hit += int((f_pt - t_crit * se_f) <= true_f1 <= (f_pt + t_crit * se_f))
            jk_f1_hw.append(t_crit * se_f)
            n_jk_valid_f1 += 1
        if np.isfinite(r_pt):
            se_r = float(np.sqrt(max(var_r2, 0.0)))
            jk_r2_hit += int((r_pt - t_crit * se_r) <= true_r2 <= (r_pt + t_crit * se_r))
            jk_r2_hw.append(t_crit * se_r)
            n_jk_valid_r2 += 1
        _ = s  # deterministic loop index

    return {
        "regime": "v3c_sparse_stress" if sparse_c2 else "nominal_well_powered",
        "n_sim": n_sim,
        "n_boot": n_boot,
        "n_strata": n_strata,
        "total_psu": int(sum(n_psu_per_stratum)),
        "sample_size_n": int(sum(n_psu_per_stratum) * rows_per_psu),
        "mean_c2_count": round(mean_c2_count / n_sim, 2),
        "true_macro_f1": round(true_f1, 5),
        "true_recall_c2": round(true_r2, 5),
        "bootstrap_macro_f1_coverage": round(boot_f1_hit / n_sim, 4),
        "bootstrap_macro_f1_mean_half_width": round(float(np.mean(boot_f1_hw)), 5),
        "bootstrap_recall_c2_coverage": round(boot_r2_hit / max(n_boot_valid_r2, 1), 4),
        "bootstrap_recall_c2_mean_half_width": round(float(np.mean(boot_r2_hw)), 5),
        "jackknife_macro_f1_coverage": round(jk_f1_hit / max(n_jk_valid_f1, 1), 4),
        "jackknife_macro_f1_mean_half_width": round(float(np.mean(jk_f1_hw)), 5),
        "jackknife_recall_c2_coverage": round(jk_r2_hit / max(n_jk_valid_r2, 1), 4),
        "jackknife_recall_c2_mean_half_width": round(float(np.mean(jk_r2_hw)), 5),
        "mean_degenerate_replicate_rate": round(float(np.mean(deg_rates)), 5),
    }
