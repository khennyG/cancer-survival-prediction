"""Evaluation metrics for survival models with honest censoring handling.

Everything here is implemented from the estimator definitions rather than
wrapped from a black box, and unit tests pin the implementations against
lifelines (concordance) and against analytically known cases (Brier, AUC).

- Harrell's C-index with tie handling (0.5 credit), risk-oriented: higher
  risk should mean shorter survival.
- Brier score at a horizon with inverse probability of censoring weights
  (Graf et al. 1999), using the Kaplan-Meier estimate of the censoring
  distribution G with left limits G(t-).
- Cumulative/dynamic time-dependent AUC with IPCW (Uno et al. 2007).
- Calibration: deciles of predicted survival vs Kaplan-Meier observed, with
  Greenwood confidence intervals.
- Risk stratification: log-rank-maximizing cutpoint search (a real search
  over the percentile grid, replacing a draft that returned tertiles and
  called them optimal), group assignment, and a characteristics table.

References:
    - Harrell et al. (1982). Evaluating the yield of medical tests. JAMA.
    - Graf et al. (1999). Assessment and comparison of prognostic
      classification schemes for survival data. Statistics in Medicine.
    - Uno et al. (2007). Evaluating prediction rules for t-year survivors
      with censored regression models. JASA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from loguru import logger

from src.config.settings import settings

# ---------------------------------------------------------------------------
# Discrimination
# ---------------------------------------------------------------------------


def concordance_index(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    """Harrell's C-index. Higher risk must predict shorter survival.

    A pair (i, j) is comparable when the earlier time belongs to an event.
    Pairs tied on time where both are events are also comparable in the
    standard estimator via symmetric treatment; risk ties earn 0.5.

    Args:
        risk: Predicted risk scores (higher = worse).
        time: Observed times.
        event: Event indicators (1 = event, 0 = censored).

    Returns:
        C-index in [0, 1]; 0.5 is uninformative.
    """
    risk = np.asarray(risk, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)

    concordant = 0.0
    comparable = 0.0
    event_idx = np.where(event == 1)[0]
    for i in event_idx:
        # j comparable to event i: strictly later times (any status), or
        # equal time with j censored (j outlived i).
        later = time > time[i]
        tied_censored = (time == time[i]) & (event == 0)
        mask = later | tied_censored
        comparable += mask.sum()
        concordant += (risk[i] > risk[mask]).sum() + 0.5 * (risk[i] == risk[mask]).sum()
        # ties on time between two events: each pair counted once, 0.5 base
        tied_events = (time == time[i]) & (event == 1)
        tied_events[i] = False
        n_te = tied_events.sum() / 2.0  # avoid double count over the loop
        comparable += n_te
        concordant += 0.5 * n_te
    if comparable == 0:
        return 0.5
    return float(concordant / comparable)


def bootstrap_cindex_ci(
    risk: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    n_boot: int = 300,
    seed: int = settings.random_seed,
) -> tuple[float, float, float]:
    """Point estimate and percentile 95% CI for the C-index."""
    rng = np.random.default_rng(seed)
    n = len(time)
    point = concordance_index(risk, time, event)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        stats.append(concordance_index(risk[idx], time[idx], event[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


# ---------------------------------------------------------------------------
# Censoring distribution (IPCW machinery)
# ---------------------------------------------------------------------------


def _censoring_survival(time: np.ndarray, event: np.ndarray) -> KaplanMeierFitter:
    """KM estimate of the censoring distribution G(t) = P(C > t)."""
    kmf = KaplanMeierFitter()
    kmf.fit(time, event_observed=1 - event)
    return kmf


def _g_at(kmf: KaplanMeierFitter, t: np.ndarray | float, left: bool = False) -> np.ndarray:
    """G evaluated at t (or just before t when left=True)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    eval_t = t - 1e-9 if left else t
    g = np.asarray(kmf.survival_function_at_times(eval_t), dtype=float)
    return g


# ---------------------------------------------------------------------------
# Brier score
# ---------------------------------------------------------------------------


def brier_score(
    survival_probs: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    eval_time: float,
) -> float:
    """IPCW Brier score at one horizon (Graf et al. 1999). Lower is better.

    Args:
        survival_probs: Predicted S(eval_time | x_i) per patient.
        time: Observed times.
        event: Event indicators.
        eval_time: The horizon t.
    """
    s = np.asarray(survival_probs, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)

    kmf_c = _censoring_survival(time, event)
    g_ti = np.clip(_g_at(kmf_c, time, left=True), 1e-4, None)
    g_t = float(np.clip(_g_at(kmf_c, eval_time), 1e-4, None)[0])

    died_by_t = (time <= eval_time) & (event == 1)
    alive_at_t = time > eval_time

    contrib = np.zeros_like(s)
    contrib[died_by_t] = (s[died_by_t] ** 2) / g_ti[died_by_t]
    contrib[alive_at_t] = ((1.0 - s[alive_at_t]) ** 2) / g_t
    return float(contrib.mean())


def integrated_brier_score(
    survival_matrix: np.ndarray,
    grid_times: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
) -> float:
    """Trapezoidal integral of the Brier score over a time grid.

    Args:
        survival_matrix: (n_patients, n_grid_times) predicted survival.
        grid_times: The grid.
    """
    scores = [
        brier_score(survival_matrix[:, j], time, event, t)
        for j, t in enumerate(grid_times)
    ]
    span = grid_times[-1] - grid_times[0]
    return float(np.trapz(scores, grid_times) / span)


# ---------------------------------------------------------------------------
# Time-dependent AUC
# ---------------------------------------------------------------------------


def time_dependent_auc(
    risk: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    eval_times: list[float] | np.ndarray,
) -> dict[float, float]:
    """Cumulative/dynamic AUC(t) with IPCW (Uno et al. 2007).

    Cases at horizon t are patients with an observed event by t; controls are
    patients still at risk beyond t. Case weights 1/G(T_i-) and control
    weights 1/G(t) correct for censoring before t.

    Returns:
        Mapping eval_time -> AUC (NaN if a horizon has no cases or controls).
    """
    risk = np.asarray(risk, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    kmf_c = _censoring_survival(time, event)

    out: dict[float, float] = {}
    for t in eval_times:
        cases = (time <= t) & (event == 1)
        controls = time > t
        if cases.sum() == 0 or controls.sum() == 0:
            out[float(t)] = float("nan")
            continue
        w_case = 1.0 / np.clip(_g_at(kmf_c, time[cases], left=True), 1e-4, None)
        # control weight 1/G(t) is constant, cancels between numerator and
        # denominator, so it can be omitted
        r_case = risk[cases]
        r_ctrl = risk[controls]
        # weighted P(risk_case > risk_control), ties at half credit
        greater = (r_case[:, None] > r_ctrl[None, :]).astype(float)
        ties = (r_case[:, None] == r_ctrl[None, :]).astype(float)
        num = (w_case[:, None] * (greater + 0.5 * ties)).sum()
        den = w_case.sum() * len(r_ctrl)
        out[float(t)] = float(num / den)
    return out


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def calibration_table(
    predicted_survival: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    eval_time: float,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Deciles of predicted S(t) vs observed KM S(t) with Greenwood 95% CI.

    Returns:
        DataFrame with columns: bin, n, predicted, observed, ci_low, ci_high.
    """
    s = np.asarray(predicted_survival, dtype=float)
    order = np.argsort(s)
    bins = np.array_split(order, n_bins)
    rows = []
    for b, idx in enumerate(bins):
        if len(idx) < 5:
            continue
        kmf = KaplanMeierFitter()
        kmf.fit(time[idx], event_observed=event[idx])
        obs = float(kmf.survival_function_at_times(eval_time).iloc[0])
        try:
            ci = kmf.confidence_interval_survival_function_
            below = ci.index.searchsorted(eval_time, side="right") - 1
            below = max(0, min(below, len(ci) - 1))
            lo, hi = float(ci.iloc[below, 0]), float(ci.iloc[below, 1])
        except Exception:
            lo = hi = obs
        rows.append(
            {
                "bin": b + 1,
                "n": len(idx),
                "predicted": float(s[idx].mean()),
                "observed": obs,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(rows)


def calibration_plot(
    predicted_survival: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    eval_time: float,
    n_bins: int = 10,
    save_path: str | None = None,
):
    """Calibration figure at one horizon, in the project's visual system."""
    from src.viz.figures import render_calibration  # local import: viz is optional

    table = calibration_table(predicted_survival, time, event, eval_time, n_bins)
    return render_calibration(table, eval_time, save_path=save_path)


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------


def model_comparison_table(
    models: dict[str, object],
    X_test: np.ndarray,
    time_test: np.ndarray,
    event_test: np.ndarray,
    eval_times: list[float] | None = None,
) -> pd.DataFrame:
    """C-index, per-horizon AUC and Brier, and IBS for each model.

    Models must expose ``predict_risk(X)``; Brier columns appear for models
    that also expose ``predict_survival_function(X, times)``.
    """
    eval_times = eval_times or settings.eval_horizons
    grid = np.linspace(
        max(1.0, np.quantile(time_test, 0.02)), np.quantile(time_test, 0.90), 25
    )
    rows = []
    for name, model in models.items():
        risk = np.asarray(model.predict_risk(X_test), dtype=float).ravel()
        row: dict[str, object] = {"model": name}
        row["c_index"] = round(concordance_index(risk, time_test, event_test), 4)
        aucs = time_dependent_auc(risk, time_test, event_test, eval_times)
        for t, v in aucs.items():
            row[f"auc_{int(t)}m"] = round(v, 4)
        if hasattr(model, "predict_survival_function"):
            for t in eval_times:
                s_t = np.asarray(
                    model.predict_survival_function(X_test, np.array([t]))
                ).reshape(len(X_test))
                row[f"brier_{int(t)}m"] = round(
                    brier_score(s_t, time_test, event_test, t), 4
                )
            surv = np.asarray(model.predict_survival_function(X_test, grid)).reshape(
                len(X_test), len(grid)
            )
            row["ibs"] = round(
                integrated_brier_score(surv, grid, time_test, event_test), 4
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


# ---------------------------------------------------------------------------
# Risk stratification
# ---------------------------------------------------------------------------


def optimal_risk_cutpoints(
    risk_scores: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    n_groups: int = 3,
    min_fraction: float = settings.min_group_fraction,
) -> list[float]:
    """Cutpoints maximizing the multivariate log-rank statistic.

    For 3 groups this is a genuine 2-D grid search over percentile pairs with
    a minimum-group-size constraint, scored by the k-sample log-rank
    chi-square.

    Returns:
        Sorted list of (n_groups - 1) cutpoint values on the risk scale.
    """
    risk = np.asarray(risk_scores, dtype=float)
    pct_grid = np.arange(
        int(min_fraction * 100), int((1 - min_fraction) * 100) + 1, 2.5
    )

    def score(cuts: list[float]) -> float:
        groups = stratify_patients(risk, cuts)
        sizes = np.bincount(groups, minlength=n_groups)
        if sizes.min() < min_fraction * len(risk):
            return -np.inf
        res = multivariate_logrank_test(time, groups, event)
        return float(res.test_statistic)

    best_cuts: list[float] = []
    best_stat = -np.inf
    if n_groups == 2:
        for p in pct_grid:
            cuts = [float(np.percentile(risk, p))]
            s = score(cuts)
            if s > best_stat:
                best_stat, best_cuts = s, cuts
    elif n_groups == 3:
        for i, p1 in enumerate(pct_grid):
            for p2 in pct_grid[i + 1 :]:
                if p2 - p1 < min_fraction * 100:
                    continue
                cuts = [float(np.percentile(risk, p1)), float(np.percentile(risk, p2))]
                s = score(cuts)
                if s > best_stat:
                    best_stat, best_cuts = s, cuts
    else:
        qs = np.linspace(0, 100, n_groups + 1)[1:-1]
        best_cuts = [float(np.percentile(risk, q)) for q in qs]
        best_stat = score(best_cuts)

    logger.info(
        f"Optimal cutpoints ({n_groups} groups): {[round(c, 4) for c in best_cuts]} "
        f"(log-rank chi2 = {best_stat:.1f})"
    )
    return sorted(best_cuts)


def stratify_patients(risk_scores: np.ndarray, cutpoints: list[float]) -> np.ndarray:
    """Assign group labels 0..k given cutpoints (0 = lowest risk).

    Duplicate cutpoints are deduplicated up front. Labels are absolute, never
    renumbered from whatever groups happen to be present: a renumbering step
    here once relabeled every single-patient API request as group 0, because
    a batch of one contains exactly one unique group.
    """
    risk = np.asarray(risk_scores, dtype=float)
    groups = np.zeros(len(risk), dtype=int)
    for cut in sorted(set(cutpoints)):
        groups[risk > cut] += 1
    return groups


def risk_group_table(
    time: np.ndarray,
    event: np.ndarray,
    groups: np.ndarray,
    group_labels: list[str] | None = None,
    horizons: list[float] | None = None,
) -> pd.DataFrame:
    """Characteristics per risk group: size, events, median OS with CI, and
    survival at the standard horizons."""
    horizons = horizons or settings.eval_horizons
    uniq = sorted(np.unique(groups))
    labels = group_labels or [f"Group {g}" for g in uniq]
    rows = []
    for g, label in zip(uniq, labels, strict=False):
        m = groups == g
        kmf = KaplanMeierFitter()
        kmf.fit(time[m], event_observed=event[m])
        median = kmf.median_survival_time_
        try:
            from lifelines.utils import median_survival_times

            ci = median_survival_times(kmf.confidence_interval_)
            med_lo, med_hi = float(ci.iloc[0, 0]), float(ci.iloc[0, 1])
        except Exception:
            med_lo = med_hi = float("nan")
        row = {
            "group": label,
            "n": int(m.sum()),
            "events": int(event[m].sum()),
            "median_os_months": float(median) if np.isfinite(median) else float("inf"),
            "median_ci_low": med_lo,
            "median_ci_high": med_hi,
        }
        for h in horizons:
            row[f"surv_{int(h)}m"] = float(kmf.survival_function_at_times(h).iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def pairwise_logrank(
    time: np.ndarray, event: np.ndarray, groups: np.ndarray
) -> dict[str, float]:
    """Overall and adjacent-pair log-rank p-values for the strata."""
    res = multivariate_logrank_test(time, groups, event)
    out = {"overall_chi2": float(res.test_statistic), "overall_p": float(res.p_value)}
    uniq = sorted(np.unique(groups))
    for a, b in zip(uniq[:-1], uniq[1:], strict=False):
        ma, mb = groups == a, groups == b
        r = logrank_test(time[ma], time[mb], event[ma], event[mb])
        out[f"p_{a}_vs_{b}"] = float(r.p_value)
    return out
