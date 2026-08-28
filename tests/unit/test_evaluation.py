"""Tests for the evaluation metrics: pinned to lifelines and to known cases."""

from __future__ import annotations

import numpy as np
from lifelines.utils import concordance_index as lifelines_ci

from src.models.evaluation import (
    brier_score,
    concordance_index,
    integrated_brier_score,
    optimal_risk_cutpoints,
    pairwise_logrank,
    risk_group_table,
    stratify_patients,
    time_dependent_auc,
)


def _random_survival(n=300, seed=0, censor=True):
    rng = np.random.default_rng(seed)
    t = rng.exponential(40, n) + 0.5
    e = rng.binomial(1, 0.7, n) if censor else np.ones(n, int)
    risk = -t + rng.normal(0, 15, n)
    return risk, t, e


def test_cindex_matches_lifelines_exactly():
    risk, t, e = _random_survival()
    ours = concordance_index(risk, t, e)
    theirs = lifelines_ci(t, -risk, e)
    assert abs(ours - theirs) < 1e-12


def test_cindex_perfect_ordering_is_one():
    t = np.linspace(1, 100, 50)
    assert concordance_index(-t, t, np.ones(50, int)) == 1.0


def test_cindex_reversed_ordering_is_zero():
    t = np.linspace(1, 100, 50)
    assert concordance_index(t, t, np.ones(50, int)) == 0.0


def test_cindex_constant_risk_is_half():
    t = np.linspace(1, 100, 50)
    assert concordance_index(np.zeros(50), t, np.ones(50, int)) == 0.5


def test_brier_perfect_predictor_is_zero():
    _, t, _ = _random_survival(censor=False)
    e = np.ones(len(t), int)
    s = (t > 30).astype(float)
    assert brier_score(s, t, e, 30.0) < 1e-12


def test_brier_uninformative_half_probability():
    _, t, _ = _random_survival(censor=False)
    e = np.ones(len(t), int)
    s = np.full(len(t), 0.5)
    assert abs(brier_score(s, t, e, 30.0) - 0.25) < 1e-12


def test_integrated_brier_monotone_sensible():
    risk, t, e = _random_survival()
    grid = np.linspace(5, 80, 10)
    surv = np.clip(1 - grid[None, :] / 200 - 0.001 * risk[:, None], 0.01, 0.99)
    ibs = integrated_brier_score(surv, grid, t, e)
    assert 0.0 < ibs < 0.5


def test_auc_without_censoring_equals_plain_auc():
    risk, t, _ = _random_survival(censor=False)
    e = np.ones(len(t), int)
    ours = time_dependent_auc(risk, t, e, [30.0])[30.0]
    cases, ctrl = t <= 30, t > 30
    plain = np.mean([
        (risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])
        for i in np.where(cases)[0] for j in np.where(ctrl)[0]
    ])
    assert abs(ours - plain) < 1e-12


def test_auc_informative_beats_half():
    risk, t, e = _random_survival()
    auc = time_dependent_auc(risk, t, e, [20.0, 40.0])
    assert all(v > 0.7 for v in auc.values())


def test_cutpoints_respect_min_group_size():
    rng = np.random.default_rng(1)
    n = 400
    risk = rng.random(n)
    t = np.exp(2.5 - 2 * risk + rng.normal(0, 0.6, n)) + 0.5
    e = np.ones(n, int)
    cuts = optimal_risk_cutpoints(risk, t, e, n_groups=3, min_fraction=0.15)
    groups = stratify_patients(risk, cuts)
    sizes = np.bincount(groups)
    assert len(cuts) == 2 and cuts[0] < cuts[1]
    assert sizes.min() >= 0.15 * n - 1


def test_stratify_orders_by_risk():
    risk = np.array([0.1, 0.5, 0.9])
    groups = stratify_patients(risk, [0.3, 0.7])
    assert list(groups) == [0, 1, 2]


def test_stratify_singleton_keeps_absolute_label():
    """Regression: a lone high-risk patient must stay group 2, not be
    renumbered to 0 because it is the only group in the batch."""
    assert list(stratify_patients(np.array([0.99]), [0.43, 0.80])) == [2]
    assert list(stratify_patients(np.array([0.60]), [0.43, 0.80])) == [1]
    assert list(stratify_patients(np.array([0.10]), [0.43, 0.80])) == [0]


def test_risk_groups_separate_on_informative_data():
    rng = np.random.default_rng(2)
    n = 450
    risk = rng.random(n)
    t = np.exp(3.2 - 2.2 * risk + rng.normal(0, 0.5, n)) + 0.5
    e = rng.binomial(1, 0.8, n)
    cuts = optimal_risk_cutpoints(risk, t, e, n_groups=3)
    groups = stratify_patients(risk, cuts)
    lr = pairwise_logrank(t, e, groups)
    assert lr["overall_p"] < 1e-6
    table = risk_group_table(t, e, groups)
    assert len(table) == 3
    meds = table["median_os_months"].to_numpy()
    finite = np.isfinite(meds)
    assert (np.diff(meds[finite]) <= 0).all()  # higher risk, shorter median
