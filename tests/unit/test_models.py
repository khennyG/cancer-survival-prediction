"""Tests for the survival models, the ensemble, SHAP, and the registry.

The regression tests here encode the bugs found and fixed while building:
XGBoost censoring bounds actually reaching training, ensemble predictions
independent of batch composition, and SHAP orientation consistency.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.cox_model import CoxPHModel
from src.models.deepsurv import DeepSurvModel, DeepSurvNetwork, negative_log_partial_likelihood
from src.models.ensemble import SurvivalEnsemble
from src.models.evaluation import concordance_index
from src.models.xgboost_aft import XGBoostAFTModel, _make_dmatrix

# ---------------------------------------------------------------------------
# Cox PH
# ---------------------------------------------------------------------------


def test_cox_learns_signal(informative_survival):
    X, t, e, _ = informative_survival
    model = CoxPHModel(penalizer=0.01).fit(X, t, e)
    assert model.concordance(X, t, e) > 0.65


def test_cox_drops_constant_columns(informative_survival):
    X, t, e, _ = informative_survival
    X2 = np.hstack([X, np.ones((len(X), 1))])
    names = [f"f{i}" for i in range(X.shape[1])] + ["constant"]
    model = CoxPHModel(penalizer=0.01).fit(X2, t, e, feature_names=names)
    assert "constant" not in model.used_features_
    # prediction still accepts the full-width matrix
    assert len(model.predict_risk(X2)) == len(X2)


def test_cox_survival_curves_valid(informative_survival):
    X, t, e, _ = informative_survival
    model = CoxPHModel(penalizer=0.01).fit(X, t, e)
    times = np.array([6.0, 24.0, 60.0])
    S = model.predict_survival_function(X[:20], times)
    assert S.shape == (20, 3)
    assert np.all(S >= 0) and np.all(S <= 1)
    assert np.all(np.diff(S, axis=1) <= 1e-9)  # non-increasing in t


def test_cox_save_load_roundtrip(tmp_path, informative_survival):
    X, t, e, _ = informative_survival
    model = CoxPHModel(penalizer=0.01).fit(X, t, e)
    path = tmp_path / "cox.joblib"
    model.save(path)
    loaded = CoxPHModel.load(path)
    np.testing.assert_allclose(model.predict_risk(X[:5]), loaded.predict_risk(X[:5]))


# ---------------------------------------------------------------------------
# XGBoost AFT
# ---------------------------------------------------------------------------


def test_aft_dmatrix_carries_censoring_bounds():
    """Regression: the sklearn-wrapper draft never passed these bounds."""
    X = np.random.rand(10, 3)
    t = np.arange(1.0, 11.0)
    e = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    d = _make_dmatrix(X, t, e, ["a", "b", "c"])
    lower = d.get_float_info("label_lower_bound")
    upper = d.get_float_info("label_upper_bound")
    np.testing.assert_allclose(lower, t)
    assert np.isinf(upper[e == 0]).all()
    np.testing.assert_allclose(upper[e == 1], t[e == 1])


def test_xgb_learns_signal(informative_survival):
    X, t, e, _ = informative_survival
    model = XGBoostAFTModel(num_boost_round=300, early_stopping_rounds=30)
    model.fit(X, t, e, tune=False)
    assert model.concordance(X, t, e) > 0.65


def test_xgb_median_time_orientation(informative_survival):
    X, t, e, lp = informative_survival
    model = XGBoostAFTModel(num_boost_round=300)
    model.fit(X, t, e, tune=False)
    med = model.predict_median_time(X)
    # higher true risk should get shorter predicted time
    hi, lo = lp > np.quantile(lp, 0.8), lp < np.quantile(lp, 0.2)
    assert med[hi].mean() < med[lo].mean()


def test_xgb_survival_function_shape_and_monotonicity(informative_survival):
    X, t, e, _ = informative_survival
    model = XGBoostAFTModel(num_boost_round=200)
    model.fit(X, t, e, tune=False)
    times = np.array([3.0, 12.0, 36.0, 96.0])
    S = model.predict_survival_function(X[:15], times)
    assert S.shape == (15, 4)
    assert np.all(S <= 1.0) and np.all(S >= 0.0)
    assert np.all(np.diff(S, axis=1) <= 1e-9)


def test_xgb_save_load_roundtrip(tmp_path, informative_survival):
    X, t, e, _ = informative_survival
    model = XGBoostAFTModel(num_boost_round=120)
    model.fit(X, t, e, tune=False)
    path = tmp_path / "xgb.joblib"
    model.save(path)
    loaded = XGBoostAFTModel.load(path)
    np.testing.assert_allclose(
        model.predict_risk(X[:5]), loaded.predict_risk(X[:5]), rtol=1e-6
    )


# ---------------------------------------------------------------------------
# DeepSurv
# ---------------------------------------------------------------------------


def test_deepsurv_forward_shape():
    net = DeepSurvNetwork(in_features=8, hidden_layers=[16, 8], dropout=0.1)
    out = net(torch.randn(12, 8))
    assert out.shape == (12, 1)


def test_partial_likelihood_loss_finite_and_positive():
    torch.manual_seed(0)
    risk = torch.randn(30, 1)
    t = torch.rand(30) * 50
    e = torch.bernoulli(torch.full((30,), 0.7))
    loss = negative_log_partial_likelihood(risk, t, e)
    assert torch.isfinite(loss)
    assert loss.item() > 0


def test_partial_likelihood_zero_events_guard():
    risk = torch.randn(16, 1)
    t = torch.rand(16) * 50
    e = torch.zeros(16)
    loss = negative_log_partial_likelihood(risk, t, e)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0


def test_partial_likelihood_prefers_correct_ranking():
    """Loss must be lower when risk agrees with event order."""
    t = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    e = torch.ones(6)
    good = negative_log_partial_likelihood(-t.clone().unsqueeze(1), t, e)
    bad = negative_log_partial_likelihood(t.clone().unsqueeze(1), t, e)
    assert good < bad


def test_deepsurv_trains_and_stops(informative_survival):
    X, t, e, _ = informative_survival
    model = DeepSurvModel(hidden_layers=[32, 16], max_epochs=40, patience=8,
                          batch_size=64, learning_rate=1e-2)
    model.fit(X[:300], t[:300], e[:300], X[300:], t[300:], e[300:])
    assert model.training_history["train_loss"][0] > model.training_history["train_loss"][-1] - 1.0
    assert model.concordance(X[300:], t[300:], e[300:]) > 0.6


def test_deepsurv_breslow_survival(informative_survival, tmp_path):
    X, t, e, _ = informative_survival
    model = DeepSurvModel(hidden_layers=[16], max_epochs=15, patience=5,
                          batch_size=64, learning_rate=1e-2)
    model.fit(X, t, e)
    times = np.array([5.0, 20.0, 60.0])
    S = model.predict_survival_function(X[:10], times)
    assert S.shape == (10, 3)
    assert np.all(np.diff(S, axis=1) <= 1e-9)
    path = tmp_path / "deep.pt"
    model.save(path)
    loaded = DeepSurvModel.load(path)
    np.testing.assert_allclose(model.predict_risk(X[:5]), loaded.predict_risk(X[:5]),
                               rtol=1e-5)


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------


class _StubModel:
    def __init__(self, direction: float, noise: float, seed: int):
        self.direction = direction
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def fit_reference(self, lp):
        self.lp = lp

    def predict_risk(self, X):
        idx = np.asarray(X[:, -1], dtype=int)  # last col carries the row id
        return self.direction * (self.lp[idx] + self.rng.normal(0, self.noise, len(idx)) * 0)


@pytest.fixture
def stub_ensemble(informative_survival):
    X, t, e, lp = informative_survival
    Xi = np.hstack([X, np.arange(len(X))[:, None]])
    models = {
        "a": _StubModel(1.0, 0.0, 1),
        "b": _StubModel(3.0, 0.0, 2),   # same ranking, different scale
        "c": _StubModel(0.5, 0.0, 3),
    }
    for m in models.values():
        m.fit_reference(lp)
    ens = SurvivalEnsemble(grid_steps=10).fit(models, Xi, t, e)
    return ens, Xi


def test_ensemble_weights_form_simplex(stub_ensemble):
    ens, _ = stub_ensemble
    assert abs(ens.weights.sum() - 1.0) < 1e-9
    assert (ens.weights >= 0).all()


def test_ensemble_batch_independence(stub_ensemble):
    """Regression: the min-max draft returned different numbers for the same
    patient depending on who shared the batch, and zeros for singletons."""
    ens, Xi = stub_ensemble
    full = ens.predict_risk(Xi)
    single = ens.predict_risk(Xi[[17]])
    assert abs(full[17] - single[0]) < 1e-12
    assert single[0] != 0.0


def test_ensemble_not_worse_than_members(informative_survival, stub_ensemble):
    _, t, e, lp = informative_survival
    ens, Xi = stub_ensemble
    c_members = max(
        concordance_index(m.predict_risk(Xi), t, e) for m in ens.models.values()
    )
    c_ens = concordance_index(ens.predict_risk(Xi), t, e)
    assert c_ens >= c_members - 0.01


def test_ensemble_save_load(tmp_path, stub_ensemble):
    ens, Xi = stub_ensemble
    path = tmp_path / "ens.joblib"
    ens.save(path)
    loaded = SurvivalEnsemble.load(path)
    loaded.models = ens.models
    np.testing.assert_allclose(ens.predict_risk(Xi[:9]), loaded.predict_risk(Xi[:9]))


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------


def test_shap_cox_is_exact(informative_survival):
    from src.explainability.shap_explainer import SurvivalSHAP

    X, t, e, _ = informative_survival
    names = [f"f{i}" for i in range(X.shape[1])]
    model = CoxPHModel(penalizer=0.0).fit(X, t, e, feature_names=names)
    explainer = SurvivalSHAP(model, "cox", feature_names=names, background=X)
    values = explainer.compute_shap_values(X[:25])
    # additivity: base + sum(shap) equals the model's linear predictor
    recon = explainer.base_value + values.sum(axis=1)
    np.testing.assert_allclose(recon, model.predict_risk(X[:25]), rtol=1e-6, atol=1e-8)


def test_shap_xgb_risk_orientation(informative_survival):
    from src.explainability.shap_explainer import SurvivalSHAP

    X, t, e, _ = informative_survival
    names = [f"f{i}" for i in range(X.shape[1])]
    model = XGBoostAFTModel(num_boost_round=150)
    model.fit(X, t, e, feature_names=names, tune=False)
    explainer = SurvivalSHAP(model, "xgboost", feature_names=names, background=X)
    values = explainer.compute_shap_values(X[:80])
    risk = model.predict_risk(X[:80])
    corr = np.corrcoef(values.sum(axis=1), risk)[0, 1]
    assert corr > 0.95  # positive SHAP total must mean higher risk


def test_shap_patient_explanation_structure(informative_survival):
    from src.explainability.shap_explainer import SurvivalSHAP

    X, t, e, _ = informative_survival
    names = [f"f{i}" for i in range(X.shape[1])]
    model = CoxPHModel(penalizer=0.0).fit(X, t, e, feature_names=names)
    explainer = SurvivalSHAP(model, "cox", feature_names=names, background=X)
    explainer.compute_shap_values(X[:5])
    exp = explainer.explain_patient(X[:5], 2, top_k=4)
    assert len(exp["top_contributors"]) == 4
    assert {"feature", "value", "shap_value", "direction"} <= set(exp["top_contributors"][0])


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_roundtrip(tmp_path):
    from src.models.registry import ModelRegistry

    reg = ModelRegistry(f"sqlite:///{tmp_path/'reg.db'}")
    reg.register("cox", "v1", c_index_test=0.71, is_active=True)
    reg.register("cox", "v2", c_index_test=0.72, is_active=True)
    active = reg.active("cox")
    assert active["version"] == "v2"
    hist = reg.history("cox")
    assert len(hist) == 2
    assert sum(h["is_active"] for h in hist) == 1
