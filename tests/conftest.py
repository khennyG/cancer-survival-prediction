"""Shared fixtures: a small generated cohort and engineered matrices.

Session-scoped so the whole suite pays the generation cost once. NLP uses
the deterministic tfidf_svd backend; BioBERT never downloads in tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.synthetic_generator import SyntheticCancerDataset
from src.features.clinical_features import ClinicalFeatureEngineer


@pytest.fixture(scope="session")
def cohort():
    ds = SyntheticCancerDataset(n_patients=500, seed=11)
    patients, notes = ds.generate()
    return patients, notes, ds.truth_df


@pytest.fixture(scope="session")
def engineered(cohort):
    patients, _, _ = cohort
    train = patients.iloc[:350].reset_index(drop=True)
    test = patients.iloc[350:].reset_index(drop=True)
    fe = ClinicalFeatureEngineer().fit(train)
    return {
        "fe": fe,
        "X_train": fe.transform(train),
        "X_test": fe.transform(test),
        "names": fe.get_feature_names_out(),
        "t_train": train["time_months"].to_numpy(),
        "e_train": train["event_observed"].to_numpy(),
        "t_test": test["time_months"].to_numpy(),
        "e_test": test["event_observed"].to_numpy(),
        "train_frame": train,
        "test_frame": test,
    }


@pytest.fixture(scope="session")
def informative_survival():
    """Synthetic data with a known risk driver, for model sanity checks."""
    rng = np.random.default_rng(3)
    n = 400
    X = rng.standard_normal((n, 6))
    lp = 0.9 * X[:, 0] + 0.5 * X[:, 1]
    u = rng.uniform(1e-6, 1, n)
    t = (-np.log(u) / (0.02 * np.exp(lp))) ** (1 / 1.3)
    c = rng.uniform(10, 120, n)
    time = np.minimum(t, c)
    event = (t <= c).astype(int)
    return X, time.astype(float), event, lp
