"""Tests for the synthetic cohort generator: the ground truth must be trustworthy."""

from __future__ import annotations

import pandas as pd

from src.data.synthetic_generator import SyntheticCancerDataset


def test_generator_reproducible():
    a = SyntheticCancerDataset(n_patients=120, seed=5)
    b = SyntheticCancerDataset(n_patients=120, seed=5)
    pa, na = a.generate()
    pb, nb = b.generate()
    pd.testing.assert_frame_equal(pa, pb)
    pd.testing.assert_frame_equal(na, nb)


def test_generator_different_seeds_differ():
    pa, _ = SyntheticCancerDataset(n_patients=120, seed=1).generate()
    pb, _ = SyntheticCancerDataset(n_patients=120, seed=2).generate()
    assert not pa["time_months"].equals(pb["time_months"])


def test_censoring_rate_near_target(cohort):
    patients, _, _ = cohort
    censoring = 1 - patients["event_observed"].mean()
    assert 0.20 < censoring < 0.42


def test_stage_marginals_match_spec(cohort):
    patients, _, _ = cohort
    dist = patients["stage"].value_counts(normalize=True)
    assert abs(dist["I"] - 0.20) < 0.07
    assert abs(dist["II"] - 0.30) < 0.07
    assert abs(dist["III"] - 0.30) < 0.07
    assert abs(dist["IV"] - 0.20) < 0.07


def test_event_rate_rises_with_stage(cohort):
    patients, _, _ = cohort
    rates = patients.groupby("stage")["event_observed"].mean()
    assert rates["I"] < rates["II"] < rates["IV"]


def test_survival_shortens_with_stage(cohort):
    patients, _, _ = cohort
    med = patients.groupby("stage")["time_months"].median()
    assert med["I"] > med["III"] > med["IV"]


def test_missingness_structure(cohort):
    patients, _, _ = cohort
    # biomarkers exist only for breast
    non_breast = patients[patients["cancer_type"] != "breast"]
    assert non_breast["er_status"].isna().all()
    # masked columns have registry-realistic holes; KPS is the classic
    # casualty and is masked hardest
    for col, hi in (("tumor_size_cm", 0.22), ("kps_score", 0.40), ("grade", 0.22)):
        rate = patients[col].isna().mean()
        assert 0.0 < rate < hi, col
    assert patients["kps_score"].isna().mean() > patients["grade"].isna().mean()


def test_treatments_confounded_by_stage(cohort):
    patients, _, _ = cohort
    surgery_by_stage = patients.groupby("stage")["treatment_surgery"].mean()
    assert surgery_by_stage["I"] > surgery_by_stage["IV"]
    chemo_by_stage = patients.groupby("stage")["treatment_chemo"].mean()
    assert chemo_by_stage["IV"] > chemo_by_stage["I"]


def test_ground_truth_is_predictive(cohort):
    from src.models.evaluation import concordance_index

    patients, _, truth = cohort
    df = patients.merge(truth, on="patient_id")
    c = concordance_index(
        df["true_log_hazard"].to_numpy(),
        df["time_months"].to_numpy(),
        df["event_observed"].to_numpy(),
    )
    assert c > 0.70  # the oracle must clearly beat chance


def test_notes_carry_signal(cohort):
    patients, notes, _ = cohort
    merged = patients.merge(notes, on="patient_id")
    stage_iv = merged[merged["stage"] == "IV"]["note_text"]
    mentions = stage_iv.str.contains("stage IV|metastatic|M1", case=False).mean()
    assert mentions > 0.6


def test_positive_times_and_binary_events(cohort):
    patients, _, _ = cohort
    assert (patients["time_months"] > 0).all()
    assert set(patients["event_observed"].unique()) <= {0, 1}
