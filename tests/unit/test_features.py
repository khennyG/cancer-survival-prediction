"""Tests for feature engineering: schema stability is the contract."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.data_loader import load_patients, stratified_split_frame
from src.features.nlp_features import ClinicalNLPFeatures, extract_entities


def test_no_nan_output(engineered):
    assert not np.isnan(engineered["X_train"]).any()
    assert not np.isnan(engineered["X_test"]).any()


def test_schema_identical_across_frames(engineered):
    assert engineered["X_train"].shape[1] == engineered["X_test"].shape[1]
    assert len(engineered["names"]) == engineered["X_train"].shape[1]


def test_single_row_matches_batch(engineered):
    """The API sends one patient at a time; the row must transform identically."""
    fe = engineered["fe"]
    frame = engineered["test_frame"]
    batch = fe.transform(frame)
    single = fe.transform(frame.iloc[[7]])
    np.testing.assert_allclose(single[0], batch[7])


def test_missing_indicators_fire(engineered):
    names = engineered["names"]
    frame = engineered["test_frame"].copy()
    frame.loc[frame.index[0], "kps_score"] = np.nan
    X = engineered["fe"].transform(frame)
    j = names.index("kps_score_missing")
    assert X[0, j] == 1.0


def test_indicator_columns_exist_even_without_missingness(engineered):
    """The contract emits indicators regardless of the data seen (the draft
    this replaced only emitted them when NaNs happened to be present)."""
    fe = engineered["fe"]
    complete = engineered["test_frame"].dropna(subset=["kps_score", "tumor_size_cm"])
    X = fe.transform(complete)
    assert X.shape[1] == len(fe.get_feature_names_out())


def test_unseen_category_does_not_crash(engineered):
    frame = engineered["test_frame"].copy()
    frame.loc[frame.index[0], "cancer_type"] = "unknown_type"
    X = engineered["fe"].transform(frame)
    onehots = [i for i, n in enumerate(engineered["names"]) if n.startswith("cancer_type_")]
    assert X[0, onehots].sum() == 0.0


def test_loader_rejects_bad_times(tmp_path):
    bad = pd.DataFrame({"time_months": [3.0, -1.0], "event_observed": [1, 0]})
    p = tmp_path / "bad.csv"
    bad.to_csv(p, index=False)
    try:
        load_patients(p)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_loader_drops_ground_truth_columns(tmp_path, cohort):
    patients, _, truth = cohort
    merged = patients.merge(truth, on="patient_id")
    p = tmp_path / "leaky.csv"
    merged.to_csv(p, index=False)
    df = load_patients(p)
    assert "true_log_hazard" not in df.columns
    assert "frailty" not in df.columns


def test_split_preserves_event_ratio(cohort):
    patients, _, _ = cohort
    tr, va, te = stratified_split_frame(patients, seed=1)
    overall = patients["event_observed"].mean()
    for part in (tr, va, te):
        assert abs(part["event_observed"].mean() - overall) < 0.03
    ids = set(tr.patient_id) | set(va.patient_id) | set(te.patient_id)
    assert len(ids) == len(patients)


def test_nlp_tfidf_backend(cohort):
    _, notes, _ = cohort
    texts = notes["note_text"].tolist()
    nlp = ClinicalNLPFeatures(backend="tfidf_svd", n_components=20)
    nlp.fit(texts[:300])
    X = nlp.transform(texts[300:360])
    assert X.shape == (60, 20 + 15)
    assert nlp.backend_used_ == "tfidf_svd"
    assert not np.isnan(X).any()


def test_nlp_roundtrip_save_load(tmp_path, cohort):
    _, notes, _ = cohort
    texts = notes["note_text"].tolist()[:200]
    nlp = ClinicalNLPFeatures(backend="tfidf_svd", n_components=8)
    nlp.fit(texts)
    a = nlp.transform(texts[:5])
    path = tmp_path / "nlp.joblib"
    nlp.save(path)
    loaded = ClinicalNLPFeatures.load(path)
    b = loaded.transform(texts[:5])
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_entity_extraction_stage_and_margins():
    note = (
        "Extent of disease: AJCC stage III. Operative findings: sigmoid colectomy; "
        "margins involved by carcinoma. ECOG performance status 2."
    )
    feats = dict(zip(
        ["stage", "m1", "grade", "margin_pos", "margin_neg", "surgery", "chemo",
         "radiation", "er_pos", "er_neg", "her2_pos", "kps", "palliative",
         "decline", "robust"],
        extract_entities(note), strict=False,
    ))
    assert feats["stage"] == 3.0
    assert feats["margin_pos"] == 1.0
    assert feats["margin_neg"] == 0.0
    assert feats["surgery"] == 1.0
    assert abs(feats["kps"] - 0.65) < 1e-9


def test_entity_extraction_biomarkers():
    note = "Receptor profile: ER-positive, HER2-non-amplified. Karnofsky performance status 90."
    vals = extract_entities(note)
    names = ["stage", "m1", "grade", "margin_pos", "margin_neg", "surgery", "chemo",
             "radiation", "er_pos", "er_neg", "her2_pos", "kps", "palliative",
             "decline", "robust"]
    feats = dict(zip(names, vals, strict=False))
    assert feats["er_pos"] == 1.0
    assert feats["her2_pos"] == 0.0
    assert abs(feats["kps"] - 0.9) < 1e-9
