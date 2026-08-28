"""Training pipeline entrypoint.

Orchestrates: data loading -> stratified split -> clinical feature
engineering -> NLP feature extraction -> model training (Cox, XGBoost-AFT,
DeepSurv) -> ensembling -> evaluation -> risk stratification -> artifact and
metrics persistence.

Every number the README and dashboard report is written by this pipeline into
``models/metrics.json``; nothing is typed in by hand.

Usage:
    python -m src.main generate --patients 5000 --seed 42
    python -m src.main train
    python -m src.main train --skip-nlp --no-tune     # fast smoke run
    python -m src.main predict --input new_patients.csv --output preds.csv
"""

from __future__ import annotations

import json
import time as _time
from datetime import datetime
from pathlib import Path

import click
import numpy as np
import pandas as pd
from loguru import logger

from src.config.settings import settings


@click.group()
def cli() -> None:
    """Multi-modal cancer survival prediction pipeline."""


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--patients", default=settings.n_patients, help="Cohort size.")
@click.option("--seed", default=settings.random_seed, help="Random seed.")
@click.option("--output-dir", default="data", help="Output directory.")
def generate(patients: int, seed: int, output_dir: str) -> None:
    """Generate the synthetic cohort."""
    from src.data.synthetic_generator import SyntheticCancerDataset

    ds = SyntheticCancerDataset(n_patients=patients, seed=seed)
    ds.generate()
    ds.save(Path(output_dir))


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


def _attach_notes(frame: pd.DataFrame, notes_df: pd.DataFrame) -> pd.Series:
    """Notes aligned to the frame by explicit merge on patient_id.

    Alignment by merge, never by filtered row order: the draft this replaced
    selected notes with ``isin`` and relied on the two files sharing row
    order, which happens to hold for generated data and silently misaligns
    for anything else.
    """
    merged = frame[["patient_id"]].merge(notes_df, on="patient_id", how="left")
    if merged["note_text"].isna().any():
        missing = int(merged["note_text"].isna().sum())
        logger.warning(f"{missing} patients without notes; using empty strings")
    return merged["note_text"].fillna("")


@cli.command()
@click.option("--data-dir", default="data", help="Data directory.")
@click.option("--model-dir", default="models", help="Artifact output directory.")
@click.option("--skip-nlp", is_flag=True, help="Skip NLP features entirely.")
@click.option("--nlp-backend", default="auto", help="auto | biobert | tfidf_svd")
@click.option("--tune/--no-tune", default=True, help="Optuna tuning for XGBoost.")
@click.option("--n-trials", default=settings.xgboost_n_trials, help="Optuna trials.")
def train(
    data_dir: str,
    model_dir: str,
    skip_nlp: bool,
    nlp_backend: str,
    tune: bool,
    n_trials: int,
) -> None:
    """Train all survival models end to end."""
    from src.data.data_loader import load_patients, stratified_split_frame
    from src.features.clinical_features import ClinicalFeatureEngineer
    from src.models.cox_model import CoxPHModel
    from src.models.deepsurv import DeepSurvModel
    from src.models.ensemble import SurvivalEnsemble
    from src.models.evaluation import (
        bootstrap_cindex_ci,
        model_comparison_table,
        optimal_risk_cutpoints,
        pairwise_logrank,
        risk_group_table,
        stratify_patients,
    )
    from src.models.xgboost_aft import XGBoostAFTModel

    t_start = _time.time()
    data_path, model_path = Path(data_dir), Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    version = datetime.now().strftime("v%Y%m%d_%H%M%S")
    logger.add(model_path / "train.log", level="INFO")
    logger.info(f"=== training pipeline {version} ===")

    # 1. Data ---------------------------------------------------------------
    patients = load_patients(data_path / "synthetic_patients.csv")
    train_df, val_df, test_df = stratified_split_frame(patients)
    y = {
        split: (frame["time_months"].to_numpy(), frame["event_observed"].to_numpy())
        for split, frame in (("train", train_df), ("val", val_df), ("test", test_df))
    }

    # 2. Clinical features --------------------------------------------------
    fe = ClinicalFeatureEngineer().fit(train_df)
    X_clin = {
        "train": fe.transform(train_df),
        "val": fe.transform(val_df),
        "test": fe.transform(test_df),
    }
    feature_names = fe.get_feature_names_out()
    fe.save(model_path / "feature_engineer.joblib")

    # 3. NLP features -------------------------------------------------------
    nlp_meta: dict[str, object] = {"enabled": False}
    X_full = dict(X_clin)
    if not skip_nlp:
        from src.features.nlp_features import ClinicalNLPFeatures

        notes_df = pd.read_csv(data_path / "synthetic_notes.csv")
        notes = {
            "train": _attach_notes(train_df, notes_df),
            "val": _attach_notes(val_df, notes_df),
            "test": _attach_notes(test_df, notes_df),
        }
        nlp = ClinicalNLPFeatures(backend=nlp_backend)
        nlp.fit(notes["train"])
        X_nlp = {s: nlp.transform(notes[s]) for s in ("train", "val", "test")}
        X_full = {s: np.hstack([X_clin[s], X_nlp[s]]) for s in X_clin}
        feature_names = feature_names + nlp.get_feature_names()
        nlp.save(model_path / "nlp_features.joblib")
        nlp_meta = {
            "enabled": True,
            "backend": nlp.backend_used_,
            "n_features": X_nlp["train"].shape[1],
            "pca_explained_variance": round(nlp.explained_variance, 4),
        }
    logger.info(f"Feature matrix: {X_full['train'].shape[1]} columns")

    # 4. Models -------------------------------------------------------------
    cox = CoxPHModel(penalizer=0.05)
    cox.fit(X_full["train"], *y["train"], feature_names=feature_names)
    cox.save(model_path / "cox_model.joblib")

    xgb_model = XGBoostAFTModel()
    xgb_model.fit(
        X_full["train"], *y["train"],
        X_val=X_full["val"], time_val=y["val"][0], event_val=y["val"][1],
        feature_names=feature_names, tune=tune, n_trials=n_trials,
    )
    xgb_model.save(model_path / "xgboost_aft.joblib")

    deep = DeepSurvModel()
    deep.fit(
        X_full["train"], *y["train"],
        X_val=X_full["val"], time_val=y["val"][0], event_val=y["val"][1],
    )
    # Post-hoc temperature scaling: keeps the ranking, fixes the absolute
    # survival curves (see DeepSurvModel.calibrate_temperature).
    deep_temperature = deep.calibrate_temperature(
        X_full["train"], *y["train"],
        X_full["val"], y["val"][0], y["val"][1],
    )
    deep.save(model_path / "deepsurv.pt")

    members = {"cox": cox, "xgboost": xgb_model, "deepsurv": deep}
    ensemble = SurvivalEnsemble().fit(members, X_full["val"], *y["val"])
    ensemble.save(model_path / "ensemble.joblib")

    # 5. Multi-modal ablation ----------------------------------------------
    # Same model class, same split, clinical-only vs clinical+notes, so the
    # value of the text stream is a measured number instead of a claim.
    ablation: dict[str, dict[str, float]] = {}
    if nlp_meta.get("enabled"):
        cox_clin = CoxPHModel(penalizer=0.05).fit(
            X_clin["train"], *y["train"],
            feature_names=fe.get_feature_names_out(),
        )
        xgb_clin = XGBoostAFTModel().fit(
            X_clin["train"], *y["train"],
            X_val=X_clin["val"], time_val=y["val"][0], event_val=y["val"][1],
            feature_names=fe.get_feature_names_out(), tune=False,
        )
        ablation = {
            "cox": {
                "clinical_only": round(cox_clin.concordance(X_clin["test"], *y["test"]), 4),
                "with_notes": round(cox.concordance(X_full["test"], *y["test"]), 4),
            },
            "xgboost_untuned": {
                "clinical_only": round(xgb_clin.concordance(X_clin["test"], *y["test"]), 4),
            },
        }
        xgb_full_untuned = XGBoostAFTModel().fit(
            X_full["train"], *y["train"],
            X_val=X_full["val"], time_val=y["val"][0], event_val=y["val"][1],
            feature_names=feature_names, tune=False,
        )
        ablation["xgboost_untuned"]["with_notes"] = round(
            xgb_full_untuned.concordance(X_full["test"], *y["test"]), 4
        )

    # 6. Evaluation ---------------------------------------------------------
    all_models = {**members, "ensemble": ensemble}
    comparison = model_comparison_table(all_models, X_full["test"], *y["test"])
    comparison.to_csv(model_path / "comparison.csv")
    logger.info(f"\n{comparison}")

    cindex_ci = {
        name: dict(zip(("point", "lo", "hi"),
                       (round(v, 4) for v in bootstrap_cindex_ci(
                           np.asarray(m.predict_risk(X_full["test"])).ravel(),
                           *y["test"])), strict=False))
        for name, m in all_models.items()
    }

    # Schoenfeld residuals are defined against the fitting data
    ph_check = cox.check_assumptions(X_full["train"], *y["train"])

    # 7. Risk stratification (cutpoints chosen on val, applied to test) -----
    risk_val = ensemble.predict_risk(X_full["val"])
    cutpoints = optimal_risk_cutpoints(risk_val, *y["val"], n_groups=settings.n_risk_groups)
    risk_test = ensemble.predict_risk(X_full["test"])
    groups_test = stratify_patients(risk_test, cutpoints)
    group_labels = ["Low risk", "Intermediate risk", "High risk"][: settings.n_risk_groups]
    strat_table = risk_group_table(*y["test"], groups_test, group_labels)
    logrank = pairwise_logrank(*y["test"], groups_test)
    logger.info(f"\n{strat_table}\nlog-rank: {logrank}")

    # 8. Persist predictions and metrics ------------------------------------
    pred_rows = []
    for split, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        risks = {name: np.asarray(m.predict_risk(X_full[split])).ravel()
                 for name, m in all_models.items()}
        block = pd.DataFrame({
            "patient_id": frame["patient_id"].values,
            "split": split,
            "time_months": y[split][0],
            "event_observed": y[split][1],
            **{f"risk_{k}": v for k, v in risks.items()},
        })
        block["risk_group"] = stratify_patients(risks["ensemble"], cutpoints)
        pred_rows.append(block)
    predictions = pd.concat(pred_rows, ignore_index=True)
    predictions.to_csv(model_path / "predictions.csv", index=False)

    history_path = model_path / "training_history.json"
    history_path.write_text(json.dumps(deep.training_history))

    metrics = {
        "version": version,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "runtime_seconds": round(_time.time() - t_start, 1),
        "n_patients": int(len(patients)),
        "splits": {s: int(len(f)) for s, f in
                   (("train", train_df), ("val", val_df), ("test", test_df))},
        "event_rate": round(float(patients["event_observed"].mean()), 4),
        "n_features": int(X_full["train"].shape[1]),
        "nlp": nlp_meta,
        "test_c_index": {k: round(float(v.concordance(X_full["test"], *y["test"])), 4)
                         for k, v in all_models.items()},
        "test_c_index_ci": cindex_ci,
        "comparison_table": json.loads(comparison.reset_index().to_json(orient="records")),
        "xgb_distribution_comparison": xgb_model.distribution_comparison_,
        "xgb_best_params": xgb_model.best_params,
        "ensemble_weights": dict(zip(ensemble.model_names,
                                     [round(float(w), 4) for w in ensemble.weights], strict=False)),
        "ensemble_val_c_index": round(ensemble.val_c_index, 4),
        "ablation": ablation,
        "risk_cutpoints": [round(float(c), 6) for c in cutpoints],
        "risk_groups": json.loads(strat_table.to_json(orient="records")),
        "logrank": {k: (round(v, 6) if v > 1e-6 else v) for k, v in logrank.items()},
        "ph_check": json.loads(ph_check.to_json(orient="records")),
        "deepsurv_epochs": len(deep.training_history["train_loss"]),
        "deepsurv_temperature": round(deep_temperature, 3),
    }
    (model_path / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info(f"Wrote {model_path/'metrics.json'} ({metrics['runtime_seconds']}s total)")

    # 9. Registry (best effort) ---------------------------------------------
    try:
        from src.models.registry import ModelRegistry

        reg = ModelRegistry()
        for name in all_models:
            reg.register(
                model_name=name,
                version=version,
                c_index_test=metrics["test_c_index"][name],
                parameters=xgb_model.best_params if name == "xgboost" else None,
                artifact_path=str(model_path),
                is_active=True,
            )
        logger.info(f"Registered {len(all_models)} models in registry ({reg.url_summary})")
    except Exception as exc:  # registry must never break training
        logger.warning(f"Model registry unavailable: {exc}")


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--input", "input_path", required=True, help="CSV of raw patient rows.")
@click.option("--output", "output_path", required=True, help="Destination CSV.")
@click.option("--model-dir", default="models", help="Trained artifact directory.")
def predict(input_path: str, output_path: str, model_dir: str) -> None:
    """Batch prediction: ensemble risk, group, and survival at the horizons."""
    from src.api.service import PredictionService

    service = PredictionService(Path(model_dir))
    df = pd.read_csv(input_path)
    out = service.predict_frame(df)
    out.to_csv(output_path, index=False)
    logger.info(f"Wrote predictions for {len(out)} patients to {output_path}")


if __name__ == "__main__":
    cli()
