"""Shared prediction service: one place that knows how to load artifacts.

The API, the dashboard, the batch CLI, and the figure renderers all need the
same sequence: load transformers and models, build the exact training-time
feature matrix from raw patient rows (clinical plus optional note text), and
produce risk, group, survival curves, and SHAP explanations. Centralizing it
here means a feature-schema change cannot silently diverge between surfaces.

Patients without a note get the neutral text representation: zero on every
PCA component (PCA is mean-centered, so zero IS the average note) and the
concept extractor's defaults. That choice is explicit here rather than an
accident of NaN handling.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from src.config.settings import settings
from src.features.clinical_features import ClinicalFeatureEngineer
from src.models.cox_model import CoxPHModel
from src.models.deepsurv import DeepSurvModel
from src.models.ensemble import SurvivalEnsemble
from src.models.evaluation import stratify_patients
from src.models.xgboost_aft import XGBoostAFTModel

RISK_LABELS = ["low", "intermediate", "high"]


class PredictionService:
    """Loads trained artifacts once and serves every prediction surface."""

    def __init__(self, model_dir: str | Path = "models", data_dir: str | Path = "data") -> None:
        self.model_dir = Path(model_dir)
        self.data_dir = Path(data_dir)

        self.fe = ClinicalFeatureEngineer.load(self.model_dir / "feature_engineer.joblib")
        self.metrics = json.loads((self.model_dir / "metrics.json").read_text())

        self.nlp = None
        nlp_path = self.model_dir / "nlp_features.joblib"
        if nlp_path.exists() and self.metrics.get("nlp", {}).get("enabled"):
            from src.features.nlp_features import ClinicalNLPFeatures

            self.nlp = ClinicalNLPFeatures.load(nlp_path)

        self.models: dict[str, object] = {
            "cox": CoxPHModel.load(self.model_dir / "cox_model.joblib"),
            "xgboost": XGBoostAFTModel.load(self.model_dir / "xgboost_aft.joblib"),
            "deepsurv": DeepSurvModel.load(self.model_dir / "deepsurv.pt"),
        }
        self.ensemble = SurvivalEnsemble.load(self.model_dir / "ensemble.joblib")
        self.ensemble.models = self.models

        self.feature_names: list[str] = list(self.fe.get_feature_names_out())
        if self.nlp is not None:
            self.feature_names += self.nlp.get_feature_names()
        self.cutpoints: list[float] = list(self.metrics.get("risk_cutpoints", []))
        self._shap = None
        logger.info(
            f"PredictionService ready: {len(self.feature_names)} features, "
            f"nlp={'on' if self.nlp else 'off'}"
        )

    # ------------------------------------------------------------------
    # Feature assembly
    # ------------------------------------------------------------------

    def _neutral_nlp_block(self, n: int) -> np.ndarray:
        from src.features.nlp_features import ENTITY_FEATURE_NAMES

        n_pc = self.nlp.pca.n_components_
        block = np.zeros((n, n_pc + len(ENTITY_FEATURE_NAMES)))
        block[:, n_pc + ENTITY_FEATURE_NAMES.index("nlp_kps_norm")] = 0.5
        return block

    def transform(
        self, frame: pd.DataFrame, notes: pd.Series | None = None
    ) -> np.ndarray:
        """Raw rows (+ optional notes) to the model feature matrix."""
        X = self.fe.transform(frame)
        if self.nlp is None:
            return X
        if notes is None and "note_text" in frame.columns:
            notes = frame["note_text"]
        if notes is None:
            block = self._neutral_nlp_block(len(frame))
        else:
            texts = notes.fillna("").astype(str)
            has_text = texts.str.strip().str.len() > 0
            block = self._neutral_nlp_block(len(frame))
            if has_text.any():
                block[has_text.to_numpy()] = self.nlp.transform(texts[has_text])
        return np.hstack([X, block])

    def matrix_for_split(
        self, split: str, sample: int | None = None
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Feature matrix and raw frame for a stored split (test/val/train)."""
        pred = pd.read_csv(self.model_dir / "predictions.csv")
        ids = pred.loc[pred["split"] == split, "patient_id"]
        patients = pd.read_csv(self.data_dir / "synthetic_patients.csv")
        frame = patients[patients["patient_id"].isin(ids)].reset_index(drop=True)
        # preserve the split's stored order so rows align with predictions.csv
        frame = (
            ids.to_frame().merge(frame, on="patient_id", how="left").reset_index(drop=True)
        )
        if sample:
            frame = frame.sample(n=min(sample, len(frame)), random_state=settings.random_seed)
            frame = frame.reset_index(drop=True)
        notes = None
        notes_path = self.data_dir / "synthetic_notes.csv"
        if self.nlp is not None and notes_path.exists():
            notes_df = pd.read_csv(notes_path)
            notes = (
                frame[["patient_id"]]
                .merge(notes_df, on="patient_id", how="left")["note_text"]
            )
        return self.transform(frame, notes), frame

    # ------------------------------------------------------------------
    # Prediction surfaces
    # ------------------------------------------------------------------

    def ensemble_survival(self, X: np.ndarray, times: np.ndarray) -> np.ndarray:
        return self.ensemble.predict_survival_function(X, np.asarray(times, dtype=float))

    def risk_group(self, risk: np.ndarray) -> np.ndarray:
        return stratify_patients(np.asarray(risk, dtype=float), self.cutpoints)

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Batch predictions for raw rows: risks, group, survival horizons."""
        X = self.transform(frame)
        out = frame[["patient_id"]].copy() if "patient_id" in frame.columns else pd.DataFrame(index=frame.index)
        for name, model in self.models.items():
            out[f"risk_{name}"] = np.asarray(model.predict_risk(X)).ravel()
        risk = self.ensemble.predict_risk(X)
        out["risk_ensemble"] = risk
        out["risk_group"] = [RISK_LABELS[g] for g in self.risk_group(risk)]
        surv = self.ensemble_survival(X, np.asarray(settings.eval_horizons))
        for j, h in enumerate(settings.eval_horizons):
            out[f"survival_{int(h)}m"] = surv[:, j].round(4)
        return out

    def _shap_explainer(self):
        if self._shap is None:
            from src.explainability.shap_explainer import SurvivalSHAP

            X_bg, _ = self.matrix_for_split("train", sample=300)
            self._shap = SurvivalSHAP(
                self.models["xgboost"], "xgboost",
                feature_names=self.feature_names, background=X_bg,
            )
        return self._shap

    def predict_one(
        self, features: dict, note_text: str | None = None, explain: bool = True
    ) -> dict:
        """Full payload for a single patient (the API's /predict)."""
        frame = pd.DataFrame([features])
        notes = pd.Series([note_text or ""])
        X = self.transform(frame, notes)
        risk = float(self.ensemble.predict_risk(X)[0])
        group = int(self.risk_group(np.array([risk]))[0])

        grid = np.linspace(1, 96, 60)
        curve = self.ensemble_survival(X, grid)[0]
        horizons = self.ensemble_survival(X, np.asarray(settings.eval_horizons))[0]

        payload = {
            "risk_score": round(risk, 4),
            "risk_percentile": round(risk * 100, 1),  # ensemble risk IS a percentile
            "risk_group": RISK_LABELS[group],
            "survival": {
                f"{int(h)}m": round(float(s), 4)
                for h, s in zip(settings.eval_horizons, horizons, strict=False)
            },
            "survival_curve": {
                "months": [round(float(g), 1) for g in grid],
                "survival": [round(float(s), 4) for s in curve],
            },
            "model_risks": {
                name: round(float(m.predict_risk(X)[0]), 4)
                for name, m in self.models.items()
            },
        }
        if explain:
            explainer = self._shap_explainer()
            explainer.compute_shap_values(X)
            exp = explainer.explain_patient(X, 0)
            payload["explanation"] = {
                "base_value": round(exp["base_value"], 4),
                "explainer": exp["explainer"],
                "top_contributors": [
                    {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}
                    for c in exp["top_contributors"]
                ],
            }
        return payload


@lru_cache(maxsize=1)
def get_service() -> PredictionService:
    """Process-wide singleton used by the API and dashboard."""
    return PredictionService(settings.model_dir, settings.data_dir)
