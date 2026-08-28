"""FastAPI prediction service.

Endpoints:
    GET  /health          liveness + model status
    GET  /model/info      training metadata and test metrics
    POST /predict         one patient -> risk, group, survival curve, SHAP
    POST /predict/batch   up to 500 patients

Models load once at startup through the shared PredictionService, the same
code path the dashboard and batch CLI use. Every response field is computed
by the trained pipeline; the API layer only shapes JSON.

Run:
    uvicorn src.api.main:app --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from loguru import logger

from src.api.schemas import (
    BatchRequest,
    BatchResponse,
    HealthResponse,
    ModelInfo,
    PatientFeatures,
    SurvivalPrediction,
)

_state: dict = {"service": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        from src.api.service import get_service

        _state["service"] = get_service()
        logger.info("API ready")
    except Exception as exc:
        logger.error(f"Could not load models: {exc}. Train first: make train")
        _state["service"] = None
    yield
    _state["service"] = None


app = FastAPI(
    title="Cancer Survival Prediction API",
    description=(
        "Multi-modal survival analysis: Cox PH, XGBoost-AFT, and DeepSurv over "
        "structured clinical features plus BioBERT-embedded notes, combined by a "
        "validation-optimized ensemble, with SHAP explanations per prediction."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _service():
    if _state["service"] is None:
        raise HTTPException(503, "models not loaded; run the training pipeline first")
    return _state["service"]


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    svc = _state["service"]
    return HealthResponse(
        status="ok",
        models_loaded=svc is not None,
        version=svc.metrics.get("version") if svc else None,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


@app.get("/model/info", response_model=ModelInfo)
async def model_info() -> ModelInfo:
    svc = _service()
    m = svc.metrics
    return ModelInfo(
        version=m["version"],
        trained_at=m["trained_at"],
        n_patients=m["n_patients"],
        n_features=m["n_features"],
        event_rate=m["event_rate"],
        test_c_index=m["test_c_index"],
        ensemble_weights=m["ensemble_weights"],
        nlp=m["nlp"],
        risk_cutpoints=m["risk_cutpoints"],
        features=svc.feature_names,
    )


@app.post("/predict", response_model=SurvivalPrediction)
async def predict(patient: PatientFeatures) -> SurvivalPrediction:
    svc = _service()
    data = patient.model_dump()
    note = data.pop("note_text", None)
    try:
        payload = svc.predict_one(data, note_text=note, explain=True)
    except Exception as exc:
        logger.exception("prediction failed")
        raise HTTPException(422, f"prediction failed: {exc}") from exc
    return SurvivalPrediction(**payload)


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(request: BatchRequest) -> BatchResponse:
    svc = _service()
    preds = []
    for patient in request.patients:
        data = patient.model_dump()
        note = data.pop("note_text", None)
        preds.append(
            SurvivalPrediction(
                **svc.predict_one(data, note_text=note, explain=request.explain)
            )
        )
    return BatchResponse(predictions=preds, count=len(preds))
