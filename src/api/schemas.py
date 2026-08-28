"""Pydantic schemas for the prediction API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PatientFeatures(BaseModel):
    """Raw patient features, in the same units as the training table.

    Optional fields may be omitted; the pipeline imputes them exactly as it
    did at training time (median/mode plus a missingness indicator), so an
    incomplete referral is a first-class input, not an error.
    """

    age_at_diagnosis: float = Field(ge=18, le=100, description="Years")
    sex: int = Field(ge=0, le=1, description="0 = female, 1 = male")
    cancer_type: str = Field(description="breast | lung | colorectal | prostate | pancreatic")
    stage: str = Field(description="I, II, III, or IV")
    grade: int | None = Field(default=None, ge=1, le=4)
    tumor_size_cm: float | None = Field(default=None, ge=0, le=30)
    lymph_nodes_positive: int | None = Field(default=None, ge=0, le=60)
    margin_status: int = Field(default=0, ge=0, le=1)
    er_status: int | None = Field(default=None, ge=0, le=1)
    her2_status: int | None = Field(default=None, ge=0, le=1)
    kps_score: int | None = Field(default=None, ge=0, le=100)
    charlson_index: int | None = Field(default=None, ge=0, le=15)
    treatment_surgery: int = Field(default=0, ge=0, le=1)
    treatment_chemo: int = Field(default=0, ge=0, le=1)
    treatment_radiation: int = Field(default=0, ge=0, le=1)
    note_text: str | None = Field(
        default=None,
        description="Free-text clinical note; adds the BioBERT feature stream",
        max_length=20000,
    )


class Contribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str


class Explanation(BaseModel):
    base_value: float
    explainer: str | None
    top_contributors: list[Contribution]


class SurvivalCurve(BaseModel):
    months: list[float]
    survival: list[float]


class SurvivalPrediction(BaseModel):
    risk_score: float = Field(description="Ensemble risk in (0,1); also a cohort percentile")
    risk_percentile: float
    risk_group: str
    survival: dict[str, float] = Field(description="S(t) at 12/36/60 months")
    survival_curve: SurvivalCurve
    model_risks: dict[str, float]
    explanation: Explanation | None = None


class BatchRequest(BaseModel):
    patients: list[PatientFeatures] = Field(max_length=500)
    explain: bool = False


class BatchResponse(BaseModel):
    predictions: list[SurvivalPrediction]
    count: int


class ModelInfo(BaseModel):
    version: str
    trained_at: str
    n_patients: int
    n_features: int
    event_rate: float
    test_c_index: dict[str, float]
    ensemble_weights: dict[str, float]
    nlp: dict
    risk_cutpoints: list[float]
    features: list[str]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    version: str | None
    timestamp: str
