"""Clinical feature engineering with a stable, data-independent schema.

sklearn-style fit/transform over the raw patient table. The output schema is a
fixed contract decided at class definition time, not discovered from whichever
split happens to be passed in: missingness indicators exist for every
imputable column whether or not that particular frame contains NaNs. (The
draft this replaced emitted indicator columns conditionally, which meant train
and test could produce different matrices.)

Pipeline:
    1. Imputation: median for continuous, mode for ordinal/categorical,
       zero for biomarkers, always paired with missingness indicators.
    2. Encoding: ordinal for stage/grade, one-hot for cancer_type,
       passthrough binaries.
    3. Scaling: StandardScaler over continuous columns and continuous
       interactions. Ordinals stay in natural units (a coefficient then
       reads "per stage step").
    4. Interactions: stage x grade, age x Charlson, treatment pairs.
    5. Derived buckets: age groups, comorbidity burden.

References:
    - Harrell (2015). Regression Modeling Strategies. (missingness indicators,
      spending degrees of freedom deliberately)
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

_STAGE_MAP = {"I": 1.0, "II": 2.0, "III": 3.0, "IV": 4.0}

# The imputation contract: every column here always gets an indicator.
_IMPUTE_MEDIAN = ["age_at_diagnosis", "tumor_size_cm", "lymph_nodes_positive",
                  "kps_score", "charlson_index"]
_IMPUTE_MODE = ["stage", "grade"]
_IMPUTE_ZERO = ["er_status", "her2_status"]

_BINARY = ["sex", "margin_status", "er_status", "her2_status",
           "treatment_surgery", "treatment_chemo", "treatment_radiation"]

_CONTINUOUS_SCALED = ["age_at_diagnosis", "tumor_size_cm", "lymph_nodes_positive",
                      "kps_score", "charlson_index",
                      "stage_x_grade", "age_x_charlson"]


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transforms the raw patient table into the model feature matrix.

    Attributes:
        medians_: Fitted medians for continuous imputation.
        modes_: Fitted modes for ordinal/categorical imputation.
        scaler_: Fitted StandardScaler over continuous columns.
        cancer_types_: One-hot categories, fixed at fit time.
        feature_names_: Output column names, in emission order.
    """

    def __init__(self) -> None:
        self.medians_: dict[str, float] | None = None
        self.modes_: dict[str, object] | None = None
        self.scaler_: StandardScaler | None = None
        self.cancer_types_: list[str] | None = None
        self.feature_names_: list[str] | None = None

    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> ClinicalFeatureEngineer:
        """Learn imputation statistics, categories, and scaling from train data."""
        logger.info(f"Fitting ClinicalFeatureEngineer on {len(X)} patients")
        self.medians_ = {c: float(X[c].median()) for c in _IMPUTE_MEDIAN if c in X.columns}
        self.modes_ = {c: X[c].mode(dropna=True).iloc[0] for c in _IMPUTE_MODE if c in X.columns}
        self.cancer_types_ = sorted(X["cancer_type"].dropna().unique().tolist())

        assembled = self._assemble(X)
        cont = [c for c in _CONTINUOUS_SCALED if c in assembled.columns]
        self.scaler_ = StandardScaler().fit(assembled[cont].to_numpy())

        self.feature_names_ = list(assembled.columns)
        logger.info(f"Feature schema: {len(self.feature_names_)} columns")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Emit the feature matrix with the exact schema learned at fit."""
        if self.feature_names_ is None:
            raise RuntimeError("ClinicalFeatureEngineer must be fitted before transform")
        assembled = self._assemble(X)
        cont = [c for c in _CONTINUOUS_SCALED if c in assembled.columns]
        assembled[cont] = self.scaler_.transform(assembled[cont].to_numpy())
        # Enforce the fitted schema exactly, in order.
        assembled = assembled.reindex(columns=self.feature_names_, fill_value=0.0)
        out = assembled.to_numpy(dtype=np.float64)
        if np.isnan(out).any():
            bad = [c for c in assembled.columns if assembled[c].isna().any()]
            raise ValueError(f"NaNs survived feature engineering in: {bad}")
        return out

    def get_feature_names_out(self) -> list[str]:
        return list(self.feature_names_ or [])

    # ------------------------------------------------------------------

    def _assemble(self, X: pd.DataFrame) -> pd.DataFrame:
        """Impute, encode, interact, and bucket. Unscaled."""
        df = X.copy()
        parts: dict[str, np.ndarray] = {}

        # Missingness indicators come from the contract, not the data.
        for col in _IMPUTE_MEDIAN + _IMPUTE_MODE + _IMPUTE_ZERO:
            present = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
            parts[f"{col}_missing"] = present.isna().to_numpy(dtype=float)

        # Impute
        for col, med in (self.medians_ or {}).items():
            df[col] = df[col].fillna(med) if col in df.columns else med
        for col, mode in (self.modes_ or {}).items():
            df[col] = df[col].fillna(mode) if col in df.columns else mode
        for col in _IMPUTE_ZERO:
            df[col] = df[col].fillna(0.0) if col in df.columns else 0.0

        # Ordinal encodings in natural units
        stage_ord = df["stage"].map(_STAGE_MAP).astype(float)
        stage_ord = stage_ord.fillna(_STAGE_MAP.get(str(self.modes_.get("stage", "II")), 2.0))
        grade_ord = pd.to_numeric(df["grade"], errors="coerce").clip(1, 4)
        grade_ord = grade_ord.fillna(float(self.modes_.get("grade", 2)))
        parts["stage_ordinal"] = stage_ord.to_numpy()
        parts["grade_ordinal"] = grade_ord.to_numpy()

        # Continuous (raw here; scaled centrally in transform)
        for col in _IMPUTE_MEDIAN:
            parts[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)

        # Binaries
        for col in _BINARY:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df.columns else pd.Series(0.0, index=df.index)
            parts[col] = vals.to_numpy(dtype=float)

        # One-hot cancer type over categories fixed at fit
        for cat in self.cancer_types_ or []:
            parts[f"cancer_type_{cat}"] = (df["cancer_type"] == cat).to_numpy(dtype=float)

        # Interactions (natural units; the products get scaled)
        parts["stage_x_grade"] = parts["stage_ordinal"] * parts["grade_ordinal"]
        parts["age_x_charlson"] = parts["age_at_diagnosis"] * parts["charlson_index"]
        parts["tx_surgery_chemo"] = parts["treatment_surgery"] * parts["treatment_chemo"]
        parts["tx_chemo_radiation"] = parts["treatment_chemo"] * parts["treatment_radiation"]
        parts["tx_trimodal"] = (
            parts["treatment_surgery"] * parts["treatment_chemo"] * parts["treatment_radiation"]
        )

        # Derived buckets
        age = parts["age_at_diagnosis"]
        parts["age_under_45"] = (age < 45).astype(float)
        parts["age_45_64"] = ((age >= 45) & (age < 65)).astype(float)
        parts["age_65_74"] = ((age >= 65) & (age < 75)).astype(float)
        parts["age_75_plus"] = (age >= 75).astype(float)
        cci = parts["charlson_index"]
        parts["comorbidity_none"] = (cci == 0).astype(float)
        parts["comorbidity_mild"] = ((cci >= 1) & (cci <= 2)).astype(float)
        parts["comorbidity_severe"] = (cci >= 3).astype(float)

        assembled = pd.DataFrame(parts, index=df.index)
        return assembled

    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Saved ClinicalFeatureEngineer to {path}")

    @classmethod
    def load(cls, path: str | Path) -> ClinicalFeatureEngineer:
        obj = joblib.load(path)
        logger.info(f"Loaded ClinicalFeatureEngineer from {path}")
        return obj
