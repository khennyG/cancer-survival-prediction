"""Data loading and stratified splitting for survival datasets.

Two levels of API:

- Frame level (what the pipeline uses): ``load_patients`` returns a validated
  raw DataFrame from CSV or a database URL, and ``stratified_split_frame``
  produces train/val/test frames that preserve the event ratio. Feature
  engineering happens after the split, fitted on train only.
- Matrix level (convenience / tests): ``load_dataset`` returns a
  ``SurvivalDataset`` with a numeric matrix, as specified in the sprint plan.

Ground-truth columns from the generator (true linear predictor, frailty) are
refused as features by name, so an accidental join can never leak them into a
model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split

from src.config.settings import settings

REQUIRED_COLUMNS = ("time_months", "event_observed")
LEAK_COLUMNS = ("true_linear_predictor", "true_log_hazard", "frailty")


@dataclass
class SurvivalDataset:
    """Container for a survival analysis dataset.

    Attributes:
        features: Feature matrix (n_samples, n_features).
        time: Time-to-event array (months).
        event: Event indicator array (1 = event, 0 = censored).
        patient_ids: Optional patient identifier array.
        feature_names: Column names of the feature matrix.
    """

    features: np.ndarray
    time: np.ndarray
    event: np.ndarray
    patient_ids: np.ndarray | None = None
    feature_names: list[str] | None = None

    def __post_init__(self) -> None:
        if not (len(self.features) == len(self.time) == len(self.event)):
            raise ValueError("features, time, and event must have equal length")
        if np.any(self.time <= 0):
            raise ValueError("all survival times must be positive")
        if not set(np.unique(self.event)).issubset({0, 1}):
            raise ValueError("event must be binary (0/1)")

    @property
    def n_samples(self) -> int:
        return len(self.time)

    @property
    def n_features(self) -> int:
        return self.features.shape[1]

    @property
    def event_rate(self) -> float:
        return float(self.event.mean())


def _validate_frame(df: pd.DataFrame, source: str) -> pd.DataFrame:
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"required column '{col}' not found in {source}")
    if (df["time_months"] <= 0).any():
        raise ValueError(f"{source}: found non-positive survival times")
    if not set(df["event_observed"].unique()).issubset({0, 1}):
        raise ValueError(f"{source}: event_observed must be binary 0/1")
    leaked = [c for c in LEAK_COLUMNS if c in df.columns]
    if leaked:
        logger.warning(f"Dropping ground-truth columns from {source}: {leaked}")
        df = df.drop(columns=leaked)
    return df


def load_patients(source: str | Path, table: str = "patients") -> pd.DataFrame:
    """Load the raw patient table from a CSV path or a database URL.

    Args:
        source: Filesystem path to a CSV, or a SQLAlchemy database URL
            (e.g. ``postgresql://...`` or ``sqlite:///cohort.db``).
        table: Table name when reading from a database.

    Returns:
        Validated raw patient DataFrame.
    """
    src = str(source)
    if "://" in src:
        from sqlalchemy import create_engine

        logger.info(f"Loading patients from database: {src.split('@')[-1]} table={table}")
        engine = create_engine(src)
        df = pd.read_sql_table(table, engine)
    else:
        path = Path(source)
        logger.info(f"Loading patients from {path}")
        df = pd.read_csv(path)
    df = _validate_frame(df, str(source))
    logger.info(
        f"Loaded {len(df)} patients, event rate {df['event_observed'].mean():.1%}"
    )
    return df


def stratified_split_frame(
    df: pd.DataFrame,
    train_ratio: float = settings.train_ratio,
    val_ratio: float = settings.val_ratio,
    test_ratio: float = settings.test_ratio,
    seed: int = settings.random_seed,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the raw frame into train/val/test preserving the event ratio."""
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1")

    idx = np.arange(len(df))
    idx_train, idx_rest = train_test_split(
        idx,
        test_size=val_ratio + test_ratio,
        stratify=df["event_observed"].values,
        random_state=seed,
    )
    rel_val = val_ratio / (val_ratio + test_ratio)
    idx_val, idx_test = train_test_split(
        idx_rest,
        test_size=1.0 - rel_val,
        stratify=df["event_observed"].values[idx_rest],
        random_state=seed,
    )
    parts = tuple(df.iloc[i].reset_index(drop=True) for i in (idx_train, idx_val, idx_test))
    logger.info(
        "Split sizes (event rates): "
        + ", ".join(
            f"{name}={len(p)} ({p['event_observed'].mean():.1%})"
            for name, p in zip(("train", "val", "test"), parts, strict=False)
        )
    )
    return parts


def load_dataset(
    source: str | Path,
    time_col: str = "time_months",
    event_col: str = "event_observed",
    id_col: str = "patient_id",
    exclude_cols: list[str] | None = None,
) -> SurvivalDataset:
    """Load a survival dataset as a numeric matrix (convenience API).

    Categorical columns are integer-coded; NaNs are preserved for downstream
    imputation. For the real pipeline prefer ``load_patients`` +
    ``ClinicalFeatureEngineer``.
    """
    if "://" in str(source):
        df = load_patients(source)
    else:
        df = _validate_frame(pd.read_csv(source), str(source))

    time = df[time_col].to_numpy(dtype=np.float64)
    event = df[event_col].to_numpy(dtype=np.int32)
    patient_ids = df[id_col].to_numpy() if id_col in df.columns else None

    drop = {time_col, event_col, id_col, *(exclude_cols or [])}
    feature_df = df.drop(columns=[c for c in drop if c in df.columns])
    for col in feature_df.select_dtypes(include=["object", "category"]).columns:
        feature_df[col] = feature_df[col].astype("category").cat.codes.replace(-1, np.nan)

    return SurvivalDataset(
        features=feature_df.to_numpy(dtype=np.float64),
        time=time,
        event=event,
        patient_ids=patient_ids,
        feature_names=list(feature_df.columns),
    )
