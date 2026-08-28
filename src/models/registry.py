"""Model registry: versioned metadata for every trained model.

Writes one row per (model_name, version) with metrics, parameters, and the
artifact location, and maintains an ``is_active`` flag per model name. Runs
against PostgreSQL when ``DATABASE_URL`` is set (the docker-compose service),
and falls back to a local SQLite file otherwise so `make train` works with no
infrastructure running. The table shape mirrors ``sql/001_schema.sql``.
"""

from __future__ import annotations

import json
from datetime import datetime

from loguru import logger
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    update,
)
from sqlalchemy.orm import Session, declarative_base

from src.config.settings import settings

Base = declarative_base()


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(50), nullable=False)
    version = Column(String(32), nullable=False)
    c_index_train = Column(Float)
    c_index_val = Column(Float)
    c_index_test = Column(Float)
    brier_score = Column(Float)
    parameters = Column(Text)         # JSON string (portable across sqlite/pg)
    feature_names = Column(Text)      # JSON list
    trained_at = Column(DateTime, default=datetime.utcnow)
    artifact_path = Column(String(255))
    is_active = Column(Boolean, default=False)


class ModelRegistry:
    """Thin registry facade over SQLAlchemy."""

    def __init__(self, database_url: str | None = None) -> None:
        url = database_url or settings.database_url or "sqlite:///models/registry.db"
        self.engine = create_engine(url)
        Base.metadata.create_all(self.engine)
        self.url_summary = url.split("@")[-1] if "@" in url else url

    def register(
        self,
        model_name: str,
        version: str,
        c_index_test: float | None = None,
        c_index_val: float | None = None,
        c_index_train: float | None = None,
        brier_score: float | None = None,
        parameters: dict | None = None,
        feature_names: list[str] | None = None,
        artifact_path: str | None = None,
        is_active: bool = False,
    ) -> int:
        """Insert a model version; optionally activate it (deactivating others)."""
        with Session(self.engine) as session:
            if is_active:
                session.execute(
                    update(ModelVersion)
                    .where(ModelVersion.model_name == model_name)
                    .values(is_active=False)
                )
            row = ModelVersion(
                model_name=model_name,
                version=version,
                c_index_test=c_index_test,
                c_index_val=c_index_val,
                c_index_train=c_index_train,
                brier_score=brier_score,
                parameters=json.dumps(parameters) if parameters else None,
                feature_names=json.dumps(feature_names) if feature_names else None,
                artifact_path=artifact_path,
                is_active=is_active,
            )
            session.add(row)
            session.commit()
            logger.info(f"Registry: {model_name} {version} registered (id={row.id})")
            return int(row.id)

    def active(self, model_name: str) -> dict | None:
        """The active version row for a model, as a plain dict."""
        with Session(self.engine) as session:
            row = (
                session.query(ModelVersion)
                .filter_by(model_name=model_name, is_active=True)
                .order_by(ModelVersion.trained_at.desc())
                .first()
            )
            if row is None:
                return None
            return {
                "model_name": row.model_name,
                "version": row.version,
                "c_index_test": row.c_index_test,
                "trained_at": row.trained_at.isoformat() if row.trained_at else None,
                "artifact_path": row.artifact_path,
            }

    def history(self, model_name: str | None = None) -> list[dict]:
        """All registered versions, newest first."""
        with Session(self.engine) as session:
            q = session.query(ModelVersion).order_by(ModelVersion.trained_at.desc())
            if model_name:
                q = q.filter_by(model_name=model_name)
            return [
                {
                    "model_name": r.model_name,
                    "version": r.version,
                    "c_index_test": r.c_index_test,
                    "is_active": r.is_active,
                    "trained_at": r.trained_at.isoformat() if r.trained_at else None,
                }
                for r in q.all()
            ]
