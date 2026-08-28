"""Weighted survival ensemble with batch-independent score normalization.

Cox, XGBoost-AFT, and DeepSurv emit risk on incompatible scales (a linear
predictor, a negative log-time, a network activation), so raw averaging is
meaningless. The draft this replaced min-max normalized each model's scores
*within whatever batch was being predicted*: predictions changed depending on
who else was in the batch, and a single-patient request normalized every
model's score to exactly 0, making the API's ensemble output constant.

The fix: at fit time each model's validation-score distribution is frozen as
an empirical CDF. At predict time a new score maps through that stored ECDF
to a percentile. Same patient in, same risk out, batch of one or one
thousand.

Weights are found by grid search over the probability simplex, maximizing
validation C-index. Ensemble survival curves are the weight-averaged curves
of the members that can produce them.

References:
    - Dietterich (2000). Ensemble Methods in Machine Learning.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import joblib
import numpy as np
from loguru import logger

from src.config.settings import settings
from src.models.evaluation import concordance_index


class SurvivalEnsemble:
    """Convex-weighted combination of survival models.

    Attributes:
        weights: Optimized weights over ``model_names`` (sum to 1).
        models: Mapping name -> fitted model (set at fit or after load).
        val_c_index: Best validation C-index reached by the search.
        ecdf_refs_: Per-model sorted validation scores (the frozen ECDFs).
    """

    def __init__(self, grid_steps: int = settings.ensemble_grid_steps) -> None:
        self.grid_steps = grid_steps
        self.weights: np.ndarray | None = None
        self.model_names: list[str] = []
        self.models: dict[str, object] = {}
        self.val_c_index: float = 0.0
        self.ecdf_refs_: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------

    def _to_percentile(self, name: str, scores: np.ndarray) -> np.ndarray:
        """Map raw scores to (0, 1) through the stored validation ECDF."""
        ref = self.ecdf_refs_[name]
        ranks = np.searchsorted(ref, scores, side="right")
        return (ranks + 0.5) / (len(ref) + 1.0)

    def fit(
        self,
        models: dict[str, object],
        X_val: np.ndarray,
        time_val: np.ndarray,
        event_val: np.ndarray,
    ) -> SurvivalEnsemble:
        """Freeze ECDFs and search the simplex for C-index-optimal weights."""
        self.models = models
        self.model_names = list(models.keys())
        logger.info(f"Optimizing ensemble weights over {self.model_names}")

        percentiles = {}
        for name, model in models.items():
            raw = np.asarray(model.predict_risk(X_val), dtype=float).ravel()
            self.ecdf_refs_[name] = np.sort(raw)
            percentiles[name] = self._to_percentile(name, raw)
            logger.info(
                f"  {name}: individual val C-index "
                f"{concordance_index(raw, time_val, event_val):.4f}"
            )

        step = 1.0 / self.grid_steps
        grid = np.arange(0.0, 1.0 + step / 2, step)
        best_c, best_w = -np.inf, None
        for combo in product(grid, repeat=len(self.model_names)):
            total = sum(combo)
            if abs(total - 1.0) > 1e-9:
                continue
            w = np.asarray(combo)
            mixed = sum(
                w[i] * percentiles[n] for i, n in enumerate(self.model_names)
            )
            c = concordance_index(mixed, time_val, event_val)
            if c > best_c:
                best_c, best_w = c, w

        self.weights = best_w
        self.val_c_index = float(best_c)
        for name, w in zip(self.model_names, self.weights, strict=False):
            logger.info(f"  weight[{name}] = {w:.3f}")
        logger.info(f"Ensemble val C-index: {self.val_c_index:.4f}")
        return self

    # ------------------------------------------------------------------

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        """Weighted percentile risk in (0, 1). Batch-size independent."""
        if self.weights is None:
            raise RuntimeError("ensemble not fitted")
        mixed = np.zeros(len(X), dtype=float)
        for w, name in zip(self.weights, self.model_names, strict=False):
            if w == 0:
                continue
            raw = np.asarray(self.models[name].predict_risk(X), dtype=float).ravel()
            mixed += w * self._to_percentile(name, raw)
        return mixed

    def predict_survival_function(self, X: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Weight-averaged survival curves from members that provide them."""
        curves, weights = [], []
        for w, name in zip(self.weights, self.model_names, strict=False):
            model = self.models[name]
            if w > 0 and hasattr(model, "predict_survival_function"):
                s = np.asarray(model.predict_survival_function(X, times))
                curves.append(s.reshape(len(X), len(np.atleast_1d(times))))
                weights.append(w)
        if not curves:
            raise RuntimeError("no ensemble member can produce survival curves")
        weights = np.asarray(weights) / np.sum(weights)
        return np.tensordot(weights, np.stack(curves), axes=1)

    def concordance(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
        return concordance_index(self.predict_risk(X), time, event)

    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist weights and ECDFs (member models save themselves)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "weights": self.weights,
                "model_names": self.model_names,
                "val_c_index": self.val_c_index,
                "grid_steps": self.grid_steps,
                "ecdf_refs": self.ecdf_refs_,
            },
            path,
        )
        logger.info(f"Saved ensemble to {path}")

    @classmethod
    def load(cls, path: str | Path) -> SurvivalEnsemble:
        state = joblib.load(path)
        obj = cls(grid_steps=state["grid_steps"])
        obj.weights = state["weights"]
        obj.model_names = state["model_names"]
        obj.val_c_index = state["val_c_index"]
        obj.ecdf_refs_ = state["ecdf_refs"]
        logger.info(f"Loaded ensemble from {path} (attach .models before predicting)")
        return obj
