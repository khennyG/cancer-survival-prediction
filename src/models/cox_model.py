"""Cox Proportional Hazards wrapper around lifelines.

Adds the things the raw fitter does not give you for free in a pipeline:
constant-column handling (the feature schema legitimately contains indicator
columns that can be all-zero in a given split; lifelines would fail on them),
a consistent risk orientation (predict_risk returns the linear predictor,
higher = worse), survival curves on arbitrary time grids, hazard ratio
extraction with confidence intervals, and Schoenfeld-based proportional
hazards checking.

References:
    - Cox (1972). Regression models and life-tables. JRSS-B.
    - Davidson-Pilon (2019). lifelines: survival analysis in Python. JOSS.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from loguru import logger

from src.models.evaluation import concordance_index


class CoxPHModel:
    """Cox PH survival model with a pipeline-friendly interface.

    Attributes:
        fitter: The underlying lifelines CoxPHFitter.
        penalizer: L2 (ridge) penalty strength; stabilizes the fit in the
            presence of correlated engineered features.
        feature_names: Input feature names.
        used_features_: Features actually used (constant columns dropped).
    """

    def __init__(self, penalizer: float = 0.05, l1_ratio: float = 0.0) -> None:
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.fitter = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
        self.feature_names: list[str] | None = None
        self.used_features_: list[str] | None = None

    # ------------------------------------------------------------------

    def _frame(self, X: np.ndarray, subset_used: bool = True) -> pd.DataFrame:
        names = self.feature_names or [f"x{i}" for i in range(X.shape[1])]
        df = pd.DataFrame(np.asarray(X, dtype=float), columns=names)
        if subset_used and self.used_features_ is not None:
            df = df[self.used_features_]
        return df

    def fit(
        self,
        X: np.ndarray,
        time: np.ndarray,
        event: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> CoxPHModel:
        """Fit the model. Drops zero-variance columns and remembers them."""
        self.feature_names = feature_names or [f"x{i}" for i in range(X.shape[1])]
        df = self._frame(X, subset_used=False)
        stds = df.std()
        self.used_features_ = [c for c in df.columns if stds[c] > 0]
        dropped = [c for c in df.columns if stds[c] == 0]
        if dropped:
            logger.info(f"Cox: dropping constant columns {dropped}")

        train_df = df[self.used_features_].copy()
        train_df["time"] = np.asarray(time, dtype=float)
        train_df["event"] = np.asarray(event, dtype=int)
        logger.info(
            f"Fitting Cox PH on {len(train_df)} samples, "
            f"{len(self.used_features_)} features (penalizer={self.penalizer})"
        )
        self.fitter.fit(train_df, duration_col="time", event_col="event")
        logger.info(f"Cox PH train concordance: {self.fitter.concordance_index_:.4f}")
        return self

    # ------------------------------------------------------------------

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        """Linear predictor beta.x (log partial hazard). Higher = worse."""
        return self.fitter.predict_log_partial_hazard(self._frame(X)).to_numpy().ravel()

    def predict_survival_function(
        self, X: np.ndarray, times: np.ndarray | None = None
    ) -> np.ndarray:
        """S(t | x) on the given grid. Returns (n_patients, n_times)."""
        sf = self.fitter.predict_survival_function(self._frame(X), times=times)
        return sf.to_numpy().T  # lifelines returns (times, patients)

    def predict_median_survival(self, X: np.ndarray) -> np.ndarray:
        med = self.fitter.predict_median(self._frame(X))
        return np.asarray(med, dtype=float).ravel()

    def concordance(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
        return concordance_index(self.predict_risk(X), time, event)

    # ------------------------------------------------------------------

    def hazard_ratios(self) -> pd.DataFrame:
        """Hazard ratios with 95% CI and p-values, sorted by |log HR|."""
        s = self.fitter.summary
        out = pd.DataFrame(
            {
                "covariate": s.index,
                "hazard_ratio": np.exp(s["coef"]),
                "hr_ci_low": np.exp(s["coef lower 95%"]),
                "hr_ci_high": np.exp(s["coef upper 95%"]),
                "p_value": s["p"],
                "coef": s["coef"],
                "se": s["se(coef)"],
            }
        ).reset_index(drop=True)
        return out.reindex(
            out["coef"].abs().sort_values(ascending=False).index
        ).reset_index(drop=True)

    def feature_importance(self) -> pd.DataFrame:
        """|coefficient| ranking (features are standardized upstream)."""
        s = self.fitter.summary
        return (
            pd.DataFrame(
                {
                    "feature": s.index,
                    "coefficient": s["coef"].to_numpy(),
                    "abs_coefficient": np.abs(s["coef"].to_numpy()),
                }
            )
            .sort_values("abs_coefficient", ascending=False)
            .reset_index(drop=True)
        )

    def check_assumptions(
        self, X: np.ndarray, time: np.ndarray, event: np.ndarray, top_k: int = 12
    ) -> pd.DataFrame:
        """Schoenfeld residual test of proportional hazards.

        Runs on the top-k strongest covariates to keep output readable.
        Returns a frame with the test statistic and p per covariate; small p
        means evidence against proportionality for that covariate.
        """
        from lifelines.statistics import proportional_hazard_test

        df = self._frame(X)
        df["time"] = np.asarray(time, dtype=float)
        df["event"] = np.asarray(event, dtype=int)
        res = proportional_hazard_test(self.fitter, df, time_transform="rank")
        summary = res.summary.reset_index()
        summary.columns = ["covariate", *summary.columns[1:]]
        top = set(self.hazard_ratios()["covariate"].head(top_k))
        flagged = summary[summary["p"] < 0.05]["covariate"].tolist()
        if flagged:
            logger.warning(f"PH assumption flagged (p<0.05) for: {flagged}")
        return summary[summary["covariate"].isin(top)].reset_index(drop=True)

    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "fitter": self.fitter,
                "feature_names": self.feature_names,
                "used_features": self.used_features_,
                "penalizer": self.penalizer,
                "l1_ratio": self.l1_ratio,
            },
            path,
        )
        logger.info(f"Saved Cox PH model to {path}")

    @classmethod
    def load(cls, path: str | Path) -> CoxPHModel:
        state = joblib.load(path)
        obj = cls(penalizer=state["penalizer"], l1_ratio=state["l1_ratio"])
        obj.fitter = state["fitter"]
        obj.feature_names = state["feature_names"]
        obj.used_features_ = state["used_features"]
        logger.info(f"Loaded Cox PH model from {path}")
        return obj
