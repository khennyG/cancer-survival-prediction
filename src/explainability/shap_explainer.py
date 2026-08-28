"""SHAP explainability for all three survival model families.

One orientation rule everywhere: **positive SHAP value = pushes risk up**
(shorter expected survival). That requires care per family:

- Cox PH is linear in the log-hazard, so SHAP values are exact and free:
  phi_j = beta_j * (x_j - E[x_j]) with the expectation over a background
  sample. No sampling, no approximation.
- XGBoost-AFT's TreeExplainer explains the model margin, which for AFT is
  mu(x) = predicted log survival *time*: higher margin means longer life.
  Values (and the base value) are therefore negated to the risk orientation.
  This is exactly the kind of silent sign flip that makes explanation
  dashboards lie, so it is handled here once, centrally.
- DeepSurv uses DeepExplainer against a background sample, falling back to
  GradientExplainer when SHAP's op coverage refuses the network (AlphaDropout
  is not always supported); the fallback is logged.

References:
    - Lundberg & Lee (2017). A Unified Approach to Interpreting Model
      Predictions. NeurIPS.
    - Lundberg et al. (2020). From local explanations to global understanding
      with explainable AI for trees. Nature Machine Intelligence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger


class SurvivalSHAP:
    """Risk-oriented SHAP values for cox / xgboost / deepsurv models.

    Args:
        model: A fitted CoxPHModel, XGBoostAFTModel, or DeepSurvModel.
        model_type: "cox" | "xgboost" | "deepsurv".
        feature_names: Names for the feature axis.
        background: Background sample (n_bg, p) drawn from training data;
            required for cox (the expectation) and deepsurv (the reference).
    """

    def __init__(
        self,
        model: object,
        model_type: str,
        feature_names: list[str] | None = None,
        background: np.ndarray | None = None,
    ) -> None:
        self.model = model
        self.model_type = model_type
        self.feature_names = feature_names
        self.background = None if background is None else np.asarray(background, dtype=float)
        self.shap_values: np.ndarray | None = None
        self.base_value: float = 0.0
        self.explainer_used_: str | None = None

    # ------------------------------------------------------------------

    def compute_shap_values(self, X: np.ndarray) -> np.ndarray:
        """SHAP matrix (n, p), positive = risk-increasing."""
        X = np.asarray(X, dtype=float)
        logger.info(f"Computing SHAP values ({self.model_type}) for {X.shape[0]} patients")
        if self.model_type == "cox":
            values = self._shap_cox(X)
        elif self.model_type == "xgboost":
            values = self._shap_xgboost(X)
        elif self.model_type == "deepsurv":
            values = self._shap_deepsurv(X)
        else:
            raise ValueError(f"unknown model type: {self.model_type}")
        self.shap_values = values
        return values

    def _shap_cox(self, X: np.ndarray) -> np.ndarray:
        if self.background is None:
            raise ValueError("cox SHAP needs a background sample for E[x]")
        self.explainer_used_ = "linear_exact"
        beta = pd.Series(0.0, index=self.feature_names)
        fitted = self.model.fitter.params_
        beta.loc[fitted.index] = fitted.values  # dropped constant cols keep beta 0
        mu = self.background.mean(axis=0)
        # lifelines centers the log partial hazard by its training means, so
        # the additive base must be the model's own prediction at the
        # background mean; base + sum(phi) then reconstructs predict_risk(x).
        self.base_value = float(np.mean(self.model.predict_risk(self.background)))
        return beta.to_numpy()[None, :] * (X - mu[None, :])

    def _shap_xgboost(self, X: np.ndarray) -> np.ndarray:
        import shap
        import xgboost as xgb

        self.explainer_used_ = "tree_exact"
        explainer = shap.TreeExplainer(self.model.booster)
        dm = xgb.DMatrix(X, feature_names=self.feature_names)
        values = explainer.shap_values(dm)
        # margin is log predicted time; negate to risk orientation
        self.base_value = -float(np.ravel(explainer.expected_value)[0])
        return -np.asarray(values)

    def _shap_deepsurv(self, X: np.ndarray) -> np.ndarray:
        import shap
        import torch

        if self.background is None:
            raise ValueError("deepsurv SHAP needs a background sample")
        bg = torch.as_tensor(self.background[:200].astype(np.float32))
        xt = torch.as_tensor(X.astype(np.float32))
        net = self.model.network.eval()
        try:
            explainer = shap.DeepExplainer(net, bg)
            values = explainer.shap_values(xt, check_additivity=False)
            self.explainer_used_ = "deep"
        except Exception as exc:
            logger.warning(f"DeepExplainer refused ({exc}); using GradientExplainer")
            explainer = shap.GradientExplainer(net, bg)
            values = explainer.shap_values(xt)
            self.explainer_used_ = "gradient"
        if isinstance(values, list):
            values = values[0]
        values = np.asarray(values)
        if values.ndim == 3:  # (n, p, 1) from single-output nets
            values = values[..., 0]
        with torch.no_grad():
            self.base_value = float(net(bg).mean().item())
        return values

    # ------------------------------------------------------------------

    def global_importance(self) -> pd.DataFrame:
        """Mean |SHAP| per feature, descending."""
        if self.shap_values is None:
            raise RuntimeError("call compute_shap_values first")
        names = self.feature_names or [f"x{i}" for i in range(self.shap_values.shape[1])]
        return (
            pd.DataFrame(
                {"feature": names, "mean_abs_shap": np.abs(self.shap_values).mean(axis=0)}
            )
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )

    def explain_patient(
        self, X: np.ndarray, patient_idx: int = 0, top_k: int = 12
    ) -> dict:
        """Per-feature contribution breakdown for one patient.

        Returns a dict with the base value, the summed shift, and the ranked
        contribution list (feature, input value, shap value, direction).
        """
        if self.shap_values is None or patient_idx >= len(self.shap_values):
            self.compute_shap_values(np.asarray(X, dtype=float))
        names = self.feature_names or [f"x{i}" for i in range(self.shap_values.shape[1])]
        values = self.shap_values[patient_idx]
        inputs = np.asarray(X, dtype=float)[patient_idx]
        contributions = sorted(
            (
                {
                    "feature": n,
                    "value": float(v),
                    "shap_value": float(s),
                    "direction": "risk_increasing" if s > 0 else "risk_decreasing",
                }
                for n, v, s in zip(names, inputs, values, strict=False)
            ),
            key=lambda d: abs(d["shap_value"]),
            reverse=True,
        )
        return {
            "patient_idx": int(patient_idx),
            "base_value": float(self.base_value),
            "total_risk_shift": float(values.sum()),
            "explainer": self.explainer_used_,
            "top_contributors": contributions[:top_k],
            "all_contributions": contributions,
        }

    def dependence_data(self, feature: str, X: np.ndarray) -> pd.DataFrame:
        """Feature value vs SHAP value pairs for a dependence plot."""
        if self.shap_values is None:
            self.compute_shap_values(np.asarray(X, dtype=float))
        j = (self.feature_names or []).index(feature)
        return pd.DataFrame(
            {"value": np.asarray(X, dtype=float)[:, j], "shap": self.shap_values[:, j]}
        )
