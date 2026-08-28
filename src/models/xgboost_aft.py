"""XGBoost Accelerated Failure Time survival model, native API.

The AFT objective models ln(T) = mu(x) + sigma * Z with Z following a chosen
error distribution. Censoring enters through interval labels: an observed
event contributes the interval [t, t], a right-censored patient [t, +inf).

This wrapper deliberately uses ``xgb.train`` with a DMatrix instead of the
sklearn ``XGBRegressor`` facade. The draft it replaced built the bounded
DMatrix and then fit through the sklearn wrapper anyway, which silently
discards the bounds: every censored patient was treated as a death at their
censoring time. That is the single most damaging bug a survival pipeline can
have, and nothing crashes to tell you.

Provides distribution comparison (normal / logistic / extreme on the
validation set), Optuna hyperparameter search with early stopping, parametric
survival curves, and gain-based feature importance.

References:
    - Barnwal, Cho & Hocking (2022). Survival regression with accelerated
      failure time model in XGBoost. J. Computational & Graphical Statistics.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb
from loguru import logger
from scipy.stats import norm

from src.config.settings import settings
from src.models.evaluation import concordance_index


def _make_dmatrix(
    X: np.ndarray, time: np.ndarray, event: np.ndarray, feature_names: list[str]
) -> xgb.DMatrix:
    """DMatrix with AFT interval labels: [t, t] events, [t, inf) censored."""
    y_lower = np.asarray(time, dtype=np.float64)
    y_upper = np.where(np.asarray(event) == 1, y_lower, np.inf)
    d = xgb.DMatrix(np.asarray(X, dtype=np.float64), feature_names=feature_names)
    d.set_float_info("label_lower_bound", y_lower)
    d.set_float_info("label_upper_bound", y_upper)
    return d


class XGBoostAFTModel:
    """Gradient-boosted AFT survival model.

    Attributes:
        booster: Trained xgboost Booster.
        aft_distribution: Error distribution ("normal", "logistic", "extreme").
        sigma: AFT scale parameter used at training time.
        best_params: Hyperparameters from Optuna (when tuned).
        distribution_comparison_: Validation C-index per candidate
            distribution, filled by ``fit`` when a validation set is given.
    """

    def __init__(
        self,
        aft_distribution: str = "normal",
        sigma: float = 1.0,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        num_boost_round: int = 1500,
        early_stopping_rounds: int = 50,
        seed: int = settings.random_seed,
    ) -> None:
        self.aft_distribution = aft_distribution
        self.sigma = sigma
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.seed = seed
        self.booster: xgb.Booster | None = None
        self.best_params: dict | None = None
        self.feature_names: list[str] | None = None
        self.distribution_comparison_: dict[str, float] | None = None

    # ------------------------------------------------------------------

    def _params(self, overrides: dict | None = None) -> dict:
        p = {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "aft_loss_distribution": self.aft_distribution,
            "aft_loss_distribution_scale": self.sigma,
            "tree_method": "hist",
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_child_weight": 4.0,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "seed": self.seed,
            "nthread": 4,
        }
        if overrides:
            p.update(overrides)
            self.aft_distribution = p["aft_loss_distribution"]
            self.sigma = p["aft_loss_distribution_scale"]
        return p

    def _train_once(
        self,
        params: dict,
        dtrain: xgb.DMatrix,
        dval: xgb.DMatrix | None,
        num_rounds: int,
    ) -> xgb.Booster:
        evals = [(dval, "val")] if dval is not None else []
        return xgb.train(
            params,
            dtrain,
            num_boost_round=num_rounds,
            evals=evals,
            early_stopping_rounds=self.early_stopping_rounds if dval is not None else None,
            verbose_eval=False,
        )

    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        time: np.ndarray,
        event: np.ndarray,
        X_val: np.ndarray | None = None,
        time_val: np.ndarray | None = None,
        event_val: np.ndarray | None = None,
        feature_names: list[str] | None = None,
        tune: bool = True,
        n_trials: int = settings.xgboost_n_trials,
    ) -> XGBoostAFTModel:
        """Train, optionally comparing distributions and tuning with Optuna."""
        self.feature_names = feature_names or [f"x{i}" for i in range(X.shape[1])]
        dtrain = _make_dmatrix(X, time, event, self.feature_names)
        has_val = X_val is not None
        dval = _make_dmatrix(X_val, time_val, event_val, self.feature_names) if has_val else None

        if has_val:
            self._compare_distributions(dtrain, dval, X_val, time_val, event_val)

        if tune and has_val:
            self._tune(dtrain, dval, X_val, time_val, event_val, n_trials)

        params = self._params(self.best_params)
        logger.info(
            f"Training final XGBoost-AFT (dist={params['aft_loss_distribution']}, "
            f"sigma={params['aft_loss_distribution_scale']:.3f})"
        )
        self.booster = self._train_once(params, dtrain, dval, self.num_boost_round)
        c_train = concordance_index(self.predict_risk(X), time, event)
        msg = f"XGBoost-AFT trained; C(train)={c_train:.4f}"
        if has_val:
            msg += f", C(val)={concordance_index(self.predict_risk(X_val), time_val, event_val):.4f}"
        logger.info(msg)
        return self

    def _compare_distributions(
        self, dtrain: xgb.DMatrix, dval: xgb.DMatrix, X_val, time_val, event_val
    ) -> None:
        """Quick validation comparison of the three AFT error distributions."""
        results = {}
        for dist in settings.xgboost_aft_distributions:
            params = self._params({"aft_loss_distribution": dist,
                                   "aft_loss_distribution_scale": 1.0})
            booster = self._train_once(params, dtrain, dval, 600)
            pred = booster.predict(xgb.DMatrix(np.asarray(X_val, dtype=np.float64),
                                               feature_names=self.feature_names))
            results[dist] = concordance_index(-np.log(np.clip(pred, 1e-9, None)),
                                              time_val, event_val)
        self.distribution_comparison_ = {k: round(v, 4) for k, v in results.items()}
        logger.info(f"AFT distribution comparison (val C-index): {self.distribution_comparison_}")
        # Adopt the winner explicitly (Optuna may still override it later).
        self.aft_distribution = max(results, key=results.get)
        self.sigma = 1.0

    def _tune(
        self, dtrain: xgb.DMatrix, dval: xgb.DMatrix, X_val, time_val, event_val, n_trials: int
    ) -> None:
        """Optuna search over tree and AFT parameters, scored by val C-index."""
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        dval_features = xgb.DMatrix(np.asarray(X_val, dtype=np.float64),
                                    feature_names=self.feature_names)

        def objective(trial: optuna.Trial) -> float:
            params = self._params({
                "aft_loss_distribution": trial.suggest_categorical(
                    "aft_loss_distribution", settings.xgboost_aft_distributions
                ),
                "aft_loss_distribution_scale": trial.suggest_float(
                    "aft_loss_distribution_scale", 0.5, 2.0
                ),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            })
            booster = self._train_once(params, dtrain, dval, self.num_boost_round)
            pred = booster.predict(dval_features)
            return concordance_index(-np.log(np.clip(pred, 1e-9, None)), time_val, event_val)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.seed),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        self.best_params = dict(study.best_params)
        logger.info(f"Optuna best val C-index: {study.best_value:.4f}")
        logger.info(f"Optuna best params: {self.best_params}")

    # ------------------------------------------------------------------

    def _predict_scale(self, X: np.ndarray) -> np.ndarray:
        """exp(mu(x)): the AFT location on the time scale."""
        d = xgb.DMatrix(np.asarray(X, dtype=np.float64), feature_names=self.feature_names)
        return np.clip(self.booster.predict(d), 1e-9, None)

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        """-mu(x): shorter predicted log-time means higher risk."""
        return -np.log(self._predict_scale(X))

    def predict_median_time(self, X: np.ndarray) -> np.ndarray:
        """Median survival time under the fitted error distribution.

        Normal and logistic are symmetric in ln t, so the median is exp(mu).
        The extreme (Gumbel minimum) distribution has median
        exp(mu) * (ln 2)^sigma.
        """
        scale = self._predict_scale(X)
        if self.aft_distribution == "extreme":
            return scale * np.power(np.log(2.0), self.sigma)
        return scale

    def predict_survival_function(self, X: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Parametric S(t | x) = 1 - F((ln t - mu)/sigma). (n_patients, n_times)."""
        mu = np.log(self._predict_scale(X))[:, None]
        z = (np.log(np.clip(times, 1e-9, None))[None, :] - mu) / self.sigma
        if self.aft_distribution == "normal":
            return norm.sf(z)
        if self.aft_distribution == "logistic":
            return 1.0 / (1.0 + np.exp(np.clip(z, -30, 30)))
        # extreme: F(z) = 1 - exp(-e^z)
        return np.exp(-np.exp(np.clip(z, -30, 30)))

    def concordance(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
        return concordance_index(self.predict_risk(X), time, event)

    def feature_importance(self) -> dict[str, float]:
        """Gain-based importance, descending."""
        if self.booster is None:
            return {}
        gains = self.booster.get_score(importance_type="gain")
        return dict(sorted(gains.items(), key=lambda kv: kv[1], reverse=True))

    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "booster_raw": self.booster.save_raw(raw_format="ubj"),
                "feature_names": self.feature_names,
                "aft_distribution": self.aft_distribution,
                "sigma": self.sigma,
                "best_params": self.best_params,
                "distribution_comparison": self.distribution_comparison_,
            },
            path,
        )
        logger.info(f"Saved XGBoost-AFT model to {path}")

    @classmethod
    def load(cls, path: str | Path) -> XGBoostAFTModel:
        state = joblib.load(path)
        obj = cls(aft_distribution=state["aft_distribution"], sigma=state["sigma"])
        obj.booster = xgb.Booster()
        obj.booster.load_model(bytearray(state["booster_raw"]))
        obj.feature_names = state["feature_names"]
        obj.best_params = state["best_params"]
        obj.distribution_comparison_ = state.get("distribution_comparison")
        logger.info(f"Loaded XGBoost-AFT model from {path}")
        return obj
