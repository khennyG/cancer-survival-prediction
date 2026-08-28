"""DeepSurv: a Cox proportional hazards model with a neural network risk score.

PyTorch implementation of Katzman et al. (2018). The network learns f_theta(x)
and is trained by minimizing the negative Cox partial log-likelihood over
mini-batches (Breslow tie handling via logcumsumexp over descending times).

Beyond the reference architecture this adds what the paper assumes but code
needs: deterministic seeding, early stopping on validation C-index with best-
weight restore, learning-rate scheduling, a guard for event-free batches
(their partial likelihood is vacuous), and a Breslow baseline hazard fitted on
the training set so the model can produce absolute survival curves, not just
rankings.

References:
    - Katzman et al. (2018). DeepSurv. BMC Medical Research Methodology.
    - Breslow (1972). Contribution to the discussion of Cox's paper. JRSS-B.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import DataLoader, TensorDataset

from src.config.settings import settings
from src.models.evaluation import concordance_index


class DeepSurvNetwork(nn.Module):
    """BatchNorm -> [Linear -> SELU -> AlphaDropout] x L -> Linear(1).

    SELU with AlphaDropout keeps activations self-normalizing (Klambauer et
    al. 2017), which trains more stably than ReLU+BatchNorm at this depth on
    tabular input. Weights use LeCun-normal init as SELU requires.
    """

    def __init__(
        self,
        in_features: int,
        hidden_layers: list[int] | None = None,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        hidden_layers = hidden_layers or [256, 128, 64]
        self.bn = nn.BatchNorm1d(in_features)
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden_layers:
            layers.extend([nn.Linear(prev, h), nn.SELU(), nn.AlphaDropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.network:
            if isinstance(module, nn.Linear):
                # LeCun normal: std = 1/sqrt(fan_in)
                nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(self.bn(x))


def negative_log_partial_likelihood(
    risk_scores: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
) -> torch.Tensor:
    """Cox partial log-likelihood loss (Breslow approximation for ties).

    Sorting by descending time makes the running logcumsumexp at position i
    equal to log of the risk-set sum for the patient at position i.
    """
    risk_scores = risk_scores.squeeze(-1)
    order = torch.argsort(times, descending=True)
    risk_scores = risk_scores[order]
    events = events[order]
    log_cumsum = torch.logcumsumexp(risk_scores, dim=0)
    n_events = events.sum()
    if n_events == 0:
        # No events in this batch: the partial likelihood is empty.
        return torch.zeros((), device=risk_scores.device, requires_grad=True)
    return -torch.sum((risk_scores - log_cumsum) * events) / n_events


class DeepSurvModel:
    """Training/inference wrapper with the shared model interface.

    Attributes:
        network: The trained DeepSurvNetwork.
        training_history: Per-epoch train loss, val loss, and C-indices.
        baseline_times_ / baseline_cumhaz_: Breslow baseline on train data.
    """

    def __init__(
        self,
        hidden_layers: list[int] | None = None,
        dropout: float = settings.deepsurv_dropout,
        learning_rate: float = settings.learning_rate,
        batch_size: int = settings.batch_size,
        max_epochs: int = settings.max_epochs,
        patience: int = settings.early_stopping_patience,
        seed: int = settings.random_seed,
    ) -> None:
        self.hidden_layers = hidden_layers or list(settings.deepsurv_hidden_layers)
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network: DeepSurvNetwork | None = None
        self.in_features_: int | None = None
        self.training_history: dict[str, list[float]] = {
            "train_loss": [], "val_loss": [], "train_c_index": [], "val_c_index": [],
        }
        self.baseline_times_: np.ndarray | None = None
        self.baseline_cumhaz_: np.ndarray | None = None
        self.temperature_: float = 1.0

    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        time: np.ndarray,
        event: np.ndarray,
        X_val: np.ndarray | None = None,
        time_val: np.ndarray | None = None,
        event_val: np.ndarray | None = None,
    ) -> DeepSurvModel:
        """Train with early stopping on validation C-index."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.in_features_ = X.shape[1]
        self.network = DeepSurvNetwork(
            self.in_features_, self.hidden_layers, self.dropout
        ).to(self.device)
        logger.info(
            f"Training DeepSurv: {self.in_features_} features -> "
            f"{self.hidden_layers}, dropout={self.dropout}, device={self.device}"
        )

        X_t = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        t_t = torch.as_tensor(np.asarray(time, dtype=np.float32), device=self.device)
        e_t = torch.as_tensor(np.asarray(event, dtype=np.float32), device=self.device)
        loader = DataLoader(
            TensorDataset(X_t, t_t, e_t),
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )

        has_val = X_val is not None
        if has_val:
            Xv_t = torch.as_tensor(np.asarray(X_val, dtype=np.float32), device=self.device)
            tv_t = torch.as_tensor(np.asarray(time_val, dtype=np.float32), device=self.device)
            ev_t = torch.as_tensor(np.asarray(event_val, dtype=np.float32), device=self.device)

        optimizer = torch.optim.Adam(
            self.network.parameters(), lr=self.learning_rate, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5
        )

        best_val_c, best_state, wait = -np.inf, None, 0
        for epoch in range(self.max_epochs):
            self.network.train()
            total_loss, n_batches = 0.0, 0
            for xb, tb, eb in loader:
                optimizer.zero_grad()
                loss = negative_log_partial_likelihood(self.network(xb), tb, eb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item())
                n_batches += 1

            self.network.eval()
            with torch.no_grad():
                out_full = self.network(X_t)
                # History records the FULL-cohort partial likelihood, not the
                # mean of batch losses: risk-set size changes the loss scale,
                # so batch-mean train loss and full-batch val loss are not
                # comparable curves. Same normalization on both, honest gap.
                self.training_history["train_loss"].append(
                    float(negative_log_partial_likelihood(out_full, t_t, e_t).item())
                )
                train_risk = out_full.squeeze(-1).cpu().numpy()
                self.training_history["train_c_index"].append(
                    concordance_index(train_risk, time, event)
                )
                if has_val:
                    val_out = self.network(Xv_t)
                    val_loss = float(
                        negative_log_partial_likelihood(val_out, tv_t, ev_t).item()
                    )
                    val_risk = val_out.squeeze(-1).cpu().numpy()
                    val_c = concordance_index(val_risk, time_val, event_val)
                    self.training_history["val_loss"].append(val_loss)
                    self.training_history["val_c_index"].append(val_c)
                    scheduler.step(val_c)
                    if val_c > best_val_c:
                        best_val_c, wait = val_c, 0
                        best_state = {
                            k: v.detach().cpu().clone()
                            for k, v in self.network.state_dict().items()
                        }
                    else:
                        wait += 1
                    if wait >= self.patience:
                        logger.info(
                            f"Early stop at epoch {epoch + 1} "
                            f"(best val C-index {best_val_c:.4f})"
                        )
                        break
            if (epoch + 1) % 10 == 0:
                msg = (
                    f"epoch {epoch + 1}: loss={self.training_history['train_loss'][-1]:.4f}, "
                    f"train C={self.training_history['train_c_index'][-1]:.4f}"
                )
                if has_val:
                    msg += f", val C={self.training_history['val_c_index'][-1]:.4f}"
                logger.info(msg)

        if best_state is not None:
            self.network.load_state_dict(best_state)
        self.network.to(self.device).eval()
        self._fit_breslow_baseline(X, time, event)
        logger.info(f"DeepSurv done; best val C-index {best_val_c:.4f}")
        return self

    # ------------------------------------------------------------------

    def calibrate_temperature(
        self,
        X: np.ndarray,
        time: np.ndarray,
        event: np.ndarray,
        X_val: np.ndarray,
        time_val: np.ndarray,
        event_val: np.ndarray,
    ) -> float:
        """Temperature-scale the risk for absolute survival estimates.

        The network's f(x) ranks patients well, but its spread is whatever
        the partial likelihood happened to settle on, and exp(f) with too
        much spread produces survival curves that are far too confident
        (fine C-index, terrible Brier). Scaling f by a scalar a < 1 and
        refitting the Breslow baseline is the survival analogue of Platt
        scaling: discrimination is untouched (monotone transform), absolute
        curves get honest. a is chosen on the validation set by integrated
        Brier score.
        """
        from src.models.evaluation import integrated_brier_score

        grid_t = np.linspace(
            max(1.0, np.quantile(time_val, 0.05)), np.quantile(time_val, 0.85), 15
        )
        best_a, best_ibs = 1.0, np.inf
        for a in np.concatenate([np.linspace(0.05, 0.30, 11), np.linspace(0.35, 1.20, 18)]):
            self.temperature_ = float(a)
            self._fit_breslow_baseline(X, time, event)
            surv = self.predict_survival_function(X_val, grid_t)
            ibs = integrated_brier_score(surv, grid_t, time_val, event_val)
            if ibs < best_ibs:
                best_a, best_ibs = float(a), float(ibs)
        self.temperature_ = best_a
        self._fit_breslow_baseline(X, time, event)
        logger.info(
            f"DeepSurv temperature calibrated: a={best_a:.2f} "
            f"(val IBS {best_ibs:.4f})"
        )
        return best_a

    def _fit_breslow_baseline(
        self, X: np.ndarray, time: np.ndarray, event: np.ndarray
    ) -> None:
        """Breslow estimate of the baseline cumulative hazard on train data."""
        risk = np.exp(np.clip(self.temperature_ * self.predict_risk(X), -30, 30))
        order = np.argsort(time)
        t_sorted = np.asarray(time, dtype=float)[order]
        e_sorted = np.asarray(event, dtype=int)[order]
        r_sorted = risk[order]
        # risk-set sums: sum of exp(f) over all with t_j >= t_i
        rev_cumsum = np.cumsum(r_sorted[::-1])[::-1]
        uniq_times, cumhaz, running = [], [], 0.0
        i = 0
        n = len(t_sorted)
        while i < n:
            j = i
            d = 0
            while j < n and t_sorted[j] == t_sorted[i]:
                d += e_sorted[j]
                j += 1
            if d > 0:
                running += d / rev_cumsum[i]
                uniq_times.append(t_sorted[i])
                cumhaz.append(running)
            i = j
        self.baseline_times_ = np.asarray(uniq_times)
        self.baseline_cumhaz_ = np.asarray(cumhaz)

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        """Network output f_theta(x); higher = worse."""
        self.network.eval()
        with torch.no_grad():
            xt = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
            return self.network(xt).squeeze(-1).cpu().numpy()

    def predict_survival_function(self, X: np.ndarray, times: np.ndarray) -> np.ndarray:
        """S(t | x) = exp(-H0(t) * exp(f(x))). Returns (n_patients, n_times)."""
        if self.baseline_times_ is None:
            raise RuntimeError("baseline hazard not fitted; call fit() first")
        idx = np.searchsorted(self.baseline_times_, np.asarray(times, dtype=float), side="right") - 1
        h0 = np.where(idx >= 0, self.baseline_cumhaz_[np.clip(idx, 0, None)], 0.0)
        rr = np.exp(np.clip(self.temperature_ * self.predict_risk(X), -30, 30))[:, None]
        return np.exp(-h0[None, :] * rr)

    def concordance(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
        return concordance_index(self.predict_risk(X), time, event)

    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.network.state_dict() if self.network else None,
                "in_features": self.in_features_,
                "hidden_layers": self.hidden_layers,
                "dropout": self.dropout,
                "training_history": self.training_history,
                "baseline_times": self.baseline_times_,
                "baseline_cumhaz": self.baseline_cumhaz_,
                "temperature": self.temperature_,
            },
            path,
        )
        logger.info(f"Saved DeepSurv model to {path}")

    @classmethod
    def load(cls, path: str | Path) -> DeepSurvModel:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(hidden_layers=ckpt["hidden_layers"], dropout=ckpt["dropout"])
        obj.in_features_ = ckpt["in_features"]
        obj.network = DeepSurvNetwork(
            ckpt["in_features"], ckpt["hidden_layers"], ckpt["dropout"]
        )
        if ckpt["state_dict"]:
            obj.network.load_state_dict(ckpt["state_dict"])
        obj.network.to(obj.device).eval()
        obj.training_history = ckpt["training_history"]
        obj.baseline_times_ = ckpt["baseline_times"]
        obj.baseline_cumhaz_ = ckpt["baseline_cumhaz"]
        obj.temperature_ = ckpt.get("temperature", 1.0)
        logger.info(f"Loaded DeepSurv model from {path}")
        return obj
