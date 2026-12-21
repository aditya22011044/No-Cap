"""Metric-based early stopping.

Tracks a monitored metric (e.g. ``val_macro_f1``) with a patience window and a
max/min mode. State is serialisable so an interrupted run resumes the patience
countdown exactly.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.utils.errors import ConfigurationError


class EarlyStopping:
    """Patience-based early stopping on a single monitored metric."""

    def __init__(
        self,
        patience: int = 5,
        *,
        metric: str = "val_macro_f1",
        mode: str = "max",
        min_delta: float = 0.0,
    ) -> None:
        if mode not in {"max", "min"}:
            raise ConfigurationError(f"early_stopping_mode must be 'max' or 'min', got {mode!r}.")
        self.patience = int(patience)
        self.metric = metric
        self.mode = mode
        self.min_delta = float(min_delta)
        self.best: Optional[float] = None
        self.best_epoch: int = -1
        self.num_bad_epochs: int = 0

    # ------------------------------------------------------------------ #
    def _is_improvement(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def update(self, value: Optional[float], epoch: int) -> bool:
        """Record ``value`` for ``epoch``; return True if training should stop."""

        if value is None:
            self.num_bad_epochs += 1
            return self.num_bad_epochs >= self.patience
        value = float(value)
        if self._is_improvement(value):
            self.best = value
            self.best_epoch = int(epoch)
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        return self.num_bad_epochs >= self.patience

    @property
    def should_stop(self) -> bool:
        return self.num_bad_epochs >= self.patience

    def state_dict(self) -> Dict[str, Any]:
        return {
            "patience": self.patience,
            "metric": self.metric,
            "mode": self.mode,
            "min_delta": self.min_delta,
            "best": self.best,
            "best_epoch": self.best_epoch,
            "num_bad_epochs": self.num_bad_epochs,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.patience = int(state.get("patience", self.patience))
        self.metric = state.get("metric", self.metric)
        self.mode = state.get("mode", self.mode)
        self.min_delta = float(state.get("min_delta", self.min_delta))
        self.best = state.get("best")
        self.best_epoch = int(state.get("best_epoch", -1))
        self.num_bad_epochs = int(state.get("num_bad_epochs", 0))

    def reset(self) -> None:
        self.best = None
        self.best_epoch = -1
        self.num_bad_epochs = 0


__all__ = ["EarlyStopping"]
