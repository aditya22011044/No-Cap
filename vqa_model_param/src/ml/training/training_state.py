"""Mutable run-state container serialised into checkpoints.

:class:`TrainingState` is the single object the :class:`~src.ml.training.trainer.Trainer`
mutates during a run and hands to the checkpoint manager. It carries everything
needed for exact resume: epoch/step counters, batch position, best metric, early
stopping state, history and the sampler / streaming cursors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TrainingState:
    """Mutable training progress."""

    model_id: str = ""
    completed_epoch: int = -1
    current_epoch: int = 0
    global_step: int = 0
    optimizer_step: int = 0
    batch_position: int = 0
    best_validation_metric: Optional[float] = None
    best_epoch: int = -1
    early_stopping_state: Optional[Dict[str, Any]] = None
    training_history: List[Dict[str, Any]] = field(default_factory=list)
    sampler_state: Optional[Dict[str, Any]] = None
    streaming_cursor: Optional[int] = None
    completed_shard_ids: List[int] = field(default_factory=list)
    epochs_without_improvement: int = 0

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingState":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    def record_epoch(self, metrics: Dict[str, Any]) -> None:
        """Append one epoch's metrics to the in-memory history."""

        self.training_history.append(dict(metrics))

    def advance_step(self, *, optimizer_step: bool = False) -> None:
        self.global_step += 1
        self.batch_position += 1
        if optimizer_step:
            self.optimizer_step += 1

    def begin_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)
        self.batch_position = 0


__all__ = ["TrainingState"]
