"""Learning-rate scheduler construction (cosine / linear / plateau / none).

Design notes on horizon changes (Scenario C — the training config's ``max_epochs``
is increased and training is extended):

* ``cosine`` / ``linear`` schedules are step-based and expose a mutable horizon
  dict on the returned scheduler. :func:`recompute_horizon` updates that horizon
  so the LR curve is stretched over the new total number of optimizer steps,
  without losing the current optimizer step position.
* ``plateau`` reacts to validation metrics and needs no horizon.
* ``none`` returns ``None`` (constant learning rate).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional

from src.utils.errors import ConfigurationError, DependencyError


def _require_torch() -> Any:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - dependency guard
        raise DependencyError(
            "PyTorch is required to build a scheduler.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
        ) from exc
    return torch


def _get(config: Any, key: str, default: Any) -> Any:
    try:
        return config.get(key, default)
    except Exception:  # pragma: no cover - defensive
        return default


def build_scheduler(
    optimizer: Any,
    config: Mapping[str, Any],
    *,
    steps_per_epoch: int,
    max_epochs: Optional[int] = None,
) -> Optional[Any]:
    """Build a scheduler for ``optimizer``; returns ``None`` for ``none``."""

    torch = _require_torch()
    name = str(_get(config, "scheduler", "cosine")).lower()
    epochs = int(max_epochs if max_epochs is not None else _get(config, "max_epochs", 20))
    total_steps = max(1, int(steps_per_epoch) * max(1, epochs))
    warmup_ratio = float(_get(config, "warmup_ratio", 0.0))
    warmup_steps = int(_get(config, "warmup_steps", 0)) or int(round(warmup_ratio * total_steps))
    min_lr_ratio = float(_get(config, "min_lr_ratio", 0.05))

    if name in {"none", "constant", "off"}:
        return None
    if name in {"cosine", "linear"}:
        horizon = {"total": total_steps, "warmup": warmup_steps, "min": min_lr_ratio, "kind": name}

        def lr_lambda(step: int) -> float:
            total = max(1, horizon["total"])
            warmup = horizon["warmup"]
            if warmup > 0 and step < warmup:
                return float((step + 1) / max(1, warmup))
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            if horizon["kind"] == "linear":
                return float(max(horizon["min"], 1.0 - progress))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return float(horizon["min"] + (1.0 - horizon["min"]) * cosine)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scheduler._nocap_horizon = horizon  # type: ignore[attr-defined]
        return scheduler
    if name in {"plateau", "reduce_on_plateau", "reduce_lr_on_plateau"}:
        mode = str(_get(config, "plateau_mode", "max"))
        factor = float(_get(config, "plateau_factor", 0.5))
        patience = int(_get(config, "plateau_patience", 2))
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience
        )
    raise ConfigurationError(
        f"Unknown scheduler '{name}'. Supported: cosine, linear, plateau, none.",
    )


def scheduler_name(config: Mapping[str, Any]) -> str:
    return str(_get(config, "scheduler", "cosine")).lower()


def scheduler_state_dict(scheduler: Optional[Any]) -> Optional[dict]:
    return scheduler.state_dict() if scheduler is not None else None


def load_scheduler_state(scheduler: Optional[Any], state: Optional[dict]) -> None:
    if scheduler is not None and state:
        scheduler.load_state_dict(state)


def is_metric_scheduler(scheduler: Optional[Any]) -> bool:
    """Return True when the scheduler must be stepped with a validation metric."""

    if scheduler is None:
        return False
    try:
        import torch

        return isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
    except Exception:  # pragma: no cover - defensive
        return False


def recompute_horizon(scheduler: Optional[Any], new_total_steps: int) -> None:
    """Stretch a cosine/linear schedule over a new horizon (Scenario C)."""

    if scheduler is None:
        return
    horizon = getattr(scheduler, "_nocap_horizon", None)
    if isinstance(horizon, dict):
        horizon["total"] = max(1, int(new_total_steps))


def lr_lambda_factory(kind: str, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> Callable[[int], float]:
    """Public helper returning the schedule lambda (useful for tests)."""

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float((step + 1) / max(1, warmup_steps))
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        if kind == "linear":
            return float(max(min_lr_ratio, 1.0 - progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return lr_lambda


__all__ = [
    "build_scheduler",
    "scheduler_name",
    "scheduler_state_dict",
    "load_scheduler_state",
    "is_metric_scheduler",
    "recompute_horizon",
    "lr_lambda_factory",
]
