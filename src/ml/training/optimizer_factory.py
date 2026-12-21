"""Optimizer construction (AdamW / Adam / SGD).

Builds parameter groups that exclude biases and LayerNorm weights from weight
decay, matching the training config contract in ``configs/training/common.yaml``.
"""

from __future__ import annotations

from typing import Any, List, Mapping

from src.utils.errors import ConfigurationError, DependencyError


def _require_torch() -> Any:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - dependency guard
        raise DependencyError(
            "PyTorch is required to build an optimizer.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
        ) from exc
    return torch


def _get(config: Any, key: str, default: Any) -> Any:
    try:
        return config.get(key, default)
    except Exception:  # pragma: no cover - defensive
        return default


def split_weight_decay_params(model: Any, weight_decay: float) -> List[dict]:
    """Split parameters into decay / no-decay groups (biases & norms excluded)."""

    decay: List[Any] = []
    no_decay: List[Any] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    groups: List[dict] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    if not groups:
        groups.append({"params": list(model.parameters()), "weight_decay": float(weight_decay)})
    return groups


def build_optimizer(model: Any, config: Mapping[str, Any], **overrides: Any) -> Any:
    """Return an optimizer configured by ``config``.

    Supported ``optimizer`` values: ``adamw`` (default), ``adam``, ``sgd``.
    """

    torch = _require_torch()
    name = str(_get(config, "optimizer", "adamw")).lower()
    lr = float(overrides.get("lr", _get(config, "learning_rate", 3e-4)))
    weight_decay = float(overrides.get("weight_decay", _get(config, "weight_decay", 1e-4)))
    momentum = float(_get(config, "momentum", 0.9))
    param_groups = split_weight_decay_params(model, weight_decay)

    if name in {"adamw"}:
        return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    if name in {"adam"}:
        return torch.optim.Adam(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    if name in {"sgd"}:
        for group in param_groups:
            group["momentum"] = momentum
        return torch.optim.SGD(param_groups, lr=lr)
    raise ConfigurationError(
        f"Unknown optimizer '{name}'. Supported: adamw, adam, sgd.",
        hint="Set 'optimizer' in the training config to adamw/adam/sgd.",
    )


def optimizer_name(config: Mapping[str, Any]) -> str:
    return str(_get(config, "optimizer", "adamw")).lower()


__all__ = ["build_optimizer", "split_weight_decay_params", "optimizer_name"]
