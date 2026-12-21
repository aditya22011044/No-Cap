"""Reproducibility helpers for random number generators."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np


def set_global_seed(seed: int = 42, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy and (if available) PyTorch RNGs."""

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:  # PyTorch is optional in lightweight environments.
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:  # pragma: no cover - torch optional
        pass


def capture_rng_state() -> dict[str, Any]:
    """Capture RNG state for checkpointing."""

    state: dict[str, Any] = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
    }
    try:
        import torch

        state["torch_random_state"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["cuda_random_states"] = torch.cuda.get_rng_state_all()
    except Exception:  # pragma: no cover - torch optional
        pass
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG state previously produced by :func:`capture_rng_state`."""

    if "python_random_state" in state and state["python_random_state"] is not None:
        random.setstate(state["python_random_state"])
    if "numpy_random_state" in state and state["numpy_random_state"] is not None:
        np.random.set_state(state["numpy_random_state"])
    try:
        import torch

        if state.get("torch_random_state") is not None:
            torch.set_rng_state(state["torch_random_state"])
        cuda_states = state.get("cuda_random_states")
        if cuda_states is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_states)
    except Exception:  # pragma: no cover - torch optional
        pass
