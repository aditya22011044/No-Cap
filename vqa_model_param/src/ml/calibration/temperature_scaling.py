"""Temperature scaling for post-hoc probability calibration.

Learns a single scalar temperature ``T`` on a **calibration split** that minimises
the negative log-likelihood of the (already trained) model's logits, then divides
the logits by ``T`` before the softmax. Calibration must never be fitted on the
test split — see :func:`ensure_calibration_split`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from src.utils.errors import DependencyError, ValidationError

#: Default split used to fit calibration parameters.
CALIBRATION_SPLIT = "calibration"


def _require_torch() -> Any:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - dependency guard
        raise DependencyError(
            "PyTorch is required for temperature scaling.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
        ) from exc
    return torch


def ensure_calibration_split(split: Optional[str], *, default: str = CALIBRATION_SPLIT) -> str:
    """Return a safe calibration split name, rejecting the test split."""

    if split == "test":
        raise ValidationError(
            "Calibration must never be fitted on the test split.",
            hint="Use the dedicated 'calibration' split.",
        )
    return split or default


class TemperatureScaler:
    """A single scalar temperature fitted by minimising calibration NLL."""

    def __init__(self, temperature: float = 1.0, *, split: Optional[str] = None) -> None:
        self.temperature = float(temperature)
        self.split = ensure_calibration_split(split)

    # ------------------------------------------------------------------ #
    def fit(
        self,
        logits: "np.ndarray",
        labels: Sequence[int],
        *,
        max_iter: int = 50,
        lr: float = 0.01,
    ) -> "TemperatureScaler":
        """Fit the temperature on ``(logits, labels)`` from the calibration split."""

        torch = _require_torch()
        logit_array = np.asarray(logits, dtype=np.float32)
        label_array = np.asarray([int(v) for v in labels], dtype=np.int64)
        if logit_array.ndim != 2 or logit_array.shape[0] != label_array.shape[0]:
            raise ValidationError("logits must be [N, C] and match the number of labels.")
        if logit_array.shape[0] == 0:
            return self

        logits_t = torch.as_tensor(logit_array)
        labels_t = torch.as_tensor(label_array)
        temperature = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.LBFGS([temperature], lr=float(lr), max_iter=int(max_iter))
        criterion = torch.nn.CrossEntropyLoss()

        def closure() -> Any:
            optimizer.zero_grad()
            scaled = logits_t / temperature.clamp(min=1e-3)
            loss = criterion(scaled, labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float(temperature.detach().clamp(min=1e-3).item())
        return self

    def transform(self, logits: "np.ndarray", *, return_logits: bool = False) -> "np.ndarray":
        """Scale ``logits`` and return calibrated probabilities (or scaled logits)."""

        torch = _require_torch()
        tensor = torch.as_tensor(np.asarray(logits, dtype=np.float32)) / max(self.temperature, 1e-3)
        if return_logits:
            return tensor.detach().cpu().numpy()
        probabilities = torch.softmax(tensor, dim=-1)
        return probabilities.detach().cpu().numpy().astype(np.float64)

    # ------------------------------------------------------------------ #
    def state_dict(self) -> Dict[str, Any]:
        return {"method": "temperature", "temperature": self.temperature, "split": self.split}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if state:
            self.temperature = float(state.get("temperature", self.temperature))
            self.split = state.get("split", self.split)


def fit_temperature(
    logits: "np.ndarray", labels: Sequence[int], *, split: Optional[str] = None, **kwargs: Any
) -> TemperatureScaler:
    """Convenience helper returning a fitted :class:`TemperatureScaler`."""

    return TemperatureScaler(split=split).fit(logits, labels, **kwargs)


__all__ = ["TemperatureScaler", "fit_temperature", "ensure_calibration_split", "CALIBRATION_SPLIT"]
