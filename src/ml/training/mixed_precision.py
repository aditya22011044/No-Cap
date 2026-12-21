"""Mixed-precision and device selection.

Selects bf16 / fp16 / fp32 automatically (``mixed_precision: auto``): bf16 when
the CUDA device supports it, fp16 otherwise on CUDA, fp32 on CPU. A
:class:`torch.cuda.amp.GradScaler` is only used for fp16. The
:class:`MixedPrecision` wrapper centralises autocast, backward scaling and
optimizer stepping so the training loop stays readable.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Mapping, Optional

from src.utils.errors import ConfigurationError, DependencyError

_VALID = {"auto", "bf16", "fp16", "fp32", "float16", "bfloat16", "float32"}


def _require_torch() -> Any:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - dependency guard
        raise DependencyError(
            "PyTorch is required for mixed-precision training.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
        ) from exc
    return torch


def _get(config: Any, key: str, default: Any) -> Any:
    try:
        return config.get(key, default)
    except Exception:  # pragma: no cover - defensive
        return default


def resolve_device(device: str = "auto") -> str:
    """Resolve ``"auto"`` to ``cuda`` when available, else ``cpu``."""

    torch = _require_torch()
    if device and device != "auto":
        return str(device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def select_precision(preference: str, device: str) -> str:
    """Resolve a mixed-precision preference to ``bf16`` / ``fp16`` / ``fp32``."""

    torch = _require_torch()
    pref = str(preference or "auto").lower()
    if pref not in _VALID:
        raise ConfigurationError(f"Unknown mixed_precision '{preference}'. Valid: {sorted(_VALID)}.")
    if pref in {"fp32", "float32"}:
        return "fp32"
    if pref in {"bf16", "bfloat16"}:
        return "bf16" if _supports_bf16(device) else "fp16" if str(device).startswith("cuda") else "fp32"
    if pref in {"fp16", "float16"}:
        return "fp16" if str(device).startswith("cuda") else "fp32"
    # auto
    if str(device).startswith("cuda"):
        return "bf16" if _supports_bf16(device) else "fp16"
    _ = torch
    return "fp32"


def _supports_bf16(device: str) -> bool:
    torch = _require_torch()
    if not str(device).startswith("cuda"):
        return False
    try:
        return bool(torch.cuda.is_bf16_supported())
    except Exception:  # pragma: no cover - old torch
        return False


def _dtype_for(precision: str, device: str) -> Any:
    torch = _require_torch()
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.float32


class MixedPrecision:
    """Autocast + GradScaler bundle for one training run."""

    def __init__(self, device: str, precision: str) -> None:
        self.torch = _require_torch()
        self.device = device
        self.precision = precision
        self.dtype = _dtype_for(precision, device)
        self.enabled = precision in {"bf16", "fp16"} and str(device).startswith("cuda")
        self.scaler: Optional[Any] = None
        if self.enabled and precision == "fp16":
            self.scaler = self._build_scaler()

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "MixedPrecision":
        device = resolve_device(str(_get(config, "device", "auto")))
        precision = select_precision(str(_get(config, "mixed_precision", "auto")), device)
        return cls(device, precision)

    # ------------------------------------------------------------------ #
    def _build_scaler(self) -> Any:
        torch = self.torch
        device_type = "cuda"
        try:
            return torch.amp.GradScaler(device_type, enabled=True)
        except Exception:  # pragma: no cover - older torch
            return torch.cuda.amp.GradScaler(enabled=True)

    def autocast(self) -> Any:
        """Return the autocast context manager (or a null context)."""

        if not self.enabled:
            return nullcontext()
        device_type = "cuda" if str(self.device).startswith("cuda") else "cpu"
        try:
            return self.torch.amp.autocast(device_type=device_type, dtype=self.dtype)
        except Exception:  # pragma: no cover - older torch
            return self.torch.cuda.amp.autocast(dtype=self.dtype)

    def scale(self, loss: Any) -> Any:
        """Scale the loss (fp16) or pass it through unchanged."""

        return self.scaler.scale(loss) if self.scaler is not None else loss

    def step(self, optimizer: Any) -> None:
        """Run one optimizer step, un-scaling gradients when needed."""

        if self.scaler is not None:
            self.scaler.step(optimizer)
        else:
            optimizer.step()

    def update(self) -> None:
        if self.scaler is not None:
            self.scaler.update()

    def unscale_(self, optimizer: Any) -> None:
        if self.scaler is not None:
            self.scaler.unscale_(optimizer)

    # ---- serialisation ------------------------------------------------ #
    def state_dict(self) -> Optional[dict]:
        return self.scaler.state_dict() if self.scaler is not None else None

    def load_state_dict(self, state: Optional[dict]) -> None:
        if self.scaler is not None and state:
            self.scaler.load_state_dict(state)


def build_mixed_precision(config: Mapping[str, Any]) -> MixedPrecision:
    return MixedPrecision.from_config(config)


def resolve_dtype(precision: str, device: str) -> Any:
    """Public helper returning the torch dtype for a precision string."""

    return _dtype_for(precision, device)


__all__ = [
    "MixedPrecision",
    "build_mixed_precision",
    "select_precision",
    "resolve_device",
    "resolve_dtype",
]
