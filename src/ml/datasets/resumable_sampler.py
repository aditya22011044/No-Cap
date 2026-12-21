"""Deterministic, checkpointable sampler.

:class:`ResumableSampler` produces a per-epoch permutation that is fully
determined by ``(seed, epoch)`` and tracks a resume ``position`` within the
epoch. Its :meth:`state_dict` is persisted as ``sampler_state`` in checkpoints so
that a resumed run continues from the exact batch it stopped at.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, Optional

import numpy as np

from src.utils.errors import DependencyError

try:  # torch is optional at import time.
    import torch  # noqa: F401
    from torch.utils.data import Sampler as _TorchSampler
except Exception:  # pragma: no cover - torch optional
    torch = None  # type: ignore[assignment]

    class _TorchSampler:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise DependencyError(
                "PyTorch is required for the resumable sampler.",
                hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
            )


class ResumableSampler(_TorchSampler):
    """Indexed sampler with exact, serialisable resume state."""

    def __init__(
        self,
        data_source: Any,
        *,
        shuffle: bool = True,
        seed: int = 42,
        epoch: int = 0,
        position: int = 0,
        num_samples: Optional[int] = None,
    ) -> None:
        if num_samples is None:
            try:
                num_samples = len(data_source)
            except TypeError as exc:  # pragma: no cover - defensive
                raise DependencyError(
                    "ResumableSampler needs a sized data_source or an explicit num_samples.",
                ) from exc
        self.num_samples = int(num_samples)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.position = int(position) % max(1, self.num_samples) if self.num_samples else 0

    # ------------------------------------------------------------------ #
    def _indices(self, epoch: int) -> np.ndarray:
        if self.num_samples <= 0:
            return np.zeros((0,), dtype=np.int64)
        if not self.shuffle:
            return np.arange(self.num_samples, dtype=np.int64)
        rng = np.random.default_rng((self.seed, int(epoch)))
        return rng.permutation(self.num_samples).astype(np.int64)

    def __iter__(self) -> Iterator[int]:
        indices = self._indices(self.epoch)
        for idx in indices[self.position :]:
            yield int(idx)

    def __len__(self) -> int:
        return max(0, self.num_samples - self.position)

    # ---- epoch / position --------------------------------------------- #
    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.position = 0

    def advance(self, steps: int) -> None:
        """Record that ``steps`` samples have been consumed this epoch."""

        self.position = min(self.num_samples, self.position + int(steps))

    def reset(self) -> None:
        self.position = 0

    # ---- serialisation ------------------------------------------------ #
    def state_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "position": self.position,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "num_samples": self.num_samples,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.epoch = int(state.get("epoch", self.epoch))
        self.position = int(state.get("position", 0))
        self.seed = int(state.get("seed", self.seed))
        self.shuffle = bool(state.get("shuffle", self.shuffle))
        if state.get("num_samples") is not None:
            self.num_samples = int(state["num_samples"])

    @classmethod
    def from_state(cls, data_source: Any, state: Dict[str, Any]) -> "ResumableSampler":
        sampler = cls(data_source, num_samples=state.get("num_samples"))
        sampler.load_state_dict(state)
        return sampler


__all__ = ["ResumableSampler"]
