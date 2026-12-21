"""Unit tests for the foundation-model adapter loading guards.

These tests never load real weights: they exercise the CPU memory guard that
turns a would-be native out-of-memory crash into a graceful
:class:`~src.utils.errors.ModelNotReadyError`.
"""

from __future__ import annotations

import unittest
from unittest import mock

from src.ml.foundation import adapters
from src.ml.foundation.adapters import QwenVLService
from src.utils.errors import ModelNotReadyError


class FoundationGuardTest(unittest.TestCase):
    def test_available_ram_bytes_is_positive(self) -> None:
        available = adapters._available_ram_bytes()
        self.assertIsNotNone(available)
        self.assertGreater(available, 0)

    def test_checkpoint_bytes_none_for_unknown_model(self) -> None:
        self.assertIsNone(adapters._checkpoint_bytes("nocap/definitely-not-cached-xyz"))

    def test_guard_raises_when_model_exceeds_ram(self) -> None:
        service = QwenVLService("Qwen/Qwen2.5-VL-3B-Instruct", device="cpu", allow_download=False)
        with mock.patch.object(adapters, "_checkpoint_bytes", return_value=8_000_000_000), \
                mock.patch.object(adapters, "_available_ram_bytes", return_value=1_000_000_000):
            with self.assertRaises(ModelNotReadyError) as ctx:
                service._guard_cpu_memory()
        self.assertIn("needs", ctx.exception.message)

    def test_guard_passes_when_model_fits(self) -> None:
        service = QwenVLService("Qwen/Qwen2.5-VL-3B-Instruct", device="cpu", allow_download=False)
        with mock.patch.object(adapters, "_checkpoint_bytes", return_value=1_000_000_000), \
                mock.patch.object(adapters, "_available_ram_bytes", return_value=16_000_000_000):
            service._guard_cpu_memory()  # must not raise

    def test_load_degrades_before_touching_weights(self) -> None:
        service = QwenVLService("Qwen/Qwen2.5-VL-3B-Instruct", device="cpu", allow_download=False)
        with mock.patch.object(adapters, "_checkpoint_bytes", return_value=8_000_000_000), \
                mock.patch.object(adapters, "_available_ram_bytes", return_value=1_000_000_000):
            with self.assertRaises(ModelNotReadyError):
                service.load()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
