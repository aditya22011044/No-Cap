"""Unit tests for remote dataset access, capability detection, caching and retry."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.remote import (
    AccessMode,
    BoundedCache,
    CocoRemoteAccess,
    GqaRemoteAccess,
    RemoteDatasetSpec,
    RetryPolicy,
    VqaRemoteAccess,
)
from src.utils.errors import ConfigurationError, StreamingNotSupportedError


class _FakeHttpError(Exception):
    def __init__(self, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.response = type(
            "Resp",
            (),
            {"status_code": status_code, "headers": {"Retry-After": retry_after} if retry_after else {}},
        )()


class RemoteAccessTest(unittest.TestCase):
    def test_strict_streaming_rejects_archive_only_packaging(self) -> None:
        spec = RemoteDatasetSpec(dataset_id="snikhilrao/coco-2017", access=AccessMode.STRICT_STREAMING)
        coco = CocoRemoteAccess(spec=spec)
        with patch.object(coco._resolver, "list_files", return_value=["coco2017.zip"]):
            cap = coco.capability_report()
            self.assertFalse(cap["supports_record_streaming"])
            self.assertTrue(cap["requires_download"])
            self.assertEqual(coco.list_files(), ["coco2017.zip"])
            with self.assertRaises(StreamingNotSupportedError) as ctx:
                coco.stream_records("instances_val2017.json")
            self.assertIn("instances_val2017.json", str(ctx.exception))

    def test_vqa_and_gqa_capability_reports(self) -> None:
        vqa = VqaRemoteAccess()
        gqa = GqaRemoteAccess()
        self.assertFalse(vqa.capability_report()["supports_record_streaming"])
        self.assertEqual(vqa.capability_report()["media_provider"], "coco2017")
        self.assertFalse(gqa.capability_report()["supports_record_streaming"])
        self.assertEqual(gqa.capability_report()["media_provider"], "visual_genome")
        with self.assertRaises(StreamingNotSupportedError):
            vqa.stream_records("v2_questions.json")
        with self.assertRaises(StreamingNotSupportedError):
            gqa.stream_records("val_balanced_questions.json")

    def test_bounded_cache_disabled_by_default_and_lru_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            disabled = BoundedCache(scratch_dir=tmp, enabled=False)
            with self.assertRaises(ConfigurationError):
                disabled.put("k1", b"abc")

            # Tiny max_cache_gb so 100 bytes triggers eviction of older keys
            cache = BoundedCache(
                scratch_dir=tmp,
                enabled=True,
                max_cache_gb=150.0 / (1024**3),
                min_free_gb=0.0,
            )
            stale_tmp = Path(tmp) / "incomplete.tmp"
            stale_tmp.write_bytes(b"partial")
            removed = cache.cleanup_incomplete()
            self.assertEqual(len(removed), 1)
            self.assertFalse(stale_tmp.exists())

            cache.put("a", b"x" * 100)
            cache.put("b", b"y" * 100)
            self.assertGreaterEqual(cache.stats()["bytes_transferred"], 200)
            self.assertLessEqual(cache.current_bytes, cache.max_bytes + 100)

    def test_retry_policy_backoff_and_429_handling(self) -> None:
        policy = RetryPolicy(max_retries=2, backoff_seconds=0.01, max_backoff_seconds=0.05, jitter=0.0)
        self.assertTrue(policy.should_retry(_FakeHttpError(429, "1")))
        self.assertFalse(policy.should_retry(_FakeHttpError(404)))

        attempts = {"n": 0}

        def flaky() -> str:
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise _FakeHttpError(503)
            return "ok"

        with patch("src.data.remote.retry_policy.time.sleep", return_value=None):
            self.assertEqual(policy.run(flaky), "ok")
        self.assertEqual(attempts["n"], 3)


if __name__ == "__main__":
    unittest.main()
