"""Retry, backoff and resumability helpers for remote access.

Provides exponential backoff with jitter, explicit 429/``Retry-After`` handling,
bounded prefetch limits, a failed-sample tracker and a resumable processing state.
The decorator :func:`with_retry` and the :class:`RetryPolicy` are the primary
public API.
"""

from __future__ import annotations

import functools
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypeVar

from src.utils.errors import DatasetAccessError
from src.utils.io import atomic_write_json, read_json
from src.utils.logging_utils import get_logger

__all__ = ["RetryPolicy", "with_retry", "FailureTracker", "ResumableState"]

_LOGGER = get_logger(__name__)
T = TypeVar("T")

_RETRYABLE_STATUS = (408, 429, 500, 502, 503, 504)


def _status_code(exc: BaseException) -> Optional[int]:
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    if response is not None and isinstance(getattr(response, "status_code", None), int):
        return int(response.status_code)
    return None


def _retry_after(exc: BaseException) -> Optional[float]:
    response = getattr(exc, "response", None) or getattr(exc, "headers", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is None and isinstance(response, dict):
        headers = response
    if headers is None:
        return None
    value = None
    try:
        value = headers.get("Retry-After") or headers.get("retry-after")
    except AttributeError:
        return None
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass
class RetryPolicy:
    """Configuration for retrying transient remote failures."""

    max_retries: int = 5
    backoff_seconds: float = 2.0
    max_backoff_seconds: float = 60.0
    jitter: float = 0.5
    connect_timeout: float = 20.0
    read_timeout: float = 60.0
    max_concurrent_requests: int = 4
    retry_status_codes: tuple[int, ...] = _RETRYABLE_STATUS
    respect_retry_after: bool = True

    def compute_delay(self, attempt: int, retry_after: Optional[float] = None) -> float:
        """Return the backoff delay (seconds) for a zero-based ``attempt``."""

        base = min(self.max_backoff_seconds, self.backoff_seconds * (2**attempt))
        delay = base + random.uniform(0.0, self.jitter * base)
        if retry_after is not None:
            delay = max(delay, retry_after)
        return min(delay, self.max_backoff_seconds * 2.0)

    def should_retry(self, exc: BaseException) -> bool:
        """Return ``True`` if ``exc`` represents a retryable condition."""

        code = _status_code(exc)
        if code is not None:
            return code in self.retry_status_codes
        return isinstance(exc, (ConnectionError, TimeoutError, OSError))

    def run(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Call ``func`` with retries; re-raise the last error if all fail."""

        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            try:
                return func(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - policy decides retryability
                last_exc = exc
                if attempt >= self.max_retries or not self.should_retry(exc):
                    raise
                delay = self.compute_delay(attempt, _retry_after(exc) if self.respect_retry_after else None)
                _LOGGER.warning("Retry %d/%d after %.2fs: %s", attempt + 1, self.max_retries, delay, exc)
                time.sleep(delay)
        assert last_exc is not None  # pragma: no cover - loop always raises first
        raise last_exc

    @classmethod
    def from_config(cls, config: Any) -> "RetryPolicy":
        """Build a policy from a ``Config``-like object (``remote.*`` keys)."""

        if config is None:
            return cls()
        get = getattr(config, "get", None)
        if get is None:
            return cls()
        return cls(
            max_retries=int(get("remote.max_retries", 5) or 5),
            backoff_seconds=float(get("remote.backoff_seconds", 2.0) or 2.0),
            connect_timeout=float(get("remote.connect_timeout_seconds", 20) or 20),
            read_timeout=float(get("remote.read_timeout_seconds", 60) or 60),
            max_concurrent_requests=int(get("remote.max_concurrent_requests", 4) or 4),
        )


def with_retry(policy: Optional[RetryPolicy] = None) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator applying :class:`RetryPolicy` to a callable."""

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            return (policy or RetryPolicy()).run(func, *args, **kwargs)

        return wrapper

    return decorator


@dataclass
class FailureTracker:
    """Track repeatedly-failing samples so they can be skipped and reported."""

    max_failures: int = 3
    _failures: dict[str, int] = field(default_factory=dict)

    def record_failure(self, sample_id: str) -> int:
        """Increment the failure count for ``sample_id`` and return it."""

        self._failures[sample_id] = self._failures.get(sample_id, 0) + 1
        return self._failures[sample_id]

    def should_skip(self, sample_id: str) -> bool:
        return self._failures.get(sample_id, 0) >= self.max_failures

    @property
    def failed_ids(self) -> list[str]:
        return sorted(self._failures)

    def to_dict(self) -> dict[str, Any]:
        return {"failed_ids": self.failed_ids, "counts": dict(self._failures)}


@dataclass
class ResumableState:
    """Persist a set of completed ids so a run can resume after interruption."""

    state_path: str
    _done: set[str] = field(default_factory=set)
    _loaded: bool = False

    def load(self) -> set[str]:
        """Load completed ids from disk (idempotent)."""

        if not self._loaded:
            try:
                data = read_json(self.state_path)
                self._done = set(data.get("done", []))
            except (FileNotFoundError, ValueError):
                self._done = set()
            self._loaded = True
        return self._done

    def is_done(self, sample_id: str) -> bool:
        return sample_id in self.load()

    def mark_done(self, sample_id: str) -> None:
        self.load().add(sample_id)

    def save(self) -> None:
        """Persist completed ids atomically."""

        if not self.state_path:
            raise DatasetAccessError("ResumableState requires a state_path to persist progress.")
        atomic_write_json(self.state_path, {"done": sorted(self._done), "count": len(self._done)})
