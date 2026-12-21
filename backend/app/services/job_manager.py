"""In-process background jobs with progress + Server-Sent Events.

NO-CAP AI deliberately avoids Celery/Redis: jobs run in a bounded thread pool
inside the FastAPI process. Each job exposes a :class:`JobStatus` snapshot and an
append-only event stream (consumed by ``GET /api/jobs/{id}/events`` via SSE).

The manager is framework-agnostic: it does not import FastAPI, so it can be unit
tested directly.
"""

from __future__ import annotations

import queue
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional

from backend.app.schemas.jobs import JobEvent, JobStatus
from src.utils.errors import NoCapError, ValidationError
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

_TERMINAL = frozenset({"completed", "failed", "cancelled"})
_DEFAULT_STREAM_TIMEOUT = 15.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobCancelled(NoCapError):
    """Raised from inside a job body when a cancellation has been requested."""

    status_code = 499
    error_code = "job_cancelled"


class JobHandle:
    """Handle passed to a job body to report progress and observe cancellation."""

    def __init__(self, job: "_Job") -> None:
        self._job = job

    @property
    def job_id(self) -> str:
        return self._job.job_id

    @property
    def cancelled(self) -> bool:
        return self._job.cancel_event.is_set()

    def check_cancelled(self) -> None:
        """Raise :class:`JobCancelled` when cancellation was requested."""

        if self.cancelled:
            raise JobCancelled("Job cancelled by request.")

    def update(
        self,
        *,
        progress: Optional[float] = None,
        stage: Optional[str] = None,
        message: Optional[str] = None,
    ) -> None:
        """Publish a progress update for this job."""

        self._job.publish(progress=progress, stage=stage, message=message)


class _Job:
    """Mutable live state for a single background job."""

    def __init__(self, job_id: str, kind: str) -> None:
        self.job_id = job_id
        self.kind = kind
        self.status: str = "queued"
        self.progress: Optional[float] = 0.0
        self.stage: Optional[str] = None
        self.message: Optional[str] = None
        self.result: Any = None
        self.error: Optional[Dict[str, Any]] = None
        self.created_at = _now()
        self.updated_at = self.created_at
        self.events: "queue.Queue[Optional[JobEvent]]" = queue.Queue()
        self.cancel_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # ---- event emission ------------------------------------------------ #
    def _emit(self, event: str, **fields: Any) -> None:
        self.events.put(
            JobEvent(
                job_id=self.job_id,
                event=event,
                timestamp=_now(),
                **fields,
            )
        )

    def publish(
        self,
        *,
        progress: Optional[float] = None,
        stage: Optional[str] = None,
        message: Optional[str] = None,
    ) -> None:
        with self._lock:
            if progress is not None:
                self.progress = float(progress)
            if stage is not None:
                self.stage = stage
            if message is not None:
                self.message = message
            self.status = "running" if self.status == "queued" else self.status
            self.updated_at = _now()
        self._emit("progress", progress=self.progress, stage=self.stage, message=self.message)

    def start(self) -> None:
        with self._lock:
            self.status = "running"
            self.updated_at = _now()
        self._emit("started", stage=self.stage, message=self.message)

    def succeed(self, result: Any) -> None:
        with self._lock:
            self.status = "completed"
            self.progress = 1.0
            self.result = result
            self.updated_at = _now()
        self._emit("completed", progress=1.0, stage="completed", data={"analysis_id": getattr(result, "analysis_id", None)})
        self.events.put(None)

    def fail(self, error: Dict[str, Any]) -> None:
        with self._lock:
            self.status = "failed"
            self.error = error
            self.updated_at = _now()
        self._emit("failed", stage="failed", message=error.get("message"), data=error)
        self.events.put(None)

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._lock:
            if self.status in _TERMINAL:
                return
            self.status = "cancelled"
            self.updated_at = _now()
        self._emit("cancelled", stage="cancelled", message="Job cancelled.")
        self.events.put(None)


class JobManager:
    """Bounded in-process job runner with SSE event streams."""

    def __init__(self, settings: Any, *, max_workers: Optional[int] = None) -> None:
        self.settings = settings
        self.max_workers = max(1, int(max_workers or getattr(settings, "concurrent_jobs", 2) or 2))
        self._jobs: Dict[str, _Job] = {}
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(self.max_workers)

    # ------------------------------------------------------------------ #
    # Submission
    # ------------------------------------------------------------------ #
    def submit(self, kind: str, runner: Callable[[JobHandle], Any]) -> JobStatus:
        """Schedule ``runner`` in the background and return its initial status."""

        job_id = "job_" + uuid.uuid4().hex[:20]
        job = _Job(job_id, kind)
        with self._lock:
            self._jobs[job_id] = job

        def _target() -> None:
            with self._slots:
                if job.cancel_event.is_set():
                    job.cancel()
                    return
                job.start()
                handle = JobHandle(job)
                try:
                    result = runner(handle)
                except JobCancelled:
                    job.cancel()
                    return
                except NoCapError as exc:
                    job.fail(exc.to_dict())
                    return
                except Exception as exc:  # noqa: BLE001 - unexpected failures must be reported
                    _logger.exception("Background job %s failed: %s", job_id, exc)
                    job.fail({"error": "internal_error", "message": str(exc), "hint": None, "context": {}})
                    return
                if job.cancel_event.is_set():
                    job.cancel()
                    return
                job.succeed(result)

        thread = threading.Thread(target=_target, name=f"nocap-{job_id}", daemon=True)
        job.thread = thread
        thread.start()
        return self._status(job)

    # ------------------------------------------------------------------ #
    # Reads
    # ------------------------------------------------------------------ #
    def get(self, job_id: str) -> Optional[JobStatus]:
        job = self._jobs.get(job_id)
        return self._status(job) if job is not None else None

    def require(self, job_id: str) -> JobStatus:
        status = self.get(job_id)
        if status is None:
            raise ValidationError(
                f"Unknown job '{job_id}'.",
                hint="Jobs are in-process; the id may belong to a previous restart.",
                context={"job_id": job_id},
            )
        return status

    def cancel(self, job_id: str) -> JobStatus:
        job = self._jobs.get(job_id)
        if job is None:
            raise ValidationError(
                f"Unknown job '{job_id}'.",
                hint="Jobs are in-process; the id may belong to a previous restart.",
                context={"job_id": job_id},
            )
        job.cancel()
        return self._status(job)

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for job in self._jobs.values() if job.status not in _TERMINAL)

    def list_jobs(self) -> List[JobStatus]:
        with self._lock:
            return [self._status(job) for job in self._jobs.values()]

    # ------------------------------------------------------------------ #
    # Event stream
    # ------------------------------------------------------------------ #
    def stream(self, job_id: str, *, timeout: float = _DEFAULT_STREAM_TIMEOUT) -> Iterator[JobEvent]:
        """Yield events for ``job_id`` until it reaches a terminal state."""

        status = self.require(job_id)
        job = self._jobs[job_id]

        # Always emit the current snapshot first so reconnecting clients re-sync.
        yield JobEvent(
            job_id=job_id,
            event="snapshot",
            progress=status.progress,
            stage=status.stage,
            message=status.message,
            data={"status": status.status},
            timestamp=_now(),
        )
        if status.status in _TERMINAL:
            return

        while True:
            try:
                event = job.events.get(timeout=timeout)
            except queue.Empty:
                yield JobEvent(job_id=job_id, event="ping", timestamp=_now())
                continue
            if event is None:
                break
            yield event
            if event.event in _TERMINAL:
                break

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    @staticmethod
    def _status(job: _Job) -> JobStatus:
        return JobStatus(
            job_id=job.job_id,
            kind=job.kind,
            status=job.status,  # type: ignore[arg-type]
            progress=job.progress,
            stage=job.stage,
            message=job.message,
            result=job.result,
            error=job.error,
            created_at=job.created_at,
            updated_at=job.updated_at,
        )


__all__ = ["JobManager", "JobHandle", "JobCancelled"]
