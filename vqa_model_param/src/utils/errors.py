"""Structured exception hierarchy for NO-CAP AI.

Every raised error carries an actionable ``message`` and, where relevant, a
``hint`` describing how the developer can resolve the problem. The backend maps
these types onto structured HTTP error responses.
"""

from __future__ import annotations

from typing import Any, Optional


class NoCapError(Exception):
    """Base class for all NO-CAP AI errors."""

    status_code: int = 500
    error_code: str = "nocap_error"

    def __init__(
        self,
        message: str,
        *,
        hint: Optional[str] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        self.message = message
        self.hint = hint
        self.context = context or {}
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": self.error_code,
            "message": self.message,
            "hint": self.hint,
            "context": self.context,
        }


class ConfigurationError(NoCapError):
    status_code = 400
    error_code = "configuration_error"


class DependencyError(NoCapError):
    status_code = 501
    error_code = "dependency_error"


class ModelNotReadyError(NoCapError):
    """Raised when an inference request needs a trained artifact that is absent."""

    status_code = 409
    error_code = "model_not_ready"


class DatasetAccessError(NoCapError):
    status_code = 502
    error_code = "dataset_access_error"


class StreamingNotSupportedError(DatasetAccessError):
    """Raised when strict streaming is requested but the source requires a full download."""

    error_code = "streaming_not_supported"


class CheckpointError(NoCapError):
    status_code = 500
    error_code = "checkpoint_error"


class IncompatibleCheckpointError(CheckpointError):
    error_code = "incompatible_checkpoint"


class ValidationError(NoCapError):
    status_code = 422
    error_code = "validation_error"
