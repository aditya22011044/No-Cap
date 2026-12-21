"""Application settings for the NO-CAP AI backend.

Settings are assembled from three layers (lowest to highest precedence):

1. Defaults declared on :class:`Settings`.
2. ``configs/inference.yaml`` (``runtime`` / ``uploads`` / ``security`` sections).
3. ``NOCAP_*`` environment variables (see ``.env.example``).

``pydantic-settings`` is used when installed so that ``NOCAP_*`` variables are
picked up automatically. When it is absent a pydantic ``BaseModel`` fallback
keeps the module importable so the app still starts; environment variables are
then read explicitly in :func:`build_settings`.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, List

from pydantic import Field

try:  # pragma: no cover - exercised only when pydantic-settings is absent
    from pydantic_settings import BaseSettings, SettingsConfigDict

    _HAS_PYDANTIC_SETTINGS = True
except Exception:  # noqa: BLE001 - fallback keeps the app importable
    from pydantic import BaseModel as BaseSettings  # type: ignore[assignment]

    SettingsConfigDict = dict  # type: ignore[assignment,misc]
    _HAS_PYDANTIC_SETTINGS = False

from src.utils.config import Config, load_config
from src.utils.errors import ConfigurationError
from src.utils.paths import ProjectPaths, get_paths


_DEFAULT_CORS = ["http://localhost:5173", "http://127.0.0.1:5173"]
_DEFAULT_IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp"]
_DEFAULT_VIDEO_TYPES = ["video/mp4", "video/avi", "video/x-msvideo", "video/webm"]


def _as_list(value: Any, default: List[str]) -> List[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return list(default)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _load_dotenv() -> None:
    """Populate ``os.environ`` from the project ``.env`` when python-dotenv is available.

    The repository-root ``.env`` is loaded explicitly so configuration is found
    regardless of the process working directory, with ``os.getcwd()`` used only
    as a fallback.
    """

    try:  # pragma: no cover - optional dependency
        from dotenv import load_dotenv
    except Exception:  # noqa: BLE001 - missing dotenv must not break boot
        return
    root_env = Path(__file__).resolve().parents[2] / ".env"
    candidates = [root_env, Path.cwd() / ".env"]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            load_dotenv(candidate, override=False)
        except Exception:  # noqa: BLE001 - malformed .env must not break boot
            continue
        return


class Settings(BaseSettings):
    """Resolved backend configuration."""

    model_config = SettingsConfigDict(env_prefix="NOCAP_", extra="ignore")

    # ---- Identity ----------------------------------------------------------
    app_name: str = "NO-CAP AI"
    version: str = "0.1.0"
    api_prefix: str = "/api"

    # ---- Paths -------------------------------------------------------------
    project_root: str = ""
    cache_root: str = ""
    artifacts_dir: str = ""
    reports_dir: str = ""
    upload_dir: str = ""

    # ---- Server ------------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # ---- Persistence -------------------------------------------------------
    database_url: str = ""

    # ---- Security / CORS ---------------------------------------------------
    cors_origins: List[str] = Field(default_factory=lambda: list(_DEFAULT_CORS))
    sanitize_logs: bool = True
    treat_retrieved_text_as_untrusted: bool = True
    send_media_to_external_apis: bool = False

    # ---- Uploads -----------------------------------------------------------
    max_image_mb: int = 20
    max_video_mb: int = 200
    allowed_image_types: List[str] = Field(default_factory=lambda: list(_DEFAULT_IMAGE_TYPES))
    allowed_video_types: List[str] = Field(default_factory=lambda: list(_DEFAULT_VIDEO_TYPES))
    upload_cleanup_after_seconds: int = 86_400

    # ---- Runtime -----------------------------------------------------------
    inference_timeout_seconds: int = 120
    concurrent_jobs: int = 2
    enable_reactive_mode: bool = True
    enable_proactive_mode: bool = True

    # ---- Model downloads ---------------------------------------------------
    allow_download: bool = False

    # ---- Derived helpers ---------------------------------------------------
    @property
    def paths(self) -> ProjectPaths:
        return get_paths(self.project_root or None)

    def max_upload_bytes(self, media_kind: str) -> int:
        limit_mb = self.max_video_mb if media_kind == "video" else self.max_image_mb
        return max(1, int(limit_mb)) * 1024 * 1024

    def allowed_types(self, media_kind: str) -> List[str]:
        return list(self.allowed_video_types if media_kind == "video" else self.allowed_image_types)


def _load_inference_config() -> Config:
    try:
        return load_config("inference")
    except ConfigurationError:
        return Config(data={}, name="empty")


def build_settings() -> Settings:
    """Assemble :class:`Settings` from defaults, config files and the environment."""

    _load_dotenv()
    paths = get_paths(os.environ.get("NOCAP_PROJECT_ROOT") or None)
    config = _load_inference_config()

    uploads: dict[str, Any] = config.get("uploads", {}) or {}
    security: dict[str, Any] = config.get("security", {}) or {}
    runtime: dict[str, Any] = config.get("runtime", {}) or {}

    database_url = os.environ.get("NOCAP_DATABASE_URL") or (
        f"sqlite:///{(paths.artifacts / 'nocap.db').as_posix()}"
    )
    cors = os.environ.get("NOCAP_CORS_ORIGINS")
    cors_origins = _as_list(cors, _as_list(security.get("cors_origins"), _DEFAULT_CORS))

    return Settings(
        project_root=str(paths.root),
        cache_root=str(paths.cache),
        artifacts_dir=str(paths.artifacts),
        reports_dir=str(paths.reports),
        upload_dir=str(paths.uploads),
        host=os.environ.get("NOCAP_BACKEND_HOST", "0.0.0.0"),
        port=int(os.environ.get("NOCAP_BACKEND_PORT", "8000")),
        log_level=os.environ.get("NOCAP_LOG_LEVEL", "INFO"),
        database_url=database_url,
        cors_origins=cors_origins,
        sanitize_logs=bool(security.get("sanitize_logs", True)),
        treat_retrieved_text_as_untrusted=bool(security.get("treat_retrieved_text_as_untrusted", True)),
        send_media_to_external_apis=_as_bool(
            os.environ.get("NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS"),
            default=bool(security.get("send_media_to_external_apis", False)),
        ),
        max_image_mb=int(uploads.get("max_image_mb", 20)),
        max_video_mb=int(uploads.get("max_video_mb", 200)),
        allowed_image_types=_as_list(uploads.get("allowed_image_types"), _DEFAULT_IMAGE_TYPES),
        allowed_video_types=_as_list(uploads.get("allowed_video_types"), _DEFAULT_VIDEO_TYPES),
        upload_cleanup_after_seconds=int(uploads.get("cleanup_after_seconds", 86_400)),
        inference_timeout_seconds=int(runtime.get("inference_timeout_seconds", 120)),
        concurrent_jobs=max(1, int(runtime.get("concurrent_jobs", 2))),
        enable_reactive_mode=bool(runtime.get("enable_reactive_mode", True)),
        enable_proactive_mode=bool(runtime.get("enable_proactive_mode", True)),
        allow_download=os.environ.get("NOCAP_ALLOW_MODEL_DOWNLOAD", "0") in {"1", "true", "True"},
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings singleton."""

    return build_settings()


def reset_settings_cache() -> None:
    """Clear the cached settings (used by tests and ``PUT /api/settings``)."""

    get_settings.cache_clear()


__all__ = [
    "Settings",
    "build_settings",
    "get_settings",
    "reset_settings_cache",
    "_HAS_PYDANTIC_SETTINGS",
]
