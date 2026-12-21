"""FastAPI application factory for the NO-CAP AI backend.

The backend is a modular monolith: a single process hosts the API routers and the
in-process :class:`~backend.app.services.job_manager.JobManager` (SSE-backed
background jobs). No external broker, container or paid service is required.

Startup is deliberately non-fatal: runtime directories are created, the SQLite
store is initialised **when SQLAlchemy is available**, and the service container
is built. Missing optional dependencies degrade gracefully instead of preventing
boot (the app must never auto-train or auto-download anything).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api import build_router
from backend.app.config import Settings, get_settings, reset_settings_cache
from backend.app.database.connection import SQLALCHEMY_AVAILABLE, init_db, reset_engine
from backend.app.services import init_services, reset_services
from src.utils.errors import NoCapError
from src.utils.logging_utils import configure_logging, get_logger

_logger = get_logger(__name__)


def _error_payload(
    *,
    code: str,
    message: str,
    hint: str | None = None,
    context: Dict[str, Any] | None = None,
    status: int | None = None,
) -> Dict[str, Any]:
    """Build a structured error body.

    The frontend reads ``detail``/``message``/``error`` and derives its error code
    from ``error_code``/``error``; all aliases are provided for compatibility.
    """

    payload: Dict[str, Any] = {
        "error": code,
        "error_code": code,
        "message": message,
        "detail": message,
        "hint": hint,
        "context": context or {},
    }
    if status is not None:
        payload["status"] = status
    return payload


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application startup/teardown hooks."""

    settings: Settings = app.state.settings

    # 1. Ensure runtime directories exist (idempotent, cheap).
    try:
        settings.paths.ensure_runtime_dirs()
    except Exception as exc:  # noqa: BLE001 - directory setup must not break boot
        _logger.warning("Could not prepare runtime directories: %s", exc)

    # 2. Initialise the database if the driver is available.
    app.state.database_ready = False
    if SQLALCHEMY_AVAILABLE:
        try:
            init_db(settings.database_url)
            app.state.database_ready = True
        except Exception as exc:  # noqa: BLE001 - persistence is best-effort
            _logger.warning("Database initialisation failed: %s", exc)
    else:
        _logger.warning("SQLAlchemy is not installed; persistence endpoints will return 501.")

    # 3. Build the process-wide service container.
    init_services(settings)

    _logger.info("%s v%s started (api_prefix=%s).", settings.app_name, settings.version, settings.api_prefix)
    try:
        yield
    finally:
        reset_services()
        reset_engine()
        reset_settings_cache()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application."""

    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description=(
            "NO-CAP AI — agentic multimodal hallucination detection, counterfactual "
            "visual grounding and evidence verification. Truth Beyond Generation."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.database_ready = False

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # ---- Exception handlers ------------------------------------------------
    @app.exception_handler(NoCapError)
    async def _nocap_handler(_request: Request, exc: NoCapError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(
                code=exc.error_code,
                message=exc.message,
                hint=exc.hint,
                context=exc.context,
                status=exc.status_code,
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(part) for part in first.get("loc", []) if part != "body")
        message = first.get("msg", "Request validation failed.")
        if loc:
            message = f"{loc}: {message}"
        return JSONResponse(
            status_code=422,
            content=_error_payload(
                code="validation_error",
                message=message,
                hint="Inspect the request body/query parameters.",
                context={"errors": errors},
                status=422,
            ),
        )

    # ---- Routes ------------------------------------------------------------
    app.include_router(build_router(), prefix=settings.api_prefix)
    return app


app = create_app()


def main() -> None:  # pragma: no cover - manual entry point
    """Run the development server (``python -m backend.app.main``)."""

    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "backend.app.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = ["create_app", "app", "main"]
