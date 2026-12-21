"""SQLAlchemy engine/session wiring for the SQLite-backed backend store.

``sqlalchemy`` is imported lazily and its availability is probed with
``importlib.util.find_spec`` so that importing this module never fails when the
package is absent. When the driver is missing, every accessor raises
:class:`~src.utils.errors.DependencyError` (HTTP 501) with an actionable hint.
"""

from __future__ import annotations

import importlib.util
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from src.utils.errors import DependencyError
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

SQLALCHEMY_AVAILABLE: bool = importlib.util.find_spec("sqlalchemy") is not None

_engine: Optional[Any] = None
_session_factory: Optional[Any] = None
_engine_url: Optional[str] = None


def require_sqlalchemy() -> None:
    """Raise a structured :class:`DependencyError` when SQLAlchemy is missing."""

    if not SQLALCHEMY_AVAILABLE:
        raise DependencyError(
            "Persistence requires SQLAlchemy, which is not installed.",
            hint="Install backend requirements: pip install -r backend/requirements.txt",
            context={"dependency": "sqlalchemy"},
        )


def _ensure_sqlite_dir(database_url: str) -> None:
    """Create the containing directory for a sqlite file URL."""

    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        return
    target = database_url[len(prefix):]
    if target in {"", ":memory:"}:
        return
    Path(target).parent.mkdir(parents=True, exist_ok=True)


def init_db(database_url: str) -> None:
    """Initialise the engine, session factory and (if needed) the schema."""

    global _engine, _session_factory, _engine_url
    require_sqlalchemy()
    if _engine is not None and _engine_url == database_url:
        return

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.app.database import entities  # lazy: imports sqlalchemy ORM

    _ensure_sqlite_dir(database_url)
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    _engine = create_engine(database_url, future=True, connect_args=connect_args)
    _session_factory = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False, future=True)
    entities.Base.metadata.create_all(_engine)
    _engine_url = database_url
    _logger.info("Database initialised at %s", database_url)


def get_engine() -> Any:
    """Return the initialised engine (raises if :func:`init_db` was not called)."""

    require_sqlalchemy()
    if _engine is None:
        raise DependencyError(
            "Database engine is not initialised.",
            hint="Ensure the application startup hook ran, or call init_db(database_url).",
        )
    return _engine


def is_initialised() -> bool:
    """True when the engine has been created for the current process."""

    return _engine is not None


@contextmanager
def session_scope() -> Iterator[Any]:
    """Transactional session scope: commit on success, rollback on error."""

    require_sqlalchemy()
    if _session_factory is None:
        raise DependencyError(
            "Database session factory is not initialised.",
            hint="Call init_db(database_url) during application startup.",
        )
    session = _session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_engine() -> None:
    """Dispose the engine and drop cached state (used by tests)."""

    global _engine, _session_factory, _engine_url
    if _engine is not None:
        try:
            _engine.dispose()
        except Exception:  # pragma: no cover - defensive
            pass
    _engine = None
    _session_factory = None
    _engine_url = None


__all__ = [
    "SQLALCHEMY_AVAILABLE",
    "require_sqlalchemy",
    "init_db",
    "get_engine",
    "is_initialised",
    "session_scope",
    "reset_engine",
]
