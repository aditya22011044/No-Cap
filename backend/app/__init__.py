"""NO-CAP AI FastAPI application package."""

from __future__ import annotations

__all__ = ["create_app"]


def create_app(*args, **kwargs):
    """Import the factory lazily to avoid import cycles during package init."""

    from backend.app.main import create_app as _create_app

    return _create_app(*args, **kwargs)
