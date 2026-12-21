"""NO-CAP AI backend (modular monolith: FastAPI + Uvicorn + Pydantic v2).

The backend is a thin HTTP/SSE surface over the ``src`` project packages. It
never trains models and never fabricates predictions: when a trained artifact or
foundation model is unavailable, endpoints return structured 409/501 errors.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
