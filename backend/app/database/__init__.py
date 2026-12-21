"""Database package (SQLAlchemy 2 + SQLite).

The persistence layer is optional at import time: ``sqlalchemy`` is imported
lazily so the whole backend still starts in environments where it is not
installed. Endpoints that need persistence raise a structured 501 error via
:func:`require_sqlalchemy` when the driver is unavailable.
"""

from __future__ import annotations

__all__ = ["connection", "entities", "repositories"]
