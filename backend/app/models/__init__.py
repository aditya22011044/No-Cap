"""Model management package: registry, lazy loader and foundation-model manager.

Importing this package requires neither ``torch`` nor trained artifacts; the
underlying ``src.ml.*`` modules import lazily and degrade gracefully.
"""

from __future__ import annotations

__all__ = ["registry", "loader", "foundation_manager"]
