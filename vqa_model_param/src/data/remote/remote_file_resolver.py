"""Map logical file names onto actual remote dataset paths.

Kaggle datasets often nest files under version or date directories, so a plain
``join`` is not enough. The resolver consults the catalog once, then matches
logical names by exact path, basename and suffix. When a name cannot be resolved
it raises :class:`DatasetAccessError` with an actionable message: a real load must
never hand an empty ``file_path`` downstream.
"""

from __future__ import annotations

from typing import Any, Optional

from src.utils.errors import DatasetAccessError

from src.data.remote.kaggle_catalog import KaggleCatalog

__all__ = ["RemoteFileResolver"]


class RemoteFileResolver:
    """Resolve logical file names against a remote dataset's real file list."""

    def __init__(
        self,
        catalog: Optional[KaggleCatalog] = None,
        dataset_id: Optional[str] = None,
        *,
        extra_paths: Optional[list[str]] = None,
    ) -> None:
        self._catalog = catalog or KaggleCatalog()
        self._dataset_id = dataset_id
        self._extra_paths = list(extra_paths or [])
        self._files: Optional[list[str]] = None

    def list_files(self, *, refresh: bool = False) -> list[str]:
        """Return (and cache) the dataset's remote file paths."""

        if self._files is not None and not refresh:
            return self._files
        files: list[str] = list(self._extra_paths)
        if self._dataset_id:
            try:
                files.extend(self._catalog.dataset_files(self._dataset_id))
            except DatasetAccessError:
                if not files:
                    raise
        # De-duplicate while preserving order.
        seen: set[str] = set()
        self._files = [f for f in files if not (f in seen or seen.add(f))]
        return self._files

    def _normalise(self, name: str) -> str:
        return name.strip().replace("\\", "/").strip("/").lower()

    def resolve(self, logical_name: str) -> str:
        """Return the remote path for ``logical_name`` or raise loudly."""

        files = self.list_files()
        if not files:
            raise DatasetAccessError(
                f"No remote files available to resolve '{logical_name}'.",
                hint="Call list_files() after connecting, or provide extra_paths.",
                context={"logical_name": logical_name, "dataset_id": self._dataset_id},
            )

        target = self._normalise(logical_name)
        # 1. Exact relative-path match.
        for path in files:
            if self._normalise(path) == target:
                return path
        # 2. Basename match.
        for path in files:
            if self._normalise(path.split("/")[-1]) == target:
                return path
        # 3. Suffix/substring match (file may be nested under a version dir).
        suffix_matches = [p for p in files if self._normalise(p).endswith(target)]
        if len(suffix_matches) == 1:
            return suffix_matches[0]
        if len(suffix_matches) > 1:
            raise DatasetAccessError(
                f"Ambiguous match for '{logical_name}': {suffix_matches[:5]}.",
                hint="Disambiguate with a fuller relative path.",
                context={"logical_name": logical_name, "matches": suffix_matches},
            )

        similar = [p for p in files if target.split("/")[-1] in self._normalise(p)][:5]
        raise DatasetAccessError(
            f"Could not resolve remote file '{logical_name}' in dataset '{self._dataset_id}'.",
            hint=(
                "Check the logical name / dataset version; "
                f"similar available files: {similar or files[:5]}."
            ),
            context={"logical_name": logical_name, "dataset_id": self._dataset_id},
        )

    def resolve_or_none(self, logical_name: str) -> Optional[str]:
        """Resolve ``logical_name`` returning ``None`` instead of raising."""

        try:
            return self.resolve(logical_name)
        except DatasetAccessError:
            return None

    def resolve_all(self, logical_names: dict[str, str]) -> dict[str, str]:
        """Resolve a mapping of ``role -> logical_name`` into ``role -> path``."""

        resolved: dict[str, str] = {}
        for role, logical in logical_names.items():
            resolved[role] = self.resolve(logical)
        return resolved

    def describe(self) -> dict[str, Any]:
        """Return a small structured description for auditing."""

        return {
            "dataset_id": self._dataset_id,
            "num_files": len(self._files or []),
            "sample_files": (self._files or [])[:20],
            "extra_paths": list(self._extra_paths),
        }
