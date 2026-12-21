"""Thin wrapper around Kaggle's documented catalog functions.

``kagglehub`` is imported lazily inside functions so that this module remains
importable without the dependency installed. Fetching the *file list* is itself a
metadata access that may require authentication, and (depending on the available
client) may internally trigger a download; this is documented explicitly rather
than hidden.

No Kaggle API is invented here: only documented entry points are used
(``kaggle.api.kaggle_api_extended.KaggleApi`` and ``kagglehub.dataset_download``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from src.utils.errors import DatasetAccessError, DependencyError
from src.utils.logging_utils import get_logger

__all__ = ["KaggleCatalog", "dataset_files", "dataset_metadata"]

_LOGGER = get_logger(__name__)


def _import_kagglehub() -> Any:
    """Import ``kagglehub`` lazily, raising a clear error if absent."""

    try:
        import kagglehub  # type: ignore import-not-found
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise DependencyError(
            "kagglehub is required for remote Kaggle access but is not installed.",
            hint="Install it with `pip install 'kagglehub[pandas-datasets]>=0.3'`.",
        ) from exc
    return kagglehub


def _extract_name(item: Any) -> Optional[str]:
    if isinstance(item, dict):
        for key in ("name", "ref", "path", "file"):
            if item.get(key):
                return str(item[key])
        return None
    for attr in ("name", "ref", "path"):
        value = getattr(item, attr, None)
        if value:
            return str(value)
    return None


def _extract_file_names(response: Any) -> list[str]:
    names: list[str] = []
    for attr in ("files", "datasetFiles", "dataset_files"):
        values = getattr(response, attr, None)
        if values is None and isinstance(response, dict):
            values = response.get(attr)
        if not values:
            continue
        for item in values:
            name = _extract_name(item)
            if name and name not in names:
                names.append(name)
    return names


def _to_plain(value: Any) -> Any:
    """Best-effort conversion of a client response object into primitives."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    data = getattr(value, "__dict__", None)
    if isinstance(data, dict):
        return {str(k): _to_plain(v) for k, v in data.items() if not k.startswith("_")}
    return str(value)


class KaggleCatalog:
    """List and describe Kaggle datasets without fabricating an API surface."""

    def __init__(self, *, allow_download_for_listing: bool = False) -> None:
        self._api: Any = None
        self._allow_download_for_listing = allow_download_for_listing

    # ---- Kaggle API client -------------------------------------------------
    def _kaggle_api(self) -> Any:
        if self._api is not None:
            return self._api
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore import-not-found
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "The `kaggle` package is required to list Kaggle dataset files.",
                hint="Install it with `pip install 'kaggle>=1.6'` and configure credentials.",
            ) from exc
        api = KaggleApi()
        api.authenticate()
        self._api = api
        return api

    def _call_list_files(self, api: Any, dataset_id: str) -> Any:
        owner, _, slug = dataset_id.partition("/")
        for method_name in ("dataset_list_files", "dataset_files_list", "dataset_list_file"):
            method = getattr(api, method_name, None)
            if method is None:
                continue
            try:
                return method(dataset_id)
            except TypeError:
                try:
                    return method(owner, slug)
                except TypeError:
                    continue
        raise DatasetAccessError(
            f"The installed `kaggle` client exposes no dataset file-listing method for '{dataset_id}'.",
            hint="Upgrade the `kaggle` package, or list files via a metadata download.",
        )

    # ---- Public API --------------------------------------------------------
    def dataset_files(self, dataset_id: str) -> list[str]:
        """Return the remote file paths for ``dataset_id``.

        Uses the documented Kaggle metadata file-listing endpoint. If that is
        unavailable and ``allow_download_for_listing`` is set, ``kagglehub`` is
        used to materialise the dataset and its files are listed from disk
        (this downloads the dataset - never done silently).
        """

        try:
            api = self._kaggle_api()
            response = self._call_list_files(api, dataset_id)
            names = _extract_file_names(response)
            if names:
                return names
        except (DependencyError, DatasetAccessError) as exc:
            _LOGGER.warning("Kaggle metadata listing unavailable for %s: %s", dataset_id, exc.message)

        if self._allow_download_for_listing:
            return self._files_via_download(dataset_id)

        raise DatasetAccessError(
            f"Could not list files for Kaggle dataset '{dataset_id}' via metadata access.",
            hint=(
                "Verify credentials (see src.data.remote.credentials) and the dataset slug; "
                "or set allow_download_for_listing=True to resolve the file list by downloading."
            ),
            context={"dataset_id": dataset_id},
        )

    def _files_via_download(self, dataset_id: str) -> list[str]:
        kagglehub = _import_kagglehub()
        path = Path(kagglehub.dataset_download(dataset_id))
        files = [str(p.relative_to(path).as_posix()) for p in sorted(path.rglob("*")) if p.is_file()]
        if not files:
            raise DatasetAccessError(f"Dataset '{dataset_id}' downloaded but contains no files.")
        return files

    def dataset_metadata(self, dataset_id: str) -> dict[str, Any]:
        """Return best-effort metadata for ``dataset_id`` as a plain dict."""

        try:
            api = self._kaggle_api()
        except DependencyError:
            return {"dataset_id": dataset_id, "metadata_available": False}

        for method_name in ("dataset_view", "dataset_metadata", "dataset_list"):
            method = getattr(api, method_name, None)
            if method is None:
                continue
            try:
                response = method(dataset_id)
            except Exception:  # noqa: BLE001 - client raises heterogeneous errors
                continue
            plain = _to_plain(response)
            if isinstance(plain, dict) and plain:
                plain.setdefault("dataset_id", dataset_id)
                plain.setdefault("metadata_available", True)
                return plain
        return {"dataset_id": dataset_id, "metadata_available": False}


def dataset_files(dataset_id: str, *, allow_download_for_listing: bool = False) -> list[str]:
    """Convenience wrapper around :meth:`KaggleCatalog.dataset_files`."""

    return KaggleCatalog(allow_download_for_listing=allow_download_for_listing).dataset_files(dataset_id)


def dataset_metadata(dataset_id: str) -> dict[str, Any]:
    """Convenience wrapper around :meth:`KaggleCatalog.dataset_metadata`."""

    return KaggleCatalog().dataset_metadata(dataset_id)
