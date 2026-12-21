"""Kaggle credential discovery.

Credentials are resolved, in priority order, from:

1. ``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` environment variables.
2. ``$KAGGLE_CONFIG_DIR/kaggle.json``.
3. ``~/.kaggle/kaggle.json``.
4. A kagglehub cache location (best effort).

Credentials are NEVER hardcoded and NEVER printed: :func:`mask_secret` must be
used whenever a value is logged.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.utils.logging_utils import get_logger

__all__ = [
    "KaggleCredentials",
    "mask_secret",
    "resolve_credentials",
    "has_credentials",
    "credential_source",
]

_LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class KaggleCredentials:
    """A resolved Kaggle username/key pair and the source it came from."""

    username: str
    key: str
    source: str

    def masked(self) -> dict[str, str]:
        """Return a log-safe representation with secrets masked."""

        return {
            "username": mask_secret(self.username),
            "key": mask_secret(self.key),
            "source": self.source,
        }


def mask_secret(value: Optional[str], visible: int = 4) -> str:
    """Mask a secret, revealing at most ``visible`` leading characters."""

    if not value:
        return "<unset>"
    text = str(value)
    if len(text) <= visible:
        return "*" * len(text)
    return text[:visible] + "*" * (len(text) - visible)


def _from_env() -> Optional[KaggleCredentials]:
    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if username and key:
        return KaggleCredentials(username=username, key=key, source="env:KAGGLE_USERNAME/KAGGLE_KEY")
    return None


def _read_kaggle_json(path: Path, source: str) -> Optional[KaggleCredentials]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    username = data.get("username")
    key = data.get("key")
    if username and key:
        return KaggleCredentials(username=str(username), key=str(key), source=source)
    return None


def _from_config_dir() -> Optional[KaggleCredentials]:
    config_dir = os.environ.get("KAGGLE_CONFIG_DIR")
    if config_dir:
        return _read_kaggle_json(
            Path(config_dir).expanduser() / "kaggle.json", "KAGGLE_CONFIG_DIR/kaggle.json"
        )
    return None


def _from_home() -> Optional[KaggleCredentials]:
    return _read_kaggle_json(Path.home() / ".kaggle" / "kaggle.json", "~/.kaggle/kaggle.json")


def _from_kagglehub_cache() -> Optional[KaggleCredentials]:
    for env_var in ("KAGGLEHUB_CACHE", "NOCAP_CACHE_ROOT"):
        root = os.environ.get(env_var)
        if not root:
            continue
        candidate = Path(root).expanduser() / "kagglehub" / "credentials.json"
        creds = _read_kaggle_json(candidate, f"{env_var}/kagglehub/credentials.json")
        if creds:
            return creds
    return None


def resolve_credentials() -> Optional[KaggleCredentials]:
    """Resolve Kaggle credentials from the supported sources (or ``None``)."""

    for resolver in (_from_env, _from_config_dir, _from_home, _from_kagglehub_cache):
        creds = resolver()
        if creds:
            _LOGGER.debug("Resolved Kaggle credentials from %s", creds.masked())
            return creds
    return None


def has_credentials() -> bool:
    """Return ``True`` if resolvable Kaggle credentials are present."""

    return resolve_credentials() is not None


def credential_source() -> Optional[str]:
    """Return the human-readable source of the resolved credentials."""

    creds = resolve_credentials()
    return creds.source if creds else None
