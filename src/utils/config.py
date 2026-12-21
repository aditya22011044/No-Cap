"""Configuration loading with environment-variable overrides.

Configuration is expressed as layered YAML files under ``configs/``. Values may
be overridden with ``NOCAP__<SECTION>__<KEY>`` environment variables, which keeps
cluster deployment configurable without editing files.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from src.utils.errors import ConfigurationError
from src.utils.paths import get_paths

_ENV_PREFIX = "NOCAP__"


def load_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a YAML file, returning an empty dict for an empty document."""

    p = Path(path)
    if not p.exists():
        raise ConfigurationError(f"Configuration file not found: {p}")
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:  # pragma: no cover - passthrough
        raise ConfigurationError(f"Invalid YAML in {p}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigurationError(f"Top-level YAML in {p} must be a mapping.")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _coerce(raw: str) -> Any:
    """Best-effort coercion of an environment string into a Python value."""

    lowered = raw.strip().lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"null", "none", "~"}:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if "," in raw:
        return [item.strip() for item in raw.split(",") if item.strip()]
    return raw


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(data)
    for key, value in os.environ.items():
        if not key.startswith(_ENV_PREFIX):
            continue
        path = key[len(_ENV_PREFIX):].lower().split("__")
        cursor = result
        for part in path[:-1]:
            cursor = cursor.setdefault(part, {})
            if not isinstance(cursor, dict):  # pragma: no cover - defensive
                break
        else:
            cursor[path[-1]] = _coerce(value)
    return result


@dataclass
class Config:
    """A small dotted-path configuration accessor."""

    data: dict[str, Any] = field(default_factory=dict)
    name: str = "config"

    def get(self, dotted_key: str, default: Any = None) -> Any:
        cursor: Any = self.data
        for part in dotted_key.split("."):
            if not isinstance(cursor, dict) or part not in cursor:
                return default
            cursor = cursor[part]
        return cursor

    def require(self, dotted_key: str) -> Any:
        sentinel = object()
        value = self.get(dotted_key, sentinel)
        if value is sentinel:
            raise ConfigurationError(
                f"Missing required configuration key '{dotted_key}' in '{self.name}'."
            )
        return value

    def merge(self, other: "Config") -> "Config":
        return Config(data=_deep_merge(self.data, other.data), name=f"{self.name}+{other.name}")

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __contains__(self, key: str) -> bool:
        return key in self.data


def load_config(
    name: str | Iterable[str],
    *,
    root: Optional[str | os.PathLike[str]] = None,
    apply_env: bool = True,
    required: bool = False,
) -> Config:
    """Load and merge one or more config files by base name (without extension)."""

    paths = get_paths(root)
    names = [name] if isinstance(name, str) else list(name)

    merged: dict[str, Any] = {}
    loaded: list[str] = []
    for item in names:
        path = paths.config_file(item)
        if not path.exists():
            if required:
                raise ConfigurationError(f"Required configuration '{item}' not found at {path}.")
            continue
        merged = _deep_merge(merged, load_yaml(path))
        loaded.append(item)

    if apply_env:
        merged = _apply_env_overrides(merged)

    return Config(data=merged, name="+".join(loaded) or "empty")
