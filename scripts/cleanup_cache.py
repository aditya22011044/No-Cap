#!/usr/bin/env python3
"""Cache cleanup for NO-CAP AI.

Deletes the *contents* of the project cache root (``get_paths().cache``), plus
``HF_HOME`` and ``KAGGLEHUB_CACHE`` when those environment variables are set.

Safety: any path named ``checkpoints`` or ``saved_models`` is never deleted (nor
are the names listed under ``features.cleanup_never_deletes`` in
``configs/storage.yaml``). The default mode is ``--dry-run``; pass ``--yes`` to
actually delete. The reclaimed byte total is always reported.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import yaml  # noqa: E402  (path bootstrap above)

from src.utils.paths import get_paths  # noqa: E402

DEFAULT_PROTECTED: Set[str] = {"checkpoints", "saved_models"}


def _load_storage_config() -> Dict[str, Any]:
    path = _PROJECT_ROOT / "configs" / "storage.yaml"
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001 - config is a hint, not a requirement
        print(f"[cleanup] warning: could not read {path}: {exc}", file=sys.stderr)
        return {}


def _protected_names(config: Dict[str, Any]) -> Set[str]:
    names = set(DEFAULT_PROTECTED)
    never = (config.get("features") or {}).get("cleanup_never_deletes")
    if isinstance(never, (list, tuple)):
        names.update(str(item) for item in never)
    return names


def _cache_roots() -> List[Path]:
    roots: List[Path] = [get_paths().cache]
    for env_name in ("HF_HOME", "KAGGLEHUB_CACHE"):
        value = os.environ.get(env_name)
        if value:
            roots.append(Path(value).expanduser())
    unique: Dict[str, Path] = {}
    for root in roots:
        try:
            resolved = root.resolve()
        except Exception:  # noqa: BLE001 - defensive
            resolved = root
        unique.setdefault(str(resolved), resolved)
    return list(unique.values())


def _clean(path: Path, protected: Set[str], apply: bool) -> int:
    """Return the bytes reclaimed from ``path``; delete it when ``apply``."""

    if path.name in protected:
        return 0

    if path.is_dir() and not path.is_symlink():
        total = 0
        try:
            children = sorted(path.iterdir())
        except OSError:
            children = []
        for child in children:
            total += _clean(child, protected, apply)
        if apply:
            try:
                path.rmdir()  # only succeeds if now empty; protected content is preserved
            except OSError:
                pass
        return total

    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    if apply:
        try:
            path.unlink()
        except OSError:
            pass
    return size


def _human(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"


def collect_plan(protected: Set[str], apply: bool) -> Dict[str, Any]:
    roots = _cache_roots()
    reclaimed = 0
    skipped: List[str] = []
    cleaned_roots: List[Dict[str, Any]] = []

    for root in roots:
        entry: Dict[str, Any] = {"root": str(root), "exists": root.is_dir()}
        if root.is_dir():
            root_bytes = 0
            try:
                children = sorted(root.iterdir())
            except OSError:
                children = []
            for child in children:
                if child.name in protected:
                    skipped.append(str(child))
                    continue
                root_bytes += _clean(child, protected, apply)
            entry["reclaimed_bytes"] = root_bytes
            reclaimed += root_bytes
        cleaned_roots.append(entry)

    return {"roots": cleaned_roots, "reclaimed_bytes": reclaimed, "skipped": skipped}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean NO-CAP AI cache directories (dry-run by default).")
    parser.add_argument("--dry-run", action="store_true", help="report only (default behaviour).")
    parser.add_argument("--yes", action="store_true", help="actually delete the cache contents.")
    parser.add_argument("--json", action="store_true", help="emit the plan/result as JSON.")
    args = parser.parse_args(argv)

    config = _load_storage_config()
    protected = _protected_names(config)
    apply = bool(args.yes) and not bool(args.dry_run)

    plan = collect_plan(protected, apply=apply)

    features = config.get("features") or {}
    storage = config.get("storage") or {}
    hints = {
        "max_cache_gb": features.get("max_cache_gb"),
        "warn_free_gb_below": storage.get("warn_free_gb_below"),
        "hard_stop_free_gb_below": storage.get("hard_stop_free_gb_below"),
        "protected": sorted(protected),
    }

    if args.json:
        print(json.dumps({"mode": "delete" if apply else "dry-run", "hints": hints, **plan}, indent=2))
    else:
        mode = "DELETE" if apply else "DRY-RUN (pass --yes to delete)"
        print(f"NO-CAP AI — cache cleanup [{mode}]")
        print("=" * 60)
        for entry in plan["roots"]:
            if entry["exists"]:
                print(f"  root: {entry['root']}  reclaimed: {_human(entry['reclaimed_bytes'])}")
            else:
                print(f"  root: {entry['root']}  (does not exist)")
        if plan["skipped"]:
            print("\n  preserved (never deleted):")
            for item in plan["skipped"]:
                print(f"    - {item}")
        print("-" * 60)
        print(f"  total reclaimed/last: {_human(plan['reclaimed_bytes'])} ({plan['reclaimed_bytes']} bytes)")
        print(
            "  budget hints: max_cache_gb={max_cache_gb} warn_free_gb_below={warn_free_gb_below} "
            "hard_stop_free_gb_below={hard_stop_free_gb_below}".format(**hints)
        )
        if not apply:
            print("\n  This was a dry-run. Re-run with --yes to actually delete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
