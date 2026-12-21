#!/usr/bin/env python3
"""Static project validation for NO-CAP AI.

Runs four independent checks and prints a summary table:

1. **imports** — every ``src/**/*.py`` module is imported by its dotted path.
2. **yaml** — every YAML file under ``configs/`` parses via ``yaml.safe_load``.
3. **app** — the FastAPI app is built via ``backend.app.main.create_app()`` and its
   registered routes are read from ``app.openapi()["paths"]``.
4. **packaging** — ``pyproject.toml`` and ``environment.yml`` exist.

Exit status is non-zero if any check fails. The script does NOT require torch,
safetensors or SQLAlchemy; optional dependencies are imported lazily by the
project so that this validation succeeds on a plain CPU environment.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import yaml  # noqa: E402  (path bootstrap above; yaml is a hard dependency here)

CheckResult = Tuple[str, bool, List[str]]


def _module_name_for(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def check_imports(project_root: Path) -> CheckResult:
    src_root = project_root / "src"
    problems: List[str] = []
    if not src_root.exists():
        return ("imports", False, [f"missing source directory: {src_root}"])

    modules = sorted(src_root.rglob("*.py"))
    count = 0
    for path in modules:
        module = _module_name_for(path, project_root)
        if not module:
            continue
        count += 1
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - report every failure
            problems.append(f"{module}: {type(exc).__name__}: {exc}")
    detail = [f"imported {count - len(problems)}/{count} modules under src/"]
    return ("imports", not problems, detail + problems)


def check_yaml(project_root: Path) -> CheckResult:
    configs_root = project_root / "configs"
    problems: List[str] = []
    if not configs_root.exists():
        return ("yaml", False, [f"missing configs directory: {configs_root}"])

    files = sorted(
        list(configs_root.rglob("*.yaml")) + list(configs_root.rglob("*.yml"))
    )
    for path in files:
        try:
            with path.open("r", encoding="utf-8") as handle:
                yaml.safe_load(handle)
        except Exception as exc:  # noqa: BLE001 - report parse failures
            problems.append(f"{path.relative_to(project_root)}: {exc}")
    detail = [f"parsed {len(files) - len(problems)}/{len(files)} YAML files under configs/"]
    return ("yaml", not problems, detail + problems)


def check_app(project_root: Path) -> CheckResult:
    try:
        from backend.app.main import create_app

        app = create_app()
        paths: Dict[str, Any] = app.openapi().get("paths", {})
    except Exception as exc:  # noqa: BLE001 - report build failures
        return ("app", False, [f"create_app() failed: {type(exc).__name__}: {exc}"])

    routes = sorted(paths.keys())
    detail = [f"registered {len(routes)} routes via app.openapi()"]
    detail += [f"  {route}" for route in routes]
    return ("app", bool(routes), detail)


def check_packaging(project_root: Path) -> CheckResult:
    required = ["pyproject.toml", "environment.yml"]
    problems = [name for name in required if not (project_root / name).exists()]
    detail = [f"{name}: {'present' if (project_root / name).exists() else 'MISSING'}" for name in required]
    return ("packaging", not problems, detail)


def _print_table(results: List[CheckResult]) -> None:
    width = max(len(name) for name, _, _ in results)
    print("\nsummary")
    print("=" * (width + 14))
    print(f"{'check'.ljust(width)}  {'status':<6}  detail")
    print("-" * (width + 14))
    for name, ok, detail in results:
        first = detail[0] if detail else ""
        print(f"{name.ljust(width)}  {'PASS' if ok else 'FAIL':<6}  {first}")
    print("-" * (width + 14))

    failures = [(name, detail) for name, ok, detail in results if not ok]
    if failures:
        print("\nfailures")
        for name, detail in failures:
            for line in detail[1:] or detail:
                print(f"  [{name}] {line}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static NO-CAP AI project validation.")
    parser.add_argument("--json", action="store_true", help="emit results as JSON.")
    args = parser.parse_args(argv)

    project_root = _PROJECT_ROOT
    results: List[CheckResult] = [
        check_packaging(project_root),
        check_yaml(project_root),
        check_imports(project_root),
        check_app(project_root),
    ]

    if args.json:
        import json

        payload = {
            name: {"ok": ok, "detail": detail} for name, ok, detail in results
        }
        print(json.dumps(payload, indent=2))
    else:
        _print_table(results)

    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
