#!/usr/bin/env python3
"""Notebook validation for NO-CAP AI.

Validates every Jupyter notebook under ``notebooks/`` without executing it:

1. **structure** - each notebook is valid notebook JSON (parsed with the
   ``nbformat`` library when available, otherwise the standard ``json`` module);
2. **clean** - every code cell has ``execution_count is None`` and empty
   ``outputs`` (i.e. the notebook was never run / is committed clean);
3. **syntax** - every code cell source parses with :func:`ast.parse` (it is
   never executed);
4. **slurm** - each ``<base>.ipynb`` has a matching ``slurm/<base>.slurm`` file;
5. **order** - the run order prefixes ``00``..``13`` are all present.

A summary table is printed and the exit status is non-zero if any check fails.
``--notebooks-dir`` and ``--slurm-dir`` override the default locations.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.paths import get_paths  # noqa: E402

_LOGGER = get_logger(__name__)

#: Expected notebook run-order prefixes (00..13).
EXPECTED_ORDER: Tuple[str, ...] = tuple(f"{index:02d}" for index in range(14))

try:  # optional dependency: validated properly when present, degraded otherwise
    import nbformat
    import nbformat.validator  # noqa: F401  (ensures the validator is importable)

    _HAVE_NBFORMAT = True
except Exception:  # noqa: BLE001 - fall back to raw JSON parsing
    nbformat = None  # type: ignore[assignment]
    _HAVE_NBFORMAT = False


def _cell_source(cell: Dict[str, Any]) -> str:
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(str(line) for line in source)
    return str(source)


def _load_notebook(path: Path) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Return ``(notebook_json, problems)``; ``problems`` is empty on success."""

    problems: List[str] = []
    if _HAVE_NBFORMAT:
        try:
            notebook = nbformat.read(str(path), as_version=4)
            nbformat.validate(notebook)
            return notebook, problems
        except Exception as exc:  # noqa: BLE001 - report, do not raise
            problems.append(f"nbformat error: {exc}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - report, do not raise
        problems.append(f"json error: {exc}")
        return None, problems
    if not isinstance(data, dict):
        problems.append("notebook JSON is not an object")
        return None, problems
    return data, problems


def _validate_notebook(path: Path) -> Dict[str, Any]:
    record: Dict[str, Any] = {"name": path.name, "problems": [], "num_code_cells": 0}

    notebook, problems = _load_notebook(path)
    record["problems"].extend(problems)
    record["parsed"] = notebook is not None
    if notebook is None:
        return record

    cells = notebook.get("cells", [])
    dirty: List[int] = []
    syntax_errors: List[Tuple[int, str]] = []
    code_index = 0
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        record["num_code_cells"] += 1
        if cell.get("execution_count") is not None or cell.get("outputs"):
            dirty.append(code_index)
        try:
            ast.parse(_cell_source(cell))
        except SyntaxError as exc:
            syntax_errors.append((code_index, f"line {exc.lineno}: {exc.msg}"))
        code_index += 1

    record["clean"] = not dirty
    record["syntax_ok"] = not syntax_errors
    if dirty:
        record["problems"].append(f"code cells with execution_count/outputs: {dirty}")
    for index, message in syntax_errors:
        record["problems"].append(f"code cell {index} does not parse: {message}")
    return record


def _prefix(stem: str) -> Optional[str]:
    head = stem.split("_", 1)[0]
    return head if len(head) == 2 and head.isdigit() else None


def build_report(*, notebooks_dir: Path, slurm_dir: Path) -> Dict[str, Any]:
    notes: List[str] = []
    if not _HAVE_NBFORMAT:
        notes.append("nbformat not installed: falling back to plain json parsing (pip install nbformat).")

    records: List[Dict[str, Any]] = []
    if not notebooks_dir.is_dir():
        return {
            "notebooks_dir": str(notebooks_dir),
            "slurm_dir": str(slurm_dir),
            "records": [],
            "present_order": [],
            "missing_order": list(EXPECTED_ORDER),
            "notes": notes + [f"notebooks directory not found: {notebooks_dir}"],
            "ok": False,
        }

    notebooks = sorted(notebooks_dir.glob("*.ipynb"))
    present_order: List[str] = []
    for path in notebooks:
        record = _validate_notebook(path)
        expected_slurm = slurm_dir / f"{path.stem}.slurm"
        record["slurm_path"] = str(expected_slurm)
        record["slurm_present"] = expected_slurm.is_file()
        if not record["slurm_present"]:
            record["problems"].append(f"missing SLURM script: {expected_slurm}")
        prefix = _prefix(path.stem)
        record["order"] = prefix
        if prefix is not None:
            present_order.append(prefix)
        record["ok"] = (
            record.get("parsed", False)
            and record.get("clean", False)
            and record.get("syntax_ok", False)
            and record.get("slurm_present", False)
        )
        records.append(record)

    missing_order = [prefix for prefix in EXPECTED_ORDER if prefix not in set(present_order)]
    ok = bool(records) and all(record["ok"] for record in records) and not missing_order
    return {
        "notebooks_dir": str(notebooks_dir),
        "slurm_dir": str(slurm_dir),
        "records": records,
        "present_order": sorted(set(present_order)),
        "missing_order": missing_order,
        "notes": notes,
        "ok": ok,
    }


def _print_table(report: Dict[str, Any]) -> None:
    print("NO-CAP AI - notebook validation")
    print("=" * 72)
    print(f"notebooks dir : {report['notebooks_dir']}")
    print(f"slurm dir     : {report['slurm_dir']}")
    print("-" * 72)
    header = f"{'notebook'.ljust(40)}  {'JSON':<4}  {'CLEAN':<5}  {'AST':<4}  {'SLURM':<5}"
    print(header)
    print("-" * 72)
    for record in report["records"]:
        json_ok = "ok" if record.get("parsed") else "FAIL"
        clean = "ok" if record.get("clean") else "FAIL"
        ast_ok = "ok" if record.get("syntax_ok") else "FAIL"
        slurm = "ok" if record.get("slurm_present") else "FAIL"
        print(
            f"{record['name'][:40].ljust(40)}  {json_ok:<4}  {clean:<5}  {ast_ok:<4}  {slurm:<5}"
        )
    print("-" * 72)
    print(f"run order present : {', '.join(report['present_order']) or '-'}")
    print(f"run order missing : {', '.join(report['missing_order']) or '-'}")

    failing = [record for record in report["records"] if not record.get("ok")]
    if failing or report["missing_order"] or not report["records"]:
        print("\nfailures")
        for record in failing:
            for problem in record.get("problems", []):
                print(f"  [{record['name']}] {problem}")
        for prefix in report["missing_order"]:
            print(f"  [order] missing expected notebook with prefix '{prefix}'")
    for note in report["notes"]:
        print(f"  note: {note}")


def main(argv: Optional[List[str]] = None) -> int:
    paths = get_paths()
    parser = argparse.ArgumentParser(description="Validate NO-CAP AI notebooks (structure, cleanliness, syntax, slurm, order).")
    parser.add_argument("--notebooks-dir", default=None, help="notebook directory (default: <root>/notebooks).")
    parser.add_argument("--slurm-dir", default=None, help="slurm directory (default: <root>/slurm).")
    parser.add_argument("--json", action="store_true", help="emit the report as JSON.")
    args = parser.parse_args(argv)

    notebooks_dir = Path(args.notebooks_dir) if args.notebooks_dir else paths.notebooks
    slurm_dir = Path(args.slurm_dir) if args.slurm_dir else paths.slurm

    try:
        report = build_report(notebooks_dir=notebooks_dir, slurm_dir=slurm_dir)
    except Exception as exc:  # noqa: BLE001 - hard error path
        print(f"[validate_notebooks] hard error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_table(report)

    _LOGGER.debug("Notebook validation finished (ok=%s)", report["ok"])
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
