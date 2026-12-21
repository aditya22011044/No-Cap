#!/usr/bin/env python3
"""Checkpoint validation for NO-CAP AI.

Inspects ``checkpoints/<model_id>/`` for the five trained custom models and
reports, per model:

* whether any checkpoints exist at all;
* which of ``last.pt`` / ``best.pt`` / ``previous.pt`` / ``checkpoint_metadata.json``
  are present, and which actually load;
* whether the newest checkpoint (``last.pt``) is corrupted, in which case
  recovery from ``previous.pt`` is required (and whether that recovery works).

Nothing is trained or written: the checkpoint directory is only read, and it is
never created if it is absent. Optional dependency (torch) is guarded - if it is
missing the loadability of existing files is reported as unverified rather than
crashing. Exit status is non-zero only when corruption cannot be recovered.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.ml.training.checkpoint_manager import CheckpointManager  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.paths import get_paths  # noqa: E402

_LOGGER = get_logger(__name__)

#: The five custom models with checkpoint directories under ``checkpoints/``.
MODEL_IDS = (
    "claim_verifier",
    "hallucination_classifier",
    "uncertainty_classifier",
    "grounding_verifier",
    "video_verifier",
)

_CHECKPOINT_FILES = ("last.pt", "best.pt", "previous.pt")


def _torch_available() -> bool:
    try:
        return importlib.util.find_spec("torch") is not None
    except Exception:  # noqa: BLE001 - defensive
        return False


def _probe_model(model_id: str, paths: Any, *, torch_available: bool) -> Dict[str, Any]:
    dir_path = paths.checkpoint_dir(model_id)
    record: Dict[str, Any] = {
        "model_id": model_id,
        "dir": str(dir_path),
        "exists": dir_path.is_dir(),
        "files": {},
        "newest_corrupted": False,
        "corrupted": [],
        "needs_recovery": False,
        "recovered": None,
        "recovery_source": None,
        "notes": [],
        "ok": True,
    }
    if not record["exists"]:
        record["notes"].append("no checkpoint directory (model not trained yet)")
        return record

    manager = CheckpointManager(model_id, paths=paths)

    paths_by_label = {
        "last.pt": manager.last_path,
        "best.pt": manager.best_path,
        "previous.pt": manager.previous_path,
    }
    for label in _CHECKPOINT_FILES:
        target = paths_by_label[label]
        if not target.exists():
            record["files"][label] = {"present": False, "loadable": None}
            continue
        if not torch_available:
            record["files"][label] = {"present": True, "loadable": None}
            continue
        try:
            manager.load(target)
            record["files"][label] = {"present": True, "loadable": True}
        except Exception as exc:  # noqa: BLE001 - corruption path
            record["files"][label] = {"present": True, "loadable": False, "error": str(exc)}
            record["corrupted"].append(label)

    try:
        metadata = manager.load_metadata()
        record["files"]["checkpoint_metadata.json"] = {
            "present": manager.metadata_path.exists(),
            "loadable": metadata is not None,
        }
    except Exception as exc:  # noqa: BLE001 - corruption path
        record["files"]["checkpoint_metadata.json"] = {
            "present": manager.metadata_path.exists(),
            "loadable": False,
            "error": str(exc),
        }

    if not torch_available:
        if any(entry.get("present") for entry in record["files"].values()):
            record["notes"].append("torch not installed: checkpoint loadability unverified (pip install torch).")
        return record

    last = record["files"]["last.pt"]
    record["newest_corrupted"] = bool(last.get("present")) and last.get("loadable") is False

    if record["corrupted"]:
        record["needs_recovery"] = True
        try:
            _, source = manager.load_latest_valid()
            record["recovered"] = True
            record["recovery_source"] = str(source)
        except Exception as exc:  # noqa: BLE001 - unrecoverable corruption
            record["recovered"] = False
            record["ok"] = False
            record["notes"].append(f"corruption cannot be recovered: {exc}")
    return record


def build_report(*, paths: Any) -> Dict[str, Any]:
    torch_available = _torch_available()
    records = [_probe_model(model_id, paths, torch_available=torch_available) for model_id in MODEL_IDS]
    return {
        "checkpoints_root": str(paths.checkpoints),
        "torch_available": torch_available,
        "models": records,
        "ok": all(record["ok"] for record in records),
    }


def _status(record: Dict[str, Any]) -> str:
    if not record["exists"]:
        return "absent"
    if not record["corrupted"]:
        return "ok"
    if record["ok"]:
        return "recovered"
    return "CORRUPT"


def _mark(present: bool, loadable: Optional[bool]) -> str:
    if not present:
        return "-"
    if loadable is None:
        return "unverified"
    return "ok" if loadable else "FAIL"


def _print_table(report: Dict[str, Any]) -> None:
    print("NO-CAP AI - checkpoint validation")
    print("=" * 84)
    print(f"checkpoints root : {report['checkpoints_root']}")
    print(f"torch available  : {report['torch_available']}")
    if not report["torch_available"]:
        print("  note: torch is required to verify checkpoint loadability on this node.")
    print("-" * 84)
    header = f"{'model_id'.ljust(26)}  {'dir':<6}  {'last':<10}  {'best':<10}  {'prev':<10}  {'meta':<10}  status"
    print(header)
    print("-" * 84)
    for record in report["models"]:
        files = record["files"]
        last = files.get("last.pt", {})
        best = files.get("best.pt", {})
        prev = files.get("previous.pt", {})
        meta = files.get("checkpoint_metadata.json", {})
        print(
            f"{record['model_id'].ljust(26)}  "
            f"{('yes' if record['exists'] else 'no'):<6}  "
            f"{_mark(last.get('present', False), last.get('loadable')):<10}  "
            f"{_mark(best.get('present', False), best.get('loadable')):<10}  "
            f"{_mark(prev.get('present', False), prev.get('loadable')):<10}  "
            f"{_mark(meta.get('present', False), meta.get('loadable')):<10}  "
            f"{_status(record)}"
        )
    print("-" * 84)

    for record in report["models"]:
        if record["needs_recovery"]:
            print(
                f"  [{record['model_id']}] newest checkpoint corrupted "
                f"({', '.join(record['corrupted'])}); recovery source: "
                f"{record['recovery_source'] or 'NONE'}"
            )
        for note in record["notes"]:
            print(f"  [{record['model_id']}] {note}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate NO-CAP AI training checkpoints (read-only, no training).")
    parser.add_argument("--json", action="store_true", help="emit the report as JSON.")
    args = parser.parse_args(argv)

    paths = get_paths()
    try:
        report = build_report(paths=paths)
    except Exception as exc:  # noqa: BLE001 - hard error path
        print(f"[validate_checkpoints] hard error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_table(report)

    _LOGGER.debug("Checkpoint validation finished (ok=%s)", report["ok"])
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
