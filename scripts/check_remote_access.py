#!/usr/bin/env python3
"""Remote dataset access check for NO-CAP AI.

Verifies, *without downloading anything*, that the three Kaggle-backed datasets
(COCO 2017, VQA v2, GQA) are reachable and usable from this node:

* DNS resolution and HTTPS connectivity;
* Kaggle authentication status (credential values are NEVER printed - only a
  masked, log-safe representation);
* per-dataset access/permission (proved by listing the remote file manifest);
* whether strict streaming is feasible or a full download would be required;
* cache/disk headroom for the configured cache and the project root.

Exit status is non-zero (1) when the datasets cannot be accessed here, with an
actionable message describing exactly what to fix. The script never downloads a
dataset: it uses the metadata-only catalog path only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.remote.base import AccessMode, RemoteDatasetSpec  # noqa: E402
from src.data.remote.coco_remote import COCO_DATASET_ID  # noqa: E402
from src.data.remote.connectivity import connectivity_report  # noqa: E402
from src.data.remote.credentials import (  # noqa: E402
    credential_source,
    has_credentials,
    mask_secret,
    resolve_credentials,
)
from src.data.remote.gqa_remote import GQA_DATASET_ID  # noqa: E402
from src.data.remote.kaggle_catalog import dataset_files, dataset_metadata  # noqa: E402
from src.data.remote.storage_monitor import StorageMonitor  # noqa: E402
from src.data.remote.vqa_remote import VQA_DATASET_ID  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.paths import get_paths  # noqa: E402

_LOGGER = get_logger(__name__)

#: The three Kaggle datasets this project streams. Ids come from the real
#: accessor modules so a slug change is picked up automatically.
DATASETS: Tuple[Tuple[str, str], ...] = (
    ("COCO 2017", COCO_DATASET_ID),
    ("VQA v2", VQA_DATASET_ID),
    ("GQA", GQA_DATASET_ID),
)

#: Archive suffixes that cannot be byte-range streamed (need a full download).
_ARCHIVE_SUFFIXES = (
    ".zip",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".tar.bz2",
    ".tbz",
    ".tbz2",
    ".tar.xz",
    ".txz",
    ".7z",
    ".rar",
)


def _is_archive(name: str) -> bool:
    lowered = name.lower()
    return lowered.endswith(_ARCHIVE_SUFFIXES)


def _classify_packaging(files: List[str]) -> str:
    """Heuristically classify a dataset's packaging for streaming feasibility."""

    if not files:
        return "unknown"
    archives = [name for name in files if _is_archive(name)]
    loose = [name for name in files if not _is_archive(name)]
    if loose and not archives:
        return "streamable"
    if archives and not loose:
        return "archive_only"
    return "mixed"


def _recommended_mode(packaging: str) -> AccessMode:
    if packaging == "streamable":
        return AccessMode.STRICT_STREAMING
    return AccessMode.BOUNDED_CACHE


def _auth_report() -> Dict[str, Any]:
    """Return an authentication report that never contains raw secrets."""

    creds = resolve_credentials()
    present = has_credentials()
    source = credential_source()
    masked = {
        "username": mask_secret(creds.username if creds else None),
        "key": mask_secret(creds.key if creds else None),
        "source": source,
    }
    return {"present": present, "source": source, "masked": masked}


def _dataset_report(name: str, dataset_id: str) -> Dict[str, Any]:
    """Probe one dataset's access and packaging without downloading it."""

    entry: Dict[str, Any] = {"name": name, "dataset_id": dataset_id}
    files: List[str] = []
    try:
        files = list(dataset_files(dataset_id))
        entry["accessible"] = bool(files)
        entry["num_files"] = len(files)
    except Exception as exc:  # noqa: BLE001 - surface as data, never raise
        entry["accessible"] = False
        entry["num_files"] = 0
        entry["error"] = f"{type(exc).__name__}: {exc}"

    try:
        entry["metadata"] = dataset_metadata(dataset_id)
    except Exception as exc:  # noqa: BLE001 - metadata is a best-effort extra
        entry["metadata"] = {"dataset_id": dataset_id, "error": str(exc)}

    packaging = _classify_packaging(files)
    mode = _recommended_mode(packaging)
    spec = RemoteDatasetSpec(dataset_id=dataset_id, access=mode)
    entry["packaging"] = packaging
    entry["access_mode"] = spec.access.value
    entry["strict_streaming_feasible"] = packaging == "streamable"
    entry["requires_full_download"] = packaging in {"archive_only", "mixed"}
    if packaging == "unknown":
        entry["requires_full_download"] = None  # unknown, not asserted
    return entry


def build_report(*, timeout: float, host: str, node_context: Optional[str]) -> Dict[str, Any]:
    net = connectivity_report(hosts=[host], timeout=timeout, node_context=node_context)
    auth = _auth_report()

    datasets = [_dataset_report(name, dataset_id) for name, dataset_id in DATASETS]

    paths = get_paths()
    storage: Dict[str, Any] = {}
    for label, target in (("cache", paths.cache), ("project_root", paths.root)):
        try:
            storage[label] = StorageMonitor.from_config(path=str(target)).check()
        except Exception as exc:  # noqa: BLE001 - disk probe must never crash
            storage[label] = {"status": "unknown", "error": str(exc), "path": str(target)}

    network_ok = bool(net.get("ok"))
    datasets_ok = all(bool(ds.get("accessible")) for ds in datasets)
    ok = network_ok and bool(auth["present"]) and datasets_ok

    reasons: List[str] = []
    if not network_ok:
        reasons.append(f"no HTTPS connectivity to {host} (check DNS/proxy/firewall on this node).")
    if not auth["present"]:
        reasons.append(
            "no Kaggle credentials found; set KAGGLE_USERNAME/KAGGLE_KEY or install "
            "~/.kaggle/kaggle.json (or KAGGLE_CONFIG_DIR/kaggle.json)."
        )
    for ds in datasets:
        if not ds.get("accessible"):
            reasons.append(
                f"dataset '{ds['dataset_id']}' is not accessible: {ds.get('error', 'no files returned')}"
            )

    return {
        "node_context": net.get("node_context"),
        "host": host,
        "network": net,
        "authentication": auth,
        "datasets": datasets,
        "storage": storage,
        "ok": ok,
        "reasons": reasons,
    }


def _print_human(report: Dict[str, Any]) -> None:
    print("NO-CAP AI - remote dataset access check")
    print("=" * 52)
    print(f"node context : {report['node_context']}")
    print(f"target host  : {report['host']}")

    print("\nconnectivity")
    print("-" * 52)
    for check in report["network"].get("checks", []):
        status = "OK" if check.get("ok") else "FAIL"
        detail = check.get("address") or check.get("status") or check.get("error") or ""
        print(f"  [{status}] {check.get('check')}: {check.get('host', check.get('url', ''))} {detail}")
    if report["network"].get("warning"):
        print(f"  note: {report['network']['warning']}")

    auth = report["authentication"]
    print("\nauthentication (secrets masked)")
    print("-" * 52)
    print(f"  credentials present : {auth['present']}")
    print(f"  source              : {auth['source'] or '-'}")
    print(f"  username            : {auth['masked']['username']}")
    print(f"  key                 : {auth['masked']['key']}")

    print("\ndatasets")
    print("-" * 52)
    for ds in report["datasets"]:
        status = "OK" if ds.get("accessible") else "FAIL"
        print(f"  [{status}] {ds['name']} ({ds['dataset_id']})")
        print(f"        files        : {ds.get('num_files')}")
        print(f"        packaging    : {ds.get('packaging')}")
        print(f"        access mode  : {ds.get('access_mode')}")
        print(f"        strict stream: {ds.get('strict_streaming_feasible')}")
        print(f"        download reqd: {ds.get('requires_full_download')}")
        if ds.get("error"):
            print(f"        error        : {ds['error']}")

    print("\ncache / disk")
    print("-" * 52)
    for label, entry in report["storage"].items():
        print(
            f"  {label}: status={entry.get('status')} free={entry.get('free_human')} "
            f"({entry.get('path')})"
        )

    print("-" * 52)
    if report["ok"]:
        print("RESULT: remote dataset access is available on this node.")
    else:
        print("RESULT: remote dataset access is NOT available. Actions required:")
        for reason in report["reasons"]:
            print(f"  - {reason}")
        print("  - Re-run on the target (compute) node: connectivity here does not imply it there.")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check remote Kaggle dataset access (COCO 2017, VQA v2, GQA) without downloading."
    )
    parser.add_argument("--host", default="www.kaggle.com", help="host to probe for connectivity.")
    parser.add_argument("--timeout", type=float, default=20.0, help="per-request timeout in seconds.")
    parser.add_argument("--node-context", default=None, help="label for the node this runs on.")
    parser.add_argument("--json", action="store_true", help="emit the report as JSON.")
    args = parser.parse_args(argv)

    try:
        report = build_report(timeout=args.timeout, host=args.host, node_context=args.node_context)
    except Exception as exc:  # noqa: BLE001 - hard error path
        print(f"[check_remote_access] hard error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_human(report)

    _LOGGER.debug("Remote access check finished (ok=%s)", report["ok"])
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
