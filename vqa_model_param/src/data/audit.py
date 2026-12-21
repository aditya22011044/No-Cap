"""Dataset audit: a single, explicit entry point that writes audit artifacts.

IMPORTANT: this module never runs at import time. :func:`run_audit` must be
called explicitly (e.g. from the dataset-inventory notebook). All outputs are
written under ``artifacts/dataset_audit/``:

* ``dataset_inventory.json``
* ``dataset_summary.csv``
* ``remote_access_report.json``
* ``streaming_capabilities.json``
* ``missing_files.csv``
* ``corrupted_files.csv``
* ``duplicate_candidates.csv``
* ``annotation_schema.json``
* ``leakage_report.json``
* ``audit_report.html``

Heavy steps (network catalog lookups, media hashing) are opt-in so that a plain
``run_audit()`` stays cheap and offline.
"""

from __future__ import annotations

import csv
import io
import os
from pathlib import Path
from typing import Any, Optional

from src.data.discovery import Discovery, DiscoveryResult
from src.utils.io import atomic_write_json, atomic_write_text
from src.utils.logging_utils import get_logger
from src.utils.paths import get_paths

__all__ = ["run_audit"]

_LOGGER = get_logger(__name__)

_SUMMARY_FIELDS = [
    "dataset",
    "available",
    "media_files",
    "annotation_files",
    "locally_discovered",
    "validated_count",
    "sampled_validated",
    "unknown_count",
    "catalog_reported",
    "missing_media",
    "corrupted",
    "formats",
    "notes",
]


def run_audit(
    data_root: str | os.PathLike[str] | None = None,
    *,
    output_dir: str | os.PathLike[str] | None = None,
    include_catalog: bool = False,
    sample_size: int = 20,
    include_leakage: bool = False,
    max_hash_files: int = 2000,
) -> dict[str, str]:
    """Run the full dataset audit and return a mapping of artifact -> path.

    Parameters
    ----------
    data_root:
        Override for the directory containing the dataset folders.
    output_dir:
        Override for the output directory (defaults to ``artifacts/dataset_audit``).
    include_catalog:
        When ``True``, query the remote Kaggle catalog (requires network/creds).
    sample_size:
        Number of records to normalise per dataset for sampled validation.
    include_leakage:
        When ``True``, hash media files to detect duplicates (expensive).
    max_hash_files:
        Cap on the number of media files hashed when ``include_leakage`` is set.
    """

    out = Path(output_dir).expanduser().resolve() if output_dir else get_paths().dataset_audit
    out.mkdir(parents=True, exist_ok=True)

    discovery = Discovery(data_root, include_catalog=include_catalog, sample_size=sample_size)
    results = discovery.discover_all()
    adapters = discovery.adapters()

    written: dict[str, str] = {}

    # ---- 1. Inventory ------------------------------------------------------
    inventory = {name: result.to_dict() for name, result in results.items()}
    written["dataset_inventory"] = str(
        atomic_write_json(out / "dataset_inventory.json", inventory)
    )

    # ---- 2. Summary CSV ----------------------------------------------------
    summary_rows = [_summary_row(name, result) for name, result in results.items()]
    written["dataset_summary"] = str(
        _write_csv(out / "dataset_summary.csv", _SUMMARY_FIELDS, summary_rows)
    )

    # ---- 3. Remote access report + streaming capabilities ------------------
    remote_report, streaming_report = _remote_reports(include_catalog)
    written["remote_access_report"] = str(
        atomic_write_json(out / "remote_access_report.json", remote_report)
    )
    written["streaming_capabilities"] = str(
        atomic_write_json(out / "streaming_capabilities.json", streaming_report)
    )

    # ---- 4. Missing / corrupted files --------------------------------------
    missing_rows, corrupted_rows = _anomaly_rows(adapters)
    written["missing_files"] = str(
        _write_csv(out / "missing_files.csv", ["dataset", "kind", "reference", "detail"], missing_rows)
    )
    written["corrupted_files"] = str(
        _write_csv(
            out / "corrupted_files.csv", ["dataset", "path", "reason"], corrupted_rows
        )
    )

    # ---- 5. Annotation schema ----------------------------------------------
    schema = {
        name: {"audit": _safe(adapter.audit), "capabilities": _safe(adapter.capabilities)}
        for name, adapter in adapters.items()
    }
    written["annotation_schema"] = str(
        atomic_write_json(out / "annotation_schema.json", schema)
    )

    # ---- 6. Leakage / duplicates -------------------------------------------
    leakage_report, duplicate_rows = _leakage(results, adapters, include_leakage, max_hash_files)
    written["leakage_report"] = str(
        atomic_write_json(out / "leakage_report.json", leakage_report)
    )
    written["duplicate_candidates"] = str(
        _write_csv(
            out / "duplicate_candidates.csv",
            ["kind", "dataset_a", "reference_a", "dataset_b", "reference_b", "detail"],
            duplicate_rows,
        )
    )

    # ---- 7. HTML report ----------------------------------------------------
    written["audit_report"] = str(
        atomic_write_text(out / "audit_report.html", _render_html(inventory, summary_rows))
    )

    _LOGGER.info("Dataset audit written to %s", out)
    return written


def _summary_row(name: str, result: DiscoveryResult) -> dict[str, Any]:
    return {
        "dataset": name,
        "available": result.available,
        "media_files": result.media_files,
        "annotation_files": result.annotation_files,
        "locally_discovered": result.locally_discovered,
        "validated_count": result.validated_count,
        "sampled_validated": result.sampled_validated,
        "unknown_count": result.unknown_count,
        "catalog_reported": result.catalog_reported,
        "missing_media": result.missing_media,
        "corrupted": result.corrupted,
        "formats": "|".join(result.formats),
        "notes": " | ".join(result.notes),
    }


def _remote_reports(include_catalog: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    from src.data.remote import (
        build_coco_access,
        build_gqa_access,
        build_vqa_access,
        credential_source,
        has_credentials,
    )

    builders = {
        "coco2017": build_coco_access,
        "vqa_v2": build_vqa_access,
        "gqa": build_gqa_access,
    }
    access: dict[str, Any] = {}
    streaming: dict[str, Any] = {}
    for dataset_id, builder in builders.items():
        try:
            accessor = builder()
            report = accessor.capability_report()
        except Exception as exc:  # noqa: BLE001 - report construction is best-effort
            report = {"dataset_id": dataset_id, "error": str(exc)}
        access[dataset_id] = report
        streaming[dataset_id] = {
            "dataset_id": dataset_id,
            "supports_record_streaming": report.get("supports_record_streaming", False),
            "supports_media_streaming": report.get("supports_media_streaming", False),
            "requires_download": report.get("requires_download", True),
            "access_mode": report.get("access_mode"),
        }
    remote_report = {
        "catalog_queried": include_catalog,
        "credentials_present": has_credentials(),
        "credential_source": credential_source(),
        "access": access,
        "note": "Accessor construction does not connect; capability reports are static/offline.",
    }
    return remote_report, streaming


def _anomaly_rows(adapters: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    missing: list[dict[str, Any]] = []
    corrupted: list[dict[str, Any]] = []
    for name, adapter in adapters.items():
        audit = _safe(adapter.audit)
        if not isinstance(audit, dict):
            continue
        for key in ("missing_videos_by_split",):
            value = audit.get(key)
            if isinstance(value, dict):
                for split, count in value.items():
                    if count:
                        missing.append(
                            {"dataset": name, "kind": key, "reference": split, "detail": count}
                        )
        num_missing = audit.get("missing_media")
        if isinstance(num_missing, int) and num_missing:
            missing.append(
                {"dataset": name, "kind": "missing_media", "reference": "", "detail": num_missing}
            )
    return missing, corrupted


def _leakage(
    results: dict[str, DiscoveryResult],
    adapters: dict[str, Any],
    include_leakage: bool,
    max_hash_files: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from src.data import leakage

    if not include_leakage:
        return (
            {
                "computed": False,
                "reason": "Media hashing disabled. Re-run with include_leakage=True to detect duplicates.",
                "cross_dataset_media_overlap": _cross_dataset_media_overlap(results),
            },
            [],
        )
    try:
        report, rows = leakage.build_leakage_audit(adapters, max_files=max_hash_files)
        return report, rows
    except Exception as exc:  # noqa: BLE001 - leakage scan must not crash the audit
        _LOGGER.warning("Leakage scan failed: %s", exc)
        return {"computed": False, "reason": f"Leakage scan failed: {exc}"}, []


def _cross_dataset_media_overlap(results: dict[str, DiscoveryResult]) -> dict[str, Any]:
    overlap: dict[str, Any] = {}
    gqa = results.get("gqa")
    vg = results.get("visual_genome")
    if gqa is not None and vg is not None:
        overlap["gqa_vs_visual_genome"] = {
            "gqa_media": gqa.media_files,
            "visual_genome_media": vg.media_files,
            "note": "GQA reuses Visual Genome images; never duplicated or re-downloaded.",
        }
    vqa = results.get("vqa_v2")
    coco = results.get("coco2017")
    if vqa is not None and coco is not None:
        overlap["vqa_v2_vs_coco2017"] = {
            "vqa_media": vqa.media_files,
            "coco_media": coco.media_files,
            "note": "VQA v2 images map onto COCO; shared media keeps group boundaries in splitting.",
        }
    return overlap


def _safe(func: Any) -> Any:
    try:
        return func()
    except Exception as exc:  # noqa: BLE001 - audit helpers must not crash
        return {"error": str(exc)}


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return atomic_write_text(path, buffer.getvalue())


def _render_html(inventory: dict[str, Any], summary_rows: list[dict[str, Any]]) -> str:
    header = "".join(f"<th>{col}</th>" for col in _SUMMARY_FIELDS)
    body_rows = []
    for row in summary_rows:
        cells = "".join(f"<td>{_html(row.get(col))}</td>" for col in _SUMMARY_FIELDS)
        body_rows.append(f"<tr>{cells}</tr>")
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>NO-CAP AI dataset audit</title>"
        "<style>body{font-family:sans-serif}table{border-collapse:collapse}"
        "th,td{border:1px solid #ccc;padding:4px 8px;font-size:13px}"
        "th{background:#eee}</style></head><body>"
        "<h1>NO-CAP AI — dataset audit</h1>"
        "<p>Counts are kept distinct by provenance (catalog / local / validated / sampled / unknown).</p>"
        f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"
        "<h2>Notes</h2><ul>"
        + "".join(
            f"<li><b>{_html(name)}</b>: {_html(' | '.join(result.get('notes', [])))}</li>"
            for name, result in inventory.items()
        )
        + "</ul></body></html>"
    )


def _html(value: Any) -> str:
    text = "" if value is None else str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
