#!/usr/bin/env python3
"""Foundation-model preparation for NO-CAP AI (check-only by default).

Reports which of the project's foundation models are present locally and which
are missing, with setup instructions for the missing ones:

* the primary VLM ``Qwen/Qwen2.5-VL-3B-Instruct`` (or the configured alternative
  in ``configs/models.yaml``);
* Grounding DINO (``IDEA-Research/grounding-dino-tiny``);
* SAM 2 (``facebook/sam2-hiera-tiny``);
* CLIP/SigLIP (``openai/clip-vit-base-patch32``).

Model ids and any configured ``local_path`` are read from ``configs/models.yaml``
(falling back to the descriptors in ``backend/app/models/foundation_manager.py``).
Presence is determined from configured paths and the local Hugging Face hub cache.

**Downloads are disabled by default.** Nothing is fetched unless ``--allow-download``
is passed, and even then only these foundation *models* are downloaded - never any
dataset. This script never downloads datasets.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.config import load_config  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.paths import get_paths  # noqa: E402

_LOGGER = get_logger(__name__)

#: Foundation slots this project depends on (name -> config key under foundation_models).
SLOT_DEFS: Tuple[Dict[str, Any], ...] = (
    {
        "name": "vlm",
        "default": "Qwen/Qwen2.5-VL-3B-Instruct",
        "purpose": "vision-language understanding / VQA",
        "packages": ("torch", "transformers"),
    },
    {
        "name": "grounding",
        "default": "IDEA-Research/grounding-dino-tiny",
        "purpose": "open-vocabulary detection (Grounding DINO)",
        "packages": ("torch", "transformers"),
    },
    {
        "name": "segmentation",
        "default": "facebook/sam2-hiera-tiny",
        "purpose": "promptable segmentation (SAM 2)",
        "packages": ("torch",),
    },
    {
        "name": "clip",
        "default": "openai/clip-vit-base-patch32",
        "purpose": "image-text similarity (CLIP / SigLIP)",
        "packages": ("torch", "transformers"),
    },
)


def _default_descriptors() -> Dict[str, str]:
    """Best-effort defaults from the foundation manager (guarded import)."""

    try:
        from backend.app.models.foundation_manager import FOUNDATION_DESCRIPTORS

        return {descriptor.name: descriptor.model_id for descriptor in FOUNDATION_DESCRIPTORS}
    except Exception:  # noqa: BLE001 - the manager may pull optional deps; ignore
        return {}


def _hf_hub_dirs() -> List[Path]:
    """Candidate Hugging Face hub cache directories, de-duplicated."""

    candidates: List[Path] = []
    for env_name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        value = os.environ.get(env_name)
        if value:
            candidates.append(Path(value).expanduser())
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(Path(hf_home).expanduser() / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")

    seen: Dict[str, Path] = {}
    for path in candidates:
        seen.setdefault(str(path), path)
    return list(seen.values())


def _hf_cache_hit(model_id: str) -> Optional[Path]:
    repo_dir = "models--" + model_id.replace("/", "--")
    for hub in _hf_hub_dirs():
        candidate = hub / repo_dir
        if candidate.is_dir():
            return candidate
    return None


def _slot_config(config: Any, name: str) -> Dict[str, Any]:
    if config is None:
        return {}
    value = config.get(f"foundation_models.{name}", {}) or {}
    return value if isinstance(value, dict) else {}


def _resolve_slot(slot: Dict[str, Any], config: Any, defaults: Dict[str, str]) -> Dict[str, Any]:
    name = slot["name"]
    section = _slot_config(config, name)
    model_id = str(section.get("id") or defaults.get(name) or slot["default"])
    revision = section.get("revision")
    local_path = section.get("local_path")
    alternatives = section.get("alternatives") or []

    resolved: Dict[str, Any] = {
        "name": name,
        "model_id": model_id,
        "revision": revision,
        "local_path": str(local_path) if local_path else None,
        "alternatives": [str(item) for item in alternatives],
        "purpose": slot["purpose"],
        "packages": list(slot["packages"]),
        "present": False,
        "path": None,
    }

    if local_path and Path(str(local_path)).expanduser().is_dir():
        resolved["present"] = True
        resolved["path"] = str(Path(str(local_path)).expanduser())
        return resolved

    cache_hit = _hf_cache_hit(model_id)
    if cache_hit is not None:
        resolved["present"] = True
        resolved["path"] = str(cache_hit)
    return resolved


def _download_model(model_id: str, *, revision: Optional[str], local_dir: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Download only the given model repo. Returns ``(path, error)``."""

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # noqa: BLE001 - optional dependency guard
        return None, f"huggingface_hub is not installed ({exc}); run: pip install huggingface_hub"
    try:
        if local_dir:
            path = snapshot_download(repo_id=model_id, revision=revision, local_dir=local_dir)
        else:
            path = snapshot_download(repo_id=model_id, revision=revision)
        return str(path), None
    except Exception as exc:  # noqa: BLE001 - surface as an error, never crash
        return None, f"download failed: {exc}"


def build_report(*, allow_download: bool, config: Any) -> Dict[str, Any]:
    defaults = _default_descriptors()
    models: List[Dict[str, Any]] = []
    download_failures: List[str] = []

    for slot in SLOT_DEFS:
        resolved = _resolve_slot(slot, config, defaults)
        if not resolved["present"] and allow_download:
            path, error = _download_model(
                resolved["model_id"],
                revision=resolved["revision"],
                local_dir=resolved["local_path"],
            )
            resolved["downloaded"] = path is not None
            if path is not None:
                resolved["present"] = True
                resolved["path"] = path
            elif error:
                resolved["error"] = error
                download_failures.append(f"{resolved['model_id']}: {error}")
        models.append(resolved)

    return {
        "project_root": str(get_paths().root),
        "hf_hub_dirs": [str(path) for path in _hf_hub_dirs()],
        "allow_download": allow_download,
        "models": models,
        "download_failures": download_failures,
        "all_present": all(model["present"] for model in models),
    }


def _setup_hint(model: Dict[str, Any]) -> List[str]:
    hints = [
        f"fetch with: huggingface-cli download {model['model_id']}"
        f"{' --revision ' + model['revision'] if model.get('revision') else ''}",
        f"or set foundation_models.{model['name']}.local_path in configs/models.yaml",
        f"or run: python scripts/prepare_foundation_models.py --allow-download",
    ]
    if model["packages"]:
        hints.append(f"requires packages: {', '.join(model['packages'])}")
    if model["alternatives"]:
        hints.append(f"compatible alternatives: {', '.join(model['alternatives'])}")
    return hints


def _print_report(report: Dict[str, Any]) -> None:
    mode = "DOWNLOAD ENABLED" if report["allow_download"] else "CHECK-ONLY (no downloads)"
    print("NO-CAP AI - foundation model preparation")
    print("=" * 60)
    print(f"mode         : {mode}")
    print(f"project root : {report['project_root']}")
    print(f"HF hub dirs  : {', '.join(report['hf_hub_dirs'])}")
    print("-" * 60)

    for model in report["models"]:
        status = "PRESENT" if model["present"] else "MISSING"
        print(f"[{status}] {model['name']} ({model['purpose']})")
        print(f"          model id : {model['model_id']}")
        if model["present"]:
            print(f"          path     : {model['path']}")
            if model.get("downloaded"):
                print("          (downloaded just now)")
        else:
            if model.get("error"):
                print(f"          error    : {model['error']}")
            for hint in _setup_hint(model):
                print(f"          hint     : {hint}")

    print("-" * 60)
    if report["all_present"]:
        print("RESULT: all foundation models are present locally.")
    elif report["allow_download"] and not report["download_failures"]:
        print("RESULT: missing foundation models were downloaded.")
    else:
        print("RESULT: foundation models are missing. Follow the hints above.")
        if not report["allow_download"]:
            print("  (downloads are disabled by default; pass --allow-download to fetch them)")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report (and optionally download) the foundation models NO-CAP AI depends on."
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="download missing foundation models (models only; never datasets). Default: off.",
    )
    parser.add_argument("--json", action="store_true", help="emit the report as JSON.")
    args = parser.parse_args(argv)

    try:
        config = load_config("models")
    except Exception as exc:  # noqa: BLE001 - config is a hint; fall back to defaults
        _LOGGER.warning("Could not load configs/models.yaml (%s); using built-in defaults.", exc)
        config = None

    try:
        report = build_report(allow_download=bool(args.allow_download), config=config)
    except Exception as exc:  # noqa: BLE001 - hard error path
        print(f"[prepare_foundation_models] hard error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_report(report)

    _LOGGER.debug("Foundation model check finished (all_present=%s)", report["all_present"])
    # Only a requested download that failed is treated as an error.
    return 1 if report["download_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
