"""Self-contained PARAM helpers for VQA v2 -> uncertainty_classifier training.

Data is expected to be provided locally (as an uploaded ``.zip`` archive or an
already-extracted directory). Kaggle downloads are opt-in only, through
``NOCAP_ALLOW_KAGGLEHUB=1``.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from src.data.leakage import assign_splits
from src.data.schema import NOCAPBenchRecord
from src.verification.taxonomy import (
    CLAIM_ATTRIBUTE,
    CLAIM_COUNT,
    CLAIM_GENERAL_SEMANTIC,
    CLAIM_OBJECT,
    VERDICT_INSUFFICIENT,
    VERDICT_SUPPORTED,
)

VQA_KAGGLE_ID = "mnhlfuch/vqa-v2"
COCO_KAGGLE_ID = "snikhilrao/coco-2017"

_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
_VQA_JSON_GLOBS = ("*questions*.json", "*annotations*.json")


def _kagglehub_enabled() -> bool:
    """Kaggle downloads are opt-in; local zip data is the default."""
    return os.environ.get("NOCAP_ALLOW_KAGGLEHUB", "0").lower() in {"1", "true", "yes"}


def _extract_root(project_root: Path) -> Path:
    base = (
        os.environ.get("NOCAP_SCRATCH")
        or os.environ.get("NOCAP_CACHE_ROOT")
        or str(project_root / ".cache")
    )
    return Path(base).expanduser() / "datasets"


def _extract_zip(zip_path: Path, dest: Path) -> Path:
    """Extract ``zip_path`` into ``dest`` once; return the extraction directory."""
    import zipfile

    marker = dest / ".extracted"
    if marker.exists():
        print(f"[vqa] Reusing extracted archive: {dest}")
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[vqa] Extracting archive '{zip_path.name}' -> {dest}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    marker.write_text(zip_path.name, encoding="utf-8")
    return dest


def _find_vqa_root(base: Optional[Path]) -> Optional[Path]:
    """Return the directory that holds VQA ``*questions*.json`` / ``*annotations*.json``."""
    if base is None or not base.is_dir():
        return None
    for pattern in _VQA_JSON_GLOBS:
        for hit in base.rglob(pattern):
            return hit.parent
    return None


def _find_image_root(base: Optional[Path]) -> Optional[Path]:
    """Return the directory that holds image files, or ``None``."""
    if base is None or not base.is_dir():
        return None
    for ext in _IMAGE_SUFFIXES:
        for hit in base.rglob(f"*{ext}"):
            return hit.parent
    return None


def _candidate_zips(*roots: Path, keywords: Tuple[str, ...]) -> List[Path]:
    """Return local ``*.zip`` archives whose name matches ``keywords`` (code bundle excluded)."""
    found: List[Path] = []
    for root in roots:
        if root is None or not root.is_dir():
            continue
        for path in sorted(root.glob("*.zip")) + sorted(root.glob("*.ZIP")):
            name = path.name.lower()
            if "model_param" in name:
                continue
            if any(kw in name for kw in keywords):
                found.append(path)
    return found


def resolve_encoder_source(default_id: str, env_var: str, shared_keywords: Tuple[str, ...]) -> str:
    explicit = os.environ.get(env_var, "").strip()
    if explicit and Path(explicit).expanduser().is_dir():
        return str(Path(explicit).expanduser())
    shared_root = Path("/home/shared/models")
    if shared_root.is_dir():
        for entry in sorted(shared_root.iterdir()):
            if entry.is_dir() and any(kw in entry.name.lower() for kw in shared_keywords):
                return str(entry)
    return default_id


def resolve_vqa_roots(project_root: Path) -> Tuple[Path, Optional[Path]]:
    """Resolve the VQA annotation root and image root, preferring local zip data.

    Resolution order (local only by default):

    1. ``NOCAP_VQA_DIR`` / ``NOCAP_DATA_ROOT`` directory.
    2. ``NOCAP_VQA_ZIP`` archive path (extracted into scratch).
    3. ``<project>/Data/vqa_v2`` directory or a ``*vqa*.zip`` archive near the bundle.
    4. Images from the VQA archive itself, ``NOCAP_COCO_DIR`` / ``NOCAP_COCO_ZIP``,
       ``Data/coco2017``, or a ``*coco*.zip`` archive.

    Kaggle downloads only run when ``NOCAP_ALLOW_KAGGLEHUB=1`` (disabled by default).
    """
    extract_root = _extract_root(project_root)
    search_roots = (project_root, project_root / "Data", project_root.parent / "Data")

    vqa_root: Optional[Path] = None
    img_root: Optional[Path] = None

    # 1. Explicit directory via environment.
    for env_key in ("NOCAP_VQA_DIR", "NOCAP_DATA_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if not val:
            continue
        p = Path(val).expanduser()
        cand = p / "vqa_v2" if (p / "vqa_v2").is_dir() else p
        found = _find_vqa_root(cand)
        if found is not None:
            vqa_root = found
            break

    # 2. Explicit archive via environment.
    if vqa_root is None:
        zip_env = (os.environ.get("NOCAP_VQA_ZIP") or os.environ.get("NOCAP_VQA_DATA_ZIP") or "").strip()
        if zip_env:
            zp = Path(zip_env).expanduser()
            if not zp.is_file():
                raise FileNotFoundError(f"NOCAP_VQA_ZIP does not exist: {zp}")
            vqa_root = _find_vqa_root(_extract_zip(zp, extract_root / zp.stem)) or extract_root / zp.stem

    # 3. Local directory, then local archive.
    if vqa_root is None:
        for cand in (project_root / "Data" / "vqa_v2", project_root.parent / "Data" / "vqa_v2"):
            found = _find_vqa_root(cand)
            if found is not None:
                vqa_root = found
                break
    if vqa_root is None:
        for zp in _candidate_zips(*search_roots, keywords=("vqa",)):
            vqa_root = _find_vqa_root(_extract_zip(zp, extract_root / zp.stem))
            if vqa_root is not None:
                print(f"[vqa] Using local VQA archive: {zp.name}")
                break

    # 4. Opt-in Kaggle fallback (off by default; zip/local data is the intended path).
    if vqa_root is None:
        if not _kagglehub_enabled():
            raise FileNotFoundError(
                "No local VQA v2 data found. Place 'vqa_v2.zip' (or any '*vqa*.zip') next to this "
                "bundle or under Data/, or set NOCAP_VQA_ZIP to its path. To download from Kaggle "
                "instead, set NOCAP_ALLOW_KAGGLEHUB=1 (requires Kaggle credentials)."
            )
        import kagglehub

        print(f"[vqa] Fetching Kaggle dataset '{VQA_KAGGLE_ID}' via kagglehub.dataset_download()...")
        vqa_root = Path(kagglehub.dataset_download(VQA_KAGGLE_ID))
        print(f"[vqa] Downloaded/cached at: {vqa_root}")

    # ---- Images: VQA archive -> env dir -> env zip -> Data -> local zip -> (opt-in) Kaggle ----
    img_root = _find_image_root(vqa_root)
    if img_root is None:
        for env_key in ("NOCAP_COCO_DIR", "NOCAP_COCO_IMAGES_DIR"):
            val = os.environ.get(env_key, "").strip()
            if val:
                img_root = _find_image_root(Path(val).expanduser())
                if img_root is not None:
                    break
    if img_root is None:
        coco_zip_env = (os.environ.get("NOCAP_COCO_ZIP") or "").strip()
        if coco_zip_env:
            zp = Path(coco_zip_env).expanduser()
            if zp.is_file():
                img_root = _find_image_root(_extract_zip(zp, extract_root / zp.stem))
    if img_root is None:
        for cand in (project_root / "Data" / "coco2017", project_root.parent / "Data" / "coco2017"):
            img_root = _find_image_root(cand)
            if img_root is not None:
                break
    if img_root is None:
        for zp in _candidate_zips(*search_roots, keywords=("coco",)):
            img_root = _find_image_root(_extract_zip(zp, extract_root / zp.stem))
            if img_root is not None:
                print(f"[vqa] Using local COCO image archive: {zp.name}")
                break
    if img_root is None and _kagglehub_enabled() and os.environ.get("NOCAP_VQA_FETCH_COCO_IMAGES", "1") == "1":
        try:
            import kagglehub

            print(f"[vqa] Fetching COCO image provider '{COCO_KAGGLE_ID}' via kagglehub...")
            img_root = Path(kagglehub.dataset_download(COCO_KAGGLE_ID))
        except Exception as exc:
            print(f"[vqa] Warning: COCO images unavailable ({exc}); proceeding with text+synthetic degradation signals.")

    return vqa_root, img_root


def _index_images(root: Optional[Path]) -> Dict[str, Path]:
    if root is None or not root.exists():
        return {}
    index: Dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for path in root.rglob(ext):
            stem = path.stem
            index[stem] = path
            stripped = stem.lstrip("0") or "0"
            index.setdefault(stripped, path)
            # Handle COCO_val2014_000000123456.jpg -> 123456
            if "_" in stem:
                tail = stem.rsplit("_", 1)[-1]
                index.setdefault(tail, path)
                index.setdefault(tail.lstrip("0") or "0", path)
    return index


def degrade_image_severely(image: Image.Image, mode: str) -> Image.Image:
    """Create controlled low-visibility / occluded images for INSUFFICIENT_EVIDENCE."""
    w, h = image.size
    if mode == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=max(6.0, min(w, h) * 0.08)))
    if mode == "dark":
        return ImageEnhance.Brightness(image).enhance(0.06)
    if mode == "occlude":
        arr = np.asarray(image).copy()
        y1, y2 = int(h * 0.15), int(h * 0.85)
        x1, x2 = int(w * 0.15), int(w * 0.85)
        arr[y1:y2, x1:x2] = 0
        return Image.fromarray(arr)
    # downsample
    small = image.resize((max(8, w // 16), max(8, h // 16)))
    return small.resize((w, h))


def build_vqa_uncertainty_records(
    vqa_root: Path,
    img_root: Optional[Path],
    *,
    max_records: int = 50000,
    seed: int = 42,
) -> Tuple[List[NOCAPBenchRecord], Dict[str, str]]:
    """Build ANSWERABLE / AMBIGUOUS / INSUFFICIENT_EVIDENCE records from VQA v2."""
    rng = random.Random(seed)
    img_index = _index_images(img_root)
    print(f"[vqa] Indexed {len(img_index)} image keys")

    q_files = sorted(vqa_root.rglob("*questions*.json"))
    a_files = sorted(vqa_root.rglob("*annotations*.json"))

    pairs: List[Tuple[dict, dict, str]] = []
    if q_files and a_files:
        # Match val before train so smaller val loads fast, or combine up to max_records
        q_by_split = {("val" if "val" in p.name.lower() else ("train" if "train" in p.name.lower() else p.stem)): p for p in q_files}
        a_by_split = {("val" if "val" in p.name.lower() else ("train" if "train" in p.name.lower() else p.stem)): p for p in a_files}
        for sp in sorted(set(q_by_split) & set(a_by_split)):
            print(f"[vqa] Reading {q_by_split[sp].name} + {a_by_split[sp].name}...")
            qs = json.loads(q_by_split[sp].read_text(encoding="utf-8")).get("questions", [])
            anns = json.loads(a_by_split[sp].read_text(encoding="utf-8")).get("annotations", [])
            ann_map = {str(a.get("question_id")): a for a in anns}
            for q in qs:
                qid = str(q.get("question_id"))
                if qid in ann_map:
                    pairs.append((q, ann_map[qid], sp))
                    if max_records > 0 and len(pairs) >= max_records:
                        break
            if max_records > 0 and len(pairs) >= max_records:
                break
    else:
        tabular = sorted(list(vqa_root.rglob("*.csv")) + list(vqa_root.rglob("*.parquet")))
        if tabular:
            import pandas as pd

            rel = tabular[0]
            print(f"[vqa] Loading tabular file: {rel.name}")
            df = pd.read_parquet(rel) if rel.suffix == ".parquet" else pd.read_csv(rel)
            for idx, row in df.iterrows():
                if max_records > 0 and len(pairs) >= max_records:
                    break
                q_obj = {"question_id": row.get("question_id", idx), "image_id": row.get("image_id", idx), "question": row.get("question", "")}
                ans = row.get("multiple_choice_answer") or row.get("answer") or ""
                a_obj = {"multiple_choice_answer": ans, "answers": [{"answer": ans}]}
                pairs.append((q_obj, a_obj, "train"))
        else:
            raise FileNotFoundError(f"No VQA JSON or CSV/Parquet files found under {vqa_root}")

    records: List[NOCAPBenchRecord] = []
    degradation_plan: Dict[str, str] = {}
    modes = ("blur", "dark", "occlude", "downsample")

    for q, ann, sp in pairs:
        if max_records > 0 and len(records) >= max_records:
            break
        qid = str(q.get("question_id"))
        img_id = str(q.get("image_id"))
        question = str(q.get("question", "")).strip()
        if not question:
            continue
        media_path = img_index.get(img_id) or img_index.get(img_id.lstrip("0") or "0")
        if media_path is None:
            continue

        answers = [str(a.get("answer", "")).strip() for a in ann.get("answers", []) if a.get("answer")]
        ref = str(ann.get("multiple_choice_answer") or (answers[0] if answers else "")).strip()
        distinct = {a.lower() for a in answers if a}
        # Note: UncertaintyDataset treats len(distinct) >= 2 as AMBIGUOUS and single answer as ANSWERABLE
        # Keep high-agreement cases cleanly unanimous so ANSWERABLE and AMBIGUOUS stay well balanced
        is_ambig = len(distinct) >= 3
        clean_answers = answers if is_ambig else ([ref] if ref else answers[:1])

        ctype = CLAIM_COUNT if question.lower().startswith("how many") else (
            CLAIM_ATTRIBUTE if "color" in question.lower() else (
                CLAIM_OBJECT if ref.lower() in {"yes", "no"} else CLAIM_GENERAL_SEMANTIC
            )
        )

        sid = f"vqa:base:{qid}"
        records.append(
            NOCAPBenchRecord(
                sample_id=sid,
                source_dataset="vqa_v2",
                source_version="v2",
                source_record_id=qid,
                canonical_media_id=f"coco_{img_id}",
                media_id=img_id,
                media_type="image",
                media_reference=str(media_path),
                image_id=img_id,
                question=question,
                reference_answer=ref or None,
                human_answers=clean_answers or None,
                claim_text=question,
                claim_type=ctype,
                verdict=VERDICT_SUPPORTED,
                evidence_completeness=1.0,
                is_human_validated=not is_ambig,
            )
        )

        # Every 3rd record also yields a controlled severely degraded INSUFFICIENT_EVIDENCE sample
        if len(records) % 3 == 0 and (max_records <= 0 or len(records) < max_records):
            deg_sid = f"vqa:deg:{qid}"
            degradation_plan[deg_sid] = rng.choice(modes)
            records.append(
                NOCAPBenchRecord(
                    sample_id=deg_sid,
                    source_dataset="vqa_v2",
                    source_version="v2",
                    source_record_id=qid,
                    canonical_media_id=f"coco_{img_id}",
                    media_id=img_id,
                    media_type="image",
                    media_reference=str(media_path),
                    image_id=img_id,
                    question=question,
                    reference_answer=ref or None,
                    human_answers=None,
                    claim_text=question,
                    claim_type=ctype,
                    verdict=VERDICT_INSUFFICIENT,
                    evidence_completeness=0.15,
                    is_synthetic=True,
                )
            )

    assignment = assign_splits(records, seed="vqa-uncertainty-v1")
    for rec in records:
        rec.split = assignment[rec.sample_id]
    return records, degradation_plan
