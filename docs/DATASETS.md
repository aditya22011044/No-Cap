# NO-CAP AI — Datasets & NO-CAP-Bench

## 1. Eight Mandatory Datasets

Configured in `configs/datasets.yaml` (`data_root: ./Data`):

| Dataset | Access | Default Path / Slug | Role | Primary Purpose |
|---|---|---|---|---|
| `coco2017` | Remote Kaggle | `snikhilrao/coco-2017` | `train` | Object existence, counting, captions, bbox grounding, segmentation |
| `vqa_v2` | Remote Kaggle | `mnhlfuch/vqa-v2` | `train` | Visual QA, yes/no, counting, attributes, answer ambiguity |
| `gqa` | Remote Kaggle | `ammarmasselhy/gqa-questions` | `train` | Spatial, compositional, relational reasoning, false premises |
| `msrvtt` | Local | `Data/MSRVTT` | `train` | Video caption verification, action/event alignment |
| `msvd_qa` | Local | `Data/MSVD_QA` | `train` | Video QA, action verification, answer consistency |
| `visual_genome` | Local | `Data/Visual_Genome` | `train` | Objects, attributes, relationships, scene graphs, region descriptions |
| `hallusegbench` | Local | `Data/hallu_data` | `external_benchmark` | Counterfactual object substitution, distractor rejection, mask hallucinations |
| `hallusionbench` | Local | `Data/HallusionBench-main` | `external_benchmark` | Visual illusions, language hallucinations, question consistency |

The discovery module (`src/data/discovery.py`) probes `local_hints` to detect alternative folder names (e.g., `HallusionBench` vs `HallusionBench-main`, `hallu_dataset` vs `hallu_data`) and reports ambiguous or incomplete directories without modifying original files.

## 2. Dataset Adapters (`src/data/adapters/`)

- `CocoAdapter`: Normalizes instance boxes, polygon/RLE masks (via `pycocotools` when installed), and captions. Never treats missing annotations as proof of object absence.
- `VqaAdapter`: Preserves multiple `human_answers`, links `media_provider_root` to COCO 2017 where available, and reports missing COCO image IDs instead of assuming full overlap.
- `GqaAdapter`: Preserves compositional questions/programs and reuses local Visual Genome images.
- `VisualGenomeAdapter`: Normalizes objects, attributes, relationships, scene graphs, and region descriptions conservatively.
- `MsrvttAdapter` / `MsvdQaAdapter`: Normalize video captions and QA pairs, verifying whether referenced video files actually exist on disk.
- `HalluSegBenchAdapter`: Parses counterfactual pairs and masks (`hallu_data/`). Marks edits as synthetic (`is_synthetic=True`, `verdict=None`) rather than ground truth.
- `HallusionBenchAdapter`: Parses `HallusionBench.json` and reports actual evaluable sample counts. Never used to train main models.

## 3. Unified Schema — NO-CAP-Bench (`src/data/schema.py`, `src/data/unified.py`)

All normalized records conform to `NOCAPBenchRecord` and are stored as `processed_data/nocap_bench/nocap_bench.jsonl` and `.parquet` (metadata and media references only—never raw image/video blobs).

## 4. Leakage Prevention (`src/data/leakage.py`)

- Derives `canonical_media_id`, exact SHA-256 hashes, perceptual image hashes (`imagehash`), and video identities.
- Detects cross-dataset duplicates (e.g., COCO ↔ VQA v2, GQA ↔ Visual Genome).
- `assign_splits` keeps all claims for the same `canonical_media_id` and all members of a `pair_id` in the same split (`0.70` train / `0.10` validation / `0.10` calibration / `0.10` test).
- External benchmarks (`hallusegbench`, `hallusionbench`) are kept independent (`test` split only) and never mixed into training.
