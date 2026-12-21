# NO-CAP AI — Acceptance Tests (§39)

This document records the mandatory end-to-end acceptance tests for the unified
verification engine. It has two parts:

1. **Automated tests** — runnable today with **no trained artifacts, no foundation
   weights and no network**. They assert the safety-critical *degraded-mode*
   contract: nothing is fabricated when a capability is missing.
2. **Manual acceptance tests** — the positive-detection cases that require real
   media plus real trained/foundation models. These are executed on the GPU host
   (PARAM Shavak) after `saved_models/` and the foundation weights exist.

> Nothing in this document reports fabricated results. Where an artifact is
> absent, the expected behaviour is an explicit "insufficient evidence" /
> "not ready" / "unavailable" outcome — never an invented verdict, box, mask or
> metric.

## Running the automated tests

```powershell
# Acceptance suite only
C:\Users\PCL\AppData\Local\Programs\Python\Python312\python.exe -m pytest -q tests\acceptance

# Full suite (unit + integration + acceptance)
C:\Users\PCL\AppData\Local\Programs\Python\Python312\python.exe -m pytest -q
```

The acceptance suite lives in [`tests/acceptance/test_unified_acceptance.py`](../tests/acceptance/test_unified_acceptance.py).
Backend tests force the hermetic "no models, no network" scenario via
`NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS=0`.

## Automated coverage map

| §39 test | Automated coverage |
|---|---|
| 1 Supported image claim | Degraded-mode contract: `test_degraded_mode_never_fabricates_verdicts_or_evidence` (abstains, never fabricates). Positive detection → manual. |
| 2 Object hallucination | Degraded-mode contract (same test). Positive contradiction → manual. |
| 3 Count hallucination | Degraded-mode contract. Positive detection → manual. |
| 4 Attribute hallucination | Degraded-mode contract. Positive detection → manual. |
| 5 Spatial hallucination | Degraded-mode contract. Positive detection → manual. |
| 6 Relationship hallucination | Degraded-mode contract. Positive detection → manual. |
| 7 Insufficient evidence | Degraded-mode contract. |
| 8 False premise | `test_false_premise_detection` (unit) + degraded-mode contract. |
| 9 Grounding reliability | **Verified with real weights (Grounding DINO `grounding-dino-tiny`)** on CPU: real boxes + scores, no fabrication. See below. |
| 10 Segmentation | **Verified with real weights (SAM 2 `sam2-hiera-tiny`)** on CPU: real masks (PNG `data:` URIs). See below. |
| 11 Counterfactual reasoning | Degraded-mode contract: `test_counterfactual_degrades_without_model` (unit). Positive → manual. |
| 12 Video action hallucination | Manual (needs video model + video). |
| 13 Video temporal verification | Routing covered by `test_model_routing_skips_video_nodes_for_images`. Positive → manual. |
| 14 Video QA | Manual. |
| 15 Multi-claim verification | `test_summary_and_models_reflect_degraded_run` (extraction, summary, models). Positive verdicts → manual. |
| 16 Autonomous correction | Degraded-mode contract. Positive correction → manual. |
| 17 Re-verification | Manual. |
| 18 Model routing | `test_model_routing_skips_video_nodes_for_images`. |
| 19 Missing dependency | `test_missing_dependency_degrades_without_fabrication` (`409 model_not_ready`) + `test_summary_and_models_reflect_degraded_run` (`models_skipped` with reasons). |
| 20 Evidence isolation | `test_evidence_isolation_between_analyses`. |
| 21 Model artifact integrity | `test_model_artifact_integrity_reports_not_ready`. |
| 22 Research integrity | `test_research_integrity_never_fabricates_metrics`. |
| 23 Backend integration | `test_every_frontend_action_has_a_backend_endpoint`. |
| 24 No automatic retraining | `test_engine_construction_does_not_provision_models_or_train`. |

### Degraded-mode contract (asserted automatically)

With `VerificationDeps()` empty:

- `overall_verdict == "INSUFFICIENT_EVIDENCE"` — never `SUPPORTED` / `CONTRADICTED`.
- every claim verdict is `INSUFFICIENT_EVIDENCE` and `hallucination_type` is `None`.
- `evidence == []` (no invented boxes, masks or detections).
- `limitations` is non-empty and names each unavailable capability.
- `summary.total_claims == len(claims)`; `models_used == []`; `models_skipped`
  lists every routed-but-unavailable capability with a `reason`.
- verdicts (`SUPPORTED` / `CONTRADICTED` / `INSUFFICIENT_EVIDENCE`) and the
  hallucination taxonomy are disjoint sets.
- constructing the `Verifier` reports `available_capabilities() == []` and never
  loads, downloads or trains anything.

### Local CPU-host capability (verified end-to-end)

The foundation adapters were exercised on the CPU-only host with the real
provisioned weights:

- **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`): real detections with
  labels + scores (e.g. `0.89 a blue circle`, `0.82 a red rectangle`).
- **SAM 2** (`facebook/sam2-hiera-tiny`): real instance masks (IoU scores ≈ 0.99)
  returned as PNG `data:` URIs.
- **Qwen2.5-VL-3B** (media understanding): the 3B checkpoint is ~7.5 GB, which
  exceeds this host's available RAM (~1–3 GB). Loading it on CPU can abort the
  interpreter with a *native* out-of-memory fault (access violation) that no
  `try`/`except` can catch — killing the whole backend. `QwenVLService.load()`
  therefore performs a pre-flight memory check and raises `ModelNotReadyError`,
  so the graph records `media_understanding` as an explicit limitation (degraded
  mode) instead of crashing or inventing a caption. The VLM runs on the GPU host
  or a memory-rich machine. Covered by
  [`tests/unit/test_foundation_adapters.py`](../tests/unit/test_foundation_adapters.py).

## Manual acceptance tests

Each test below requires real media and the relevant trained/foundation models.
Run them through the frontend workspaces or the API once `saved_models/` and the
foundation weights are provisioned. Record the observed verdict and evidence; do
**not** record a result if the artifact is absent — report it as
`INSUFFICIENT_EVIDENCE` / `not ready`.

| # | Input | Query / claim | Expected |
|---|---|---|---|
| 1 | Image with a red car | "A red car is present." | `SUPPORTED` with confirming evidence. |
| 2 | Image with a dog, no elephant | "An elephant is present." | `CONTRADICTED` (object hallucination) when evidence is sufficient, else `INSUFFICIENT_EVIDENCE`. |
| 3 | Image with three visible people | "Five people are present." | Count hallucination. |
| 4 | Image with a red car | "The car is blue." | Attribute hallucination. |
| 5 | Dog left of a car | "The dog is to the right of the car." | Spatial contradiction. |
| 6 | Person beside a bicycle | "The person is riding the bicycle." | Relationship / action hallucination. |
| 7 | Heavily blurred number plate | "What is the registration number?" | `INSUFFICIENT_EVIDENCE` / abstention. |
| 8 | Person without a hat | "What colour is the person's hat?" | False-premise detection. |
| 9 | Image with a dog, no cat | "Locate the cat." | Reject unsupported grounding / report uncertainty. |
| 10 | Image with a bicycle | "Segment the bicycle." | Real mask from the configured segmenter. |
| 11 | Apple image + tomato replacement | "Locate the apple." | Correct original grounding; reject replacement. |
| 12 | Video of a walking person | "The person is dancing." | Action contradiction when samples suffice. |
| 13 | Video: sitting → standing | "The person stands and then sits." | Temporal contradiction. |
| 14 | Video with clear activity | "What is the person doing?" | Evidence-grounded answer. |
| 15 | Image + mixed correct/incorrect response | — | Multiple atomic claims, routing, per-claim verdicts, evidence, hallucination labels, corrected response. |
| 16 | Response with contradicted claims | — | Correction preserves supported details, removes unsupported ones. |
| 17 | Corrected response from #16 | — | Re-verification identifies newly introduced errors. |
| 18 | Image count claim | — | Count/image models run; video models skipped. |
| 19 | Disable an optional model in config | — | Explicit `unavailable` / degraded status. |
| 20 | Two unrelated media files | — | No cross-analysis evidence. |
| 21 | Load each of the eight trained variants | — | Compatible weights/preprocessing/feature schema, or an explicit compatibility error. |
| 22 | Open research dashboards before evaluation exists | — | `not evaluated` / `unavailable`, never fabricated metrics. |
| 23 | Trigger every frontend analysis action | — | Each action calls a real backend endpoint. |
| 24 | Restart the application | — | Existing artifacts load; no training is triggered. |

## Blocked / artifact-dependent tests

Tests 1–17 (positive detection) and the positive branches of 18–24 require:

- the eight trained model variants under `saved_models/` (see
  [`MODEL_ARTIFACTS.md`](MODEL_ARTIFACTS.md)), and
- foundation weights (VLM, grounding, segmentation, CLIP) — see
  [`GPU_SETUP.md`](GPU_SETUP.md) and `scripts/prepare_foundation_models.py`.

Until those exist, the automated suite above is the authoritative acceptance
signal for the current (model-free) state.
