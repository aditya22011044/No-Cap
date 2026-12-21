# NO-CAP AI — System Architecture

**NO-CAP AI** (*Truth Beyond Generation — Detect. Verify. Explain. Correct.*) is an independent multimodal verification platform that checks AI-generated image and video descriptions, answers, and claims against visual and retrieved evidence.

## 1. Layered Overview

```text
+-------------------------------------------------------------------------+
| Frontend (React + TypeScript + Vite + Tailwind + Recharts)              |
|  - 19 workspaces (Command Centre, Image/Video Intelligence, Labs, etc.) |
+------------------------------------+------------------------------------+
                                     | REST + Server-Sent Events (/api/*)
+------------------------------------v------------------------------------+
| Backend (FastAPI + Uvicorn + Pydantic + SQLite/SQLAlchemy)              |
|  - 17 modular routers, JobManager (SSE), ModelService, ReportService    |
+------------------------------------+------------------------------------+
                                     |
+------------------------------------v------------------------------------+
| Agentic Verification Graph (src/verification/agents/)                   |
|  - LangGraph StateGraph (with pure-Python fallback CompiledGraph)       |
|  - 22 modular nodes, conditional claim routing, tool budgets,           |
|    false-premise guard, bounded correction + re-verification loops      |
+--------+---------------------------+------------------------+-----------+
         |                           |                        |
+--------v----------+    +-----------v----------+    +--------v-----------+
| Custom ML Models  |    | Foundation Managers  |    | Evidence Retrieval |
| (src/ml/)         |    | (backend/app/models) |    | (src/retrieval/)   |
| 1. claim_verifier |    | - Qwen2.5-VL-3B      |    | - FAISS / NumPy    |
| 2. hallucination_ |    | - Grounding DINO     |    | - Media/analysis   |
|    classifier     |    | - SAM 2              |    |   scoped store     |
| 3. uncertainty_   |    | - CLIP / SigLIP      |    | - Hybrid reranker  |
|    classifier     |    | - SentenceTransf.    |    | - Provenance-linked|
| 4. grounding_     |    | - Lazy load/evict    |    |   evidence graph   |
|    verifier       |    |                      |    |                    |
| 5. video_verifier |    |                      |    |                    |
+-------------------+    +----------------------+    +--------------------+
```

## 2. Verification Graph Nodes

`src/verification/agents/graph.py` orchestrates 22 modular nodes (`src/verification/agents/nodes/`):

1. `input_validation`
2. `media_understanding`
3. `question_premise` (false-premise check before answering)
4. `claim_extraction` (atomic claim decomposition)
5. `claim_routing` (routes each claim only to relevant verification nodes)
6. `object_verification`
7. `attribute_verification`
8. `counting`
9. `spatial_reasoning`
10. `relationship_verification`
11. `grounding`
12. `segmentation`
13. `video_action`
14. `temporal_verification`
15. `evidence_retrieval`
16. `counterfactual`
17. `uncertainty`
18. `evidence_fusion`
19. `hallucination_classification`
20. `correction` (evidence-based correction, preserving supported claims)
21. `reverification` (bounded loop via `runtime.max_correction_loops`)
22. `report_generation`

Dependencies are injected through `VerificationDeps` (`src/verification/agents/state.py`). When a model or capability is absent, the node records a limitation and degrades to `INSUFFICIENT_EVIDENCE` rather than fabricating a verdict.

## 3. Five Custom Models (`src/ml/architectures/`)

| Model ID | Class | Task | Output |
|---|---|---|---|
| `claim_verifier` | `MultimodalClaimVerificationNetwork` | 3-class verdict | `SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE` |
| `hallucination_classifier` | `HallucinationTypeClassifier` | Multi-label (15 categories) | Per-category logits + masked `BCEWithLogitsLoss` |
| `uncertainty_classifier` | `UncertaintyClassifier` | 3-class answerability | `ANSWERABLE`, `INSUFFICIENT_EVIDENCE`, `AMBIGUOUS` |
| `grounding_verifier` | `GroundingReliabilityClassifier` | 4-class grounding reliability | `VALID_GROUNDING`, `INCORRECT_GROUNDING`, `DISTRACTOR_CONFUSION`, `INSUFFICIENT_EVIDENCE` |
| `video_verifier` | `VideoClaimVerificationNetwork` | Temporal video verification | `SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE` |

## 4. Separation of Training vs. Serving

- **Training & Evaluation** run offline on PARAM GPU nodes via 14 independent Jupyter notebooks (`notebooks/00..13`) and 14 corresponding SLURM scripts (`slurm/00..13`).
- **Backend Serving** reads finalized `saved_models/<model_id>/` artifacts (`model.safetensors` + JSON sidecars) via `ModelRegistry` and `ModelLoader`. The backend never trains models or downloads weights automatically.
