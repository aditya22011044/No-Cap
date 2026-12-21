"""Automated acceptance tests (§39) for the unified verification engine.

Runnable with no trained artifacts, no foundation weights and no network. They
assert the safety-critical degraded-mode guarantees that must hold in that
state; the tests that need real models/media are listed in
``docs/ACCEPTANCE_TESTS.md`` as manual acceptance tests.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest import mock

from fastapi.testclient import TestClient

from backend.app.config import build_settings, reset_settings_cache
from backend.app.database.connection import reset_engine
from backend.app.main import create_app
from backend.app.services import reset_services
from src.retrieval.evidence_store import EvidenceStore
from src.retrieval.pipeline import EvidenceRetriever
from src.verification.agents.graph import build_graph
from src.verification.agents.routing import NODE_TEMPORAL, NODE_VIDEO_ACTION, select_nodes
from src.verification.agents.state import VerificationDeps, VerificationState
from src.verification.claims import Claim
from src.verification.taxonomy import (
    CLAIM_COUNT,
    CLAIM_TEMPORAL,
    HALLUCINATION_CATEGORIES,
    VERDICTS,
)
from src.verification.verifier import Verifier

#: Endpoints the frontend analysis actions depend on (§25, adapted to the
#: repository's actual routing). A missing entry means a UI action is dead.
REQUIRED_ENDPOINTS: tuple[str, ...] = (
    "/api/health",
    "/api/models",
    "/api/models/capabilities",
    "/api/models/readiness",
    "/api/upload/image",
    "/api/upload/video",
    "/api/analysis/image",
    "/api/analysis/video",
    "/api/verification/claim",
    "/api/history",
    "/api/history/{analysis_id}",
    "/api/counterfactual/analyze",
    "/api/grounding/analyze",
    "/api/segmentation/analyze",
    "/api/research/metrics",
    "/api/reports/{analysis_id}",
    "/api/feedback",
)


def _run_pipeline(candidate_answer: str, *, media_id: str = "m1") -> Dict[str, Any]:
    graph = build_graph(VerificationDeps())
    state = VerificationState(
        analysis_id=f"an_{media_id}",
        media_id=media_id,
        media_type="image",
        media_reference=f"synthetic://{media_id}",
        candidate_answer=candidate_answer,
    )
    final = graph.invoke(state)
    return final.flags.get("report") or {}


class PipelineAcceptanceTest(unittest.TestCase):
    """Graph-level acceptance tests that need no trained artifacts."""

    def test_degraded_mode_never_fabricates_verdicts_or_evidence(self) -> None:
        # §39 tests 1–7, 21: with no models every claim must abstain, and no
        # verdict, evidence record or hallucination label may be invented.
        report = _run_pipeline("A red car is present with three people and a dancing dog.")
        self.assertEqual(report.get("overall_verdict"), "INSUFFICIENT_EVIDENCE")
        self.assertEqual(report.get("evidence"), [])
        self.assertGreaterEqual(len(report.get("claims", [])), 1)
        for claim in report["claims"]:
            self.assertIn(claim["verdict"], VERDICTS)
            self.assertEqual(claim["verdict"], "INSUFFICIENT_EVIDENCE")
            self.assertIsNone(claim.get("hallucination_type"))
        self.assertTrue(report.get("limitations"), "degraded run must disclose limitations")

    def test_summary_and_models_reflect_degraded_run(self) -> None:
        # §24 / §39 test 19: the report carries a consistent summary and an
        # explicit, reasoned list of the capabilities that were skipped.
        report = _run_pipeline("A red car is present with three people.")
        summary = report.get("summary") or {}
        self.assertEqual(summary.get("total_claims"), len(report.get("claims", [])))
        self.assertEqual(summary.get("contradicted_claims"), 0)
        self.assertEqual(report.get("models_used"), [])
        skipped = report.get("models_skipped") or []
        self.assertTrue(skipped, "routed-but-unavailable capabilities must be reported")
        for entry in skipped:
            self.assertTrue(entry.get("capability"))
            self.assertTrue(entry.get("reason"))
        self.assertTrue(set(VERDICTS).isdisjoint(HALLUCINATION_CATEGORIES))

    def test_model_routing_skips_video_nodes_for_images(self) -> None:
        # §39 test 18: claim types route only to relevant, media-appropriate nodes.
        count_claim = Claim(claim_id="c1", text="There are three people.", claim_type=CLAIM_COUNT)
        img_nodes = select_nodes(count_claim, media_type="image")
        self.assertIn("counting", img_nodes)
        self.assertNotIn(NODE_VIDEO_ACTION, img_nodes)
        self.assertNotIn(NODE_TEMPORAL, img_nodes)

        # Video-only nodes run for temporal claims on video, never on images.
        temporal_claim = Claim(claim_id="c2", text="He sits and then stands.", claim_type=CLAIM_TEMPORAL)
        self.assertNotIn(NODE_TEMPORAL, select_nodes(temporal_claim, media_type="image"))
        self.assertIn(NODE_TEMPORAL, select_nodes(temporal_claim, media_type="video"))

    def test_evidence_isolation_between_analyses(self) -> None:
        # §39 test 20: evidence from one analysis must never prove another.
        store = EvidenceStore(backend="numpy", dim=32)
        store.add(
            [{"evidence_id": "ev_a", "evidence_type": "DETECTION", "label": "red bicycle"}],
            media_id="media_a",
            analysis_id="an_a",
        )
        store.add(
            [{"evidence_id": "ev_b", "evidence_type": "DETECTION", "label": "blue elephant"}],
            media_id="media_b",
            analysis_id="an_b",
        )
        retriever = EvidenceRetriever(store, require_same_media=True)
        self.assertEqual(retriever.retrieve("red bicycle"), [])
        hits_a = retriever.retrieve("red bicycle", media_id="media_a", analysis_id="an_a")
        self.assertEqual([h.evidence_id for h in hits_a], ["ev_a"])
        self.assertNotIn("ev_b", [h.evidence_id for h in hits_a])

        # Two consecutive pipeline runs keep their analysis ids distinct.
        report_a = _run_pipeline("A cat is on the chair.", media_id="media_a")
        report_b = _run_pipeline("A dog is on the chair.", media_id="media_b")
        self.assertNotEqual(report_a.get("analysis_id"), report_b.get("analysis_id"))

    def test_engine_construction_does_not_provision_models_or_train(self) -> None:
        # §39 test 24: constructing the engine must not auto-load, download or
        # train anything; capabilities stay empty until explicitly injected.
        self.assertEqual(Verifier(VerificationDeps()).available_capabilities(), [])
        # Running the pipeline with no artifacts completes (degraded) rather than
        # attempting to fetch or train a model.
        report = _run_pipeline("A red car is present.")
        self.assertEqual(report.get("overall_verdict"), "INSUFFICIENT_EVIDENCE")
        self.assertEqual(Verifier(VerificationDeps()).available_capabilities(), [])


class BackendAcceptanceTest(unittest.TestCase):
    """API-level acceptance tests using an isolated, model-free backend."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "configs").mkdir(parents=True, exist_ok=True)
        self._env_backup = {
            key: os.environ.get(key)
            for key in (
                "NOCAP_PROJECT_ROOT",
                "NOCAP_DATABASE_URL",
                "NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS",
            )
        }
        os.environ["NOCAP_PROJECT_ROOT"] = str(self.root)
        os.environ["NOCAP_DATABASE_URL"] = f"sqlite:///{(self.root / 'artifacts' / 'nocap.db').as_posix()}"
        os.environ["NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS"] = "0"
        # Hermetic: pretend no foundation weights are provisioned regardless of
        # the host HF cache, so the engine must fail loudly (409 model_not_ready)
        # instead of silently running on a partially-provisioned detector.
        self._foundation_patch = mock.patch(
            "backend.app.models.foundation_manager.FoundationManager._allows_load",
            return_value=False,
        )
        self._foundation_patch.start()
        reset_settings_cache()
        reset_services()
        reset_engine()
        self.app = create_app(build_settings())
        self.client_ctx = TestClient(self.app)
        self.client = self.client_ctx.__enter__()

    def tearDown(self) -> None:
        self.client_ctx.__exit__(None, None, None)
        self._foundation_patch.stop()
        reset_services()
        reset_engine()
        reset_settings_cache()
        for key, value in self._env_backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmp.cleanup()

    def test_every_frontend_action_has_a_backend_endpoint(self) -> None:
        # §39 test 23: every analysis action the UI performs hits a real route.
        paths = set(self.app.openapi()["paths"])
        missing = [endpoint for endpoint in REQUIRED_ENDPOINTS if endpoint not in paths]
        self.assertEqual(missing, [], f"backend is missing endpoints: {missing}")

    def test_missing_dependency_degrades_without_fabrication(self) -> None:
        # §39 test 19: without trained/foundation models analysis fails loudly.
        up = self.client.post(
            "/api/upload/image",
            files={"file": ("scene.png", _png_bytes(), "image/png")},
        )
        self.assertEqual(up.status_code, 200)
        analysis = self.client.post(
            "/api/analysis/image",
            json={"file_id": up.json()["file_id"], "candidate_answer": "An elephant is present."},
        )
        self.assertEqual(analysis.status_code, 409)
        self.assertEqual(analysis.json()["error_code"], "model_not_ready")

    def test_model_artifact_integrity_reports_not_ready(self) -> None:
        # §39 test 21: absent artifacts are reported as not-ready, never faked.
        readiness = self.client.get("/api/models/readiness")
        self.assertEqual(readiness.status_code, 200)
        models = readiness.json()["models"]
        self.assertTrue(models)
        for item in models:
            self.assertFalse(item["ready"])

    def test_research_integrity_never_fabricates_metrics(self) -> None:
        # §39 test 22: dashboards report "not evaluated" before artifacts exist.
        for endpoint in ("metrics", "benchmarks", "ablation", "calibration"):
            resp = self.client.get(f"/api/research/{endpoint}")
            self.assertEqual(resp.status_code, 200)
            self.assertFalse(resp.json()["available"])


def _png_bytes() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color=(120, 80, 40)).save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    unittest.main()
