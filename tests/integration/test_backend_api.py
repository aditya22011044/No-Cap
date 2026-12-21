"""Lightweight integration tests for the FastAPI backend (no trained models, no network)."""

from __future__ import annotations

import io
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import Settings, build_settings, reset_settings_cache
from backend.app.database.connection import reset_engine
from backend.app.main import create_app
from backend.app.services import get_services, reset_services
from src.ml.registry_manifest import CUSTOM_MODEL_IDS


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color=(100, 150, 200)).save(buf, format="PNG")
    return buf.getvalue()


class BackendIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "configs").mkdir(parents=True, exist_ok=True)
        self._old_root = os.environ.get("NOCAP_PROJECT_ROOT")
        self._old_db = os.environ.get("NOCAP_DATABASE_URL")
        self._old_external = os.environ.get("NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS")
        os.environ["NOCAP_PROJECT_ROOT"] = str(self.root)
        os.environ["NOCAP_DATABASE_URL"] = f"sqlite:///{(self.root / 'artifacts' / 'nocap.db').as_posix()}"
        # Keep the suite hermetic: force the "no models, no network" scenario even
        # when a local .env enables hosted VLM fallbacks, so analysis degrades to
        # 409 model_not_ready rather than reaching out to an external provider.
        os.environ["NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS"] = "0"
        # Hermetic: pretend no foundation weights are provisioned regardless of
        # the host HF cache, so analysis must fail loudly (409 model_not_ready)
        # instead of silently running on a partially-provisioned detector.
        self._foundation_patch = mock.patch(
            "backend.app.models.foundation_manager.FoundationManager._allows_load",
            return_value=False,
        )
        self._foundation_patch.start()
        reset_settings_cache()
        reset_services()
        reset_engine()
        settings: Settings = build_settings()
        self.app = create_app(settings)
        self.client_ctx = TestClient(self.app)
        self.client = self.client_ctx.__enter__()

    def tearDown(self) -> None:
        self.client_ctx.__exit__(None, None, None)
        self._foundation_patch.stop()
        reset_services()
        reset_engine()
        reset_settings_cache()
        if self._old_root is None:
            os.environ.pop("NOCAP_PROJECT_ROOT", None)
        else:
            os.environ["NOCAP_PROJECT_ROOT"] = self._old_root
        if self._old_db is None:
            os.environ.pop("NOCAP_DATABASE_URL", None)
        else:
            os.environ["NOCAP_DATABASE_URL"] = self._old_db
        if self._old_external is None:
            os.environ.pop("NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS", None)
        else:
            os.environ["NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS"] = self._old_external
        self._tmp.cleanup()

    def test_health_and_model_readiness_without_trained_models(self) -> None:
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_gpu = self.client.get("/api/health/gpu")
        self.assertEqual(r_gpu.status_code, 200)

        r_models = self.client.get("/api/models")
        self.assertEqual(r_models.status_code, 200)
        models = r_models.json()["models"]
        # The registry reports every canonical custom model (base + variants).
        self.assertEqual(len(models), len(CUSTOM_MODEL_IDS))

        r_ready = self.client.get("/api/models/readiness")
        self.assertEqual(r_ready.status_code, 200)
        for item in r_ready.json()["models"]:
            self.assertFalse(item["ready"])

    def test_upload_validation_rejects_bad_types_and_accepts_png(self) -> None:
        r_bad = self.client.post(
            "/api/upload/image",
            files={"file": ("evil.txt", b"hello", "text/plain")},
        )
        self.assertEqual(r_bad.status_code, 422)

        r_ok = self.client.post(
            "/api/upload/image",
            files={"file": ("../../sample.png", _png_bytes(), "image/png")},
        )
        self.assertEqual(r_ok.status_code, 200)
        body = r_ok.json()
        self.assertIn("file_id", body)
        self.assertNotIn("..", body["filename"])

    def test_model_not_ready_analysis_jobs_reports_and_settings(self) -> None:
        up = self.client.post(
            "/api/upload/image",
            files={"file": ("scene.png", _png_bytes(), "image/png")},
        ).json()

        # Without trained/foundation models, analysis returns 409 model_not_ready (never fakes predictions)
        r_ana = self.client.post(
            "/api/analysis/image",
            json={
                "file_id": up["file_id"],
                "candidate_answer": "A red bicycle is parked near a tree.",
            },
        )
        self.assertEqual(r_ana.status_code, 409)
        self.assertEqual(r_ana.json()["error_code"], "model_not_ready")

        # Persist a stored report through ReportService to verify reports, history and feedback endpoints
        services = get_services()
        services.reports.save(
            {
                "analysis_id": "an_test_001",
                "status": "completed",
                "media_type": "image",
                "overall_verdict": "INSUFFICIENT_EVIDENCE",
                "claims": [],
                "evidence": [],
                "hallucination_categories": [],
                "limitations": ["Models not trained yet."],
            },
            media_reference=up["url"],
        )

        # Report generation (JSON + Markdown)
        r_rep_json = self.client.get("/api/reports/an_test_001")
        self.assertEqual(r_rep_json.status_code, 200)
        self.assertEqual(r_rep_json.json()["analysis_id"], "an_test_001")

        r_rep = self.client.get("/api/reports/an_test_001?format=markdown")
        self.assertEqual(r_rep.status_code, 200)
        self.assertIn("# Analysis an_test_001", r_rep.text)

        # History and feedback
        r_hist = self.client.get("/api/history")
        self.assertEqual(r_hist.status_code, 200)
        self.assertGreaterEqual(r_hist.json()["total"], 1)
        # The list endpoint renders ``summary`` as display text, not the structured
        # object returned by the analysis/detail endpoints.
        item = next(i for i in r_hist.json()["items"] if i["analysis_id"] == "an_test_001")
        self.assertIsInstance(item["summary"], str)
        self.assertIn("claims", item["summary"])
        r_fb = self.client.post(
            "/api/feedback",
            json={"analysis_id": "an_test_001", "helpful": True, "comment": "Accurate abstention."},
        )
        self.assertEqual(r_fb.status_code, 200)

        # Background job creation + status + cancel
        r_job = self.client.post(
            "/api/analysis/image?background=true",
            json={"file_id": up["file_id"], "candidate_answer": "There is a cat."},
        )
        self.assertEqual(r_job.status_code, 200)
        job_id = r_job.json()["job_id"]
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}").status_code, 200)
        self.assertEqual(self.client.post(f"/api/jobs/{job_id}/cancel").status_code, 200)
        time.sleep(0.1)

        # Research endpoints cleanly return available=False before notebooks run
        for ep in ("metrics", "benchmarks", "ablation", "calibration"):
            resp = self.client.get(f"/api/research/{ep}")
            self.assertEqual(resp.status_code, 200)
            self.assertFalse(resp.json()["available"])

        # Datasets and settings
        self.assertEqual(self.client.get("/api/datasets").status_code, 200)
        self.assertEqual(self.client.get("/api/datasets/audit").status_code, 200)
        r_set = self.client.get("/api/settings")
        self.assertEqual(r_set.status_code, 200)
        r_put = self.client.put("/api/settings", json={"abstain_below_confidence": 0.55})
        self.assertEqual(r_put.status_code, 200)


if __name__ == "__main__":
    unittest.main()
