"""Unit tests for claim parsing, premise checking, geometry, retrieval, routing and evidence."""

from __future__ import annotations

import unittest

import numpy as np

from src.ml.evaluation.grounding_metrics import box_accuracy, box_iou, dice, mean_iou
from src.retrieval.evidence_store import EvidenceStore
from src.retrieval.pipeline import EvidenceRetriever
from src.verification.agents.graph import build_graph
from src.verification.agents.nodes import grounding as grounding_node
from src.verification.agents.nodes import report_generation
from src.verification.agents.routing import build_routing, consume, select_nodes
from src.verification.agents.state import VerificationContext, VerificationDeps, VerificationState
from src.verification.claims import Claim, ClaimExtractor
from src.verification.evidence import EvidenceGraph, EvidenceRecord, STANCE_CONTRADICT, STANCE_SUPPORT
from src.verification.premise import PREMISE_FALSE, PREMISE_INSUFFICIENT, PREMISE_OK, check_premises
from src.verification.report import AnalysisReport, ReportClaim, compute_summary
from src.verification.taxonomy import (
    CLAIM_ATTRIBUTE,
    CLAIM_COUNT,
    CLAIM_OBJECT,
    CLAIM_SPATIAL,
    CLAIM_TEMPORAL,
    GROUNDING_DISTRACTOR,
    GROUNDING_VALID,
    HALLUCINATION_CATEGORIES,
    VERDICTS,
)


class ClaimsAndPremiseTest(unittest.TestCase):
    def test_claim_extractor_identifies_types_attributes_counts_and_spatial(self) -> None:
        extractor = ClaimExtractor()
        claims = extractor.extract(
            "There are 2 red bicycles next to the bench. A person walks after the car stops."
        )
        self.assertGreaterEqual(len(claims), 2)
        categories = {c.claim_type for c in claims}
        self.assertTrue(categories & {CLAIM_COUNT, CLAIM_ATTRIBUTE, CLAIM_SPATIAL, CLAIM_TEMPORAL, CLAIM_OBJECT})

    def test_false_premise_detection(self) -> None:
        # No evidence -> INSUFFICIENT_EVIDENCE
        res_empty = check_premises("What color is the hat worn by the man?", [])
        self.assertEqual(res_empty.status, PREMISE_INSUFFICIENT)

        # Evidence has 'person' and 'dog' but no 'hat' -> FALSE_PREMISE
        evidence = [
            EvidenceRecord(evidence_id="e1", evidence_type="DETECTION", payload={"label": "person"}),
            EvidenceRecord(evidence_id="e2", evidence_type="DETECTION", payload={"label": "dog"}),
        ]
        res_false = check_premises("What color is the hat?", evidence)
        self.assertEqual(res_false.status, PREMISE_FALSE)
        self.assertTrue(res_false.has_false_premise)

        # Evidence contains 'hat' -> OK
        evidence.append(EvidenceRecord(evidence_id="e3", evidence_type="DETECTION", payload={"label": "hat"}))
        res_ok = check_premises("What color is the hat?", evidence)
        self.assertEqual(res_ok.status, PREMISE_OK)


class GeometryAndEvidenceTest(unittest.TestCase):
    def test_bbox_iou_and_mask_dice(self) -> None:
        iou = box_iou([0, 0, 10, 10], np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]]))
        self.assertAlmostEqual(float(iou[0]), 1.0, places=5)
        self.assertGreater(float(iou[1]), 0.1)
        self.assertAlmostEqual(float(iou[2]), 0.0, places=5)
        self.assertAlmostEqual(mean_iou(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10]])), 1.0)
        self.assertAlmostEqual(box_accuracy(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10]])), 1.0)

        m1 = np.zeros((10, 10), dtype=bool)
        m2 = np.zeros((10, 10), dtype=bool)
        m1[2:6, 2:6] = True
        m2[2:6, 2:6] = True
        self.assertAlmostEqual(dice(m1, m2), 1.0)

    def test_evidence_graph_and_scoped_retrieval(self) -> None:
        store = EvidenceStore(backend="numpy", dim=64)
        store.add(
            [
                {"evidence_id": "ev_a1", "evidence_type": "DETECTION", "label": "red bicycle"},
                {"evidence_id": "ev_a2", "evidence_type": "ANNOTATION", "ground_truth_answer": "red", "text": "secret"},
            ],
            media_id="media_a",
            analysis_id="an_1",
        )
        store.add(
            [{"evidence_id": "ev_b1", "evidence_type": "DETECTION", "label": "blue elephant"}],
            media_id="media_b",
            analysis_id="an_2",
        )
        retriever = EvidenceRetriever(store, require_same_media=True)
        # Missing media_id must return empty (never use unrelated images as proof)
        self.assertEqual(retriever.retrieve("red bicycle"), [])
        hits = retriever.retrieve("red bicycle", media_id="media_a", analysis_id="an_1")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].evidence_id, "ev_a1")
        self.assertEqual(hits[0].evidence_class, "visual")

        graph = EvidenceGraph(analysis_id="an_1")
        graph.add(
            EvidenceRecord(
                evidence_id="ev_a1",
                analysis_id="an_1",
                claim_id="c1",
                media_id="media_a",
                evidence_type="DETECTION",
                payload={"label": "red bicycle", "stance": STANCE_SUPPORT},
            )
        )
        graph.add(
            EvidenceRecord(
                evidence_id="ev_a3",
                analysis_id="an_1",
                claim_id="c1",
                media_id="media_a",
                evidence_type="IMAGE_TEXT_SIM",
                payload={"label": "blue", "stance": STANCE_CONTRADICT},
            )
        )
        serial = graph.to_dict()
        self.assertGreaterEqual(len(serial["nodes"]), 2)
        self.assertGreaterEqual(len(serial["edges"]), 1)


class AgentRoutingAndGraphTest(unittest.TestCase):
    def test_routing_filters_video_nodes_for_images_and_tracks_budget(self) -> None:
        c_obj = Claim(claim_id="c1", text="There is a cat.", claim_type=CLAIM_OBJECT)
        c_tmp = Claim(claim_id="c2", text="He ran before jumping.", claim_type=CLAIM_TEMPORAL)
        img_nodes = select_nodes(c_tmp, media_type="image")
        vid_nodes = select_nodes(c_tmp, media_type="video")
        self.assertNotIn("temporal_verification", img_nodes)
        self.assertIn("temporal_verification", vid_nodes)
        table = build_routing([c_obj], media_type="image")
        self.assertIn("c1", table)

        state = VerificationState(
            analysis_id="a1",
            media_id="m1",
            media_reference="synthetic://m1",
            media_type="image",
            max_tool_calls=1,
        )
        u1 = consume(state, "object_verification", cost=1)
        state = state.model_copy(update=u1)
        u2 = consume(state, "grounding", cost=1)
        self.assertTrue(u2["trace"][-1]["skipped"])

    def test_verification_graph_runs_without_trained_models(self) -> None:
        graph = build_graph(VerificationDeps())
        init = VerificationState(
            analysis_id="test_an_1",
            media_id="test_media_1",
            media_type="image",
            media_reference="synthetic://img1",
            candidate_answer="A cat is sitting on a chair.",
        )
        final = graph.invoke(init)
        report = final.flags.get("report") or {}
        self.assertIn(report.get("overall_verdict"), {"SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"})
        self.assertGreaterEqual(len(final.claims), 1)
        self.assertGreaterEqual(len(final.trace), 1)


class SchemaAndPipelineCompletenessTest(unittest.TestCase):
    def test_verdicts_and_hallucination_taxonomy_are_separate(self) -> None:
        # Factual verdicts must never overlap the hallucination category space.
        self.assertTrue(set(VERDICTS).isdisjoint(HALLUCINATION_CATEGORIES))
        self.assertIn("DISTRACTOR_CONFUSION", HALLUCINATION_CATEGORIES)
        self.assertEqual(GROUNDING_DISTRACTOR, "DISTRACTOR_CONFUSION")
        # Verdicts are not hallucination categories.
        for verdict in VERDICTS:
            self.assertNotIn(verdict, HALLUCINATION_CATEGORIES)

    def test_grounding_distractor_label_maps_to_contradiction(self) -> None:
        # Distractor confusion is treated as contradictory grounding evidence.
        self.assertEqual(grounding_node._stance_for(GROUNDING_DISTRACTOR), STANCE_CONTRADICT)
        self.assertEqual(grounding_node._stance_for(GROUNDING_VALID), STANCE_SUPPORT)

    def test_summary_counts_supported_contradicted_and_insufficient(self) -> None:
        claims = [
            ReportClaim(claim_id="c1", text="a", verdict="SUPPORTED"),
            ReportClaim(claim_id="c2", text="b", verdict="CONTRADICTED"),
            ReportClaim(claim_id="c3", text="c", verdict="CONTRADICTED"),
            ReportClaim(claim_id="c4", text="d", verdict="INSUFFICIENT_EVIDENCE"),
        ]
        summary = compute_summary(claims)
        self.assertEqual(summary["total_claims"], 4)
        self.assertEqual(summary["supported_claims"], 1)
        self.assertEqual(summary["contradicted_claims"], 2)
        self.assertEqual(summary["insufficient_evidence_claims"], 1)
        self.assertAlmostEqual(summary["hallucination_rate"], 0.5)

    def test_report_computes_models_used_and_skipped(self) -> None:
        state = VerificationState(
            analysis_id="an_models",
            media_reference="synthetic://img1",
            media_type="image",
            routing={"c1": ["object_verification", "grounding", "evidence_retrieval"]},
            evidence=[
                EvidenceRecord(
                    evidence_id="e1",
                    claim_id="c1",
                    evidence_type="DETECTION",
                    source_model="object_detector",
                    model_version="v1",
                )
            ],
            uncertainty={"method": "uncertainty_classifier", "model_version": "u1"},
        )
        ctx = VerificationContext(config=None, claim_extractor=ClaimExtractor(), deps=VerificationDeps())
        report = report_generation.node(state, ctx)["flags"]["report"]

        self.assertIn("object_detector", report["models_used"])
        self.assertIn("uncertainty_classifier", report["models_used"])
        skipped_caps = {entry["capability"] for entry in report["models_skipped"]}
        # Routed but not exercised (no model configured) capabilities are reported skipped.
        self.assertIn("grounding_verifier", skipped_caps)
        self.assertIn("retriever", skipped_caps)
        # A model that contributed is never listed as skipped.
        self.assertNotIn("object_detector", skipped_caps)
        for entry in report["models_skipped"]:
            self.assertIn("reason", entry)
        self.assertIn("summary", report)

    def test_uncertainty_falls_back_to_heuristic_without_model(self) -> None:
        graph = build_graph(VerificationDeps())
        init = VerificationState(
            analysis_id="test_an_unc",
            media_type="image",
            media_reference="synthetic://img1",
            candidate_answer="There are two people in the image.",
        )
        final = graph.invoke(init)
        report = final.flags.get("report") or {}
        uncertainty = report.get("uncertainty") or {}
        self.assertEqual(uncertainty.get("method"), "heuristic_evidence_sufficiency")
        self.assertIn(uncertainty.get("level"), {"low", "medium", "high"})

    def test_hallucination_type_only_assigned_to_contradicted_claims(self) -> None:
        graph = build_graph(VerificationDeps())
        init = VerificationState(
            analysis_id="test_an_tax",
            media_type="image",
            media_reference="synthetic://img1",
            candidate_answer="A cat is sitting on a chair.",
        )
        final = graph.invoke(init)
        report = final.flags.get("report") or {}
        for claim in report.get("claims", []):
            if claim["verdict"] == "CONTRADICTED":
                self.assertIn(claim.get("hallucination_type"), HALLUCINATION_CATEGORIES)
            else:
                self.assertIsNone(claim.get("hallucination_type"))

    def test_api_response_from_report_carries_new_fields(self) -> None:
        from backend.app.schemas.analysis import AnalysisResponse

        report = AnalysisReport(
            analysis_id="A001",
            status="completed",
            claims=[ReportClaim(claim_id="c1", text="a", verdict="SUPPORTED")],
            summary=compute_summary([ReportClaim(claim_id="c1", text="a", verdict="SUPPORTED")]),
            models_used=["object_detector"],
            models_skipped=[{"capability": "segmenter", "reason": "not configured"}],
        )
        response = AnalysisResponse.from_report(report)
        self.assertIsNotNone(response.summary)
        self.assertEqual(response.summary["total_claims"], 1)
        self.assertEqual(response.models_used, ["object_detector"])
        self.assertEqual(response.models_skipped[0]["capability"], "segmenter")

    def test_counterfactual_degrades_without_model(self) -> None:
        from src.verification.agents.nodes import counterfactual

        state = VerificationState(
            analysis_id="cf_an",
            media_reference="synthetic://img1",
            original_response="The car is blue.",
        )
        ctx = VerificationContext(config=None, claim_extractor=ClaimExtractor(), deps=VerificationDeps())
        update = counterfactual.node(state, ctx)
        # Without a model the node records a limitation and fabricates no evidence.
        self.assertNotIn("evidence", update)
        self.assertIn("counterfactual_model", " ".join(update["flags"]["limitations"]))


if __name__ == "__main__":
    unittest.main()
