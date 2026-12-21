"""Verification subsystem: claims, evidence, agents, correction, reporting."""

from __future__ import annotations

from src.verification.claims import Claim, ClaimExtractor, parse_vlm_claims, rule_extract_claims
from src.verification.consensus import FusionResult, fuse_by_claim, fuse_evidence
from src.verification.correction import ClaimCorrection, CorrectionAgent, CorrectionResult
from src.verification.evidence import EvidenceGraph, EvidenceRecord
from src.verification.premise import (
    PREMISE_FALSE,
    PREMISE_INSUFFICIENT,
    PREMISE_OK,
    PremiseCheck,
    PremiseResult,
    check_premises,
)
from src.verification.report import AnalysisReport, ReportClaim, build_report, render_report
from src.verification.verifier import Verifier

__all__ = [
    "Verifier",
    "Claim",
    "ClaimExtractor",
    "rule_extract_claims",
    "parse_vlm_claims",
    "EvidenceRecord",
    "EvidenceGraph",
    "FusionResult",
    "fuse_evidence",
    "fuse_by_claim",
    "CorrectionAgent",
    "CorrectionResult",
    "ClaimCorrection",
    "PremiseCheck",
    "PremiseResult",
    "check_premises",
    "PREMISE_OK",
    "PREMISE_FALSE",
    "PREMISE_INSUFFICIENT",
    "AnalysisReport",
    "ReportClaim",
    "build_report",
    "render_report",
]
