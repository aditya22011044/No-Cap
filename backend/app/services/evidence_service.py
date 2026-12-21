"""Evidence serialisation service (records + graph)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from src.verification.evidence import EvidenceGraph, EvidenceRecord


class EvidenceService:
    """Convert evidence records into API payloads and the evidence graph."""

    @staticmethod
    def records_to_out(records: Sequence[Any]) -> List[Dict[str, Any]]:
        """Serialise evidence records to plain dicts (never inventing fields)."""

        serialised: List[Dict[str, Any]] = []
        for record in records:
            if isinstance(record, EvidenceRecord):
                serialised.append(record.to_dict())
            elif hasattr(record, "to_dict"):
                serialised.append(dict(record.to_dict()))
            elif isinstance(record, dict):
                serialised.append(dict(record))
        return serialised

    @staticmethod
    def graph_dict(records: Sequence[Any], *, analysis_id: str) -> Dict[str, Any]:
        """Build the frontend evidence graph for ``records``."""

        graph = EvidenceGraph(analysis_id=analysis_id)
        for record in records:
            if isinstance(record, EvidenceRecord):
                graph.add(record)
            elif isinstance(record, dict):
                try:
                    graph.add(EvidenceRecord(**record))
                except Exception:  # noqa: BLE001 - skip malformed records
                    continue
        return graph.to_dict()


__all__ = ["EvidenceService"]
