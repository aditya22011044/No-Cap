"""Atomic claim extraction.

Turns a free-text AI response into a list of atomic :class:`Claim` objects using a
deterministic rule-based extractor (with optional spaCy enrichment) or a
structured-VLM-output parser. No network access and no model downloads occur here.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field, field_validator

from src.utils.logging_utils import get_logger
from src.verification.taxonomy import (
    CLAIM_ACTION,
    CLAIM_ATTRIBUTE,
    CLAIM_CATEGORIES,
    CLAIM_COUNT,
    CLAIM_GENERAL_SEMANTIC,
    CLAIM_OBJECT,
    CLAIM_RELATIONSHIP,
    CLAIM_SPATIAL,
    CLAIM_TEMPORAL,
    CLAIM_TEXT,
)

_logger = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Lexicons / patterns
# --------------------------------------------------------------------------- #

_NUMBER_WORDS: Dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "a": 1, "an": 1, "single": 1,
}

_COLORS = frozenset(
    {
        "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown",
        "black", "white", "gray", "grey", "silver", "gold", "golden", "beige",
        "violet", "magenta", "cyan", "teal", "maroon", "navy", "turquoise",
    }
)
_ATTRIBUTE_WORDS = _COLORS | frozenset(
    {
        "large", "big", "huge", "small", "tiny", "little", "tall", "short",
        "long", "wide", "narrow", "young", "old", "new", "wooden", "metal",
        "metallic", "plastic", "glass", "leather", "clean", "dirty", "empty",
        "full", "open", "closed", "bright", "dark", "shiny", "rough", "smooth",
        "striped", "spotted", "wet", "dry", "dusty", "rusty",
    }
)
_SPATIAL_PREPS: Sequence[str] = (
    "on top of", "in front of", "to the left of", "to the right of",
    "next to", "left of", "right of", "adjacent to", "across from",
    "above", "below", "under", "beneath", "over", "inside", "outside",
    "between", "beside", "behind", "near", "on", "in", "at",
)
_RELATION_PREPS: Sequence[str] = (
    "holding", "wearing", "riding", "carrying", "touching", "chasing",
    "following", "with", "and", "next to", "beside", "near", "on",
)
_ACTION_VERBS = frozenset(
    {
        "running", "walking", "sitting", "standing", "eating", "drinking",
        "jumping", "flying", "swimming", "holding", "riding", "playing",
        "talking", "smiling", "sleeping", "reading", "writing", "driving",
        "cooking", "dancing", "throwing", "catching", "wearing", "climbing",
        "running", "laughing", "crying", "singing", "skateboarding", "surfing",
        "kicking", "petting", "feeding", "sailing", "rowing", "hiking",
    }
)
_TEMPORAL_MARKERS: Sequence[str] = (
    "before", "after", "while", "during", "then", "first", "last", "later",
    "meanwhile", "when", "until", "subsequently", "earlier", "afterward",
    "afterwards", "simultaneously",
)
_TEXT_MARKERS: Sequence[str] = (
    "sign", "text", "word", "words", "letter", "letters", "label", "says",
    "reads", "written", "caption", "inscription", "logo", "banner",
)
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "in", "on", "at", "to", "and", "or", "with", "that", "this",
        "these", "those", "there", "here", "it", "its", "as", "by", "for",
        "from", "into", "onto", "has", "have", "had", "do", "does", "did",
        "very", "some", "any", "all", "no", "not", "both", "two",
    }
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _find_first(haystack: str, needles: Sequence[str]) -> Optional[str]:
    for needle in needles:
        if re.search(rf"(?<![a-z]){re.escape(needle)}(?![a-z])", haystack):
            return needle
    return None


def _first_content_noun(tokens: Sequence[str]) -> Optional[str]:
    for token in tokens:
        if token not in _STOPWORDS and not token.isdigit() and len(token) > 1:
            return token
    return None


def _last_content_noun(tokens: Sequence[str]) -> Optional[str]:
    for token in reversed(tokens):
        if token not in _STOPWORDS and not token.isdigit() and len(token) > 1:
            return token
    return None


def _biased_sentence_split(text: str) -> List[str]:
    parts = [segment.strip() for segment in _SENTENCE_SPLIT_RE.split(text or "")]
    return [segment for segment in parts if segment]


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #


class Claim(BaseModel):
    """A single atomic, independently checkable assertion."""

    claim_id: str
    text: str
    claim_type: str
    subject: Optional[str] = None
    predicate: Optional[str] = None
    object: Optional[str] = None
    target_object: Optional[str] = None
    target_attribute: Optional[str] = None
    target_count: Optional[int] = None
    source: str = "rule"

    @field_validator("claim_type")
    @classmethod
    def _validate_claim_type(cls, value: str) -> str:
        if value not in CLAIM_CATEGORIES:
            raise ValueError(f"claim_type must be one of {CLAIM_CATEGORIES}, got {value!r}.")
        return value

    @field_validator("source")
    @classmethod
    def _validate_source(cls, value: str) -> str:
        if value not in {"rule", "vlm"}:
            raise ValueError("source must be 'rule' or 'vlm'.")
        return value


# --------------------------------------------------------------------------- #
# Rule-based extraction
# --------------------------------------------------------------------------- #


def _extract_count(sentence: str, tokens: Sequence[str]) -> Optional[Claim]:
    match = re.search(r"\b(\d+|" + "|".join(_NUMBER_WORDS) + r")\b\s+([a-z]+s?)\b", sentence)
    if not match:
        return None
    count_token, noun = match.group(1), match.group(2)
    if noun in _STOPWORDS:
        return None
    count = int(count_token) if count_token.isdigit() else _NUMBER_WORDS.get(count_token)
    if count is None:
        return None
    return Claim(
        claim_id="",
        text=sentence,
        claim_type=CLAIM_COUNT,
        subject=_first_content_noun(tokens),
        predicate="count",
        object=noun,
        target_object=noun,
        target_count=count,
    )


def _spacy_tokens(text: str) -> Optional[List[str]]:
    """Return spaCy noun-chunk/lemmatised token hints, or ``None`` when unavailable."""

    try:
        import spacy  # type: ignore
    except Exception:
        return None
    try:
        nlp = _SPACY_CACHE.get("model")
        if nlp is None:
            try:
                nlp = spacy.load("en_core_web_sm")
            except Exception:
                nlp = spacy.blank("en")
            _SPACY_CACHE["model"] = nlp
        doc = nlp(text)
        tokens = [chunk.text.lower() for chunk in getattr(doc, "noun_chunks", [])]
        return tokens or None
    except Exception as exc:  # pragma: no cover - defensive
        _logger.debug("spaCy enrichment failed: %s", exc)
        return None


_SPACY_CACHE: Dict[str, Any] = {}


def rule_extract_claims(text: str, *, start_index: int = 1) -> List[Claim]:
    """Deterministically extract atomic claims from free text."""

    claims: List[Claim] = []
    index = start_index
    for sentence in _biased_sentence_split(text):
        lower = sentence.lower()
        tokens = _tokenize(sentence)
        subject = _first_content_noun(tokens)
        object_ = _last_content_noun(tokens)
        produced = False

        count_claim = _extract_count(lower, tokens)
        if count_claim is not None:
            count_claim.claim_id = f"claim_{index}"
            claims.append(count_claim)
            index += 1
            produced = True

        text_marker = _find_first(lower, _TEXT_MARKERS)
        if text_marker:
            claims.append(
                Claim(
                    claim_id=f"claim_{index}",
                    text=sentence,
                    claim_type=CLAIM_TEXT,
                    subject=subject,
                    predicate=text_marker,
                    object=object_,
                    target_object=object_,
                )
            )
            index += 1
            produced = True

        spatial_marker = _find_first(lower, _SPATIAL_PREPS)
        if spatial_marker:
            claims.append(
                Claim(
                    claim_id=f"claim_{index}",
                    text=sentence,
                    claim_type=CLAIM_SPATIAL,
                    subject=subject,
                    predicate=spatial_marker,
                    object=object_,
                )
            )
            index += 1
            produced = True

        temporal_marker = _find_first(lower, _TEMPORAL_MARKERS)
        if temporal_marker:
            claims.append(
                Claim(
                    claim_id=f"claim_{index}",
                    text=sentence,
                    claim_type=CLAIM_TEMPORAL,
                    subject=subject,
                    predicate=temporal_marker,
                    object=object_,
                )
            )
            index += 1
            produced = True

        attribute = next((tok for tok in tokens if tok in _ATTRIBUTE_WORDS), None)
        if attribute is not None:
            # Attribute applies to the nearest content noun preceding it (or the last noun).
            noun = object_ if object_ != attribute else subject
            claims.append(
                Claim(
                    claim_id=f"claim_{index}",
                    text=sentence,
                    claim_type=CLAIM_ATTRIBUTE,
                    subject=subject,
                    predicate="is",
                    object=noun,
                    target_object=noun,
                    target_attribute=attribute,
                )
            )
            index += 1
            produced = True

        action = next((tok for tok in tokens if tok in _ACTION_VERBS), None)
        if action is not None:
            claims.append(
                Claim(
                    claim_id=f"claim_{index}",
                    text=sentence,
                    claim_type=CLAIM_ACTION,
                    subject=subject,
                    predicate=action,
                    object=object_,
                )
            )
            index += 1
            produced = True

        relation_marker = _find_first(lower, _RELATION_PREPS)
        if relation_marker and subject and object_ and subject != object_:
            claims.append(
                Claim(
                    claim_id=f"claim_{index}",
                    text=sentence,
                    claim_type=CLAIM_RELATIONSHIP,
                    subject=subject,
                    predicate=relation_marker,
                    object=object_,
                )
            )
            index += 1
            produced = True

        if not produced:
            claim_type = CLAIM_OBJECT if subject else CLAIM_GENERAL_SEMANTIC
            claims.append(
                Claim(
                    claim_id=f"claim_{index}",
                    text=sentence,
                    claim_type=claim_type,
                    subject=subject,
                    predicate="present" if claim_type == CLAIM_OBJECT else None,
                    object=subject,
                    target_object=subject if claim_type == CLAIM_OBJECT else None,
                )
            )
            index += 1

    return claims


def parse_vlm_claims(payload: Any, *, start_index: int = 1) -> List[Claim]:
    """Parse structured claims from a VLM/JSON payload (dict or list)."""

    if payload is None:
        return []
    if isinstance(payload, dict):
        raw_claims = payload.get("claims")
        if raw_claims is None and "claim_type" in payload:
            raw_claims = [payload]
        raw_claims = raw_claims or []
    elif isinstance(payload, list):
        raw_claims = payload
    else:
        return []

    claims: List[Claim] = []
    index = start_index
    for raw in raw_claims:
        if not isinstance(raw, dict):
            continue
        claim_type = raw.get("claim_type") or raw.get("type") or CLAIM_GENERAL_SEMANTIC
        if claim_type not in CLAIM_CATEGORIES:
            claim_type = CLAIM_GENERAL_SEMANTIC
        target_count = raw.get("target_count")
        if target_count is not None:
            try:
                target_count = int(target_count)
            except (TypeError, ValueError):
                target_count = None
        claims.append(
            Claim(
                claim_id=str(raw.get("claim_id") or f"claim_{index}"),
                text=str(raw.get("text") or raw.get("claim") or "").strip(),
                claim_type=claim_type,
                subject=raw.get("subject"),
                predicate=raw.get("predicate"),
                object=raw.get("object"),
                target_object=raw.get("target_object"),
                target_attribute=raw.get("target_attribute"),
                target_count=target_count,
                source="vlm",
            )
        )
        index += 1
    return [claim for claim in claims if claim.text]


class ClaimExtractor:
    """Deterministic claim extractor combining rule-based and VLM parsing."""

    def __init__(self, *, use_spacy: bool = False) -> None:
        self.use_spacy = use_spacy

    def extract_from_text(self, text: str, *, start_index: int = 1) -> List[Claim]:
        """Extract claims from free text using deterministic rules."""

        return rule_extract_claims(text, start_index=start_index)

    def extract_from_vlm(self, payload: Any, *, start_index: int = 1) -> List[Claim]:
        """Extract claims from a structured VLM output payload."""

        return parse_vlm_claims(payload, start_index=start_index)

    def extract(
        self,
        text: str,
        *,
        source: str = "rule",
        vlm_payload: Any = None,
        start_index: int = 1,
    ) -> List[Claim]:
        """Extract claims, dispatching to the rule or VLM parser."""

        if source == "vlm" or vlm_payload is not None:
            claims = self.extract_from_vlm(vlm_payload if vlm_payload is not None else text, start_index=start_index)
            if claims:
                return claims
        return self.extract_from_text(text, start_index=start_index)


__all__ = ["Claim", "ClaimExtractor", "rule_extract_claims", "parse_vlm_claims"]
