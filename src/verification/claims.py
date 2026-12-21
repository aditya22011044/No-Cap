"""Atomic claim extraction.

Turns a free-text AI response into a list of atomic :class:`Claim` objects using a
deterministic rule-based extractor (with optional spaCy enrichment) or a
structured-VLM-output parser. No network access and no model downloads occur here.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, field_validator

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

#: Nouns that name the media/scaffolding itself rather than a real object in it.
#: They must never be used as presupposed entities or detector query targets
#: (e.g. "the image"/"the video" in "A person appears in the video.").
MEDIA_NOUNS = frozenset(
    {
        "image", "images", "photo", "photos", "photograph", "photographs",
        "picture", "pictures", "video", "videos", "frame", "frames", "scene",
        "scenes", "screenshot", "screenshots", "media", "clip", "clips",
        "footage", "recording", "recordings", "background", "foreground",
    }
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;,])\s+|\n+")
_LEADING_CONJ_RE = re.compile(r"^(?:and|but|or|while|then|so)\s+", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


#: Words that are not head nouns: stopwords, attribute adjectives, action verbs
#: and the individual words that make up the multi-word marker phrases.
_FUNCTION_WORDS = (
    set(_STOPWORDS)
    | set(_ATTRIBUTE_WORDS)
    | set(_ACTION_VERBS)
    | {word for phrase in (*_SPATIAL_PREPS, *_RELATION_PREPS, *_TEMPORAL_MARKERS) for word in phrase.split()}
    | set(_TEXT_MARKERS)
)

_NUMBER_TOKEN_RE = re.compile(r"^(?:\d+|" + "|".join(_NUMBER_WORDS) + r")$")


def _is_noun(token: str) -> bool:
    return (
        token not in _FUNCTION_WORDS
        and not token.isdigit()
        and not _NUMBER_TOKEN_RE.match(token)
        and len(token) > 1
    )


def _first_content_noun(tokens: Sequence[str]) -> Optional[str]:
    for token in tokens:
        if _is_noun(token):
            return token
    return None


def _last_content_noun(tokens: Sequence[str]) -> Optional[str]:
    for token in reversed(tokens):
        if _is_noun(token):
            return token
    return None


def _nearest_noun(tokens: Sequence[str], index: int) -> Optional[str]:
    """Return the head noun nearest to ``index`` (preferring the following noun)."""

    nouns_after = [token for i, token in enumerate(tokens) if i > index and _is_noun(token)]
    if nouns_after:
        return nouns_after[0]
    nouns_before = [token for i, token in enumerate(tokens) if i < index and _is_noun(token)]
    return nouns_before[-1] if nouns_before else None


def _marker_index(tokens: Sequence[str], marker: Optional[str]) -> int:
    """Index of the first token of ``marker`` (its first word for multi-word phrases)."""

    if not marker:
        return -1
    first_word = marker.split()[0]
    return tokens.index(first_word) if first_word in tokens else -1


def _find_first(haystack: str, needles: Sequence[str]) -> Optional[str]:
    for needle in needles:
        if re.search(rf"(?<![a-z]){re.escape(needle)}(?![a-z])", haystack):
            return needle
    return None


def _biased_sentence_split(text: str) -> List[str]:
    clauses: List[str] = []
    for segment in _SENTENCE_SPLIT_RE.split(text or ""):
        cleaned = _LEADING_CONJ_RE.sub("", segment).strip()
        if cleaned:
            clauses.append(cleaned)
    return clauses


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


def _phrase(*parts: Optional[str]) -> str:
    """Join non-empty parts into one whitespace-normalised atomic phrase."""

    tokens: List[str] = []
    for part in parts:
        if part is None:
            continue
        piece = re.sub(r"\s+", " ", str(part)).strip()
        if piece:
            tokens.append(piece)
    return " ".join(tokens).strip()


def _count_match(tokens: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Match a ``<number> <noun>`` count expression, returning its parts."""

    for index, token in enumerate(tokens):
        if not _NUMBER_TOKEN_RE.match(token):
            continue
        if token in {"a", "an", "single"}:
            # Articles are not reliable count assertions ("a dog" != "1 dog").
            continue
        value = int(token) if token.isdigit() else _NUMBER_WORDS.get(token)
        if value is None:
            continue
        head = next((tok for tok in tokens[index + 1 :] if _is_noun(tok)), None)
        if head is None:
            head = _last_content_noun(tokens)
        if head is None:
            continue
        return {"count_token": token, "noun": head, "count": value}
    return None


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
    """Deterministically extract *atomic* claims from free text.

    Every emitted claim carries its own atomic ``text`` — a short, self-contained
    assertion (e.g. ``"the car is red"``) rather than the whole sentence. This keeps
    each assertion independently checkable so downstream nodes can scope evidence
    per claim and the correction agent can keep / replace / remove claims without
    affecting the others.
    """

    claims: List[Claim] = []
    index = start_index
    seen: set = set()

    def _emit(claim: Claim) -> None:
        nonlocal index
        key = (claim.claim_type, claim.text.strip().lower())
        if not claim.text.strip() or key in seen:
            return
        seen.add(key)
        claim.claim_id = f"claim_{index}"
        index += 1
        claims.append(claim)

    for sentence in _biased_sentence_split(text):
        lower = sentence.lower()
        tokens = _tokenize(sentence)
        subject = _first_content_noun(tokens)
        object_ = _last_content_noun(tokens)
        produced = False

        count = _count_match(tokens)
        if count is not None:
            noun = count["noun"]
            _emit(
                Claim(
                    claim_id="",
                    text=_phrase("there are", count["count_token"], noun),
                    claim_type=CLAIM_COUNT,
                    subject=subject,
                    predicate="count",
                    object=noun,
                    target_object=noun,
                    target_count=count["count"],
                )
            )
            produced = True

        text_marker = _find_first(lower, _TEXT_MARKERS)
        if text_marker:
            content = _nearest_noun(tokens, _marker_index(tokens, text_marker)) or object_
            _emit(
                Claim(
                    claim_id="",
                    text=_phrase("the", text_marker, "says", content),
                    claim_type=CLAIM_TEXT,
                    subject=text_marker,
                    predicate=text_marker,
                    object=content,
                    target_object=content,
                )
            )
            produced = True

        spatial_marker = _find_first(lower, _SPATIAL_PREPS)
        if spatial_marker:
            # The located object is the noun nearest the spatial marker.
            located = _nearest_noun(tokens, _marker_index(tokens, spatial_marker)) or object_
            _emit(
                Claim(
                    claim_id="",
                    text=_phrase("the", subject, "is", spatial_marker, "the", located),
                    claim_type=CLAIM_SPATIAL,
                    subject=subject,
                    predicate=spatial_marker,
                    object=located,
                )
            )
            produced = True

        temporal_marker = _find_first(lower, _TEMPORAL_MARKERS)
        if temporal_marker:
            after = _nearest_noun(tokens, _marker_index(tokens, temporal_marker)) or object_
            _emit(
                Claim(
                    claim_id="",
                    text=_phrase("the", subject, "is", temporal_marker, "the", after),
                    claim_type=CLAIM_TEMPORAL,
                    subject=subject,
                    predicate=temporal_marker,
                    object=after,
                )
            )
            produced = True

        attribute = next((tok for tok in tokens if tok in _ATTRIBUTE_WORDS), None)
        if attribute is not None:
            # The attribute attaches to the head noun nearest to it.
            attr_index = tokens.index(attribute)
            noun = _nearest_noun(tokens, attr_index) or subject
            _emit(
                Claim(
                    claim_id="",
                    text=_phrase("the", noun, "is", attribute),
                    claim_type=CLAIM_ATTRIBUTE,
                    subject=subject,
                    predicate="is",
                    object=noun,
                    target_object=noun,
                    target_attribute=attribute,
                )
            )
            produced = True

        # Transitive relation words ("wearing", "holding", ...) are handled by the
        # relationship branch below; only emit a distinct ACTION claim otherwise.
        action = next(
            (tok for tok in tokens if tok in _ACTION_VERBS and tok not in _RELATION_PREPS),
            None,
        )
        if action is not None:
            action_object = _nearest_noun(tokens, tokens.index(action))
            _emit(
                Claim(
                    claim_id="",
                    text=_phrase("the", subject, "is", action, "the", action_object),
                    claim_type=CLAIM_ACTION,
                    subject=subject,
                    predicate=action,
                    object=action_object or object_,
                )
            )
            produced = True

        relation_marker = _find_first(lower, _RELATION_PREPS)
        if (
            relation_marker
            and relation_marker not in {"and", spatial_marker}
            and subject
        ):
            related = _nearest_noun(tokens, _marker_index(tokens, relation_marker))
            if related and related != subject:
                _emit(
                    Claim(
                        claim_id="",
                        text=_phrase("the", subject, "is", relation_marker, "the", related),
                        claim_type=CLAIM_RELATIONSHIP,
                        subject=subject,
                        predicate=relation_marker,
                        object=related,
                    )
                )
                produced = True

        if not produced:
            claim_type = CLAIM_OBJECT if subject else CLAIM_GENERAL_SEMANTIC
            _emit(
                Claim(
                    claim_id="",
                    text=sentence,
                    claim_type=claim_type,
                    subject=subject,
                    predicate="present" if claim_type == CLAIM_OBJECT else None,
                    object=subject,
                    target_object=subject if claim_type == CLAIM_OBJECT else None,
                )
            )

    return claims


#: Attribute "categories" a VLM may emit in ``target_attribute`` instead of the
#: concrete value (e.g. "color" instead of "black"); these are never verifiable.
_ATTRIBUTE_CATEGORY_WORDS = frozenset(
    {
        "color", "colour", "size", "shape", "material", "texture", "state",
        "condition", "appearance", "attribute", "type", "posture", "position",
        "pattern", "level", "amount",
    }
)


def _resolve_attribute_value(value: Any, text: str) -> Optional[str]:
    """Return the concrete attribute *value* to verify for an ATTRIBUTE claim.

    A VLM sometimes returns the attribute *category* ("color") rather than the
    stated value ("black"). When that happens (or the value is missing), derive
    the value from the claim text using the attribute lexicon so downstream
    verification compares a real value against the media description.
    """

    candidate = str(value).strip().lower() if value else ""
    lowered = (text or "").lower()
    if candidate and candidate not in _ATTRIBUTE_CATEGORY_WORDS and candidate in lowered:
        return candidate
    for token in _tokenize(text or ""):
        if token in _ATTRIBUTE_WORDS:
            return token
    return candidate or (str(value) if value else None)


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
        text = str(raw.get("text") or raw.get("claim") or "").strip()
        target_attribute = raw.get("target_attribute")
        if claim_type == CLAIM_ATTRIBUTE:
            target_attribute = _resolve_attribute_value(target_attribute, text)
        target_count = raw.get("target_count")
        if target_count is not None:
            try:
                target_count = int(target_count)
            except (TypeError, ValueError):
                target_count = None
        claims.append(
            Claim(
                claim_id=str(raw.get("claim_id") or f"claim_{index}"),
                text=text,
                claim_type=claim_type,
                subject=raw.get("subject"),
                predicate=raw.get("predicate"),
                object=raw.get("object"),
                target_object=raw.get("target_object"),
                target_attribute=target_attribute,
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


__all__ = ["Claim", "ClaimExtractor", "rule_extract_claims", "parse_vlm_claims", "MEDIA_NOUNS"]
