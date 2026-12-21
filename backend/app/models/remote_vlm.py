"""Remote (hosted) vision-language foundation provider.

NO-CAP AI normally runs its foundation models locally. When local weights are
unavailable an operator may opt in to a hosted OpenAI-compatible vision-language
endpoint (for example NVIDIA NIM) to satisfy the ``media_understanding`` and
``object_detector`` capabilities used by the verification graph.

The provider is constructed only when the operator explicitly enables external
media transfer (``security.send_media_to_external_apis`` or
``NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS=1``) *and* supplies an API key via the
environment. Credentials are read from the environment and are never logged or
persisted by this module.
"""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.utils.errors import DependencyError, ModelNotReadyError
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

_DEFAULT_ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
_DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm", ".mkv", ".m4v"}
_TRUE_VALUES = {"1", "true", "yes", "on"}

#: Ordered hosted-provider registry. The engine tries each configured provider in
#: turn so a single provider outage (e.g. NVIDIA returning HTTP 503 for image
#: content-safety screening) falls through to an alternative instead of failing
#: the whole analysis. Only providers with an API key present are used.
_PROVIDER_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "nvidia": {
        "keys": ("NVIDIA_API_KEY", "NOCAP_VLM_API_KEY"),
        "endpoint": _DEFAULT_ENDPOINT,
        "model": _DEFAULT_MODEL,
    },
    "openrouter": {
        "keys": ("OPENROUTER_API_KEY",),
        "endpoint": "https://openrouter.ai/api/v1/chat/completions",
        "model": "qwen/qwen4-35b-a3b",
    },
    "gemini": {
        "keys": ("GEMINI_API_KEY", "AISTUDIO_API_KEY", "GOOGLE_API_KEY"),
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "model": "gemini-flash-latest",
    },
    "groq": {
        "keys": ("GROQ_API_KEY",),
        "endpoint": "https://api.groq.com/openai/v1/chat/completions",
        "model": "openai/gpt-oss-120b",
    },
}

#: Default provider order; overridable with ``NOCAP_VLM_PROVIDERS`` (comma list).
#: Ordered best-first: OpenRouter and Gemini are verified-working free VLMs;
#: NVIDIA is last because its image endpoint currently returns HTTP 503.
_DEFAULT_PROVIDER_ORDER = ("openrouter", "gemini", "nvidia")

#: Seconds a provider is skipped after a failure, so a sustained outage (e.g. the
#: NVIDIA image 503) is not re-attempted on every call within one analysis.
_PROVIDER_COOLDOWN_SECONDS = 120.0

#: Seconds allowed for the TCP+TLS connect phase. Kept well below the read
#: timeout so a provider that stalls during the TLS handshake (a common sign of
#: a service-side outage) fails over quickly instead of blocking the analysis
#: for the full ``NOCAP_VLM_TIMEOUT``.
_CONNECT_TIMEOUT_SECONDS = 10.0


_SYSTEM_PROMPT = (
    "You are NO-CAP AI's precise vision-language assistant. Answer factually and "
    "concisely and never invent details that are not visible."
)

#: Prompt used for VLM-assisted atomic claim extraction (see ``extract_claims``).
#: Literal JSON braces are doubled because this string is passed through
#: ``str.format`` (only ``{question_block}`` and ``{response}`` are placeholders).
_CLAIM_EXTRACTION_TEMPLATE = (
    "Decompose the ASSISTANT RESPONSE below into the smallest possible set of "
    "atomic, independently checkable factual claims about the media. Each claim "
    "must assert exactly ONE thing (one object's presence, one attribute, one "
    "count, one spatial relation, one action or one relationship) and must be "
    "written as a short, self-contained sentence.\n"
    'Respond with a JSON object exactly like {{"claims":['
    '{{"text":"<atomic claim>","claim_type":"<OBJECT|ATTRIBUTE|COUNT|SPATIAL|'
    'RELATIONSHIP|ACTION|TEMPORAL|TEXT|GENERAL_SEMANTIC>",'
    '"subject":"<subject>","predicate":"<predicate>","object":"<object>",'
    '"target_object":"<object or null>","target_attribute":"<attribute or null>",'
    '"target_count":<integer or null>}}]}}. '
    "For ATTRIBUTE claims set target_attribute to the concrete stated value "
    '(e.g. "black", "wooden", "large") -- never the category such as "color". '
    "Do not infer anything that is not stated in the response. Use an empty list "
    "when the response contains no factual claims.\n"
    "{question_block}ASSISTANT RESPONSE:\n{response}"
)


def _as_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in _TRUE_VALUES


def _first_env(*names: str) -> Optional[str]:
    for name in names:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    return None


class RemoteVLMProvider:
    """Hosted vision-language provider implementing the graph's media protocols."""

    capability = "media_understanding"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        endpoint: str,
        timeout: float = 120.0,
        max_frames: int = 4,
        max_tokens: int = 1024,
        retries: int = 2,
        name: str = "remote_vlm",
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.timeout = timeout
        self.max_frames = max(1, max_frames)
        self.max_tokens = max_tokens
        self.retries = max(1, retries)
        self.name = name

    # ------------------------------------------------------------------ #
    # MediaUnderstandingService
    # ------------------------------------------------------------------ #
    def describe(
        self,
        media_reference: str,
        *,
        question: Optional[str] = None,
        media_type: str = "image",
    ) -> Dict[str, Any]:
        """Return a caption / answer for the media via the remote VLM."""

        images = self._collect_images(media_reference, media_type)
        if not images:
            raise ModelNotReadyError(
                "No readable media was found to describe.",
                hint="Ensure the media file exists and is a supported image/video.",
                context={"media_reference": str(media_reference)},
            )
        if question:
            prompt = (
                "Answer the question about the provided content accurately and concisely.\n"
                f"Question: {question}"
            )
        else:
            prompt = (
                "Describe the provided content: main subjects, their attributes, "
                "counts, spatial relations and any actions."
            )
        text = self._chat(prompt, images)
        return {
            "caption": text,
            "description": text,
            "answer": text,
            "model": self.model,
            "frames": len(images),
        }

    # ------------------------------------------------------------------ #
    # ObjectDetector
    # ------------------------------------------------------------------ #
    def detect(
        self,
        media_reference: str,
        queries: Optional[Sequence[str]] = None,
        *,
        labels: Optional[Sequence[str]] = None,
        **_: Any,
    ) -> List[Dict[str, Any]]:
        """Return object detections (labels, scores and optional boxes).

        ``queries`` and ``labels`` are accepted as synonyms for the objects to
        look for (callers use either name).
        """

        images = self._collect_images(media_reference, "image")
        if not images:
            return []
        wanted = ", ".join(str(q) for q in (queries or labels or []) if q)
        if wanted:
            prompt = (
                f"Detect these objects in the image: {wanted}.\n"
                "Only report objects that are actually visible."
            )
        else:
            prompt = "Detect every distinct object in the image."
        prompt += (
            ' Respond with a JSON object exactly like {"objects":['
            '{"label":"<name>","score":<0-1>,"box":[x0,y0,x1,y1]}]}. '
            "Use pixel coordinates for the box and omit the box if unknown. "
            'If nothing is visible respond {"objects":[]}.'
        )
        text = self._chat(prompt, images)
        return self._parse_objects(text)

    # ------------------------------------------------------------------ #
    # Atomic claim extraction
    # ------------------------------------------------------------------ #
    def extract_claims(self, text: str, *, question: Optional[str] = None) -> Any:
        """Ask the VLM to decompose ``text`` into atomic claims (structured JSON).

        Returns the parsed JSON payload (a dict with a ``claims`` list, or a bare
        list) or an empty dict when the model returned nothing parseable. The
        caller must treat the result as a *suggestion* and fall back to the
        deterministic rule extractor when it is empty.
        """

        text = (text or "").strip()
        if not text:
            return {}
        question_block = f"QUESTION (context only): {question}\n" if question else ""
        prompt = _CLAIM_EXTRACTION_TEMPLATE.format(question_block=question_block, response=text)
        raw = self._chat(prompt, [])
        payload = _extract_json(raw)
        if isinstance(payload, (dict, list)):
            return payload
        return {}

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _collect_images(self, reference: str, media_type: str) -> List[str]:
        if self._is_url(reference):
            return [str(reference)]
        path = Path(str(reference))
        if not path.exists():
            return []
        if self._kind(reference, media_type) == "video":
            return self._video_frames(path)
        return [self._data_uri(path)]

    @staticmethod
    def _is_url(reference: str) -> bool:
        return str(reference).startswith(("http://", "https://"))

    @staticmethod
    def _kind(reference: str, media_type: str) -> str:
        if (media_type or "").lower() == "video":
            return "video"
        if Path(str(reference)).suffix.lower() in _VIDEO_EXTENSIONS:
            return "video"
        return "image"

    @staticmethod
    def _data_uri(path: Path) -> str:
        raw = Path(path).read_bytes()
        mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"

    def _video_frames(self, path: Path) -> List[str]:
        try:
            import av
        except Exception as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "PyAV is required to sample video frames for the remote VLM.",
                hint="Install av (pip install av).",
            ) from exc

        frames: List[Any] = []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for index, frame in enumerate(container.decode(stream)):
                if index % 15 == 0:
                    frames.append(frame.to_image())
        if not frames:
            return []
        step = max(1, len(frames) // self.max_frames)
        selected = frames[::step][: self.max_frames]
        uris: List[str] = []
        for image in selected:
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="JPEG", quality=85)
            uris.append("data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"))
        return uris

    def _chat(self, prompt: str, image_uris: List[str]) -> str:
        import time

        try:
            import httpx
        except Exception as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "httpx is required for the remote VLM provider.",
                hint="Install httpx (pip install httpx).",
            ) from exc

        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for uri in image_uris:
            content.append({"type": "image_url", "image_url": {"url": uri}})
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        last_status: Optional[int] = None
        last_body = ""
        timeout = httpx.Timeout(self.timeout, connect=_CONNECT_TIMEOUT_SECONDS)
        for attempt in range(self.retries):
            try:
                with httpx.Client(timeout=timeout) as client:
                    response = client.post(self.endpoint, json=payload, headers=headers)
            except Exception as exc:
                raise ModelNotReadyError(
                    f"Remote VLM request failed: {exc}",
                    hint="Check network access and NOCAP_VLM_ENDPOINT.",
                    context={"endpoint": self.endpoint},
                ) from exc

            last_status, last_body = response.status_code, response.text[:500]
            if response.status_code == 200:
                return self._extract_message(response)
            # HTTP 503 from a hosted provider is almost always a persistent
            # service-side condition (e.g. NVIDIA content-safety screening being
            # unavailable). Fast-fail so the caller can fall through to the next
            # configured provider instead of retrying into a long stall.
            if response.status_code == 503:
                break
            # Retry other transient server-side failures (5xx); the hosted model
            # may be briefly warming up or a backend dependency may be down.
            if response.status_code >= 500 and attempt + 1 < self.retries:
                time.sleep(min(2 ** attempt, 5))
                continue
            break

        raise ModelNotReadyError(
            f"Remote VLM provider '{self.name}' returned HTTP {last_status}.",
            hint="Verify the provider API key, the model id and the endpoint.",
            context={"provider": self.name, "status": last_status, "body": last_body},
        )

    @staticmethod
    def _extract_message(response: Any) -> str:
        """Extract assistant text, tolerating reasoning models with null content."""

        try:
            message = response.json()["choices"][0]["message"]
        except Exception as exc:
            raise ModelNotReadyError(
                "Remote VLM response was not in the expected chat-completions shape.",
                context={"body": response.text[:500]},
            ) from exc
        text = message.get("content")
        if not text:
            # Reasoning models may exhaust the token budget on ``reasoning_content``
            # before emitting ``content``; fall back to whatever is available.
            text = message.get("reasoning_content") or message.get("refusal")
        if not text:
            raise ModelNotReadyError(
                "Remote VLM returned an empty message.",
                hint="The model may need a larger NOCAP_VLM_MAX_TOKENS budget.",
                context={"body": response.text[:500]},
            )
        return str(text).strip()

    def _parse_objects(self, text: str) -> List[Dict[str, Any]]:
        payload = _extract_json(text)
        if isinstance(payload, dict):
            items = payload.get("objects") or payload.get("detections") or []
        elif isinstance(payload, list):
            items = payload
        else:
            items = []
        results: List[Dict[str, Any]] = []
        for item in items or []:
            if isinstance(item, str):
                results.append({"label": item, "score": 0.6})
                continue
            if not isinstance(item, dict):
                continue
            label = item.get("label") or item.get("name") or item.get("object")
            if not label:
                continue
            try:
                score = float(item.get("score", item.get("confidence", 0.6)))
            except (TypeError, ValueError):
                score = 0.6
            record: Dict[str, Any] = {"label": str(label), "score": score}
            box = item.get("box") or item.get("bbox") or item.get("coordinates")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                try:
                    record["box"] = [float(v) for v in box]
                except (TypeError, ValueError):
                    pass
            results.append(record)
        return results


class FallbackVisionProvider:
    """Try an ordered list of hosted providers until one succeeds.

    This is the object injected into :class:`VerificationDeps` as
    ``media_understanding`` / ``object_detector``. It exposes the same protocol
    as a single provider but transparently fails over between providers so a
    single-endpoint outage degrades to an available alternative rather than
    aborting the analysis.
    """

    capability = "media_understanding"

    def __init__(self, providers: Sequence[RemoteVLMProvider]) -> None:
        self.providers = list(providers)
        self.name = "remote_vlm"
        self.model = self.providers[0].model if self.providers else None
        #: provider name -> monotonic timestamp until which it is skipped.
        self._cooldown: Dict[str, float] = {}

    def describe(
        self,
        media_reference: str,
        *,
        question: Optional[str] = None,
        media_type: str = "image",
    ) -> Dict[str, Any]:
        return self._first_ok(
            "describe", media_reference, question=question, media_type=media_type
        )

    def detect(
        self,
        media_reference: str,
        queries: Optional[Sequence[str]] = None,
        *,
        labels: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        return self._first_ok("detect", media_reference, queries, labels=labels, **kwargs)

    def extract_claims(self, text: str, *, question: Optional[str] = None) -> Any:
        return self._first_ok("extract_claims", text, question=question)

    def provider_models(self) -> List[str]:
        return [f"{provider.name}:{provider.model}" for provider in self.providers]

    def _first_ok(self, method: str, *args: Any, **kwargs: Any) -> Any:
        import time

        now = time.monotonic()
        # Prefer providers that are not currently serving a cooldown; if every
        # provider is cooling down, try them all anyway so we can recover.
        candidates = [p for p in self.providers if self._cooldown.get(p.name, 0.0) <= now]
        if not candidates:
            candidates = list(self.providers)

        errors: List[str] = []
        for provider in candidates:
            try:
                result = getattr(provider, method)(*args, **kwargs)
                self._cooldown.pop(provider.name, None)
                return result
            except Exception as exc:  # noqa: BLE001 - any failure should fail over
                message = getattr(exc, "message", None) or str(exc)
                errors.append(f"{provider.name}: {message}")
                self._cooldown[provider.name] = now + _PROVIDER_COOLDOWN_SECONDS
                _logger.warning(
                    "Remote VLM provider '%s' failed (cooling down %.0fs): %s",
                    provider.name,
                    _PROVIDER_COOLDOWN_SECONDS,
                    message,
                )
                continue
        raise ModelNotReadyError(
            "All configured remote VLM providers failed.",
            hint="Check provider API keys/quotas or provision local foundation weights.",
            context={"providers": errors},
        )


def _extract_json(text: str) -> Any:
    """Best-effort JSON extraction from a model response (tolerates code fences)."""

    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except Exception:  # noqa: BLE001 - fall through to bracket extraction
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = cleaned.find(opener)
        end = cleaned.rfind(closer)
        if 0 <= start < end:
            try:
                return json.loads(cleaned[start : end + 1])
            except Exception:  # noqa: BLE001 - try the next bracket pair
                continue
    return None


def _provider_endpoints() -> List[RemoteVLMProvider]:
    """Build the ordered list of configured hosted providers (env-driven)."""

    order = _first_env("NOCAP_VLM_PROVIDERS")
    names = (
        [name.strip().lower() for name in order.split(",") if name.strip()]
        if order
        else list(_DEFAULT_PROVIDER_ORDER)
    )
    timeout = float(_first_env("NOCAP_VLM_TIMEOUT") or 120)
    max_frames = int(_first_env("NOCAP_VLM_MAX_FRAMES") or 4)
    max_tokens = int(_first_env("NOCAP_VLM_MAX_TOKENS") or 1024)

    providers: List[RemoteVLMProvider] = []
    for name in names:
        spec = _PROVIDER_DEFAULTS.get(name)
        if spec is None:
            continue
        api_key = _first_env(*spec["keys"])
        if not api_key:
            continue
        prefix = f"NOCAP_VLM_{name.upper()}"
        model = _first_env(f"{prefix}_MODEL") or spec["model"]
        endpoint = _first_env(f"{prefix}_ENDPOINT") or spec["endpoint"]
        if name == "nvidia":  # legacy primary overrides
            model = _first_env("NOCAP_VLM_MODEL") or model
            endpoint = _first_env("NOCAP_VLM_ENDPOINT") or endpoint
        providers.append(
            RemoteVLMProvider(
                api_key=api_key,
                model=model,
                endpoint=endpoint,
                timeout=timeout,
                max_frames=max_frames,
                max_tokens=max_tokens,
                name=name,
            )
        )
    return providers


def build_remote_vlm(settings: Optional[Any] = None) -> Optional[FallbackVisionProvider]:
    """Return a configured :class:`FallbackVisionProvider` or ``None``.

    The provider requires explicit opt-in to external media transfer *and* at
    least one provider API key; otherwise ``None`` is returned so the graph
    degrades gracefully. When several providers are configured they are tried in
    order (``NOCAP_VLM_PROVIDERS``) until one succeeds.
    """

    import importlib.util

    if importlib.util.find_spec("httpx") is None:
        return None
    enabled = _as_bool(os.environ.get("NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS"))
    if settings is not None and getattr(settings, "send_media_to_external_apis", False):
        enabled = True
    if not enabled:
        return None
    providers = _provider_endpoints()
    if not providers:
        _logger.warning(
            "Remote VLM is enabled but no provider API key is set "
            "(NVIDIA_API_KEY / OPENROUTER_API_KEY / GEMINI_API_KEY); skipping."
        )
        return None
    return FallbackVisionProvider(providers)


def remote_vlm_info(settings: Optional[Any] = None) -> Dict[str, Any]:
    """Return a non-secret availability record for the remote VLM provider(s)."""

    enabled = _as_bool(os.environ.get("NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS"))
    if settings is not None and getattr(settings, "send_media_to_external_apis", False):
        enabled = True
    providers = _provider_endpoints() if enabled else []
    names = [provider.name for provider in providers]
    has_key = bool(providers)
    available = bool(enabled and has_key)
    if not enabled:
        detail = "external media transfer disabled"
    elif not has_key:
        detail = "no provider API key set"
    else:
        detail = None
    return {
        "name": "remote_vlm",
        "capability": "media_understanding",
        "capabilities": ["media_understanding", "object_detector"],
        "model_id": providers[0].model if providers else _DEFAULT_MODEL,
        "providers": names,
        "purpose": "Hosted vision-language understanding (media_understanding + object_detector).",
        "available": available,
        "loaded": available,
        "missing_dependencies": [] if has_key else ["NVIDIA_API_KEY/OPENROUTER_API_KEY/GEMINI_API_KEY"],
        "detail": detail,
    }


__all__ = [
    "RemoteVLMProvider",
    "FallbackVisionProvider",
    "build_remote_vlm",
    "remote_vlm_info",
]
