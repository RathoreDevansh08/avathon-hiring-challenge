"""Natural prose around the planted content: LLM-written, sanitised, cached, with a fallback.

The LLM never sees or writes planted content. Its output is filtered sentence by sentence: any
sentence containing a digit, a known person/entity name or a doc id is dropped, so the prose
cannot contradict a planted fact or add mentions the extraction ground truth does not list.
"""

import json
import re
import time
import unicodedata
from collections.abc import Callable, Iterable
from pathlib import Path

import structlog
from pydantic import BaseModel, Field

from knowledge_assistant.platform import LLMClient, LLMError, Message, Tier

log = structlog.get_logger(__name__)

PROSE_PROMPT_VERSION = "prose-v1"
SYSTEM_PROMPT = (
    "You write realistic internal business prose for a fictional renewable-energy operator. "
    "Never mention people, companies, products, places, project names, dates, numbers or "
    "document ids. Use plain English and ASCII punctuation only. Reply with JSON only."
)
USER_PROMPT = (
    "Document type: {kind}.\nContext: {brief}.\n"
    "Write exactly 2 short paragraphs (40 to 70 words each) of natural background prose that "
    "could appear in this document. Do not invent specific facts or figures.\n"
    'Reply as {{"paragraphs": ["...", "..."]}}.'
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_DOC_ID = re.compile(r"[A-Z]{3}-[A-Z]{3}-\d{3}")
_ASCII_MAP = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "...", " ": " "}
)


class ProseReply(BaseModel):
    paragraphs: list[str] = Field(min_length=1, max_length=4)


class ProseSanitizer:
    """Drops sentences that could carry facts or names."""

    def __init__(self, banned_names: Iterable[str]) -> None:
        words = sorted({n for n in banned_names if n} | {"avathon"}, key=len, reverse=True)
        alternation = "|".join(re.escape(w) for w in words)  # never empty: "" matches everything
        self._banned = re.compile(rf"(?i)(?<!\w)(?:{alternation})(?!\w)")

    def clean(self, paragraph: str) -> str:
        text = unicodedata.normalize("NFKC", paragraph.translate(_ASCII_MAP))
        text = text.encode("ascii", "ignore").decode("ascii")
        kept = [
            sentence.strip()
            for sentence in _SENTENCE.split(text.strip())
            if sentence.strip()
            and not any(ch.isdigit() for ch in sentence)
            and not _DOC_ID.search(sentence)
            and not self._banned.search(sentence)
            and not any(ch in sentence for ch in "[]{}<>#*|")
        ]
        return " ".join(kept)


def fallback_paragraphs(kind: str, brief: str) -> list[str]:
    """Templated prose used when the LLM is unavailable or its output is filtered away."""
    return [
        f"This {kind} covers {brief}. It records the current position so that colleagues "
        "who were not involved can follow the reasoning and pick up the open points.",
        "Questions or corrections should go to the document owner. The content is reviewed "
        "regularly and updated when the underlying situation changes.",
    ]


class ProseSource:
    """Per-doc prose with a JSON cache file so an interrupted run resumes where it stopped."""

    def __init__(
        self,
        cache_path: Path,
        sanitizer: ProseSanitizer,
        llm_factory: Callable[[], LLMClient] | None,
        *,
        tier: Tier = "fast",
        min_interval_s: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._cache_path = cache_path
        self._sanitizer = sanitizer
        self._llm_factory = llm_factory
        self._llm: LLMClient | None = None
        self._llm_disabled = llm_factory is None
        self._min_interval_s = min_interval_s
        self._sleep = sleep
        self._llm_calls = 0
        self._tier = tier
        self._cache: dict[str, dict[str, object]] = {}
        if cache_path.is_file():
            self._cache = json.loads(cache_path.read_text(encoding="utf-8"))

    def paragraphs(self, doc_id: str, kind: str, brief: str) -> list[str]:
        key = f"{PROSE_PROMPT_VERSION}|{kind}|{brief}"
        cached = self._cache.get(doc_id)
        if cached and cached.get("key") == key:
            raw = cached.get("paragraphs", [])
            source = [str(p) for p in raw] if isinstance(raw, list) else []
        else:
            source = self._generate(kind, brief)
            if source:  # failures are not cached, so the next run retries them
                self._cache[doc_id] = {"key": key, "paragraphs": source}
                self._save()
        cleaned = [p for p in (self._sanitizer.clean(s) for s in source) if len(p) > 40]
        fallback = fallback_paragraphs(kind, brief)
        while len(cleaned) < 2:
            cleaned.append(fallback[len(cleaned)])
        return cleaned[:2]

    def _generate(self, kind: str, brief: str) -> list[str]:
        llm = self._client()
        if llm is None:
            return []
        if self._llm_calls and self._min_interval_s:
            self._sleep(self._min_interval_s)  # pace calls to stay under the provider rate limit
        self._llm_calls += 1
        messages = [
            Message(role="system", content=SYSTEM_PROMPT),
            Message(role="user", content=USER_PROMPT.format(kind=kind, brief=brief)),
        ]
        try:
            result = llm.complete(
                messages,
                tier=self._tier,
                temperature=0.7,
                max_tokens=600,
                response_model=ProseReply,
            )
        except LLMError as exc:
            log.warning("prose.llm_failed", error=type(exc).__name__)
            return []
        return result.parsed.paragraphs

    def _client(self) -> LLMClient | None:
        if self._llm_disabled or self._llm_factory is None:
            return None
        if self._llm is None:
            try:
                self._llm = self._llm_factory()
            except LLMError as exc:
                log.warning("prose.llm_unavailable", error=type(exc).__name__)
                self._llm_disabled = True
                return None
        return self._llm

    def _save(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._cache_path.with_suffix(".tmp")
        payload = json.dumps(self._cache, indent=1, sort_keys=True) + "\n"
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(self._cache_path)
