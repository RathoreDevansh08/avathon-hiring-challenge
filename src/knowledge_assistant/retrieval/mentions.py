"""`resolve_mentions`: light span detection + `ingestion.search_registry` (spec/SPEC-retrieval.md).

Span detection is pure and rule-based (doc ids, #containers, emails, quoted text, capitalised
phrases, "me/my"); resolution is delegated to the ingestion registries. Document matches are
checked against the ACL before they are returned, so a mention never confirms that an invisible
document exists.
"""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, Protocol, get_args

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import RegistryMatch
from knowledge_assistant.retrieval.models import ResolvedRef

RefKind = Literal["person", "entity", "topic", "container", "document"]
REF_KINDS: frozenset[str] = frozenset(get_args(RefKind))

MIN_CONFIDENCE = 0.6
MAX_LOOKUPS = 12
MAX_PHRASE_WORDS = 4

_DOC_ID = re.compile(r"\b[A-Z]{3}-[A-Z]{3}-\d{3}\b")
_HASHTAG = re.compile(r"#([A-Za-z][\w.-]*\w)")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_QUOTED = re.compile(r"[\"“']([^\"”']{2,80})[\"”']")
_WORD = r"[A-Z][\w.&'-]*\w|[A-Z]"
_CAPITALISED = re.compile(rf"\b(?:{_WORD})(?:\s+(?:{_WORD}))*")
_SELF = re.compile(r"\b(me|my|mine|myself)\b", re.IGNORECASE)

# Capitalised words that start questions or sentences rather than name things.
_STOPWORDS = frozenset(
    {
        "a", "about", "all", "an", "and", "any", "are", "by", "can", "could", "did", "do",
        "does", "find", "for", "from", "get", "give", "how", "i", "in", "is", "last", "latest",
        "list", "me", "my", "of", "on", "or", "please", "show", "summarise", "summarize", "tell",
        "that", "the", "these", "this", "those", "to", "was", "were", "what", "when", "where",
        "which", "who", "whom", "why", "with",
    }
)  # fmt: skip


class RegistrySearch(Protocol):
    def __call__(
        self, name: str, *, kind: str | None = None, limit: int = 5
    ) -> list[RegistryMatch]: ...


@dataclass(frozen=True)
class Span:
    text: str  # as written in the query
    name: str  # what to look up
    start: int
    end: int
    kind: RefKind | None = None  # kind hint for the registry
    priority: int = 0  # higher = more specific pattern, tried first

    def overlaps(self, other: "Span") -> bool:
        return self.start < other.end and other.start < self.end


def candidate_spans(text: str) -> list[Span]:
    """All candidate mention spans, most specific / longest first. Pure."""
    spans: list[Span] = []
    for m in _DOC_ID.finditer(text):
        spans.append(Span(m.group(0), m.group(0), m.start(), m.end(), "document", 5))
    for m in _HASHTAG.finditer(text):
        spans.append(Span(m.group(0), m.group(1), m.start(), m.end(), "container", 4))
    for m in _EMAIL.finditer(text):
        spans.append(Span(m.group(0), m.group(0), m.start(), m.end(), "person", 4))
    for m in _QUOTED.finditer(text):
        spans.append(Span(m.group(1), m.group(1), m.start(1), m.end(1), None, 3))
    for m in _CAPITALISED.finditer(text):
        spans.extend(_phrase_spans(m.group(0), m.start()))
    return sorted(spans, key=lambda s: (-s.priority, -(s.end - s.start), s.start))


def _phrase_spans(phrase: str, offset: int) -> list[Span]:
    """A capitalised phrase minus leading/trailing stopwords, plus its single words."""
    words = [
        (w.group(0), offset + w.start(), offset + w.end()) for w in re.finditer(r"\S+", phrase)
    ]
    while words and words[0][0].lower() in _STOPWORDS:
        words.pop(0)
    while words and words[-1][0].lower() in _STOPWORDS:
        words.pop()
    if not words:
        return []
    words = words[:MAX_PHRASE_WORDS]
    out: list[Span] = []
    if len(words) > 1:
        start, end = words[0][1], words[-1][2]
        joined = " ".join(w for w, _, _ in words)
        out.append(Span(joined, joined, start, end, None, 2))
    for word, start, end in words:
        if word.lower() not in _STOPWORDS and len(word) > 1:
            out.append(Span(word, word, start, end, None, 1))
    return out


def self_spans(text: str) -> list[Span]:
    return [Span(m.group(0), "me", m.start(), m.end(), "person", 6) for m in _SELF.finditer(text)]


def pick_non_overlapping(
    resolved: Iterable[tuple[Span, ResolvedRef]],
) -> list[ResolvedRef]:
    """Keep the first resolution per region (input is already ordered by preference)."""
    kept: list[tuple[Span, ResolvedRef]] = []
    seen_ids: set[str] = set()
    for span, ref in resolved:
        if any(span.overlaps(k) for k, _ in kept) or ref.id in seen_ids:
            continue
        kept.append((span, ref))
        seen_ids.add(ref.id)
    return [ref for _, ref in sorted(kept, key=lambda pair: pair[0].start)]


class MentionResolver:
    def __init__(
        self,
        search: RegistrySearch,
        visible_doc_ids: Callable[[list[str], AccessContext], set[str]],
    ) -> None:
        self._search = search
        self._visible_doc_ids = visible_doc_ids

    def resolve(self, text: str, ctx: AccessContext) -> list[ResolvedRef]:
        resolved: list[tuple[Span, ResolvedRef]] = [
            (span, _self_ref(span, ctx)) for span in self_spans(text)
        ]
        taken = [span for span, _ in resolved]
        lookups = 0
        pending_docs: list[tuple[Span, ResolvedRef]] = []
        for span in candidate_spans(text):
            if lookups >= MAX_LOOKUPS:
                break
            if any(span.overlaps(t) for t in taken):
                continue
            lookups += 1
            ref = self._best_match(span)
            if ref is None:
                continue
            taken.append(span)
            if ref.kind == "document":
                pending_docs.append((span, ref))
            else:
                resolved.append((span, ref))
        if pending_docs:
            visible = self._visible_doc_ids([ref.id for _, ref in pending_docs], ctx)
            resolved.extend((s, r) for s, r in pending_docs if r.id in visible)
        return pick_non_overlapping(resolved)

    def _best_match(self, span: Span) -> ResolvedRef | None:
        matches = self._search(span.name, kind=span.kind, limit=3)
        for match in sorted(matches, key=lambda m: -m.score):
            if match.score < MIN_CONFIDENCE or match.kind not in REF_KINDS:
                continue
            return ResolvedRef(
                text=span.text,
                id=match.id,
                kind=_as_kind(match.kind),
                type=match.type,
                label=match.label,
                confidence=round(min(1.0, match.score), 4),
            )
        return None


def _self_ref(span: Span, ctx: AccessContext) -> ResolvedRef:
    return ResolvedRef(
        text=span.text,
        id=ctx.person_id,
        kind="person",
        label=ctx.display_name,
        confidence=1.0,
    )


def _as_kind(kind: str) -> RefKind:
    match kind:
        case "person":
            return "person"
        case "entity":
            return "entity"
        case "topic":
            return "topic"
        case "container":
            return "container"
        case _:
            return "document"
