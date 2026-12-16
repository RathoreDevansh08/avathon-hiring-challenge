"""LLM metadata extraction per sub_type (DATA-MODEL §4) and the evidence-span check.

One structured call per document (fast tier, temperature 0); long documents are extracted per
section group and merged. The model quotes an evidence span for every item; `verify_extraction`
locates that quote in the document text (char offsets) and drops items whose quote is missing or
doesn't contain the claimed value. Caching by `content_hash` is done by the caller (service).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

from pydantic import BaseModel, Field

from knowledge_assistant.ingestion.models import ParsedDoc
from knowledge_assistant.platform import LLMClient, Message
from knowledge_assistant.sample_data import CATEGORY_OF, Category, DateKind, EntityType, SubType

SCHEMA_VERSION = "1"
MAX_TOPICS = 8
MAX_SEGMENT_CHARS = 16_000
MAX_OUTPUT_TOKENS = 3_000
MIN_WORD_OVERLAP = 0.5

# --- response schemas ------------------------------------------------------------------------

_SPAN_HELP = (
    "Exact verbatim quote (at most 200 characters) from the document that contains the value"
)


class EntityMention(BaseModel):
    name: str = Field(description="The name exactly as written in the document")
    type: str = Field(description="One of: project, org, system, component, product, location")
    span: str = Field(description=_SPAN_HELP)


class PersonMention(BaseModel):
    name: str = Field(description="The person's name exactly as written in the document")
    span: str = Field(description=_SPAN_HELP)


class DocMention(BaseModel):
    text: str = Field(
        description="A reference to another document: a title, a doc id, '#123', "
        "or a phrase like 'the Voltix contract'"
    )
    span: str = Field(description=_SPAN_HELP)


class KeyDate(BaseModel):
    kind: str = Field(description="One of: deadline, renewal, go_live, incident, review")
    date: str = Field(description="ISO date YYYY-MM-DD")
    span: str = Field(description=_SPAN_HELP + " (must contain the date as written)")


class DecisionItem(BaseModel):
    text: str = Field(description="What was decided, close to the document's wording")
    decided_by: str | None = Field(default=None, description="Name of who decided, if stated")
    span: str = Field(description=_SPAN_HELP)


class ActionItemEntry(BaseModel):
    text: str = Field(description="The task, close to the document's wording")
    owner: str | None = Field(default=None, description="Name of the person who owns it")
    due: str | None = Field(default=None, description="Due date YYYY-MM-DD if stated")
    status: str = Field(default="open", description="open or done")
    span: str = Field(description=_SPAN_HELP)


class BaseExtraction(BaseModel):
    """Fields extracted for every sub_type."""

    summary_1line: str = Field(default="", description="One-sentence summary of the document")
    topics: list[str] = Field(
        default_factory=list, description="Up to 8 topic ids from the controlled vocabulary"
    )
    entities_mentioned: list[EntityMention] = Field(default_factory=list)
    people_mentioned: list[PersonMention] = Field(default_factory=list)
    doc_mentions: list[DocMention] = Field(default_factory=list)
    key_dates: list[KeyDate] = Field(default_factory=list)


class OutcomeExtraction(BaseExtraction):
    """Collaboration types and design docs also carry decisions and action items."""

    decisions: list[DecisionItem] = Field(default_factory=list)
    action_items: list[ActionItemEntry] = Field(default_factory=list)


def schema_for(sub_type: SubType) -> type[BaseExtraction]:
    if CATEGORY_OF[sub_type] is Category.COLLABORATION or sub_type is SubType.DESIGN_DOC:
        return OutcomeExtraction
    return BaseExtraction


# --- prompt + call ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You extract structured metadata from one internal company document. "
    "Reply with JSON only, matching the given schema. Rules:\n"
    "- Extract only what the document states; never guess.\n"
    "- Every item needs `span`: an exact, verbatim quote copied from the document (at most 200 "
    "characters) that contains the extracted value (name, date, reference or task).\n"
    "- Names must be copied exactly as they appear in the text.\n"
    "- `topics`: choose up to 8 ids from the topic vocabulary provided.\n"
    "- Dates are ISO YYYY-MM-DD.\n"
    "- Leave a list empty when nothing applies."
)


@dataclass(frozen=True)
class TopicChoice:
    topic_id: str
    label: str


def build_messages(
    *,
    doc_id: str,
    title: str,
    sub_type: SubType,
    text: str,
    vocabulary: Sequence[TopicChoice],
    part: tuple[int, int] = (1, 1),
) -> list[Message]:
    topics = "\n".join(f"- {t.topic_id}: {t.label}" for t in vocabulary)
    part_note = f" (part {part[0]} of {part[1]})" if part[1] > 1 else ""
    user = (
        f"Document id: {doc_id}\nType: {sub_type.value}\nTitle: {title}{part_note}\n\n"
        f"Topic vocabulary:\n{topics}\n\n"
        f"Document text:\n<<<\n{text}\n>>>"
    )
    return [Message(role="system", content=SYSTEM_PROMPT), Message(role="user", content=user)]


def segment_text(doc: ParsedDoc, max_chars: int = MAX_SEGMENT_CHARS) -> list[str]:
    """Split a long document on block boundaries into segments of at most ~max_chars."""
    if len(doc.text) <= max_chars:
        return [doc.text]
    segments: list[str] = []
    start: int | None = None
    end = 0
    for block in doc.blocks:
        if start is not None and block.char_end - start > max_chars:
            segments.append(doc.text[start:end])
            start = None
        if start is None:
            start = block.char_start
        end = block.char_end
    if start is not None:
        segments.append(doc.text[start:end])
    return segments


class Extractor:
    """Runs the structured extraction call(s) for one document."""

    def __init__(self, llm: LLMClient, *, max_segment_chars: int = MAX_SEGMENT_CHARS) -> None:
        self._llm = llm
        self._max_segment_chars = max_segment_chars

    def extract(
        self,
        *,
        doc_id: str,
        title: str,
        sub_type: SubType,
        doc: ParsedDoc,
        vocabulary: Sequence[TopicChoice],
    ) -> tuple[BaseExtraction, str]:
        """Returns the merged extraction and the model name that produced it."""
        schema = schema_for(sub_type)
        segments = segment_text(doc, self._max_segment_chars)
        results: list[BaseExtraction] = []
        model = ""
        for index, segment in enumerate(segments, start=1):
            messages = build_messages(
                doc_id=doc_id,
                title=title,
                sub_type=sub_type,
                text=segment,
                vocabulary=vocabulary,
                part=(index, len(segments)),
            )
            result = self._llm.complete(
                messages,
                tier="fast",
                temperature=0.0,
                max_tokens=MAX_OUTPUT_TOKENS,
                response_model=schema,
            )
            results.append(result.parsed)
            model = result.model
        return merge_extractions(schema, results), model


def merge_extractions(
    schema: type[BaseExtraction], parts: Sequence[BaseExtraction]
) -> BaseExtraction:
    """Union of per-segment results; the first non-empty summary wins; topics capped at 8."""
    if len(parts) == 1:
        return parts[0]
    merged: dict[str, object] = {
        "summary_1line": next((p.summary_1line for p in parts if p.summary_1line), ""),
        "topics": list(dict.fromkeys(t for p in parts for t in p.topics))[:MAX_TOPICS],
    }
    for name in schema.model_fields:
        if name in merged:
            continue
        seen: dict[str, BaseModel] = {}
        for part in parts:
            for item in getattr(part, name, []):
                seen.setdefault(item.model_dump_json(), item)
        merged[name] = list(seen.values())
    return schema.model_validate(merged)


# --- evidence check --------------------------------------------------------------------------

_CHAR_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " "})
_STRIP = " \t\n\"'`.,;:…"
_ORDINAL = re.compile(r"(\d)(st|nd|rd|th)\b")
_CONTENT_WORD = re.compile(r"[a-z0-9][a-z0-9'-]{3,}")
_FOLLOW_UP = re.compile(
    r"\b(follow(?:ing|s|ed)?[- ]up|as discussed|as agreed|as per|per our|further to|"
    r"following (?:on from|our|the)|recap of|as mentioned in|picking up from)\b",
    re.IGNORECASE,
)
_MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
_DATE_KINDS = {
    "deadline": DateKind.DEADLINE,
    "renewal": DateKind.RENEWAL,
    "go_live": DateKind.GO_LIVE,
    "go-live": DateKind.GO_LIVE,
    "incident": DateKind.INCIDENT,
    "review": DateKind.REVIEW_DUE,
    "review_due": DateKind.REVIEW_DUE,
}
_ENTITY_TYPES = {t.value: t for t in EntityType}


def normalize(text: str) -> str:
    return _normalize_with_map(text)[0]


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Lower-case, unify quotes/dashes, collapse whitespace; keep a map back to original offsets."""
    out: list[str] = []
    index: list[int] = []
    previous_space = True
    for position, char in enumerate(text.translate(_CHAR_MAP)):
        if char.isspace():
            if previous_space:
                continue
            out.append(" ")
            previous_space = True
        else:
            out.append(char.lower())
            previous_space = False
        index.append(position)
    return "".join(out), index


class EvidenceLocator:
    """Finds verbatim evidence quotes in one document's text."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._normalized, self._index = _normalize_with_map(text)

    def locate(self, span: str) -> tuple[int, int] | None:
        """Char offsets of `span` in the original text, or None when the quote isn't there."""
        candidates = [span, *span.replace("…", "...").split("...")]
        for candidate in candidates:
            needle = normalize(candidate).strip(_STRIP)
            if len(needle) < 3:
                continue
            position = self._normalized.find(needle)
            if position >= 0:
                start = self._index[position]
                end = self._index[position + len(needle) - 1] + 1
                return start, end
        return None


def contains_value(span: str, value: str) -> bool:
    needle = normalize(value).strip(_STRIP)
    return bool(needle) and needle in normalize(span)


def contains_words(span: str, value: str, threshold: float = MIN_WORD_OVERLAP) -> bool:
    """Paraphrased values (decisions, tasks): enough of their content words occur in the span."""
    words = set(_CONTENT_WORD.findall(normalize(value)))
    if not words:
        return contains_value(span, value)
    haystack = normalize(span)
    found = sum(1 for word in words if word in haystack)
    return found / len(words) >= threshold


def parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def date_variants(value: date) -> set[str]:
    month = _MONTHS[value.month - 1]
    short = month[:3]
    d, m, y = value.day, value.month, value.year
    return {
        value.isoformat(),
        f"{y}/{m:02d}/{d:02d}",
        f"{d:02d}.{m:02d}.{y}",
        f"{d}.{m}.{y}",
        f"{d:02d}/{m:02d}/{y}",
        f"{m:02d}/{d:02d}/{y}",
        f"{d}/{m}/{y}",
        f"{m}/{d}/{y}",
        f"{d} {month} {y}",
        f"{d} {short} {y}",
        f"{month} {d} {y}",
        f"{short} {d} {y}",
        f"{month} {d}",
        f"{short} {d}",
        f"{d} {month}",
        f"{d} {short}",
    }


def contains_date(span: str, value: date) -> bool:
    haystack = _ORDINAL.sub(r"\1", normalize(span)).replace(",", "")
    haystack = re.sub(r"\s+", " ", haystack)
    for variant in date_variants(value):
        if re.search(rf"(?<![\w/.-]){re.escape(variant)}(?![\w/-])", haystack):
            return True
    return False


# --- verified output -------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedEntity:
    name: str
    type: EntityType
    span: tuple[int, int]


@dataclass(frozen=True)
class VerifiedPerson:
    name: str
    span: tuple[int, int]


@dataclass(frozen=True)
class VerifiedDocMention:
    text: str
    span: tuple[int, int]
    follow_up: bool


@dataclass(frozen=True)
class VerifiedDate:
    kind: DateKind
    at: date
    span: tuple[int, int]


@dataclass(frozen=True)
class VerifiedDecision:
    text: str
    decided_by: str | None
    span: tuple[int, int]


@dataclass(frozen=True)
class VerifiedActionItem:
    text: str
    owner: str | None
    due: date | None
    status: str
    span: tuple[int, int]


@dataclass
class VerifiedExtraction:
    summary_1line: str = ""
    topics: list[str] = field(default_factory=list)
    entities: list[VerifiedEntity] = field(default_factory=list)
    people: list[VerifiedPerson] = field(default_factory=list)
    doc_mentions: list[VerifiedDocMention] = field(default_factory=list)
    key_dates: list[VerifiedDate] = field(default_factory=list)
    decisions: list[VerifiedDecision] = field(default_factory=list)
    action_items: list[VerifiedActionItem] = field(default_factory=list)
    dropped: int = 0


def verify_extraction(extraction: BaseExtraction, text: str) -> VerifiedExtraction:
    """Keep only items whose evidence span is in `text` and contains the claimed value."""
    locator = EvidenceLocator(text)
    out = VerifiedExtraction(
        summary_1line=extraction.summary_1line.strip(),
        topics=list(dict.fromkeys(t.strip() for t in extraction.topics if t.strip()))[:MAX_TOPICS],
    )

    for entity in extraction.entities_mentioned:
        entity_type = _ENTITY_TYPES.get(entity.type.strip().lower())
        span = _checked(locator, entity.span, contains_value(entity.span, entity.name))
        if entity_type is None or span is None:
            out.dropped += 1
            continue
        out.entities.append(VerifiedEntity(entity.name.strip(), entity_type, span))

    for person in extraction.people_mentioned:
        span = _checked(locator, person.span, contains_value(person.span, person.name))
        if span is None:
            out.dropped += 1
            continue
        out.people.append(VerifiedPerson(person.name.strip(), span))

    for mention in extraction.doc_mentions:
        span = _checked(locator, mention.span, contains_value(mention.span, mention.text))
        if span is None:
            out.dropped += 1
            continue
        context = text[max(0, span[0] - 80) : span[1]]
        follow_up = bool(_FOLLOW_UP.search(mention.span) or _FOLLOW_UP.search(context))
        out.doc_mentions.append(VerifiedDocMention(mention.text.strip(), span, follow_up))

    for key_date in extraction.key_dates:
        kind = _DATE_KINDS.get(key_date.kind.strip().lower())
        at = parse_iso_date(key_date.date)
        ok = kind is not None and at is not None and contains_date(key_date.span, at)
        span = _checked(locator, key_date.span, ok)
        if span is None or kind is None or at is None:
            out.dropped += 1
            continue
        out.key_dates.append(VerifiedDate(kind, at, span))

    if isinstance(extraction, OutcomeExtraction):
        for decision in extraction.decisions:
            span = _checked(locator, decision.span, contains_words(decision.span, decision.text))
            if span is None:
                out.dropped += 1
                continue
            decided_by = _optional_name(decision.decided_by, decision.span)
            out.decisions.append(VerifiedDecision(decision.text.strip(), decided_by, span))
        for item in extraction.action_items:
            span = _checked(locator, item.span, contains_words(item.span, item.text))
            if span is None:
                out.dropped += 1
                continue
            due = parse_iso_date(item.due)
            if due is not None and not contains_date(item.span, due):
                due = None
            status = "done" if item.status.strip().lower() == "done" else "open"
            owner = _optional_name(item.owner, item.span)
            out.action_items.append(VerifiedActionItem(item.text.strip(), owner, due, status, span))
    return out


def _checked(locator: EvidenceLocator, span: str, value_ok: bool) -> tuple[int, int] | None:
    if not value_ok:
        return None
    return locator.locate(span)


def _optional_name(name: str | None, span: str) -> str | None:
    """An owner/decider is kept only when the evidence names them."""
    if name and name.strip() and contains_value(span, name):
        return name.strip()
    return None
