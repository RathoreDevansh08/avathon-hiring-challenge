"""Document-to-document links (DATA-MODEL §5). Pure functions over Postgres-derived facts.

The full link set is recomputed from Postgres (documents, doc_mentions, doc embeddings) after
each run and applied as a diff, so a link whose target arrives in a later run still appears and
the Neo4j projection stays derivable from PG.

- System: REFERENCES (`references`), ATTACHED (`attachments`), SUPERSEDES (`supersedes`),
  CLOSES (PR `closes_issues`), REPLY_TO / IN_THREAD (`thread_id`).
- Derived: NEXT_IN_SERIES (`series_id` + `occurrence_no`), SIMILAR_TO (doc embedding).
- Extracted: resolved doc mentions, typed by the (source, target) category rule, or FOLLOWS_UP
  when the mention carries a follow-up cue and points to an earlier doc.
"""

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

from knowledge_assistant.ingestion.extraction import normalize
from knowledge_assistant.ingestion.models import LinkRow, MentionRow
from knowledge_assistant.sample_data import CATEGORY_OF, Category, LinkType, Provenance, SubType

SIMILARITY_THRESHOLD = 0.85
SIMILAR_TOP_K = 3
WORKS_ON_MIN_DOCS = 2
MIN_TITLE_MATCH_CHARS = 8

_DOC_ID = re.compile(r"\b[A-Z]{3}-[A-Z]{3}-\d{3}\b")
_ISSUE_REF = re.compile(r"#(\d+)\b")
_PR_WORDS = re.compile(r"\b(pr|pull request|merge request)\b", re.IGNORECASE)

# Words in a mention that name the target's type ("the Voltix contract", "billing design doc").
_TYPE_WORDS: dict[SubType, re.Pattern[str]] = {
    SubType.CONTRACT: re.compile(r"\b(contract|agreement|msa|sow|nda|license)\b"),
    SubType.SOP: re.compile(r"\b(sop|procedure|runbook|playbook)\b"),
    SubType.REPORT: re.compile(r"\breport\b"),
    SubType.DESIGN_DOC: re.compile(r"\b(design|rfc|architecture)\b"),
    SubType.GITHUB_README: re.compile(r"\breadme\b"),
    SubType.GITHUB_ISSUE: re.compile(r"\bissue\b"),
    SubType.GITHUB_PR: re.compile(r"\b(pr|pull request)\b"),
    SubType.CONFLUENCE_PAGE: re.compile(r"\b(confluence|wiki) page\b"),
    SubType.SHAREPOINT_DOC: re.compile(r"\bsharepoint\b"),
    SubType.MEETING: re.compile(r"\b(meeting|sync|standup|review call)\b"),
    SubType.EMAIL_THREAD: re.compile(r"\b(email|mail)\b"),
    SubType.TEAMS_THREAD: re.compile(r"\b(thread|channel|teams)\b"),
}


@dataclass(frozen=True)
class DocInfo:
    doc_id: str
    sub_type: SubType
    title: str
    event_at: datetime
    thread_id: str | None = None
    series_id: str | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)
    entity_ids: tuple[str, ...] = ()
    session_id: UUID | None = None
    supersedes: str | None = None
    reference_ids: tuple[str, ...] = ()
    attachment_ids: tuple[str, ...] = ()

    @property
    def category(self) -> Category:
        return CATEGORY_OF[self.sub_type]

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "DocInfo":
        return cls(
            doc_id=row["doc_id"],
            sub_type=SubType(row["sub_type"]),
            title=row["title"],
            event_at=row["event_at"],
            thread_id=row.get("thread_id"),
            series_id=row.get("series_id"),
            attributes=row.get("attributes") or {},
            entity_ids=tuple(row.get("entity_ids") or ()),
            session_id=row.get("session_id"),
            supersedes=row.get("supersedes"),
            reference_ids=tuple(row.get("reference_ids") or ()),
            attachment_ids=tuple(row.get("attachment_ids") or ()),
        )


def mention_link_type(
    src: SubType,
    dst: SubType,
    *,
    follow_up: bool = False,
    src_at: datetime | None = None,
    dst_at: datetime | None = None,
) -> LinkType:
    """The type-pair rule (no LLM): collaboration -> enterprise/knowledge is DISCUSSES,
    knowledge -> enterprise is IMPLEMENTS, anything else REFERENCES; a follow-up cue pointing
    to an earlier doc makes it FOLLOWS_UP."""
    if follow_up and src_at is not None and dst_at is not None and dst_at <= src_at:
        return LinkType.FOLLOWS_UP
    src_cat, dst_cat = CATEGORY_OF[src], CATEGORY_OF[dst]
    if src_cat is Category.COLLABORATION and dst_cat in {Category.ENTERPRISE, Category.KNOWLEDGE}:
        return LinkType.DISCUSSES
    if src_cat is Category.KNOWLEDGE and dst_cat is Category.ENTERPRISE:
        return LinkType.IMPLEMENTS
    return LinkType.REFERENCES


# --- system + derived links ------------------------------------------------------------------


def _link(src: str, dst: str, type_: LinkType, source: Provenance, **kw: Any) -> LinkRow:
    return LinkRow(src, dst, type_.value, source.value, **kw)


def system_links(doc: DocInfo, docs: Mapping[str, DocInfo]) -> list[LinkRow]:
    links: list[LinkRow] = []
    for ref in doc.reference_ids:
        if ref in docs and ref != doc.doc_id:
            links.append(_link(doc.doc_id, ref, LinkType.REFERENCES, Provenance.SYSTEM))
    for attachment in doc.attachment_ids:
        if attachment in docs and attachment != doc.doc_id:
            links.append(_link(doc.doc_id, attachment, LinkType.ATTACHED, Provenance.SYSTEM))
    if doc.supersedes and doc.supersedes in docs and doc.supersedes != doc.doc_id:
        links.append(_link(doc.doc_id, doc.supersedes, LinkType.SUPERSEDES, Provenance.SYSTEM))
    if doc.sub_type is SubType.GITHUB_PR:
        repo = doc.attributes.get("repo")
        for number in doc.attributes.get("closes_issues") or []:
            target = find_repo_item(docs.values(), repo, int(number), SubType.GITHUB_ISSUE)
            if target is not None:
                links.append(_link(doc.doc_id, target, LinkType.CLOSES, Provenance.SYSTEM))
    return links


def find_repo_item(
    docs: Iterable[DocInfo], repo: Any, number: int, sub_type: SubType
) -> str | None:
    for doc in docs:
        if (
            doc.sub_type is sub_type
            and doc.attributes.get("repo") == repo
            and doc.attributes.get("number") == number
        ):
            return doc.doc_id
    return None


def thread_links(docs: Iterable[DocInfo]) -> list[LinkRow]:
    """Each later doc in a thread REPLY_TO its predecessor and IN_THREAD the thread's first doc."""
    links: list[LinkRow] = []
    for members in _group(docs, lambda d: d.thread_id).values():
        ordered = sorted(members, key=lambda d: (d.event_at, d.doc_id))
        root = ordered[0]
        for previous, current in zip(ordered, ordered[1:], strict=False):
            links.append(
                _link(current.doc_id, previous.doc_id, LinkType.REPLY_TO, Provenance.SYSTEM)
            )
            links.append(_link(current.doc_id, root.doc_id, LinkType.IN_THREAD, Provenance.SYSTEM))
    return links


def series_links(docs: Iterable[DocInfo]) -> list[LinkRow]:
    """Meeting n -> meeting n+1 within a series, ordered by occurrence_no then event_at."""
    links: list[LinkRow] = []
    meetings = (d for d in docs if d.sub_type is SubType.MEETING)
    for members in _group(meetings, lambda d: d.series_id).values():
        ordered = sorted(
            members,
            key=lambda d: (int(d.attributes.get("occurrence_no") or 0), d.event_at, d.doc_id),
        )
        for current, following in zip(ordered, ordered[1:], strict=False):
            links.append(
                _link(current.doc_id, following.doc_id, LinkType.NEXT_IN_SERIES, Provenance.DERIVED)
            )
    return links


def similarity_links(
    pairs: Iterable[tuple[str, str, float]],
    *,
    threshold: float = SIMILARITY_THRESHOLD,
    top_k: int = SIMILAR_TOP_K,
) -> list[LinkRow]:
    """Top-k neighbours per doc with cosine >= threshold (pairs: src, dst, cosine)."""
    by_src: dict[str, list[tuple[str, float]]] = {}
    for src, dst, score in pairs:
        if src != dst and score >= threshold:
            by_src.setdefault(src, []).append((dst, score))
    links: list[LinkRow] = []
    for src, neighbours in by_src.items():
        for dst, score in sorted(neighbours, key=lambda n: (-n[1], n[0]))[:top_k]:
            links.append(
                _link(src, dst, LinkType.SIMILAR_TO, Provenance.DERIVED, confidence=round(score, 4))
            )
    return links


def _group[T](items: Iterable[T], key_of: Callable[[T], str | None]) -> dict[str, list[T]]:
    groups: dict[str, list[T]] = {}
    for item in items:
        group_key = key_of(item)
        if group_key:
            groups.setdefault(group_key, []).append(item)
    return {k: v for k, v in groups.items() if len(v) > 1}


# --- mention resolution ----------------------------------------------------------------------


@dataclass(frozen=True)
class MentionTarget:
    doc_id: str
    confidence: float


class DocMatcher:
    """Resolves a doc mention ("ENT-CON-003", "#37", a title, "the Voltix contract") to a doc.

    Order: doc id, `#n` in the source repo, title match, entity + type words, then (optionally)
    title embedding similarity >= 0.85.
    """

    def __init__(
        self,
        docs: Sequence[DocInfo],
        *,
        entities_in: Callable[[str], set[str]],
        similar_title: Callable[[str], tuple[str, float] | None] | None = None,
    ) -> None:
        self._docs = {d.doc_id: d for d in docs}
        self._entities_in = entities_in
        self._similar_title = similar_title
        self._titles = [(normalize(d.title).strip(" .:"), d) for d in docs if d.title.strip()]

    def match(self, mention: str, src: DocInfo) -> MentionTarget | None:
        for candidate_id in _DOC_ID.findall(mention):
            if candidate_id in self._docs and candidate_id != src.doc_id:
                return MentionTarget(candidate_id, 1.0)

        repo = src.attributes.get("repo")
        issue_ref = _ISSUE_REF.search(mention)
        if issue_ref and repo:
            number = int(issue_ref.group(1))
            order = (SubType.GITHUB_PR, SubType.GITHUB_ISSUE)
            if not _PR_WORDS.search(mention):
                order = (SubType.GITHUB_ISSUE, SubType.GITHUB_PR)
            for sub_type in order:
                target = find_repo_item(self._visible(src), repo, number, sub_type)
                if target is not None and target != src.doc_id:
                    return MentionTarget(target, 0.95)

        found = self._by_title(normalize(mention).strip(" .:\"'"), src)
        if found is not None:
            return found
        found = self._by_entity_and_type(mention, src)
        if found is not None:
            return found
        if self._similar_title is not None:
            hit = self._similar_title(mention)
            if hit is not None and hit[0] in self._docs and hit[0] != src.doc_id:
                return MentionTarget(hit[0], round(hit[1], 4))
        return None

    def _visible(self, src: DocInfo) -> list[DocInfo]:
        return [
            d for d in self._docs.values() if d.session_id is None or d.session_id == src.session_id
        ]

    def _by_title(self, needle: str, src: DocInfo) -> MentionTarget | None:
        if len(needle) < MIN_TITLE_MATCH_CHARS:
            return None
        best: tuple[int, DocInfo] | None = None
        for title, doc in self._titles:
            if doc.doc_id == src.doc_id or not _visible_to(doc, src):
                continue
            if title == needle:
                return MentionTarget(doc.doc_id, 0.95)
            if len(title) >= MIN_TITLE_MATCH_CHARS and (title in needle or needle in title):
                overlap = min(len(title), len(needle))
                if (
                    best is None
                    or overlap > best[0]
                    or (overlap == best[0] and doc.event_at > best[1].event_at)
                ):
                    best = (overlap, doc)
        return MentionTarget(best[1].doc_id, 0.85) if best else None

    def _by_entity_and_type(self, mention: str, src: DocInfo) -> MentionTarget | None:
        lowered = mention.lower()
        sub_types = {st for st, pattern in _TYPE_WORDS.items() if pattern.search(lowered)}
        entities = self._entities_in(mention)
        if not sub_types or not entities:
            return None
        candidates = [
            d
            for d in self._docs.values()
            if d.sub_type in sub_types
            and d.doc_id != src.doc_id
            and _visible_to(d, src)
            and entities & set(d.entity_ids)
        ]
        if not candidates:
            return None
        earlier = [d for d in candidates if d.event_at <= src.event_at]
        pool = earlier or candidates
        best = max(pool, key=lambda d: (len(entities & set(d.entity_ids)), d.event_at, d.doc_id))
        return MentionTarget(best.doc_id, 0.75)


def _visible_to(target: DocInfo, src: DocInfo) -> bool:
    return target.session_id is None or target.session_id == src.session_id


def mention_links(
    src: DocInfo, mentions: Sequence[MentionRow], matcher: DocMatcher, docs: Mapping[str, DocInfo]
) -> list[LinkRow]:
    links: dict[tuple[str, str], LinkRow] = {}
    for mention in mentions:
        target = matcher.match(mention.text, src)
        if target is None:
            continue
        dst = docs[target.doc_id]
        link_type = mention_link_type(
            src.sub_type,
            dst.sub_type,
            follow_up=mention.follow_up,
            src_at=src.event_at,
            dst_at=dst.event_at,
        )
        key = (dst.doc_id, link_type.value)
        if key not in links or links[key].confidence < target.confidence:
            links[key] = _link(
                src.doc_id,
                dst.doc_id,
                link_type,
                Provenance.EXTRACTED,
                confidence=target.confidence,
                evidence=mention.text[:500],
            )
    return list(links.values())


# --- the whole set + diff --------------------------------------------------------------------


def compute_links(
    docs: Sequence[DocInfo],
    mentions_by_doc: Mapping[str, Sequence[MentionRow]],
    similar_pairs: Iterable[tuple[str, str, float]],
    matcher: DocMatcher,
) -> list[LinkRow]:
    """Every doc link the corpus implies. System links win over derived/extracted duplicates."""
    by_id = {d.doc_id: d for d in docs}
    links: dict[tuple[str, str, str], LinkRow] = {}

    def add(rows: Iterable[LinkRow]) -> None:
        for row in rows:
            links.setdefault(row.key, row)

    for doc in docs:
        add(system_links(doc, by_id))
    add(thread_links(docs))
    add(series_links(docs))
    for doc in docs:
        add(mention_links(doc, mentions_by_doc.get(doc.doc_id, ()), matcher, by_id))
    corpus = {d.doc_id for d in docs if d.session_id is None}
    add(link for link in similarity_links(similar_pairs) if link.dst_doc_id in corpus)
    return sorted(links.values(), key=lambda link: link.key)


def diff_links(
    current: Iterable[LinkRow], desired: Iterable[LinkRow]
) -> tuple[list[LinkRow], list[LinkRow]]:
    """(removed, upserted): rows to delete and rows to insert or update."""
    now = {link.key: link for link in current}
    want = {link.key: link for link in desired}
    removed = [link for k, link in now.items() if k not in want]
    upserted = [
        link for k, link in want.items() if k not in now or _payload(now[k]) != _payload(link)
    ]
    return removed, upserted


def _payload(link: LinkRow) -> tuple[str, float, str | None]:
    # confidence is stored as `real` (float32), so compare at 3 decimals
    return (link.source, round(link.confidence, 3), link.evidence)


def works_on(
    person_project_docs: Iterable[tuple[str, str, str]], *, min_docs: int = WORKS_ON_MIN_DOCS
) -> list[tuple[str, str, int]]:
    """(person, project, weight) for people with a role on >= min_docs docs about the project.

    Input rows: (person_id, project entity_id, doc_id).
    """
    docs: dict[tuple[str, str], set[str]] = {}
    for person_id, project_id, doc_id in person_project_docs:
        docs.setdefault((person_id, project_id), set()).add(doc_id)
    return sorted(
        (person, project, len(ids))
        for (person, project), ids in docs.items()
        if len(ids) >= min_docs
    )
