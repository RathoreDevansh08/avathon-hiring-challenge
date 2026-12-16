"""Compile `SearchFilters` + `AccessContext` into SQLAlchemy expressions (spec/SPEC-retrieval.md).

Pure: builds expressions only, never touches a connection. Every value is a bound parameter; no
SQL text is ever assembled from user input. The ACL clause is always the first clause, so callers
that `and_(*compiled.doc_clauses)` get `access_item_ids && :ctx_items` ahead of everything else.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from uuid import UUID

from sqlalchemy import ColumnElement, and_, exists, false, or_, select, true

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import DateKind, SubType
from knowledge_assistant.retrieval.models import AttrKey, DateFilter, PersonFilter, SearchFilters
from knowledge_assistant.retrieval.schema import chunks, doc_dates, doc_people, documents


@dataclass(frozen=True)
class AttributeSpec:
    """Where an allow-listed attribute key lives: the sub_types carrying it and its jsonb key."""

    sub_types: frozenset[SubType]
    json_key: str
    is_array: bool = False


GITHUB_TYPES = frozenset({SubType.GITHUB_ISSUE, SubType.GITHUB_PR})

# DATA-MODEL §2 "Type-specific attributes". The key set must equal `AttrKey` (unit-tested).
ATTRIBUTE_SPECS: dict[AttrKey, AttributeSpec] = {
    "contract.status": AttributeSpec(frozenset({SubType.CONTRACT}), "status"),
    "contract.contract_type": AttributeSpec(frozenset({SubType.CONTRACT}), "contract_type"),
    "contract.counterparty": AttributeSpec(frozenset({SubType.CONTRACT}), "counterparty"),
    "sop.status": AttributeSpec(frozenset({SubType.SOP}), "status"),
    "sop.process_area": AttributeSpec(frozenset({SubType.SOP}), "process_area"),
    "report.report_type": AttributeSpec(frozenset({SubType.REPORT}), "report_type"),
    "design_doc.status": AttributeSpec(frozenset({SubType.DESIGN_DOC}), "status"),
    "github.state": AttributeSpec(GITHUB_TYPES, "state"),
    "github.labels": AttributeSpec(GITHUB_TYPES, "labels", is_array=True),
    "github.repo": AttributeSpec(GITHUB_TYPES | {SubType.GITHUB_README}, "repo"),
    "confluence.space": AttributeSpec(frozenset({SubType.CONFLUENCE_PAGE}), "space"),
    "confluence.labels": AttributeSpec(
        frozenset({SubType.CONFLUENCE_PAGE}), "labels", is_array=True
    ),
}

# Date kinds that are columns on `documents` (btree-indexed); every other kind lives in doc_dates.
_DOCUMENT_DATE_COLUMNS = {
    DateKind.EVENT: documents.c.event_at,
    DateKind.CREATED: documents.c.created_at,
    DateKind.UPDATED: documents.c.updated_at,
}


@dataclass(frozen=True)
class CompiledFilters:
    """`doc_clauses` apply to `docs.documents`; `chunk_clauses` apply to `docs.chunks` rows."""

    doc_clauses: tuple[ColumnElement[bool], ...]
    chunk_clauses: tuple[ColumnElement[bool], ...]

    def doc_where(self) -> ColumnElement[bool]:
        return and_(*self.doc_clauses)

    def chunk_where(self) -> ColumnElement[bool]:
        """Clauses for a chunk query that joins `chunks` to `documents`."""
        return and_(*self.doc_clauses, *self.chunk_clauses)


def acl_clause(ctx: AccessContext, *, session_id: UUID | None = None) -> ColumnElement[bool]:
    """`access_item_ids && :ctx_items`, or the caller's own uploads in the given session."""
    shared: ColumnElement[bool] = documents.c.access_item_ids.overlap(sorted(ctx.access_item_ids))
    if session_id is None:
        return shared
    own_upload = and_(
        documents.c.owner_user_id == ctx.user_id,
        documents.c.session_id == session_id,
    )
    return or_(shared, own_upload)


def day_bounds(from_: date | None, to: date | None) -> tuple[datetime | None, datetime | None]:
    """Inclusive date range -> half-open UTC datetime range `[start, end)`."""
    start = datetime.combine(from_, time.min, tzinfo=UTC) if from_ else None
    end = datetime.combine(to + timedelta(days=1), time.min, tzinfo=UTC) if to else None
    return start, end


def compile_filters(
    filters: SearchFilters,
    ctx: AccessContext,
    *,
    related_doc_ids: Sequence[str] | None = None,
) -> CompiledFilters:
    """All filters as AND-ed clauses, ACL first.

    `related_doc_ids` is the doc-id set the `related_docs` graph template returned for
    `filters.related` (resolved by the caller, since it needs Neo4j). Passing `None` while
    `filters.related` is set is a programming error.
    """
    if filters.related is not None and related_doc_ids is None:
        raise ValueError("filters.related must be resolved to doc ids before compiling")

    clauses: list[ColumnElement[bool]] = [acl_clause(ctx, session_id=filters.session_id)]
    clauses.extend(_scope_clauses(filters, ctx))
    clauses.extend(_person_clause(p) for p in filters.people)
    clauses.extend(_date_clause(d) for d in filters.dates)
    clauses.extend(_in_clauses(filters))
    clauses.extend(_attribute_clause(key, value) for key, value in filters.attributes.items())
    if filters.latest_only:
        clauses.append(documents.c.is_latest.is_(True))
    if filters.doc_ids:
        clauses.append(documents.c.doc_id.in_(sorted(set(filters.doc_ids))))
    if related_doc_ids is not None:
        clauses.append(documents.c.doc_id.in_(sorted(set(related_doc_ids))))

    chunk_clauses: list[ColumnElement[bool]] = []
    if filters.speakers:
        chunk_clauses.append(chunks.c.speakers.overlap(sorted(set(filters.speakers))))
    return CompiledFilters(tuple(clauses), tuple(chunk_clauses))


def speakers_exist_clause(speakers: Sequence[str]) -> ColumnElement[bool]:
    """Doc-level form of the speaker filter, for queries that do not scan chunks."""
    if not speakers:
        return true()
    return exists(
        select(chunks.c.chunk_id).where(
            chunks.c.doc_id == documents.c.doc_id,
            chunks.c.speakers.overlap(sorted(set(speakers))),
        )
    )


def _scope_clauses(filters: SearchFilters, ctx: AccessContext) -> list[ColumnElement[bool]]:
    if filters.scope == "team":
        if not ctx.team_ids:
            return [false()]
        return [documents.c.owning_team.in_(sorted(ctx.team_ids))]
    if filters.scope == "personal":
        return [documents.c.person_ids.contains([ctx.person_id])]
    return []


def _person_clause(person: PersonFilter) -> ColumnElement[bool]:
    in_any_role = documents.c.person_ids.contains([person.person_id])
    if not person.roles:
        return in_any_role
    # An alias, so the EXISTS still has a FROM when the outer query itself selects doc_people.
    dp = doc_people.alias("dp_filter")
    with_role = exists(
        select(dp.c.doc_id).where(
            dp.c.doc_id == documents.c.doc_id,
            dp.c.person_id == person.person_id,
            dp.c.role.in_(sorted(str(r) for r in person.roles)),
        )
    )
    # The array predicate is implied by the EXISTS but lets the GIN index prune first.
    return and_(in_any_role, with_role)


def _date_clause(date_filter: DateFilter) -> ColumnElement[bool]:
    start, end = day_bounds(date_filter.from_, date_filter.to)
    column = _DOCUMENT_DATE_COLUMNS.get(date_filter.kind)
    if column is not None:
        bounds: list[ColumnElement[bool]] = []
        if start is not None:
            bounds.append(column >= start)
        if end is not None:
            bounds.append(column < end)
        return and_(true(), *bounds)
    conditions: list[ColumnElement[bool]] = [
        doc_dates.c.doc_id == documents.c.doc_id,
        doc_dates.c.kind == str(date_filter.kind),
    ]
    if start is not None:
        conditions.append(doc_dates.c.at >= start)
    if end is not None:
        conditions.append(doc_dates.c.at < end)
    return exists(select(doc_dates.c.doc_id).where(*conditions))


def _in_clauses(filters: SearchFilters) -> list[ColumnElement[bool]]:
    out: list[ColumnElement[bool]] = []
    simple = (
        (documents.c.format, filters.formats),
        (documents.c.category, filters.categories),
        (documents.c.sub_type, filters.sub_types),
        (documents.c.source_system, filters.source_systems),
        (documents.c.container_id, filters.containers),
        (documents.c.owning_team, filters.teams),
        (documents.c.sensitivity, filters.sensitivity),
    )
    for column, values in simple:
        if values:
            out.append(column.in_(sorted({str(v) for v in values})))
    # Multi-select facets: a doc matches when it has any of the selected topics / entities.
    if filters.topics:
        out.append(documents.c.topic_ids.overlap(sorted(set(filters.topics))))
    if filters.entities:
        out.append(documents.c.entity_ids.overlap(sorted(set(filters.entities))))
    return out


def attribute_documents(key: AttrKey, value: str | list[str]) -> list[dict[str, object]]:
    """The jsonb documents to test with `attributes @> doc`; any of them matching is a match."""
    spec = ATTRIBUTE_SPECS[key]
    values = [value] if isinstance(value, str) else list(value)
    if spec.is_array:
        return [{spec.json_key: [v]} for v in values]
    return [{spec.json_key: v} for v in values]


def _attribute_clause(key: AttrKey, value: str | list[str]) -> ColumnElement[bool]:
    spec = ATTRIBUTE_SPECS[key]
    candidates = attribute_documents(key, value)
    if not candidates:
        return false()
    containment = or_(*(documents.c.attributes.contains(doc) for doc in candidates))
    return and_(
        documents.c.sub_type.in_(sorted(str(t) for t in spec.sub_types)),
        containment,
    )
