"""Graph templates (spec/DATA-MODEL.md §9): validated params -> fixed Cypher -> GraphResult.

`GraphRunner` is the only place that talks to Neo4j. `GraphTemplates` validates parameters,
picks a fixed query from `cypher.py`, and turns records into doc ids, paths and rows.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, LiteralString

from neo4j import READ_ACCESS, Driver, Query
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import LinkType, Role, SubType
from knowledge_assistant.retrieval import cypher
from knowledge_assistant.retrieval.filters import day_bounds
from knowledge_assistant.retrieval.models import (
    GraphPath,
    GraphResult,
    RetrievalError,
    TemplateId,
)
from knowledge_assistant.retrieval.scoring import (
    SHARED_ENTITY,
    SHARED_TOPIC,
    SUPERNODE_DEGREE,
    edge_weight,
    expansion_score,
    format_path,
    path_weight,
)

GRAPH_TIMEOUT_S = 2.0
PER_NODE_LIMIT = 25
PER_HOP_LIMIT = 200
RESULT_LIMIT = 50
ALL_LINK_TYPES: tuple[str, ...] = tuple(str(t) for t in LinkType)
# Entity-role weights for entity/person anchored rankings.
_MENTION_WEIGHT = 0.6


class GraphRunner:
    """Runs one fixed Cypher query in a read transaction with a hard timeout."""

    def __init__(self, driver: Driver, *, timeout_s: float = GRAPH_TIMEOUT_S) -> None:
        self._driver = driver
        self._timeout_s = timeout_s

    def run(self, query: LiteralString, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        try:
            with self._driver.session(default_access_mode=READ_ACCESS) as session:
                result = session.run(Query(query, timeout=self._timeout_s), dict(params))
                return [{k: to_native(v) for k, v in record.data().items()} for record in result]
        except (Neo4jError, DriverError) as exc:
            raise RetrievalError(f"graph query failed: {type(exc).__name__}") from exc


Runner = Callable[[LiteralString, Mapping[str, Any]], list[dict[str, Any]]]


def to_native(value: Any) -> Any:
    """neo4j temporal values -> stdlib; lists recursively."""
    if isinstance(value, list):
        return [to_native(v) for v in value]
    native = getattr(value, "to_native", None)
    if callable(native):
        return native()
    return value


# --- parameter models (one per template) ---------------------------------------------------


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class RelatedDocsParams(_Params):
    doc_id: str
    link_types: list[LinkType] = Field(default_factory=list)
    hops: int = Field(default=1, ge=1, le=3)
    sub_types: list[SubType] = Field(default_factory=list)


class _DateRange(_Params):
    date_from: date | None = Field(default=None, alias="from")
    date_to: date | None = Field(default=None, alias="to")


class DocsByEntityParams(_DateRange):
    entity_ids: list[str] = Field(min_length=1)
    roles: list[str] = Field(default_factory=list)  # subject | party | counterparty | mentioned
    sub_types: list[SubType] = Field(default_factory=list)


class DocsByPersonParams(_DateRange):
    person_id: str
    roles: list[Role] = Field(default_factory=list)
    sub_types: list[SubType] = Field(default_factory=list)


class PeopleForParams(_Params):
    entity_id: str | None = None
    doc_id: str | None = None


class DecisionsParams(_DateRange):
    entity_ids: list[str] = Field(default_factory=list)
    containers: list[str] = Field(default_factory=list)
    container: str | None = None


class ActionItemsParams(_Params):
    owner: str | None = None
    status: str | None = None
    due_from: date | None = None
    due_to: date | None = None
    entity_ids: list[str] = Field(default_factory=list)


class DocParams(_Params):
    doc_id: str


class TimelineParams(_DateRange):
    entity_id: str


# --- pure helpers ---------------------------------------------------------------------------


def rel_types_for_roles(roles: Sequence[Role]) -> tuple[list[str], list[str]]:
    """Roles -> (Person-Document relationship types, SENT_TO kinds). [] roles = every role."""
    chosen = list(roles) or list(cypher.ROLE_RELATIONSHIPS)
    rels = sorted({cypher.ROLE_RELATIONSHIPS[r] for r in chosen})
    kinds = sorted(
        {"to" for r in chosen if r == Role.RECIPIENT} | {"cc" for r in chosen if r == Role.CC}
    )
    return rels, kinds


def role_for_relationship(rel: str, kind: str = "") -> str:
    """Inverse of ROLE_RELATIONSHIPS (SENT_TO splits on `kind`)."""
    if rel == "SENT_TO":
        return str(Role.CC) if kind == "cc" else str(Role.RECIPIENT)
    for role, rel_type in cypher.ROLE_RELATIONSHIPS.items():
        if rel_type == rel:
            return str(role)
    return rel.lower()


def path_from_record(nodes: Sequence[Any], rels: Sequence[Sequence[Any]]) -> str:
    """Records carry `path_nodes` names and `path_rels` as `[type, start-node name]`."""
    names = [str(n) for n in nodes]
    steps = [
        (str(rel[0]), str(rel[1]) == names[i]) for i, rel in enumerate(rels) if i < len(names) - 1
    ]
    return format_path(names, steps) if names else ""


@dataclass
class _Reached:
    hops: int
    weight: float
    nodes: list[str]
    rels: list[tuple[str, bool]]
    weights: list[float]


def utc_bounds(date_from: date | None, date_to: date | None) -> dict[str, datetime | None]:
    start, end = day_bounds(date_from, date_to)
    return {"date_from": start, "date_to": end}


# --- templates ------------------------------------------------------------------------------


class GraphTemplates:
    def __init__(self, run: Runner, *, clock: Callable[[], float] = time.perf_counter) -> None:
        self._run = run
        self._clock = clock

    def query(
        self, template: TemplateId, params: Mapping[str, Any], ctx: AccessContext
    ) -> GraphResult:
        started = self._clock()
        try:
            result = self._dispatch(template, params, ctx)
        except ValidationError as exc:
            raise ValueError(f"invalid parameters for graph template {template!r}") from exc
        result.latency_ms = (self._clock() - started) * 1000.0
        return result

    def _dispatch(
        self, template: TemplateId, params: Mapping[str, Any], ctx: AccessContext
    ) -> GraphResult:
        match template:
            case "related_docs":
                return self.related_docs(RelatedDocsParams.model_validate(params), ctx)
            case "docs_by_entity":
                return self.docs_by_entity(DocsByEntityParams.model_validate(params), ctx)
            case "docs_by_person":
                return self.docs_by_person(DocsByPersonParams.model_validate(params), ctx)
            case "people_for":
                return self.people_for(PeopleForParams.model_validate(params), ctx)
            case "decisions":
                return self.decisions(DecisionsParams.model_validate(params), ctx)
            case "action_items":
                return self.action_items(ActionItemsParams.model_validate(params), ctx)
            case "thread_or_series":
                return self.thread_or_series(DocParams.model_validate(params), ctx)
            case "timeline":
                return self.timeline(TimelineParams.model_validate(params), ctx)
            case "version_chain":
                return self.version_chain(DocParams.model_validate(params), ctx)
        raise ValueError(f"unknown graph template {template!r}")

    # related_docs + expansion ---------------------------------------------------------------

    def related_docs(self, p: RelatedDocsParams, ctx: AccessContext) -> GraphResult:
        reached = self.walk(
            [p.doc_id],
            ctx,
            hops=p.hops,
            link_types=[str(t) for t in p.link_types] or list(ALL_LINK_TYPES),
            shared=False,
        )
        wanted = {str(t) for t in p.sub_types}
        paths = [
            GraphPath(
                doc_id=doc_id,
                path=format_path(r.nodes, r.rels),
                hops=r.hops,
                score=expansion_score(1.0, r.hops, r.weight),
            )
            for doc_id, (r, sub_type) in reached.items()
            if not wanted or sub_type in wanted
        ]
        paths.sort(key=lambda g: (-g.score, g.hops, g.doc_id))
        return GraphResult(template="related_docs", doc_ids=[g.doc_id for g in paths], paths=paths)

    def walk(
        self,
        seeds: Sequence[str],
        ctx: AccessContext,
        *,
        hops: int,
        link_types: Sequence[str],
        shared: bool,
    ) -> dict[str, tuple[_Reached, str]]:
        """Breadth-first walk from `seeds`, one bounded Cypher query per hop.

        Each hop only expands from docs that already passed the ACL, and only into docs that
        pass it, so every Document on every returned path is visible to `ctx`.
        Returns doc_id -> (best path, sub_type), excluding the seeds.
        """
        acl = sorted(ctx.access_item_ids)
        best: dict[str, tuple[_Reached, str]] = {}
        frontier: dict[str, _Reached] = {s: _Reached(0, 1.0, [s], [], []) for s in seeds}
        for hop in range(1, hops + 1):
            if not frontier:
                break
            base = {
                "frontier": sorted(frontier),
                "acl": acl,
                "per_node": PER_NODE_LIMIT,
                "per_hop": PER_HOP_LIMIT,
            }
            steps: list[tuple[str, str, str, str, bool, float]] = []
            for rec in self._run(cypher.EXPAND_LINKS, {**base, "link_types": list(link_types)}):
                rel = str(rec["rel"])
                steps.append(
                    (
                        str(rec["src"]),
                        str(rec["dst"]),
                        str(rec["sub_type"]),
                        rel,
                        bool(rec["forward"]),
                        edge_weight(rel),
                    )
                )
            if shared:
                shared_params = {**base, "max_degree": SUPERNODE_DEGREE}
                for rec in self._run(cypher.EXPAND_SHARED, shared_params):
                    kind = SHARED_TOPIC if rec["is_topic"] else SHARED_ENTITY
                    weight = edge_weight(kind, topic_degree=int(rec["degree"] or 0))
                    label = f"{rec['via']}:{rec['through']}"
                    steps.append(
                        (
                            str(rec["src"]),
                            str(rec["dst"]),
                            str(rec["sub_type"]),
                            label,
                            True,
                            weight,
                        )
                    )
            next_frontier: dict[str, _Reached] = {}
            for src, dst, sub_type, rel, forward, weight in steps:
                if dst in seeds or src not in frontier:
                    continue
                origin = frontier[src]
                weights = [*origin.weights, weight]
                cand = _Reached(
                    hop,
                    path_weight(weights),
                    [*origin.nodes, dst],
                    [*origin.rels, (rel, forward)],
                    weights,
                )
                known = best.get(dst)
                if known is None or _better(cand, known[0]):
                    best[dst] = (cand, sub_type)
                    if known is None:
                        next_frontier[dst] = cand
            frontier = next_frontier
        return best

    # anchored doc lists ----------------------------------------------------------------------

    def docs_by_entity(self, p: DocsByEntityParams, ctx: AccessContext) -> GraphResult:
        records = self._run(
            cypher.DOCS_BY_ENTITY,
            {
                "entity_ids": p.entity_ids,
                "roles": p.roles,
                "sub_types": [str(s) for s in p.sub_types],
                "acl": sorted(ctx.access_item_ids),
                "limit": RESULT_LIMIT,
                **utc_bounds(p.date_from, p.date_to),
            },
        )
        return self._anchored("docs_by_entity", records, forward=False)

    def docs_by_person(self, p: DocsByPersonParams, ctx: AccessContext) -> GraphResult:
        rel_types, kinds = rel_types_for_roles(p.roles)
        records = self._run(
            cypher.DOCS_BY_PERSON,
            {
                "person_id": p.person_id,
                "rel_types": rel_types,
                "sent_to_kinds": kinds or ["to", "cc"],
                "sub_types": [str(s) for s in p.sub_types],
                "acl": sorted(ctx.access_item_ids),
                "limit": RESULT_LIMIT,
                **utc_bounds(p.date_from, p.date_to),
            },
        )
        return self._anchored("docs_by_person", records, forward=None)

    def docs_in_container(self, container_id: str, ctx: AccessContext) -> GraphResult:
        records = self._run(
            cypher.DOCS_IN_CONTAINER,
            {
                "container_id": container_id,
                "acl": sorted(ctx.access_item_ids),
                "limit": RESULT_LIMIT,
            },
        )
        return self._anchored("docs_by_entity", records, forward=False)

    def timeline(self, p: TimelineParams, ctx: AccessContext) -> GraphResult:
        records = self._run(
            cypher.TIMELINE,
            {
                "entity_ids": [p.entity_id],
                "acl": sorted(ctx.access_item_ids),
                "limit": RESULT_LIMIT,
                **utc_bounds(p.date_from, p.date_to),
            },
        )
        result = self._anchored("timeline", records, forward=False, keep_order=True)
        result.rows = [_doc_row(r) for r in records]
        return result

    def _anchored(
        self,
        template: TemplateId,
        records: Sequence[Mapping[str, Any]],
        *,
        forward: bool | None,
        keep_order: bool = False,
    ) -> GraphResult:
        """One-hop anchor -> doc records into ranked paths. Duplicate docs keep the best edge."""
        best: dict[str, GraphPath] = {}
        order: list[str] = []
        for rank, rec in enumerate(records):
            doc_id = str(rec["doc_id"])
            rel = str(rec["rel"])
            is_forward = bool(rec.get("forward", False)) if forward is None else forward
            weight = float(rec.get("confidence", 1.0) or 1.0)
            if rel == "MENTIONS_ORG" or rec.get("role") == "mentioned":
                weight *= _MENTION_WEIGHT
            # anchor -> doc: the arrow points to the doc when the edge starts at the anchor.
            path = format_path([str(rec["anchor"]), doc_id], [(rel, is_forward)])
            score = weight / (1.0 + rank * 0.01)
            if doc_id not in best:
                order.append(doc_id)
                best[doc_id] = GraphPath(doc_id=doc_id, path=path, hops=1, score=score)
            elif score > best[doc_id].score:
                best[doc_id] = GraphPath(doc_id=doc_id, path=path, hops=1, score=score)
        paths = [best[d] for d in order]
        if not keep_order:
            paths.sort(key=lambda g: (-g.score, order.index(g.doc_id)))
        return GraphResult(template=template, doc_ids=[g.doc_id for g in paths], paths=paths)

    # people / outcomes / structure ----------------------------------------------------------

    def people_for(self, p: PeopleForParams, ctx: AccessContext) -> GraphResult:
        if (p.entity_id is None) == (p.doc_id is None):
            raise ValueError("people_for needs exactly one of entity_id or doc_id")
        rel_types, _ = rel_types_for_roles([])
        common = {"acl": sorted(ctx.access_item_ids), "rel_types": rel_types, "limit": 25}
        if p.doc_id is not None:
            records = self._run(cypher.PEOPLE_FOR_DOC, {**common, "doc_id": p.doc_id})
        else:
            records = self._run(
                cypher.PEOPLE_FOR_ENTITY,
                {**common, "entity_ids": [p.entity_id], "per_hop": PER_HOP_LIMIT},
            )
        rows = [
            {
                "person_id": rec["person_id"],
                "name": rec["name"],
                "roles": sorted({role_for_relationship(str(r[0]), str(r[1])) for r in rec["rels"]}),
                "weight": int(rec["weight"]),
                "doc_ids": list(rec["doc_ids"]),
            }
            for rec in records
        ]
        doc_ids = sorted({d for row in rows for d in row["doc_ids"]})
        return GraphResult(template="people_for", doc_ids=doc_ids, rows=rows)

    def decisions(self, p: DecisionsParams, ctx: AccessContext) -> GraphResult:
        containers = list(p.containers) + ([p.container] if p.container else [])
        params: dict[str, Any] = {
            "acl": sorted(ctx.access_item_ids),
            "containers": containers,
            "limit": RESULT_LIMIT,
            **utc_bounds(p.date_from, p.date_to),
        }
        if p.entity_ids:
            records = self._run(cypher.DECISIONS_BY_ENTITY, {**params, "entity_ids": p.entity_ids})
        else:
            records = self._run(cypher.DECISIONS, params)
        return _outcomes("decisions", records)

    def action_items(self, p: ActionItemsParams, ctx: AccessContext) -> GraphResult:
        params: dict[str, Any] = {
            "acl": sorted(ctx.access_item_ids),
            "owner": p.owner,
            "status": p.status,
            "due_from": p.due_from,
            "due_to": p.due_to,
            "limit": RESULT_LIMIT,
        }
        if p.entity_ids:
            records = self._run(
                cypher.ACTION_ITEMS_BY_ENTITY, {**params, "entity_ids": p.entity_ids}
            )
        else:
            records = self._run(cypher.ACTION_ITEMS, params)
        return _outcomes("action_items", records)

    def thread_or_series(self, p: DocParams, ctx: AccessContext) -> GraphResult:
        records = self._run(
            cypher.THREAD_OR_SERIES,
            {
                "doc_id": p.doc_id,
                "acl": sorted(ctx.access_item_ids),
                "per_hop": PER_HOP_LIMIT,
                "max_degree": SUPERNODE_DEGREE,
                "limit": RESULT_LIMIT,
            },
        )
        rows = [_doc_row(r) | {"via": r["via"]} for r in records]
        ids = [str(r["doc_id"]) for r in rows]
        if p.doc_id in ids:
            at = ids.index(p.doc_id)
            for i, row in enumerate(rows):
                row["position"] = i - at
            rows[at]["prev_doc_id"] = ids[at - 1] if at > 0 else None
            rows[at]["next_doc_id"] = ids[at + 1] if at + 1 < len(ids) else None
        return GraphResult(
            template="thread_or_series", doc_ids=ids, paths=_paths(records), rows=rows
        )

    def version_chain(self, p: DocParams, ctx: AccessContext) -> GraphResult:
        records = self._run(
            cypher.VERSION_CHAIN,
            {"doc_id": p.doc_id, "acl": sorted(ctx.access_item_ids), "limit": RESULT_LIMIT},
        )
        rows = [
            _doc_row(r) | {"version": r["version"], "is_latest": bool(r["is_latest"])}
            for r in records
        ]
        return GraphResult(
            template="version_chain",
            doc_ids=[str(r["doc_id"]) for r in records],
            paths=_paths(records),
            rows=rows,
        )


def _better(a: _Reached, b: _Reached) -> bool:
    return (a.hops, -a.weight) < (b.hops, -b.weight)


def _doc_row(rec: Mapping[str, Any]) -> dict[str, Any]:
    event_at = rec.get("event_at")
    return {
        "doc_id": rec["doc_id"],
        "title": rec.get("title"),
        "sub_type": rec.get("sub_type"),
        "event_at": event_at.isoformat() if isinstance(event_at, datetime | date) else event_at,
    }


def _paths(records: Sequence[Mapping[str, Any]]) -> list[GraphPath]:
    return [
        GraphPath(
            doc_id=str(r["doc_id"]),
            path=path_from_record(r["path_nodes"], r["path_rels"]),
            hops=int(r["hops"]),
            score=expansion_score(1.0, int(r["hops"]), 1.0),
        )
        for r in records
    ]


def _outcomes(template: TemplateId, records: Sequence[Mapping[str, Any]]) -> GraphResult:
    rows: list[dict[str, Any]] = []
    for rec in records:
        row = {k: v for k, v in rec.items()}
        for key in ("due", "decided_at"):
            value = row.get(key)
            if isinstance(value, datetime | date):
                row[key] = value.isoformat()
        rows.append(row)
    doc_ids = list(dict.fromkeys(str(r["doc_id"]) for r in rows))
    return GraphResult(template=template, doc_ids=doc_ids, rows=rows)
