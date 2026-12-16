"""Ingestion orchestration (SPEC-ingestion "Pipeline" and "Behavior").

discover -> parse/chunk (process pool) -> extract (cached by content_hash, bounded LLM
concurrency) -> embed -> resolve -> write PG (one transaction per doc) -> project to Neo4j ->
corpus link pass (diff) -> derived graph facts -> report.

All clients are injected (`IngestionService(engine=..., driver=..., llm=..., embedder=...)`).
"""

import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import structlog
from neo4j import Driver
from pydantic import ValidationError
from sqlalchemy import Engine

from knowledge_assistant.ingestion import repository as repo
from knowledge_assistant.ingestion.api import (
    DocFailure,
    EntityRecord,
    GraphSyncReport,
    IngestionReport,
    PersonRecord,
    RegistryMatch,
)
from knowledge_assistant.ingestion.chunker import chunk_document
from knowledge_assistant.ingestion.errors import IngestionError
from knowledge_assistant.ingestion.extraction import (
    SCHEMA_VERSION,
    BaseExtraction,
    Extractor,
    TopicChoice,
    VerifiedExtraction,
    schema_for,
    verify_extraction,
)
from knowledge_assistant.ingestion.graph_store import (
    GraphStore,
    Neo4jNameSearch,
    Projection,
    RelKey,
    build_documents,
    build_registry,
    build_works_on,
    diff_projection,
)
from knowledge_assistant.ingestion.linking import (
    DocInfo,
    DocMatcher,
    compute_links,
    diff_links,
    works_on,
)
from knowledge_assistant.ingestion.metadata import (
    at_midnight,
    attributes_json,
    category_of,
    content_hash,
    dedupe_dates,
    system_dates,
    system_entities,
    system_people,
)
from knowledge_assistant.ingestion.models import (
    ActionItemRow,
    ChunkDraft,
    ChunkRow,
    DecisionRow,
    DocDateRow,
    DocEntityRow,
    DocPersonRow,
    DocTopicRow,
    DocumentRow,
    DocumentWrite,
    MentionRow,
    ParsedDoc,
    PersonRow,
)
from knowledge_assistant.ingestion.parsers import parse_document
from knowledge_assistant.ingestion.resolve import (
    Registry,
    Resolution,
    Resolver,
    cosine,
    entities_from_seed,
    key,
    load_vocabulary,
    people_from_seed,
)
from knowledge_assistant.platform import Embedder, LLMClient
from knowledge_assistant.sample_data import (
    ROLES_BY_SUBTYPE,
    SOURCE_META,
    ContainerKind,
    DateKind,
    EntityRole,
    EntityType,
    Format,
    Provenance,
    SeedData,
    SourceMeta,
    SubType,
)

log = structlog.get_logger(__name__)

EMBED_BATCH_SIZE = 64
LLM_CONCURRENCY = 4
DOC_TITLE_SIMILARITY = 0.9
SIDECAR_SUFFIX = ".meta.json"

_METHOD_CONFIDENCE = {"exact": 0.95, "alias": 0.95, "fulltext": 0.85}


# --- discovery + per-doc preparation (picklable, runs in a process pool) ---------------------


@dataclass(frozen=True)
class Discovered:
    sidecar: Path
    path: Path | None
    meta: SourceMeta | None
    error: str | None = None


def discover(source_dir: Path) -> list[Discovered]:
    """Every `<file>.meta.json` under `source_dir`, validated against `SourceMeta`."""
    found = []
    for sidecar in sorted(source_dir.rglob(f"*{SIDECAR_SUFFIX}")):
        content = _content_file(sidecar)
        try:
            meta = SOURCE_META.validate_json(sidecar.read_bytes())
        except (ValidationError, OSError) as exc:
            found.append(Discovered(sidecar, content, None, f"invalid metadata: {exc}"))
            continue
        if content is None:
            found.append(Discovered(sidecar, None, meta, "content file not found"))
            continue
        found.append(Discovered(sidecar, content, meta))
    return found


def _content_file(sidecar: Path) -> Path | None:
    direct = sidecar.with_name(sidecar.name.removesuffix(SIDECAR_SUFFIX))
    if direct.is_file():
        return direct
    stem = direct.name
    siblings = [
        p
        for p in sidecar.parent.glob(f"{stem}.*")
        if p.is_file() and not p.name.endswith(SIDECAR_SUFFIX)
    ]
    return siblings[0] if len(siblings) == 1 else None


@dataclass(frozen=True)
class Prepared:
    parsed: ParsedDoc
    chunks: tuple[ChunkDraft, ...]


def prepare_document(path: Path, fmt: Format) -> Prepared:
    parsed = parse_document(path, fmt)
    return Prepared(parsed, tuple(chunk_document(parsed)))


# --- run state -------------------------------------------------------------------------------


@dataclass
class _Job:
    meta: SourceMeta
    path: Path
    content_hash: str
    doc_id: str
    prepared: Prepared | None = None
    extraction: BaseExtraction | None = None
    verified: VerifiedExtraction | None = None
    owner_user_id: UUID | None = None
    session_id: UUID | None = None


@dataclass
class _RunState:
    report: IngestionReport = field(default_factory=IngestionReport)
    unresolved_people: set[str] = field(default_factory=set)


class IngestionService:
    def __init__(
        self,
        *,
        engine: Engine,
        driver: Driver | None,
        llm: LLMClient | None,
        embedder: Embedder,
        seed: SeedData | None = None,
        parse_workers: int = 0,
        llm_concurrency: int = LLM_CONCURRENCY,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._engine = engine
        self._graph = GraphStore(driver) if driver is not None else None
        self._extractor = Extractor(llm) if llm is not None else None
        self._embedder = embedder
        self._seed = seed
        self._parse_workers = parse_workers
        self._llm_concurrency = max(1, llm_concurrency)
        self._clock = clock
        self._vocabulary = load_vocabulary()

    # -- public operations ------------------------------------------------------------------

    def run(self, source_dir: Path, *, force: bool = False, prune: bool = False) -> IngestionReport:
        started = time.perf_counter()
        state = _RunState()
        resolver = self._prepare_registries()

        discovered = discover(source_dir)
        jobs, seen_ids = self._plan(discovered, state, force=force)
        processed = self._process(jobs, resolver, state)

        if prune:
            state.report.pruned = self._prune(seen_ids)
        self._finish(processed, resolver, state)
        state.report.duration_s = round(time.perf_counter() - started, 3)
        if state.unresolved_people:
            log.info("ingestion.unresolved_people", names=sorted(state.unresolved_people))
        return state.report

    def ingest_upload(
        self, path: Path, meta: SourceMeta, *, owner_user_id: UUID, session_id: UUID
    ) -> str:
        state = _RunState()
        resolver = self._prepare_registries()
        digest = content_hash(path.read_bytes(), meta)
        doc_id = meta.doc_id  # chosen by sessions: `UPL-XXX-NNN`, unique, fits the id pattern
        job = _Job(meta, path, digest, doc_id, owner_user_id=owner_user_id, session_id=session_id)
        processed = self._process([job], resolver, state)
        if not processed:
            reason = state.report.failed[0].reason if state.report.failed else "unknown error"
            raise IngestionError(f"upload ingestion failed: {reason}")
        self._finish(processed, resolver, state)
        return doc_id

    def graph_sync(self, *, verify: bool = False) -> GraphSyncReport:
        graph = self._require_graph()
        with self._engine.connect() as conn:
            expected = self._full_projection(conn)
        if not verify:
            graph.ensure_schema()
            with self._engine.connect() as conn:
                doc_ids = repo.all_doc_ids(conn)
                registry = repo.registry_rows(conn)
            graph.remove_stale(
                {
                    "Document": doc_ids,
                    "Person": [p["person_id"] for p in registry["people"]],
                    "Entity": [e["entity_id"] for e in registry["entities"]],
                    "Topic": [t["topic_id"] for t in registry["topics"]],
                }
            )
            graph.clear_documents(doc_ids)
            graph.run("MATCH (:Person)-[r:WORKS_ON]->() DELETE r")
            graph.write(expected)
            graph.remove_stale({})
        labels, edges = graph.label_counts(), graph.edge_sets()
        return GraphSyncReport(
            nodes_by_label=labels,
            edges_by_type={rel: len(pairs) for rel, pairs in edges.items()},
            drift=diff_projection(expected, labels, edges),
        )

    def get_person(self, person_id: str) -> PersonRecord | None:
        with self._engine.connect() as conn:
            row = repo.get_person(conn, person_id)
        return _person_record(row) if row else None

    def get_entity(self, entity_id: str) -> EntityRecord | None:
        with self._engine.connect() as conn:
            row = repo.get_entity(conn, entity_id)
        if row is None:
            return None
        return EntityRecord(
            entity_id=row.entity_id,
            type=EntityType(row.type),
            name=row.name,
            aliases=list(row.aliases),
            provisional=row.provisional,
        )

    def search_registry(
        self, name: str, *, kind: str | None = None, limit: int = 5
    ) -> list[RegistryMatch]:
        """Exact id/email/alias first, then Neo4j full-text, then embedding similarity."""
        if not name.strip():
            return []
        with self._engine.connect() as conn:
            registry = Registry(
                repo.load_people(conn), repo.load_entities(conn), repo.load_topics(conn)
            )
            containers = repo.container_ids(conn)
            titles = repo.document_titles(conn)
        resolver = self._make_resolver(registry)
        matches: dict[tuple[str, str], RegistryMatch] = {}

        def add(id_: str, match_kind: str, score: float) -> None:
            match = _registry_match(registry, id_, match_kind, score, containers, titles)
            if match is None:
                return
            current = matches.get((match_kind, id_))
            if current is None or current.score < match.score:
                matches[(match_kind, id_)] = match

        wanted = {kind} if kind else {"person", "entity", "topic", "container", "document"}
        for registry_kind in ("person", "entity", "topic"):
            if registry_kind not in wanted:
                continue
            found = registry.index(registry_kind).lookup(name)
            if found is not None:
                add(found.id, registry_kind, 1.0 if found.method == "exact" else 0.95)
            for id_, score in resolver.similar(name, registry_kind):
                add(id_, registry_kind, score)
            if self._graph is not None:
                for id_, score in Neo4jNameSearch(self._graph).search(
                    name, kind=registry_kind, type=None, limit=limit
                ):
                    add(id_, registry_kind, round(score / (score + 1.0), 4))
        lowered = key(name)
        if "container" in wanted:
            for container_id, _ in containers:
                if key(container_id) == lowered or lowered in key(container_id):
                    add(container_id, "container", 1.0 if key(container_id) == lowered else 0.7)
        if "document" in wanted:
            for doc_id, title in titles:
                if lowered in {key(doc_id), key(title)}:
                    add(doc_id, "document", 1.0)
            if self._graph is not None:
                for doc_id, _, score in Neo4jNameSearch(self._graph).search_titles(
                    name, limit=limit
                ):
                    add(doc_id, "document", round(score / (score + 1.0), 4))
        ranked = sorted(matches.values(), key=lambda m: (-m.score, m.kind, m.id))
        return ranked[:limit]

    # -- registries -------------------------------------------------------------------------

    def _prepare_registries(self) -> Resolver:
        with self._engine.begin() as conn:
            if self._seed is not None:
                repo.upsert_people(conn, people_from_seed(self._seed))
                repo.upsert_entities(conn, entities_from_seed(self._seed), overwrite=True)
            repo.upsert_topics(conn, self._vocabulary)
            registry = Registry(
                repo.load_people(conn), repo.load_entities(conn), repo.load_topics(conn)
            )
            rows = repo.registry_rows(conn)
        if self._graph is not None:
            self._graph.ensure_schema()
            self._graph.write(build_registry(rows["people"], rows["entities"], rows["topics"]))
        return self._make_resolver(registry)

    def _make_resolver(self, registry: Registry) -> Resolver:
        fulltext = Neo4jNameSearch(self._graph) if self._graph is not None else None
        return Resolver(registry, fulltext=fulltext, embedder=self._embedder)

    # -- planning ---------------------------------------------------------------------------

    def _plan(
        self, discovered: Sequence[Discovered], state: _RunState, *, force: bool
    ) -> tuple[list[_Job], set[str]]:
        with self._engine.connect() as conn:
            known = repo.content_hashes(conn)
        jobs: list[_Job] = []
        seen: set[str] = set()
        for item in discovered:
            doc_id = item.meta.doc_id if item.meta else None
            if doc_id is not None:
                seen.add(doc_id)
            if item.error or item.meta is None or item.path is None:
                self._fail(state, doc_id, item.path or item.sidecar, item.error or "invalid")
                continue
            if any(job.doc_id == item.meta.doc_id for job in jobs):
                self._fail(state, doc_id, item.path, "duplicate doc_id")
                continue
            try:
                digest = content_hash(item.path.read_bytes(), item.meta)
            except OSError as exc:
                self._fail(state, doc_id, item.path, f"unreadable: {exc}")
                continue
            if not force and known.get(item.meta.doc_id) == digest:
                state.report.skipped_unchanged += 1
                continue
            jobs.append(_Job(item.meta, item.path, digest, item.meta.doc_id))
        return jobs, seen

    # -- the per-document pipeline ----------------------------------------------------------

    def _process(self, jobs: list[_Job], resolver: Resolver, state: _RunState) -> list[str]:
        if not jobs:
            return []
        jobs = self._parse_all(jobs, state)
        extraction_started = time.perf_counter()
        jobs = self._extract_all(jobs, state)
        state.report.extraction_duration_s = round(time.perf_counter() - extraction_started, 3)

        written: list[str] = []
        for job in jobs:
            try:
                write = self._build_write(job, resolver, state)
                with self._engine.begin() as conn:
                    repo.write_document(conn, write, ingested_at=self._clock())
            except Exception as exc:  # per-doc isolation: report and continue
                self._fail(
                    state, job.doc_id, job.path, f"write failed: {type(exc).__name__}: {exc}"
                )
                continue
            written.append(job.doc_id)
            state.report.processed += 1
            sub_type = str(job.meta.sub_type)
            state.report.by_sub_type[sub_type] = state.report.by_sub_type.get(sub_type, 0) + 1
            if job.verified is not None:
                state.report.dropped_extractions += job.verified.dropped

        if self._graph is not None and written:
            self._graph.clear_documents(written)
            with self._engine.connect() as conn:
                rows = repo.projection_rows(conn, written)
                aliases = _entity_aliases(repo.registry_rows(conn)["entities"])
            # outgoing doc links are re-projected after the link pass
            self._graph.write(build_documents({**rows, "doc_links": []}, aliases))
        return written

    def _parse_all(self, jobs: list[_Job], state: _RunState) -> list[_Job]:
        """Parse + chunk, in a process pool when `parse_workers > 1` (inline otherwise)."""
        results: list[Prepared | Exception] = []
        if self._parse_workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=self._parse_workers) as pool:
                futures = [
                    pool.submit(prepare_document, job.path, Format(job.meta.format)) for job in jobs
                ]
                for future in futures:
                    try:
                        results.append(future.result())
                    except Exception as exc:  # per-doc isolation
                        results.append(exc)
        else:
            for job in jobs:
                try:
                    results.append(prepare_document(job.path, Format(job.meta.format)))
                except Exception as exc:  # per-doc isolation
                    results.append(exc)
        ok: list[_Job] = []
        for job, result in zip(jobs, results, strict=True):
            if isinstance(result, Exception):
                self._fail(state, job.doc_id, job.path, f"parse failed: {result}")
                continue
            job.prepared = result
            ok.append(job)
        return ok

    def _extract_all(self, jobs: list[_Job], state: _RunState) -> list[_Job]:
        pending: list[_Job] = []
        with self._engine.connect() as conn:
            for job in jobs:
                cached = repo.get_cached_extraction(conn, job.content_hash, SCHEMA_VERSION)
                if cached is None:
                    pending.append(job)
                    continue
                schema = schema_for(SubType(job.meta.sub_type))
                job.extraction = schema.model_validate(cached)

        choices = [TopicChoice(t.topic_id, t.label) for t in self._vocabulary]

        def run(job: _Job) -> tuple[BaseExtraction, str]:
            prepared = job.prepared
            if prepared is None:
                raise IngestionError("document was not parsed")
            if self._extractor is None:
                raise IngestionError("no LLM configured for extraction")
            return self._extractor.extract(
                doc_id=job.doc_id,
                title=job.meta.title,
                sub_type=SubType(job.meta.sub_type),
                doc=prepared.parsed,
                vocabulary=choices,
            )

        failed: set[str] = set()
        if pending:
            with ThreadPoolExecutor(max_workers=self._llm_concurrency) as pool:
                futures = [(job, pool.submit(run, job)) for job in pending]
                for job, future in futures:
                    try:
                        extraction, model = future.result()
                    except Exception as exc:  # per-doc isolation (LLM errors, invalid output)
                        self._fail(state, job.doc_id, job.path, f"extraction failed: {exc}")
                        failed.add(job.doc_id)
                        continue
                    job.extraction = extraction
                    with self._engine.begin() as conn:
                        repo.put_cached_extraction(
                            conn,
                            job.content_hash,
                            SCHEMA_VERSION,
                            model,
                            extraction.model_dump(mode="json"),
                            created_at=self._clock(),
                        )
        ok = []
        for job in jobs:
            if job.doc_id in failed or job.prepared is None or job.extraction is None:
                continue
            job.verified = verify_extraction(job.extraction, job.prepared.parsed.text)
            ok.append(job)
        return ok

    def _build_write(self, job: _Job, resolver: Resolver, state: _RunState) -> DocumentWrite:
        if job.prepared is None or job.verified is None:
            raise IngestionError("document was not prepared")
        drafts = job.prepared.chunks
        if not drafts:
            raise IngestionError("document produced no chunks")
        embeddings = self._embed([d.text for d in drafts])
        return build_document_write(
            job.meta,
            doc_id=job.doc_id,
            digest=job.content_hash,
            drafts=drafts,
            embeddings=embeddings,
            verified=job.verified,
            resolver=resolver,
            unresolved_people=state.unresolved_people,
            owner_user_id=job.owner_user_id,
            session_id=job.session_id,
        )

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = list(texts[start : start + EMBED_BATCH_SIZE])
            vectors.extend(self._embedder.embed(batch, kind="passage"))
        return vectors

    # -- corpus-level steps -----------------------------------------------------------------

    def _prune(self, seen_ids: set[str]) -> int:
        with self._engine.begin() as conn:
            stale = sorted(repo.corpus_doc_ids(conn) - seen_ids)
            pruned = repo.delete_documents(conn, stale)
        if self._graph is not None and stale:
            self._graph.delete_documents(stale)
        return pruned

    def _finish(self, processed: Sequence[str], resolver: Resolver, state: _RunState) -> None:
        """Link pass + derived facts + graph refresh + report (always over the whole corpus)."""
        with self._engine.begin() as conn:
            docs = [DocInfo.from_row(row) for row in repo.document_index(conn)]
            matcher = DocMatcher(
                docs,
                entities_in=resolver.registry.entities_in_text,
                similar_title=self._title_matcher(docs),
            )
            desired = compute_links(
                docs,
                repo.doc_mentions_by_doc(conn),
                repo.similar_documents(conn, threshold=0.85, top_k=3),
                matcher,
            )
            removed, upserted = diff_links(repo.load_links(conn), desired)
            repo.replace_links(conn, removed, upserted)
            repo.refresh_is_latest(conn)

        if self._graph is not None:
            self._refresh_graph(processed, [link.key for link in removed])

        with self._engine.connect() as conn:
            state.report.links_by_type = repo.link_counts(conn)
            state.report.field_coverage = field_coverage(repo.coverage_rows(conn))
            state.report.provisional_entities = sorted(
                e.entity_id for e in repo.load_entities(conn) if e.provisional
            )

    def _refresh_graph(
        self, processed: Sequence[str], removed: Sequence[tuple[str, str, str]]
    ) -> None:
        graph = self._require_graph()
        graph.delete_links(removed)
        with self._engine.connect() as conn:
            links = repo.projection_rows(conn, None)["doc_links"]
            registry = repo.registry_rows(conn)
            degree = repo.topic_degree(conn)
            flags = repo.is_latest_flags(conn)
            pairs = repo.person_project_docs(conn)
        link_projection = Projection()
        for link in links:
            link_projection.rel(
                _link_key(link["type"]),
                link["src_doc_id"],
                link["dst_doc_id"],
                {"source": link["source"], "confidence": float(link["confidence"])},
            )
        graph.write(
            build_registry(registry["people"], registry["entities"], registry["topics"], degree)
        )
        graph.write(link_projection)
        graph.set_document_flags(flags)
        graph.replace_works_on(build_works_on(works_on(pairs)))
        log.info("ingestion.graph_refreshed", docs=len(processed), links=len(links))

    def _title_matcher(self, docs: Sequence[DocInfo]) -> Callable[[str], tuple[str, float] | None]:
        corpus = [d for d in docs if d.session_id is None and d.title.strip()]
        vectors: list[list[float]] = []

        def match(mention: str) -> tuple[str, float] | None:
            if not corpus:
                return None
            if not vectors:
                vectors.extend(self._embed([d.title for d in corpus]))
            query = self._embedder.embed([mention], kind="query")[0]
            best = max(
                (
                    (doc.doc_id, cosine(query, vector))
                    for doc, vector in zip(corpus, vectors, strict=True)
                ),
                key=lambda item: item[1],
            )
            return best if best[1] >= DOC_TITLE_SIMILARITY else None

        return match

    def _full_projection(self, conn: Any) -> Projection:
        registry = repo.registry_rows(conn)
        projection = build_registry(
            registry["people"], registry["entities"], registry["topics"], repo.topic_degree(conn)
        )
        projection.merge(
            build_documents(repo.projection_rows(conn, None), _entity_aliases(registry["entities"]))
        )
        projection.merge(build_works_on(works_on(repo.person_project_docs(conn))))
        return projection

    def _require_graph(self) -> GraphStore:
        if self._graph is None:
            raise IngestionError("no Neo4j driver configured")
        return self._graph

    @staticmethod
    def _fail(state: _RunState, doc_id: str | None, path: Path, reason: str) -> None:
        log.warning("ingestion.doc_failed", doc_id=doc_id, path=str(path), reason=reason)
        state.report.failed.append(DocFailure(doc_id=doc_id, path=str(path), reason=reason))


# --- pure builders ---------------------------------------------------------------------------


def _link_key(link_type: str) -> RelKey:
    return RelKey(link_type, ("Document", "doc_id"), ("Document", "doc_id"))


def _entity_aliases(entities: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    return {e["entity_id"]: [e["type"], e["name"], *(e.get("aliases") or [])] for e in entities}


def _confidence(resolution: Resolution) -> float:
    return _METHOD_CONFIDENCE.get(resolution.method, round(max(resolution.score, 0.5), 4))


def mean_vector(vectors: Sequence[Sequence[float]]) -> list[float] | None:
    if not vectors:
        return None
    dim = len(vectors[0])
    mean = [sum(v[i] for v in vectors) / len(vectors) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in mean)) or 1.0
    return [x / norm for x in mean]


def build_document_write(
    meta: SourceMeta,
    *,
    doc_id: str,
    digest: str,
    drafts: Sequence[ChunkDraft],
    embeddings: Sequence[list[float]],
    verified: VerifiedExtraction,
    resolver: Resolver,
    unresolved_people: set[str] | None = None,
    owner_user_id: UUID | None = None,
    session_id: UUID | None = None,
) -> DocumentWrite:
    """Assemble every row of one document from its metadata, chunks and verified extraction."""
    registry = resolver.registry
    provisional_before = len(resolver.provisional)
    new_people: list[PersonRow] = []
    unresolved = unresolved_people if unresolved_people is not None else set()

    def person_id_for(raw: str) -> str:
        person_id, row = resolver.system_person(raw)
        if row is not None:
            new_people.append(row)
        return person_id

    def entity_id_for(ref: str, type_hint: str | None) -> str | None:
        if ref in registry.entities:
            return ref
        type_ = EntityType(type_hint) if type_hint in {t.value for t in EntityType} else None
        found, _ = resolver.resolve_entity(ref, type_)
        return found.id if found else None

    # people
    people = system_people(meta, person_id_for)
    have = {(p.person_id, p.role) for p in people}
    for person in verified.people:
        found = resolver.resolve_person(person.name)
        if found is None:
            unresolved.add(person.name)
            continue
        if (found.id, "mentioned") not in have:
            have.add((found.id, "mentioned"))
            people.append(DocPersonRow(found.id, "mentioned", Provenance.EXTRACTED.value, {}))

    # entities
    entities: dict[tuple[str, str], DocEntityRow] = {
        (e.entity_id, e.role): e for e in system_entities(meta, entity_id_for)
    }
    title_entities = registry.entities_in_text(meta.title)
    for entity_id in sorted(title_entities):
        entities.setdefault(
            (entity_id, EntityRole.SUBJECT.value),
            DocEntityRow(entity_id, EntityRole.SUBJECT.value, Provenance.DERIVED.value, 0.9),
        )
    for entity in verified.entities:
        found, _ = resolver.resolve_entity(entity.name, entity.type)
        if found is None:
            continue
        role = (
            EntityRole.SUBJECT.value if found.id in title_entities else EntityRole.MENTIONED.value
        )
        entities.setdefault(
            (found.id, role),
            DocEntityRow(found.id, role, Provenance.EXTRACTED.value, _confidence(found)),
        )

    # topics (every doc gets >= 1: nearest vocabulary topic when extraction found none)
    topics: dict[str, DocTopicRow] = {}
    for label in verified.topics:
        found = resolver.resolve_topic(label)
        if found is not None and found.id not in topics:
            topics[found.id] = DocTopicRow(found.id, Provenance.EXTRACTED.value, _confidence(found))
    if not topics:
        nearest = resolver.nearest_topic(f"{meta.title}. {verified.summary_1line}")
        if nearest is not None:
            topics[nearest.id] = DocTopicRow(
                nearest.id, Provenance.DERIVED.value, round(max(nearest.score, 0.0), 4)
            )

    # outcomes
    action_items = []
    dates: list[DocDateRow] = list(system_dates(meta))
    for n, item in enumerate(verified.action_items, start=1):
        owner = resolver.resolve_person(item.owner) if item.owner else None
        action_items.append(
            ActionItemRow(
                id=f"{doc_id}:ai:{n}",
                text=item.text,
                status=item.status,
                span=item.span,
                owner_person_id=owner.id if owner else None,
                due=item.due,
            )
        )
        if item.due is not None:
            dates.append(
                DocDateRow(DateKind.DUE.value, at_midnight(item.due), Provenance.EXTRACTED.value)
            )
    decisions = []
    for n, decision in enumerate(verified.decisions, start=1):
        decided_by = resolver.resolve_person(decision.decided_by) if decision.decided_by else None
        decisions.append(
            DecisionRow(
                id=f"{doc_id}:dec:{n}",
                text=decision.text,
                span=decision.span,
                decided_by_person_id=decided_by.id if decided_by else None,
                decided_at=meta.event_at,
            )
        )
    for key_date in verified.key_dates:
        dates.append(
            DocDateRow(key_date.kind.value, at_midnight(key_date.at), Provenance.EXTRACTED.value)
        )

    mentions = tuple(
        MentionRow(n, m.text, m.span, m.follow_up) for n, m in enumerate(verified.doc_mentions)
    )

    # chunks (speakers resolved to person ids)
    chunk_rows = []
    for draft, embedding in zip(drafts, embeddings, strict=True):
        speakers: list[str] = []
        for label in draft.speakers:
            found = resolver.resolve_person(label)
            if found is not None and found.id not in speakers:
                speakers.append(found.id)
        chunk_rows.append(
            ChunkRow(
                chunk_id=f"{doc_id}:{draft.ord}",
                ord=draft.ord,
                text=draft.text,
                section_path=draft.section_path,
                char_start=draft.char_start,
                char_end=draft.char_end,
                speakers=tuple(speakers),
                event_at=draft.event_at or meta.event_at,
                embedding=list(embedding),
            )
        )

    is_upload = session_id is not None
    document = DocumentRow(
        doc_id=doc_id,
        sub_type=str(meta.sub_type),
        category=category_of(meta),
        title=meta.title,
        source_system=meta.source_system.value,
        source_url=meta.source_url,
        format=meta.format.value,
        language=meta.language,
        container_kind=ContainerKind(meta.container.kind).value,
        container_id=meta.container.id,
        owning_team=meta.owning_team,
        sensitivity=meta.sensitivity.value,
        created_at=meta.created_at,
        updated_at=meta.updated_at,
        event_at=meta.event_at,
        version=meta.version,
        thread_id=meta.thread_id,
        series_id=meta.series_id,
        parent_id=meta.parent_id,
        access_item_ids=() if is_upload else tuple(meta.access_item_ids),
        person_ids=tuple(dict.fromkeys(p.person_id for p in people)),
        topic_ids=tuple(topics),
        entity_ids=tuple(dict.fromkeys(e.entity_id for e in entities.values())),
        attributes=attributes_json(meta),
        summary_1line=verified.summary_1line or None,
        content_hash=digest,
        owner_user_id=owner_user_id,
        session_id=session_id,
        doc_embedding=mean_vector(embeddings),
        supersedes=meta.supersedes,
        reference_ids=tuple(meta.references),
        attachment_ids=tuple(meta.attachments),
    )
    return DocumentWrite(
        document=document,
        chunks=tuple(chunk_rows),
        people=tuple(people),
        entities=tuple(entities.values()),
        topics=tuple(topics.values()),
        dates=tuple(dedupe_dates(dates)),
        action_items=tuple(action_items),
        decisions=tuple(decisions),
        mentions=mentions,
        new_people=tuple(new_people),
        new_entities=tuple(resolver.provisional[provisional_before:]),
    )


def field_coverage(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """% of docs per sub_type with each role / date kind / attribute filled (plus topics etc.)."""
    by_type: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_type.setdefault(row["sub_type"], []).append(row)
    coverage: dict[str, dict[str, float]] = {}
    for sub_type, docs in sorted(by_type.items()):
        total = len(docs)
        counts: Counter[str] = Counter()
        fields: set[str] = set()
        for role in ROLES_BY_SUBTYPE.get(SubType(sub_type), frozenset()):
            fields.add(f"role:{role.value}")
        fields.add(f"date:{DateKind.EVENT.value}")
        for doc in docs:
            for role in doc["roles"] or []:
                counts[f"role:{role}"] += 1
            for kind in doc["date_kinds"] or []:
                fields.add(f"date:{kind}")
                counts[f"date:{kind}"] += 1
            for name, value in (doc["attributes"] or {}).items():
                fields.add(f"attr:{name}")
                if value not in (None, "", [], {}):
                    counts[f"attr:{name}"] += 1
            counts["topics"] += 1 if doc["n_topics"] else 0
            counts["entities"] += 1 if doc["n_entities"] else 0
            counts["chunks"] += 1 if doc["n_chunks"] else 0
        fields |= {"topics", "entities", "chunks"}
        coverage[sub_type] = {
            name: round(100.0 * counts[name] / total, 1) for name in sorted(fields)
        }
    return coverage


def _person_record(row: PersonRow) -> PersonRecord:
    return PersonRecord(
        person_id=row.person_id,
        display_name=row.display_name,
        email=row.email,
        aliases=list(row.aliases),
        is_external=row.is_external,
        team_id=row.team_id,
        org_id=row.org_id,
    )


def _registry_match(
    registry: Registry,
    id_: str,
    kind: str,
    score: float,
    containers: Sequence[tuple[str, str]],
    titles: Sequence[tuple[str, str]],
) -> RegistryMatch | None:
    score = round(min(max(score, 0.0), 1.0), 4)
    if kind == "person" and id_ in registry.people:
        return RegistryMatch(
            id=id_, kind=kind, label=registry.people[id_].display_name, score=score
        )
    if kind == "entity" and id_ in registry.entities:
        entity = registry.entities[id_]
        return RegistryMatch(id=id_, kind=kind, type=entity.type, label=entity.name, score=score)
    if kind == "topic" and id_ in registry.topics:
        return RegistryMatch(id=id_, kind=kind, label=registry.topics[id_].label, score=score)
    if kind == "container":
        container_kind = dict(containers).get(id_)
        return RegistryMatch(id=id_, kind=kind, type=container_kind, label=id_, score=score)
    if kind == "document":
        title = dict(titles).get(id_)
        return RegistryMatch(id=id_, kind=kind, label=title or id_, score=score) if title else None
    return None
