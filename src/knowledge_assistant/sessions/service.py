"""Session use cases. The engine and clock are injected; `api.py` wires the process defaults."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid4

from sqlalchemy import Engine

from knowledge_assistant.agent_workflow import RunView
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import ingest_upload
from knowledge_assistant.retrieval import DocumentResults, SearchRequest
from knowledge_assistant.sample_data import SourceMeta
from knowledge_assistant.sessions import repository as repo
from knowledge_assistant.sessions import rules
from knowledge_assistant.sessions.models import (
    Page,
    PopularSearch,
    SessionFileView,
    SessionNotFound,
    SessionSummary,
    SessionView,
    Visibility,
)

Clock = Callable[[], datetime]
POPULAR_MAX_AGE = timedelta(minutes=10)  # SPEC-sessions: refreshed every 10 min or on demand


class IngestUpload(Protocol):
    """Signature of `ingestion.ingest_upload`; injected so tests need no ingestion pipeline."""

    def __call__(
        self, path: Path, meta: SourceMeta, *, owner_user_id: UUID, session_id: UUID
    ) -> str: ...


def utc_now() -> datetime:
    return datetime.now(UTC)


class SessionService:
    """All writes are owner-only; reads apply the viewer's ACL (see `get_session`)."""

    def __init__(
        self,
        engine: Engine,
        *,
        clock: Clock = utc_now,
        ingest: IngestUpload = ingest_upload,
        popular_max_age: timedelta = POPULAR_MAX_AGE,
    ) -> None:
        self._engine = engine
        self._clock = clock
        self._ingest = ingest
        self._popular_max_age = popular_max_age

    # --- lifecycle (T8.2) -------------------------------------------------------------------

    def create_session(
        self, ctx: AccessContext, *, visibility: Visibility, title: str | None = None
    ) -> UUID:
        checked_visibility = rules.check_visibility(visibility)
        checked_title = None if title is None else rules.clean_title(title)
        session_id = uuid4()
        with self._engine.begin() as conn:
            repo.insert_session(
                conn,
                session_id=session_id,
                owner_user_id=ctx.user_id,
                owner_name=ctx.display_name,
                title=checked_title,
                visibility=checked_visibility,
                now=self._clock(),
            )
        return session_id

    def rename(self, session_id: UUID, ctx: AccessContext, title: str) -> None:
        checked_title = rules.clean_title(title)
        with self._engine.begin() as conn:
            rules.ensure_owner(repo.get_session(conn, session_id, for_update=True), ctx.user_id)
            repo.update_title(conn, session_id, title=checked_title, now=self._clock())

    def set_visibility(self, session_id: UUID, ctx: AccessContext, visibility: Visibility) -> None:
        checked_visibility = rules.check_visibility(visibility)
        with self._engine.begin() as conn:
            rules.ensure_owner(repo.get_session(conn, session_id, for_update=True), ctx.user_id)
            repo.update_visibility(
                conn, session_id, visibility=checked_visibility, now=self._clock()
            )

    def archive(self, session_id: UUID, ctx: AccessContext) -> None:
        with self._engine.begin() as conn:
            rules.ensure_owner(repo.get_session(conn, session_id, for_update=True), ctx.user_id)
            repo.mark_archived(conn, session_id, now=self._clock())

    # --- recording (T8.2) -------------------------------------------------------------------

    def record_search(
        self,
        session_id: UUID,
        ctx: AccessContext,
        request: SearchRequest,
        results: DocumentResults,
    ) -> UUID:
        query_id = uuid4()
        now = self._clock()
        with self._engine.begin() as conn:
            # The row lock serializes appends so `ord` stays gap-free and unique.
            rules.ensure_owner(repo.get_session(conn, session_id, for_update=True), ctx.user_id)
            repo.insert_query(
                conn,
                query_id=query_id,
                session_id=session_id,
                query=request.query,
                mode=request.mode,
                filters=rules.filters_to_json(request),
                result_doc_ids=rules.result_doc_ids(results),
                now=now,
            )
            repo.touch(conn, session_id, now=now, title_if_unset=rules.derive_title(request.query))
        return query_id

    def record_answer(self, session_query_id: UUID, ctx: AccessContext, run: RunView) -> None:
        with self._engine.begin() as conn:
            query = repo.get_query(conn, session_query_id)
            if query is None:
                raise SessionNotFound("session query not found")
            rules.ensure_owner(
                repo.get_session(conn, query.session_id, for_update=True), ctx.user_id
            )
            repo.update_answer(
                conn,
                session_query_id,
                agent_thread_id=run.thread_id,
                answer_text=run.answer,
                citation_doc_ids=rules.citation_doc_ids(run),
            )
            repo.touch(
                conn,
                query.session_id,
                now=self._clock(),
                title_if_unset=rules.derive_title(query.query),
            )

    # --- reading (T8.3) ---------------------------------------------------------------------

    def list_history(
        self, ctx: AccessContext, *, limit: int = 20, cursor: str | None = None
    ) -> Page[SessionSummary]:
        page_size = rules.clamp_limit(limit)
        after = None if cursor is None else rules.decode_cursor(cursor)
        with self._engine.connect() as conn:
            rows = repo.history_page(conn, ctx.user_id, after=after, limit=page_size + 1)
        items, next_cursor = rules.page_of(rows, page_size)
        return Page[SessionSummary](items=items, next_cursor=next_cursor)

    def list_public(
        self, ctx: AccessContext, *, limit: int = 20, cursor: str | None = None
    ) -> Page[SessionSummary]:
        # Only titles and counts are listed; content is ACL-filtered when a session is opened.
        page_size = rules.clamp_limit(limit)
        after = None if cursor is None else rules.decode_cursor(cursor)
        with self._engine.connect() as conn:
            rows = repo.public_page(conn, after=after, limit=page_size + 1)
        items, next_cursor = rules.page_of(rows, page_size)
        return Page[SessionSummary](items=items, next_cursor=next_cursor)

    def get_session(self, session_id: UUID, ctx: AccessContext) -> SessionView:
        with self._engine.connect() as conn:
            session = repo.get_session(conn, session_id)
            if session is None or not rules.can_view(session, ctx.user_id):
                raise SessionNotFound("session not found")
            queries = repo.session_queries(conn, session_id)
            files = repo.session_files(conn, session_id)
            accessible = repo.accessible_doc_ids(
                conn,
                rules.referenced_doc_ids(queries),
                access_item_ids=ctx.access_item_ids,
                viewer_id=ctx.user_id,
                session_id=session_id,
            )
        return rules.session_view(session, queries, files, accessible, viewer_id=ctx.user_id)

    # --- popular searches (T8.4) ------------------------------------------------------------

    def refresh_popular_searches(self) -> None:
        """Refresh `mv_popular_searches` now (on demand)."""
        with self._engine.begin() as conn:
            repo.refresh_popular_searches(conn)

    def popular_searches(self, *, limit: int = 10, window_days: int = 30) -> list[PopularSearch]:
        """Normalized query text and counts from public sessions only; never results/answers."""
        page_size = rules.clamp_limit(limit)
        days = rules.check_window_days(window_days)
        with self._engine.begin() as conn:
            if days == rules.POPULAR_VIEW_WINDOW_DAYS:
                repo.refresh_popular_searches_if_stale(conn, max_age=self._popular_max_age)
                rows = repo.popular_from_view(conn, limit=page_size)
            else:
                # The view bakes in a 30-day window; other windows aggregate live (same rules).
                rows = repo.popular_live(conn, window_days=days, limit=page_size)
        return [PopularSearch(query=r.query, count=r.count, last_used=r.last_used) for r in rows]

    # --- session uploads (T8.4, stretch) ----------------------------------------------------

    def add_session_file(
        self, session_id: UUID, ctx: AccessContext, *, path: Path, filename: str
    ) -> SessionFileView:
        doc_format = rules.upload_format(filename, path.stat().st_size)
        with self._engine.connect() as conn:
            rules.ensure_owner(repo.get_session(conn, session_id), ctx.user_id)
            number = repo.count_session_files(conn, session_id) + 1
            doc_id = rules.upload_doc_id(session_id, number)
            while repo.doc_id_taken(conn, doc_id):
                number += 1
                doc_id = rules.upload_doc_id(session_id, number)
        now = self._clock()
        meta = rules.upload_meta(
            doc_id=doc_id,
            session_id=session_id,
            filename=filename,
            doc_format=doc_format,
            ctx=ctx,
            now=now,
        )
        # Ingestion runs outside any sessions transaction: it is slow and owns its own writes.
        ingested_doc_id = self._ingest(path, meta, owner_user_id=ctx.user_id, session_id=session_id)
        with self._engine.begin() as conn:
            rules.ensure_owner(repo.get_session(conn, session_id, for_update=True), ctx.user_id)
            row = repo.insert_file(
                conn,
                file_id=uuid4(),
                session_id=session_id,
                doc_id=ingested_doc_id,
                filename=filename,
                uploaded_by=ctx.user_id,
                now=now,
            )
            repo.touch(conn, session_id, now=now, title_if_unset=None)
        return SessionFileView(
            doc_id=row.doc_id, filename=row.filename, uploaded_at=row.uploaded_at
        )
