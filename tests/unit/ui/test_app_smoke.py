"""Streamlit AppTest smoke tests: login, search, and the summary flow up to HITL#1.

Module APIs are stubbed with monkeypatch (no DB, graph or LLM). The UI calls them through the
package attributes (`identity.authenticate`, …), so patching the package is enough.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from streamlit.testing.v1 import AppTest

from knowledge_assistant import agent_workflow, identity, retrieval, sessions, telemetry
from knowledge_assistant.agent_workflow import (
    AgentRequest,
    PendingReview,
    ReviewCommand,
    RunStatus,
    RunView,
    StepView,
)
from knowledge_assistant.identity import AccessContext, AuthSession
from knowledge_assistant.retrieval import (
    Category,
    DocumentHit,
    DocumentResults,
    FacetValue,
    FilterOptions,
    Format,
    GraphResult,
    MatchInfo,
    Role,
    SearchRequest,
    SubType,
)
from knowledge_assistant.sessions import Page, PopularSearch, SessionSummary
from knowledge_assistant.telemetry import TraceContext
from knowledge_assistant.ui import state
from knowledge_assistant.ui.views import login

APP_PATH = str(Path(__file__).resolve().parents[3] / "src/knowledge_assistant/ui/app.py")
TIMEOUT = 60
SESSION_HANDLE = "opaque-session-handle"
LOGIN_PHRASE = "correct horse battery staple"
NOW = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)

CTX = AccessContext(
    user_id=UUID("00000000-0000-0000-0000-000000000001"),
    username="priya.nair",
    person_id="person:priya.nair",
    display_name="Priya Nair",
    team_ids=frozenset({"team:grid-ops"}),
    access_item_ids=frozenset({"chan:grid-ops"}),
)

HIT = DocumentHit(
    doc_id="ENT-CON-003",
    title="Voltix supply contract",
    sub_type=SubType.CONTRACT,
    category=Category.ENTERPRISE,
    source_system="sharepoint",
    source_url="https://sharepoint.example/contracts/voltix",
    format=Format.PDF,
    people={Role.OWNER: ["Priya Nair"]},
    event_at=NOW - timedelta(days=30),
    container="Contracts",
    topics=["supply"],
    entities=["org:voltix"],
    snippet="the <b>Voltix</b> contract expires in June",
    score=0.87,
    match=MatchInfo(fts_rank=0.4, vector_sim=0.8),
)


@dataclass
class Backend:
    """Records calls made by the UI; tests tweak its fields to change stub behaviour."""

    login_error: Exception | None = None
    session_error: Exception | None = None
    calls: list[tuple[str, Any]] = field(default_factory=list)
    session_id: UUID = field(default_factory=uuid4)
    trace_id: UUID = field(default_factory=uuid4)

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    # identity
    def authenticate(self, username: str, password: str) -> AuthSession:
        self.calls.append(("authenticate", username))
        if self.login_error is not None:
            raise self.login_error
        return AuthSession(token=SESSION_HANDLE, user_id=CTX.user_id, expires_at=NOW)

    def resolve_session(self, token: str) -> AccessContext:
        if self.session_error is not None:
            raise self.session_error
        assert token == SESSION_HANDLE
        return CTX

    def logout(self, token: str) -> None:
        self.calls.append(("logout", token))

    # retrieval
    def list_filter_options(self, ctx: AccessContext) -> FilterOptions:
        return FilterOptions(
            people=[FacetValue(value="person:priya.nair", label="Priya Nair", count=3)],
            formats=[FacetValue(value="pdf", label="pdf", count=3)],
            categories=[FacetValue(value="enterprise", label="Enterprise", count=3)],
            date_min=date(2025, 1, 1),
            date_max=date(2026, 12, 31),
        )

    def search_documents(self, req: SearchRequest, ctx: AccessContext) -> DocumentResults:
        self.calls.append(("search_documents", req))
        return DocumentResults(hits=[HIT], total_candidates=12, latency_ms=42.0)

    def graph_query(self, template: str, params: dict[str, Any], ctx: AccessContext) -> GraphResult:
        self.calls.append(("graph_query", (template, params)))
        return GraphResult(template="related_docs", doc_ids=["COL-MTG-001"])

    # sessions
    def create_session(
        self, ctx: AccessContext, *, visibility: str, title: str | None = None
    ) -> UUID:
        self.calls.append(("create_session", visibility))
        return self.session_id

    def record_search(
        self, session_id: UUID, ctx: AccessContext, request: SearchRequest, results: Any
    ) -> UUID:
        self.calls.append(("record_search", request.query))
        return uuid4()

    def record_answer(self, query_id: UUID, ctx: AccessContext, run: RunView) -> None:
        self.calls.append(("record_answer", run.thread_id))

    def list_history(
        self, ctx: AccessContext, *, limit: int = 20, cursor: str | None = None
    ) -> Page[SessionSummary]:
        return Page[SessionSummary](items=[])

    def list_public(
        self, ctx: AccessContext, *, limit: int = 20, cursor: str | None = None
    ) -> Page[SessionSummary]:
        return Page[SessionSummary](items=[])

    def popular_searches(self, *, limit: int = 10, window_days: int = 30) -> list[PopularSearch]:
        return [PopularSearch(query="voltix contract", count=4, last_used=NOW)]

    # agent workflow
    def start_run(self, req: AgentRequest, ctx: AccessContext, *, hitl_mode: str) -> RunStatus:
        self.calls.append(("start_run", (req, hitl_mode)))
        return RunStatus(thread_id="thread-1", state="awaiting_review", hitl_mode="manual")

    def get_run(self, thread_id: str, ctx: AccessContext) -> RunView:
        return RunView(
            thread_id=thread_id,
            state="awaiting_review",
            hitl_mode="manual",
            query="voltix contract",
            rewritten_query="Voltix supply contract terms and expiry",
            categories=[Category.ENTERPRISE],
            pending=PendingReview(
                point="plan",
                payload={"rewritten_query": "Voltix supply contract terms and expiry"},
                editable_fields=["rewritten_query", "categories", "filters"],
            ),
            steps=[
                StepView(
                    checkpoint_id="cp1",
                    node="guardrail",
                    started_at=NOW,
                    latency_ms=12.0,
                    summary="in scope",
                ),
                StepView(
                    checkpoint_id="cp2",
                    node="understand_query",
                    started_at=NOW,
                    latency_ms=340.0,
                    summary="rewrote query",
                ),
            ],
            trace_id=self.trace_id,
        )

    def resume(self, thread_id: str, ctx: AccessContext, command: ReviewCommand) -> RunStatus:
        self.calls.append(("resume", command))
        return RunStatus(thread_id=thread_id, state="awaiting_review", hitl_mode="manual")

    # telemetry
    @contextmanager
    def trace(self, name: str, **_: Any) -> Iterator[TraceContext]:
        yield TraceContext(trace_id=self.trace_id, span_id=uuid4(), name=name)


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> Backend:
    stub = Backend()
    patched: tuple[tuple[Any, tuple[str, ...]], ...] = (
        (identity, ("authenticate", "resolve_session", "logout")),
        (retrieval, ("list_filter_options", "search_documents", "graph_query")),
        (
            sessions,
            (
                "create_session",
                "record_search",
                "record_answer",
                "list_history",
                "list_public",
                "popular_searches",
            ),
        ),
        (agent_workflow, ("start_run", "get_run", "resume")),
        (telemetry, ("trace",)),
    )
    for module, names in patched:
        for name in names:
            monkeypatch.setattr(module, name, getattr(stub, name))
    return stub


# --- helpers -----------------------------------------------------------------------------------


def _app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    return at


def _signed_in() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.session_state[state.AUTH] = SESSION_HANDLE
    at.run()
    return at


def _login(at: AppTest, username: str = "priya.nair", phrase: str = LOGIN_PHRASE) -> None:
    at.text_input(key=login.USERNAME_KEY).input(username)
    at.text_input(key=login.CREDENTIAL_FIELD_KEY).input(phrase)
    at.button(key=login.SUBMIT_KEY).click()
    at.run()


def _all_markdown(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def _search(at: AppTest, query: str = "voltix contract") -> None:
    at.text_input(key=state.QUERY).input(query)
    at.button(key="ka.search.go").click()
    at.run()


# --- login -------------------------------------------------------------------------------------


def test_login_page_is_shown_without_a_session(backend: Backend) -> None:
    at = _app()

    assert not at.exception
    assert at.text_input(key=login.USERNAME_KEY) is not None
    assert state.AUTH not in at.session_state


def test_login_success_keeps_only_the_token(backend: Backend) -> None:
    at = _app()

    _login(at)

    assert not at.exception
    assert at.session_state[state.AUTH] == SESSION_HANDLE
    # The password widget is either cleared or gone once the form is no longer rendered.
    assert login.CREDENTIAL_FIELD_KEY not in at.session_state or (
        at.session_state[login.CREDENTIAL_FIELD_KEY] == ""
    )
    assert "Priya Nair" in "\n".join(m.value for m in at.sidebar.markdown)


def test_login_failure_shows_a_generic_error_with_trace_id(backend: Backend) -> None:
    backend.login_error = identity.InvalidCredentials("user priya.nair: wrong password")
    at = _app()

    _login(at, phrase="not-it")

    assert not at.exception
    assert state.AUTH not in at.session_state
    message = at.error[0].value
    assert "Invalid username or password." in message
    assert "wrong password" not in message
    assert str(backend.trace_id) in message


def test_locked_account_gets_a_lockout_message(backend: Backend) -> None:
    backend.login_error = identity.AccountLocked()
    at = _app()

    _login(at)

    assert "temporarily locked" in at.error[0].value


def test_expired_session_returns_to_login(backend: Backend) -> None:
    backend.session_error = identity.SessionExpired()

    at = _signed_in()

    assert not at.exception
    assert state.AUTH not in at.session_state
    assert any("expired" in info.value for info in at.info)


def test_logout_clears_the_session(backend: Backend) -> None:
    at = _signed_in()

    at.button(key="ka.logout").click()
    at.run()

    assert ("logout", SESSION_HANDLE) in backend.calls
    assert state.AUTH not in at.session_state


# --- search ------------------------------------------------------------------------------------


def test_search_renders_results_and_records_them(backend: Backend) -> None:
    at = _signed_in()

    _search(at)

    assert not at.exception
    page = _all_markdown(at)
    assert "Voltix supply contract" in page
    assert "**Voltix**" in page
    assert backend.names().count("search_documents") == 1
    assert ("create_session", "private") in backend.calls
    assert ("record_search", "voltix contract") in backend.calls


def test_popular_search_prefills_and_runs(backend: Backend) -> None:
    at = _signed_in()

    at.button(key="ka.popular.0").click()
    at.run()

    assert at.session_state[state.QUERY] == "voltix contract"
    assert "search_documents" in backend.names()


# --- summary -----------------------------------------------------------------------------------


def test_summary_reaches_the_plan_review_and_approves(backend: Backend) -> None:
    at = _signed_in()
    _search(at)

    at.button(key="ka.run.start").click()
    at.run()

    assert not at.exception
    starts = [args for name, args in backend.calls if name == "start_run"]
    assert len(starts) == 1
    request, mode = starts[0]
    assert mode == "manual"
    assert request.candidate_doc_ids == ["ENT-CON-003"]
    assert "Review the plan" in _all_markdown(at)

    at.button(key="ka.review.thread-1.plan.2.approve").click()
    at.run()

    resumed = [cmd for name, cmd in backend.calls if name == "resume"]
    assert resumed
    assert resumed[0].action == "approve"
