"""Left pane: user badge, New session, My history, Public sessions, Popular searches.

Rendered before the main pane, so clicks here may still set the main pane's widget keys
(query, filters) in the same run.
"""

from collections.abc import Callable
from uuid import UUID

import streamlit as st

from knowledge_assistant import sessions
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.sessions import Page, SessionSummary
from knowledge_assistant.ui import gate, state
from knowledge_assistant.ui.errors import safe_call

PAGE_SIZE = 10
POPULAR_KEY = "ka.popular.items"


def render(ctx: AccessContext) -> None:
    with st.sidebar:
        _user_badge(ctx)
        st.button(
            "New session",
            key="ka.sidebar.new_session",
            icon=":material/add:",
            type="primary",
            width="stretch",
            on_click=_request_new_session,
        )
        _history(ctx)
        _public(ctx)
        _popular(ctx)


def _user_badge(ctx: AccessContext) -> None:
    with st.container(border=True):
        st.markdown(f"**{ctx.display_name}**  \n`{ctx.username}`")
        teams = ", ".join(sorted(ctx.team_ids)) or "no team"
        st.caption(f"Team: {teams}")
        st.button(
            "Log out",
            key="ka.logout",
            icon=":material/logout:",
            on_click=gate.sign_out,
        )


def _request_new_session() -> None:
    st.session_state[state.NEW_SESSION_PENDING] = True


def _summary_label(summary: SessionSummary) -> str:
    icon = "🌐" if summary.visibility == "public" else "🔒"
    return f"{icon} {summary.title or 'Untitled session'}"


def _summary_caption(summary: SessionSummary, *, show_owner: bool) -> str:
    when = summary.updated_at.strftime("%Y-%m-%d %H:%M")
    owner = f"{summary.owner_name} · " if show_owner else ""
    return f"{owner}{when} · {summary.query_count} queries"


def _session_list(
    ctx: AccessContext,
    *,
    title: str,
    items_key: str,
    cursor_key: str,
    loaded_key: str,
    loader: Callable[..., Page[SessionSummary]],
    show_owner: bool,
) -> None:
    st.subheader(title)
    if not st.session_state.get(loaded_key):
        page: Page[SessionSummary] | None = safe_call(
            f"list_{items_key}", lambda: loader(ctx, limit=PAGE_SIZE), user_id=str(ctx.user_id)
        )
        st.session_state[items_key] = list(page.items) if page else []
        st.session_state[cursor_key] = page.next_cursor if page else None
        st.session_state[loaded_key] = True
    items: list[SessionSummary] = st.session_state.get(items_key, [])
    if not items:
        st.caption("Nothing here yet.")
    for summary in items:
        if st.button(
            _summary_label(summary),
            key=f"{items_key}.open.{summary.session_id}",
            width="stretch",
            type="tertiary",
        ):
            open_session(ctx, summary.session_id)
            st.rerun()
        st.caption(_summary_caption(summary, show_owner=show_owner))
    cursor = st.session_state.get(cursor_key)
    if isinstance(cursor, str) and st.button("Load more", key=f"{items_key}.more"):
        page = safe_call(
            f"list_{items_key}_more",
            lambda: loader(ctx, limit=PAGE_SIZE, cursor=cursor),
            user_id=str(ctx.user_id),
        )
        if page is not None:
            st.session_state[items_key] = items + list(page.items)
            st.session_state[cursor_key] = page.next_cursor
            st.rerun()


def _history(ctx: AccessContext) -> None:
    _session_list(
        ctx,
        title="My history",
        items_key=state.HISTORY_ITEMS,
        cursor_key=state.HISTORY_CURSOR,
        loaded_key=state.HISTORY_LOADED,
        loader=sessions.list_history,
        show_owner=False,
    )


def _public(ctx: AccessContext) -> None:
    _session_list(
        ctx,
        title="Public sessions",
        items_key=state.PUBLIC_ITEMS,
        cursor_key=state.PUBLIC_CURSOR,
        loaded_key=state.PUBLIC_LOADED,
        loader=sessions.list_public,
        show_owner=True,
    )


def _popular(ctx: AccessContext) -> None:
    st.subheader("Popular searches")
    if POPULAR_KEY not in st.session_state:
        popular = safe_call("popular_searches", lambda: sessions.popular_searches(limit=8))
        st.session_state[POPULAR_KEY] = popular or []
    for i, item in enumerate(st.session_state[POPULAR_KEY]):
        st.button(
            f"{item.query} ({item.count})",
            key=f"ka.popular.{i}",
            type="tertiary",
            on_click=prefill_query,
            args=(item.query,),
        )
    if st.button("Refresh lists", key="ka.sidebar.refresh", icon=":material/refresh:"):
        for key in (POPULAR_KEY, state.HISTORY_LOADED, state.PUBLIC_LOADED):
            st.session_state.pop(key, None)
        st.rerun()


def prefill_query(query: str) -> None:
    """Callback: put `query` in the search box and run it."""
    st.session_state[state.QUERY] = query
    st.session_state[state.SEARCH_REQUESTED] = True


def open_session(ctx: AccessContext, session_id: UUID) -> None:
    """Load a session for viewing; the owner also continues searching in it."""
    view = safe_call(
        "get_session", lambda: sessions.get_session(session_id, ctx), user_id=str(ctx.user_id)
    )
    if view is None:
        return
    state.reset_search_session(st.session_state)
    st.session_state[state.HISTORY_LOADED] = True
    st.session_state[state.VIEWED_SESSION] = view
    st.session_state[state.SESSION_FILES] = list(view.files)
    if view.is_owner:
        st.session_state[state.SESSION_ID] = session_id
        st.session_state[state.PUBLIC] = view.summary.visibility == "public"
