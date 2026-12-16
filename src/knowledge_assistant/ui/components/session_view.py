"""Main-pane session sections: the New-session chooser and a loaded session's transcript.

Everything shown comes from `sessions.get_session`, which already filters results and answers
by the viewer's ACL; the UI only renders what it gets.
"""

from collections.abc import Callable
from typing import Literal

import streamlit as st

from knowledge_assistant import sessions
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval import SearchFilters
from knowledge_assistant.sessions import SessionQueryView, SessionView, Visibility
from knowledge_assistant.ui import filter_state, state
from knowledge_assistant.ui.errors import safe_call

_VISIBILITY_LABELS: dict[Visibility, str] = {
    "private": "🔒 Private (only you)",
    "public": "🌐 Public (others see it, filtered by their own access)",
}


def visibility(value: object) -> Visibility:
    return "public" if value else "private"


def render_new_session_form(ctx: AccessContext) -> None:
    if not st.session_state.get(state.NEW_SESSION_PENDING):
        return
    with st.container(border=True):
        st.subheader("New session")
        choice: Literal["private", "public"] | None = st.radio(
            "Who can see this session?",
            options=("private", "public"),
            format_func=lambda v: _VISIBILITY_LABELS[v],
            key=state.NEW_SESSION_VISIBILITY,
            horizontal=True,
        )
        title = st.text_input("Title (optional)", key="ka.new_session.title")
        left, right = st.columns(2)
        if left.button("Create session", key="ka.new_session.create", type="primary"):
            chosen = visibility(choice == "public")
            session_id = safe_call(
                "create_session",
                lambda: sessions.create_session(
                    ctx, visibility=chosen, title=(title or "").strip() or None
                ),
                user_id=str(ctx.user_id),
            )
            if session_id is not None:
                state.reset_search_session(st.session_state)
                st.session_state[state.SESSION_ID] = session_id
                st.session_state[state.PUBLIC] = chosen == "public"
                st.session_state[state.NEW_SESSION_PENDING] = False
                st.rerun()
        if right.button("Cancel", key="ka.new_session.cancel"):
            st.session_state[state.NEW_SESSION_PENDING] = False
            st.rerun()


def _rerun_query(query: SessionQueryView) -> None:
    """Callback: prefill the query, mode and filters from a past query and search again."""
    st.session_state[state.QUERY] = query.query
    st.session_state[state.MODE] = "fts" if query.mode == "fts" else "semantic"
    st.session_state[state.HYBRID] = query.mode == "hybrid"
    try:
        filters = SearchFilters.model_validate(query.filters)
    except ValueError:
        filters = SearchFilters()
    filter_state.apply_filters_to_state(filters, st.session_state)
    st.session_state[state.SEARCH_REQUESTED] = True


def _open_run(thread_id: str) -> None:
    st.session_state[state.RUN_THREAD] = thread_id


def render_viewed_session(ctx: AccessContext) -> None:
    view: SessionView | None = st.session_state.get(state.VIEWED_SESSION)
    if view is None:
        return
    summary = view.summary
    with st.expander(
        f"{'🌐' if summary.visibility == 'public' else '🔒'} {summary.title or 'Untitled session'}"
        f" · {summary.owner_name} · {len(view.queries)} queries",
        expanded=not view.is_owner,
        key="ka.viewed_session.expander",
    ):
        if view.is_owner:
            _owner_controls(ctx, view)
        else:
            st.caption(
                "Shared by its owner. Results and answers built from documents you can't "
                "access are hidden."
            )
        for query in view.queries:
            _query_row(view, query)
        if view.files:
            st.caption("Files: " + ", ".join(f.filename for f in view.files))
        st.button(
            "Close",
            key="ka.viewed_session.close",
            on_click=lambda: st.session_state.pop(state.VIEWED_SESSION, None),
        )


def _query_row(view: SessionView, query: SessionQueryView) -> None:
    with st.container(border=True):
        st.markdown(f"**{query.ord}. {query.query}**")
        st.caption(
            f"{query.mode} · {len(query.result_doc_ids)} visible results · "
            f"{query.created_at:%Y-%m-%d %H:%M}"
        )
        if query.answer_hidden:
            st.info("The answer is hidden because it used documents you can't access.")
        elif query.answer_text:
            st.markdown(query.answer_text)
        cols = st.columns(2)
        cols[0].button(
            "Search again",
            key=f"ka.viewed_session.rerun.{query.query_id}",
            on_click=_rerun_query,
            args=(query,),
        )
        if view.is_owner and query.agent_thread_id:
            cols[1].button(
                "Open agent run",
                key=f"ka.viewed_session.run.{query.query_id}",
                on_click=_open_run,
                args=(query.agent_thread_id,),
            )


def _owner_action(ctx: AccessContext, name: str, fn: Callable[[], None]) -> None:
    def run() -> bool:
        fn()
        return True

    if safe_call(name, run, user_id=str(ctx.user_id)):
        st.session_state.pop(state.HISTORY_LOADED, None)
        st.session_state.pop(state.PUBLIC_LOADED, None)
        st.session_state.pop(state.VIEWED_SESSION, None)
        st.rerun()


def _owner_controls(ctx: AccessContext, view: SessionView) -> None:
    sid = view.summary.session_id
    cols = st.columns([3, 1, 1])
    new_title = cols[0].text_input(
        "Rename", value=view.summary.title, key="ka.viewed_session.title"
    )
    if cols[1].button("Save title", key="ka.viewed_session.rename") and new_title:
        _owner_action(ctx, "rename_session", lambda: sessions.rename(sid, ctx, new_title))
    if cols[2].button("Archive", key="ka.viewed_session.archive"):
        _owner_action(ctx, "archive_session", lambda: sessions.archive(sid, ctx))
