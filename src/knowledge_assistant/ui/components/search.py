"""Query box -> retrieval.search_documents -> result cards (with Related expander).

Each search is recorded in the current session via sessions.record_search; the session is
created lazily with the Public/Private toggle's visibility.
"""

from uuid import UUID

import streamlit as st

from knowledge_assistant import retrieval, sessions
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval import (
    DocumentHit,
    DocumentResults,
    GraphResult,
    SearchMode,
    SearchRequest,
)
from knowledge_assistant.ui import filter_state as fs
from knowledge_assistant.ui import state
from knowledge_assistant.ui.components import filter_bar
from knowledge_assistant.ui.components.session_view import visibility
from knowledge_assistant.ui.errors import safe_call
from knowledge_assistant.ui.formatting import (
    escape_markdown,
    format_ms,
    match_explainer,
    people_summary,
    snippet_markdown,
)

SEARCH_BUTTON = "ka.search.go"


def ensure_session(ctx: AccessContext, query: str) -> UUID | None:
    """The session to record into; created on first use with the toggle's visibility."""
    current = st.session_state.get(state.SESSION_ID)
    if isinstance(current, UUID):
        return current
    chosen = visibility(st.session_state.get(state.PUBLIC))
    created = safe_call(
        "create_session",
        lambda: sessions.create_session(ctx, visibility=chosen, title=query[:80]),
        user_id=str(ctx.user_id),
    )
    if created is not None:
        st.session_state[state.SESSION_ID] = created
        st.session_state.pop(state.HISTORY_LOADED, None)
    return created


def _apply_visibility_change(ctx: AccessContext) -> None:
    if not st.session_state.pop(filter_bar.VISIBILITY_CHANGED, False):
        return
    session_id = st.session_state.get(state.SESSION_ID)
    if not isinstance(session_id, UUID):
        return  # applied when the session is created
    chosen = visibility(st.session_state.get(state.PUBLIC))
    safe_call(
        "set_visibility",
        lambda: sessions.set_visibility(session_id, ctx, chosen),
        user_id=str(ctx.user_id),
    )
    st.session_state.pop(state.HISTORY_LOADED, None)
    st.session_state.pop(state.PUBLIC_LOADED, None)


def render(ctx: AccessContext) -> None:
    mode = filter_bar.render_toggles()
    _apply_visibility_change(ctx)
    q_col, b_col = st.columns([6, 1], vertical_alignment="bottom")
    q_col.text_input(
        "Search or ask a question",
        key=state.QUERY,
        max_chars=500,
        placeholder="e.g. contracts expiring before June, or what did Anna say about firmware?",
    )
    clicked = b_col.button("Search", key=SEARCH_BUTTON, type="primary", icon=":material/search:")
    requested = bool(st.session_state.pop(state.SEARCH_REQUESTED, False))
    if clicked or requested:
        run_search(ctx, mode)
    render_results(ctx)


def build_request(mode: SearchMode, session_id: UUID | None) -> SearchRequest:
    query = str(st.session_state.get(state.QUERY) or "").strip()
    return SearchRequest(
        query=query,
        mode=mode,
        filters=fs.filters_from_state(st.session_state, session_id=session_id),
        k=int(st.session_state.get(state.TOP_K) or 10),
        rerank=bool(st.session_state.get(state.RERANK)),
        graph_expand=bool(st.session_state.get(state.GRAPH_EXPAND)),
    )


def run_search(ctx: AccessContext, mode: SearchMode) -> None:
    query = str(st.session_state.get(state.QUERY) or "").strip()
    if not query:
        st.warning("Type something to search for.")
        return
    user_id = str(ctx.user_id)
    session_id = ensure_session(ctx, query)
    request = safe_call("build_request", lambda: build_request(mode, session_id), user_id=user_id)
    if request is None:
        return
    with st.status("Searching…", expanded=False) as status:
        results = safe_call(
            "search_documents", lambda: retrieval.search_documents(request, ctx), user_id=user_id
        )
        status.update(
            label="Search done" if results else "Search failed",
            state="complete" if results else "error",
        )
    if results is None:
        return
    st.session_state[state.RESULTS] = results
    st.session_state[state.LAST_REQUEST] = request
    st.session_state.pop(state.RUN_THREAD, None)
    if session_id is not None:
        query_id = safe_call(
            "record_search",
            lambda: sessions.record_search(session_id, ctx, request, results),
            user_id=user_id,
        )
        st.session_state[state.SESSION_QUERY_ID] = query_id
        st.session_state.pop(state.HISTORY_LOADED, None)


# --- results -----------------------------------------------------------------------------------


def _remove_chip(chip_key: str) -> None:
    """Callback: drop one active filter and search again."""
    request = st.session_state.get(state.LAST_REQUEST)
    if not isinstance(request, SearchRequest):
        return
    fs.apply_filters_to_state(fs.remove_chip(request.filters, chip_key), st.session_state)
    st.session_state[state.SEARCH_REQUESTED] = True


def render_active_chips(labels: dict[str, str]) -> None:
    request = st.session_state.get(state.LAST_REQUEST)
    if not isinstance(request, SearchRequest):
        return
    chips = fs.filter_chips(request.filters, labels)
    if not chips:
        return
    cols = st.columns(min(len(chips), 6))
    for i, chip in enumerate(chips):
        cols[i % len(cols)].button(
            f"{chip.label} ✕",
            key=f"ka.chip.search.{chip.key}",
            on_click=_remove_chip,
            args=(chip.key,),
            help="Remove this filter",
        )


def render_results(ctx: AccessContext) -> None:
    results = st.session_state.get(state.RESULTS)
    if not isinstance(results, DocumentResults):
        return
    options = st.session_state.get(state.FILTER_OPTIONS)
    labels = filter_bar.facet_labels(options) if options is not None else {}
    render_active_chips(labels)
    st.caption(
        f"{len(results.hits)} results from {results.total_candidates} candidates · "
        f"{format_ms(results.latency_ms)}"
    )
    if not results.hits:
        st.info("No documents match. Try fewer filters or the other search mode.")
    for hit in results.hits:
        render_card(ctx, hit)


def _badge(color: str, text: str) -> str:
    return f":{color}-badge[{escape_markdown(text)}]"


def title_markdown(hit: DocumentHit) -> str:
    title = escape_markdown(hit.title or hit.doc_id)
    if hit.source_url.startswith(("https://", "http://")):
        return f"#### [{title}]({hit.source_url})"
    return f"#### {title}"


def render_card(ctx: AccessContext, hit: DocumentHit) -> None:
    with st.container(border=True):
        st.markdown(title_markdown(hit))
        st.markdown(
            " ".join(
                [
                    _badge("blue", hit.sub_type.value.replace("_", " ")),
                    _badge("gray", hit.source_system),
                    _badge("violet", hit.format.value),
                    _badge("green", hit.category.value),
                ]
            )
        )
        meta = [people_summary(hit.people), f"{hit.event_at:%Y-%m-%d}", hit.container]
        st.caption(" · ".join(escape_markdown(part) for part in meta if part))
        tags = [_badge("orange", t) for t in hit.topics] + [_badge("red", e) for e in hit.entities]
        if tags:
            st.markdown(" ".join(tags))
        if hit.snippet:
            st.markdown(snippet_markdown(hit.snippet))
        st.caption(f"{escape_markdown(match_explainer(hit.match))} · score {hit.score:.3f}")
        with st.expander("Related", icon=":material/hub:"):
            _related(ctx, hit)


def _pivot(doc_id: str) -> None:
    """Callback: search again around `doc_id` (its 1-hop neighbourhood)."""
    st.session_state[fs.RELATED_DOC] = doc_id
    st.session_state[fs.RELATED_LINKS] = []
    st.session_state[fs.RELATED_HOPS] = 1
    st.session_state[state.SEARCH_REQUESTED] = True


def related_items(result: GraphResult) -> list[tuple[str, str, str]]:
    """(doc_id, title, path) for each related doc, in result order."""
    titles = {
        str(row.get("doc_id")): str(row.get("title"))
        for row in result.rows
        if row.get("doc_id") and row.get("title")
    }
    paths = {p.doc_id: p.path for p in result.paths}
    ordered = list(dict.fromkeys([*result.doc_ids, *paths]))
    return [(d, titles.get(d, d), paths.get(d, "")) for d in ordered]


def _related(ctx: AccessContext, hit: DocumentHit) -> None:
    key = state.RELATED_PREFIX + hit.doc_id
    result = st.session_state.get(key)
    if not isinstance(result, GraphResult):
        if not st.button("Show related documents", key=f"ka.related.load.{hit.doc_id}"):
            return
        result = safe_call(
            "related_docs",
            lambda: retrieval.graph_query("related_docs", {"doc_id": hit.doc_id, "hops": 1}, ctx),
            user_id=str(ctx.user_id),
        )
        if result is None:
            return
        st.session_state[key] = result
    items = related_items(result)
    if not items:
        st.caption("No linked documents you can access.")
    for doc_id, title, path in items:
        cols = st.columns([5, 1], vertical_alignment="center")
        cols[0].markdown(f"**{escape_markdown(title)}**  \n{escape_markdown(path or doc_id)}")
        cols[1].button(
            "Pivot",
            key=f"ka.related.pivot.{hit.doc_id}.{doc_id}",
            on_click=_pivot,
            args=(doc_id,),
            help="Search around this document",
        )
