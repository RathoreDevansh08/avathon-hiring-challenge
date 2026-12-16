"""Agent panel: start a summary run, follow its steps, review at HITL interrupts, see the answer.

While a run is `running` a fragment polls `agent_workflow.get_run` and re-renders only the
timeline. Any other state renders in the normal script flow, so review forms can write the
filter bar's widget keys (extracted filters become the same chips/controls as typed ones).
"""

import json
from collections.abc import Sequence
from typing import Any, Literal

import streamlit as st

from knowledge_assistant import agent_workflow, sessions, telemetry
from knowledge_assistant.agent_workflow import (
    AgentRequest,
    HitlMode,
    PendingReview,
    ReviewCommand,
    RunStatus,
    RunView,
    StepView,
)
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval import (
    Category,
    DocumentResults,
    SearchFilters,
    SearchRequest,
)
from knowledge_assistant.ui import filter_state as fs
from knowledge_assistant.ui import gate, state
from knowledge_assistant.ui.components.search import ensure_session
from knowledge_assistant.ui.errors import safe_call
from knowledge_assistant.ui.formatting import (
    NODE_LABELS,
    STATUS_ICONS,
    cited_numbers,
    escape_markdown,
    format_ms,
    timeline,
)

LAST_STATE = "ka.run.last_state"
POLL_SECONDS = 1.5
POINT_LABELS = {
    "plan": "the plan (rewritten query, categories, filters)",
    "sources": "the sources (pin or drop documents)",
    "answer": "the draft answer",
}
# Fields with a structured editor; anything else in `editable_fields` gets a JSON box.
_ANSWER_FIELDS = ("draft_answer", "answer")
_SOURCE_FIELDS = ("pinned_doc_ids", "excluded_doc_ids")


# --- start -------------------------------------------------------------------------------------


def render(ctx: AccessContext) -> None:
    st.subheader("Summary", anchor=False)
    results = st.session_state.get(state.RESULTS)
    has_results = isinstance(results, DocumentResults) and bool(results.hits)
    cols = st.columns([3, 2, 2], vertical_alignment="center")
    cols[0].checkbox(
        "Use my whole accessible corpus (not just these results)",
        key=state.RUN_WHOLE_CORPUS,
        # A keyed widget keeps its first value across reruns, so the default must not depend on
        # whether a search has run yet. Without results the run uses the whole corpus anyway.
        value=False,
        disabled=not has_results,
    )
    cols[1].toggle(
        "Auto-approve steps",
        key=state.RUN_AUTO,
        help="Run straight through without stopping for review. Every step stays visible.",
    )
    if cols[2].button(
        "Generate summary", key="ka.run.start", type="primary", icon=":material/auto_awesome:"
    ):
        _start(ctx)
    thread_id = st.session_state.get(state.RUN_THREAD)
    if isinstance(thread_id, str):
        render_run(ctx, thread_id)


def _current_query_id(ctx: AccessContext, request: SearchRequest) -> Any:
    """The session query the answer belongs to; records an empty search when none exists."""
    query_id = st.session_state.get(state.SESSION_QUERY_ID)
    last = st.session_state.get(state.LAST_REQUEST)
    if query_id is not None and isinstance(last, SearchRequest) and last.query == request.query:
        return query_id
    session_id = ensure_session(ctx, request.query)
    if session_id is None:
        return None
    empty = DocumentResults(hits=[], total_candidates=0, latency_ms=0.0)
    return safe_call(
        "record_search",
        lambda: sessions.record_search(session_id, ctx, request, empty),
        user_id=str(ctx.user_id),
    )


def _start(ctx: AccessContext) -> None:
    query = str(st.session_state.get(state.QUERY) or "").strip()
    if not query:
        st.warning("Type a question first.")
        return
    results = st.session_state.get(state.RESULTS)
    last = st.session_state.get(state.LAST_REQUEST)
    session_id = ensure_session(ctx, query)
    if isinstance(last, SearchRequest) and last.query == query:
        filters = last.filters
    else:
        filters = fs.filters_from_state(st.session_state, session_id=session_id)
    use_results = isinstance(results, DocumentResults) and not st.session_state.get(
        state.RUN_WHOLE_CORPUS
    )
    candidates = [h.doc_id for h in results.hits] if use_results and results else []
    mode: HitlMode = "auto" if st.session_state.get(state.RUN_AUTO) else "manual"
    user_id = str(ctx.user_id)

    def start() -> RunStatus:
        request = AgentRequest(
            query=query, filters=filters, candidate_doc_ids=candidates, session_id=session_id
        )
        return agent_workflow.start_run(request, ctx, hitl_mode=mode)

    with st.status("Starting the agent…", expanded=False):
        status = safe_call("start_run", start, user_id=user_id)
    if status is None:
        return
    search_request = (
        last
        if isinstance(last, SearchRequest) and last.query == query
        else safe_call("build_request", lambda: SearchRequest(query=query[:500], filters=filters))
    )
    query_id = _current_query_id(ctx, search_request) if search_request else None
    st.session_state[state.RUN_THREAD] = status.thread_id
    st.session_state[state.RUN_QUERY_ID] = query_id
    st.session_state[state.RUN_VERSIONS] = []
    _after_status(status)


def _after_status(status: RunStatus) -> None:
    st.session_state[LAST_STATE] = status.state
    st.rerun()


def _resume(ctx: AccessContext, thread_id: str, command: ReviewCommand) -> None:
    status = safe_call(
        "resume",
        lambda: agent_workflow.resume(thread_id, ctx, command),
        user_id=str(ctx.user_id),
    )
    if status is not None:
        _after_status(status)


# --- run view ----------------------------------------------------------------------------------


def render_run(ctx: AccessContext, thread_id: str) -> None:
    if st.session_state.get(LAST_STATE) == "running":
        _poll(thread_id)
        return
    run = safe_call(
        "get_run", lambda: agent_workflow.get_run(thread_id, ctx), user_id=str(ctx.user_id)
    )
    if run is None:
        return
    if run.state == "running":
        _after_status(run)
    st.session_state[LAST_STATE] = run.state
    _render_timeline(run)
    _render_intermediate(run)
    if run.state == "awaiting_review" and run.pending is not None:
        _render_review(ctx, run, run.pending)
    elif run.state == "completed":
        _render_answer(ctx, run)
    elif run.state == "refused":
        st.warning(
            "This question is outside what the assistant can answer from company documents."
            + (f"\n\n{run.refusal_reason}" if run.refusal_reason else "")
        )
    elif run.state == "failed":
        reference = f" (trace id: `{run.trace_id}`)" if run.trace_id else ""
        st.error("The summary run failed. Please try again." + reference)
    if run.state != "running":
        _render_rewind(ctx, run)


@st.fragment(run_every=POLL_SECONDS)
def _poll(thread_id: str) -> None:
    """Re-render only the timeline until the run leaves `running`, then rerun the page."""
    ctx = gate.resolve_context()
    if ctx is None:
        st.rerun()
        return
    run = safe_call(
        "get_run", lambda: agent_workflow.get_run(thread_id, ctx), user_id=str(ctx.user_id)
    )
    if run is None:
        return
    if run.state != "running":
        st.session_state[LAST_STATE] = run.state
        st.rerun()
    with st.status("The agent is working…", state="running", expanded=True):
        _render_timeline(run)


def _render_timeline(run: RunView) -> None:
    st.markdown(f"**Run** `{run.thread_id}` · {run.hitl_mode} mode · {run.state}")
    for row in timeline(run):
        latency = f" · {format_ms(row.latency_ms)}" if row.latency_ms is not None else ""
        label = f"{STATUS_ICONS[row.status]} {NODE_LABELS[row.node]}{latency}"
        if row.step_index is None:
            st.caption(label + (f" · {row.summary}" if row.summary else ""))
            continue
        step = run.steps[row.step_index]
        with st.expander(label + (f" · {step.summary}" if step.summary else "")):
            st.caption(f"Started {step.started_at:%H:%M:%S} · review: {step.review_action}")
            if step.output:
                st.json(step.output, expanded=False)


def _render_intermediate(run: RunView) -> None:
    if not (run.rewritten_query or run.categories or run.configs or run.findings):
        return
    with st.expander("Plan and findings", icon=":material/account_tree:"):
        if run.rewritten_query:
            st.markdown(f"**Rewritten query:** {escape_markdown(run.rewritten_query)}")
        if run.question_shape:
            st.markdown(f"**Question shape:** {run.question_shape}")
        if run.categories:
            st.markdown("**Categories:** " + ", ".join(c.value for c in run.categories))
        if run.configs:
            st.dataframe(
                [c.model_dump(mode="json") for c in run.configs], hide_index=True, width="stretch"
            )
        if run.findings:
            st.dataframe(_findings_rows(run), hide_index=True, width="stretch")


def _findings_rows(run: RunView) -> list[dict[str, object]]:
    return [
        {
            "category": f.category.value,
            "claim": f.claim,
            "confidence": round(f.confidence, 2),
            "chunks": ", ".join(f.chunk_ids),
            "graph evidence": "; ".join(f.graph_evidence),
        }
        for f in run.findings
    ]


# --- review (HITL) -----------------------------------------------------------------------------


def _review_prefix(run: RunView, pending: PendingReview) -> str:
    return f"ka.review.{run.thread_id}.{pending.point}.{len(run.steps)}"


def _render_review(ctx: AccessContext, run: RunView, pending: PendingReview) -> None:
    prefix = _review_prefix(run, pending)
    with st.container(border=True):
        st.markdown(f"⏸️ **Review {POINT_LABELS.get(pending.point, pending.point)}**")
        approve_tab, edit_tab, regen_tab = st.tabs(["Approve", "Edit", "Regenerate"])
        with approve_tab:
            _payload_preview(run, pending)
            if st.button("Approve and continue", key=f"{prefix}.approve", type="primary"):
                _resume(ctx, run.thread_id, ReviewCommand(action="approve"))
        with edit_tab:
            patch = _edit_form(run, pending, prefix)
            if st.button("Apply edits and continue", key=f"{prefix}.edit", type="primary"):
                if patch is None:
                    st.error("Fix the highlighted fields first.")
                elif not patch:
                    st.info("Nothing changed; use Approve instead.")
                else:
                    _resume(ctx, run.thread_id, ReviewCommand(action="edit", patch=patch))
        with regen_tab:
            instruction = st.text_area(
                "What should change?",
                key=f"{prefix}.instruction",
                placeholder="e.g. focus on the 2026 contracts and keep it under 5 bullets",
            )
            if st.button("Regenerate", key=f"{prefix}.regenerate"):
                if not (instruction or "").strip():
                    st.warning("Say what should change.")
                else:
                    command = ReviewCommand(action="reject", instruction=instruction.strip())
                    _resume(ctx, run.thread_id, command)


def _payload_preview(run: RunView, pending: PendingReview) -> None:
    payload = pending.payload
    if pending.point == "plan":
        rewritten = payload.get("rewritten_query") or run.rewritten_query
        if rewritten:
            st.markdown(f"**Rewritten query:** {escape_markdown(str(rewritten))}")
        cats = payload.get("categories") or [c.value for c in run.categories]
        st.markdown("**Categories:** " + (", ".join(str(c) for c in cats) or "none"))
        chips = fs.filter_chips(_payload_filters(run, pending))
        st.markdown("**Filters:** " + (" · ".join(c.label for c in chips) or "none"))
    elif pending.point == "sources":
        for source in _payload_sources(pending):
            st.markdown(f"- {escape_markdown(source['title'])} (`{source['doc_id']}`)")
    elif pending.point == "answer":
        st.markdown(str(payload.get("draft_answer") or payload.get("answer") or run.answer or ""))
    with st.expander("Raw review payload"):
        st.json(payload, expanded=False)


def _payload_filters(run: RunView, pending: PendingReview) -> SearchFilters:
    raw = pending.payload.get("filters")
    if isinstance(raw, dict):
        try:
            return SearchFilters.model_validate(raw)
        except ValueError:
            pass
    return run.filters


def _payload_sources(pending: PendingReview) -> list[dict[str, str]]:
    """Sources offered at HITL#2 as [{doc_id, title}], tolerant of the payload's exact shape."""
    payload = pending.payload
    raw = payload.get("candidates") or payload.get("sources") or payload.get("merged_chunks") or []
    out: dict[str, dict[str, str]] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("doc_id"):
                doc_id = str(item["doc_id"])
                out.setdefault(doc_id, {"doc_id": doc_id, "title": str(item.get("title", doc_id))})
            elif isinstance(item, str):
                out.setdefault(item, {"doc_id": item, "title": item})
    return list(out.values())


def _edit_form(run: RunView, pending: PendingReview, prefix: str) -> dict[str, Any] | None:
    """Widgets for `pending.editable_fields`; returns the patch of changed fields (None if bad)."""
    patch: dict[str, Any] = {}
    ok = True
    fields = list(pending.editable_fields)
    payload = pending.payload
    if "rewritten_query" in fields:
        original = str(payload.get("rewritten_query") or run.rewritten_query or "")
        value = st.text_input("Rewritten query", value=original, key=f"{prefix}.rewritten")
        if value and value != original:
            patch["rewritten_query"] = value
    if "categories" in fields:
        original_cats = [str(c) for c in payload.get("categories") or run.categories]
        chosen = st.multiselect(
            "Categories",
            [c.value for c in Category],
            default=[c for c in original_cats if c in {x.value for x in Category}],
            key=f"{prefix}.categories",
        )
        if sorted(chosen) != sorted(original_cats):
            patch["categories"] = chosen
    if "filters" in fields:
        edited = _filters_editor(run, pending, prefix)
        if edited != _payload_filters(run, pending):
            patch["filters"] = edited.model_dump(mode="json", by_alias=True)
    if any(f in fields for f in _SOURCE_FIELDS):
        patch.update(_sources_editor(pending, prefix))
    for field in _ANSWER_FIELDS:
        if field in fields:
            original = str(payload.get(field) or run.answer or "")
            text = st.text_area("Answer", value=original, height=240, key=f"{prefix}.{field}")
            if text != original:
                patch[field] = text
    handled = {"rewritten_query", "categories", "filters", *_SOURCE_FIELDS, *_ANSWER_FIELDS}
    for field in [f for f in fields if f not in handled]:
        original_json = json.dumps(payload.get(field), indent=2, default=str)
        text = st.text_area(f"{field} (JSON)", value=original_json, key=f"{prefix}.json.{field}")
        if text != original_json:
            try:
                patch[field] = json.loads(text)
            except json.JSONDecodeError:
                st.error(f"`{field}` isn't valid JSON.")
                ok = False
    return patch if ok else None


def _filters_editor(run: RunView, pending: PendingReview, prefix: str) -> SearchFilters:
    """Extracted filters as removable chips; can be swapped with the filter bar's controls."""
    key = f"{prefix}.filters"
    if not isinstance(st.session_state.get(key), SearchFilters):
        st.session_state[key] = _payload_filters(run, pending)
    working: SearchFilters = st.session_state[key]
    st.markdown("**Filters the agent will use**")
    chips = fs.filter_chips(working)
    if not chips:
        st.caption("No filters.")
    cols = st.columns(min(max(len(chips), 1), 4))
    for i, chip in enumerate(chips):
        cols[i % len(cols)].button(
            f"{chip.label} ✕",
            key=f"{prefix}.chip.{chip.key}",
            on_click=_drop_review_chip,
            args=(key, chip.key),
        )
    c1, c2 = st.columns(2)
    c1.button(
        "Edit these in the filter bar",
        key=f"{prefix}.to_bar",
        on_click=fs.apply_filters_to_state,
        args=(working, st.session_state),
        help="Loads them into the filter controls above; then come back and use them.",
    )
    c2.button(
        "Use the filter bar's filters",
        key=f"{prefix}.from_bar",
        on_click=_take_bar_filters,
        args=(key,),
    )
    return working


def _drop_review_chip(key: str, chip_key: str) -> None:
    current = st.session_state.get(key)
    if isinstance(current, SearchFilters):
        st.session_state[key] = fs.remove_chip(current, chip_key)


def _take_bar_filters(key: str) -> None:
    session_id = st.session_state.get(state.SESSION_ID)
    st.session_state[key] = fs.filters_from_state(st.session_state, session_id=session_id)


def _sources_editor(pending: PendingReview, prefix: str) -> dict[str, list[str]]:
    sources = _payload_sources(pending)
    if not sources:
        st.caption("No sources to adjust.")
        return {}
    st.markdown("**Sources** (pin to always use, drop to exclude)")
    pinned: list[str] = []
    dropped: list[str] = []
    for source in sources:
        choice = st.radio(
            source["title"],
            options=("keep", "pin", "drop"),
            horizontal=True,
            key=f"{prefix}.src.{source['doc_id']}",
        )
        if choice == "pin":
            pinned.append(source["doc_id"])
        elif choice == "drop":
            dropped.append(source["doc_id"])
    patch: dict[str, list[str]] = {}
    if pinned and "pinned_doc_ids" in pending.editable_fields:
        patch["pinned_doc_ids"] = pinned
    if dropped and "excluded_doc_ids" in pending.editable_fields:
        patch["excluded_doc_ids"] = dropped
    return patch


# --- answer ------------------------------------------------------------------------------------


def _faithfulness_badge(score: float | None) -> None:
    if score is None:
        return
    color: Literal["green", "orange", "red"] = (
        "green" if score >= 0.8 else "orange" if score >= 0.5 else "red"
    )
    st.badge(f"Faithfulness {score:.0%}", color=color, icon=":material/verified:")


def _render_answer(ctx: AccessContext, run: RunView) -> None:
    with st.container(border=True):
        st.markdown("### Answer")
        _faithfulness_badge(run.faithfulness)
        st.markdown(run.answer or "_No answer text._")
        _render_citations(run)
        if run.unsupported_claims:
            with st.expander(f"⚠️ {len(run.unsupported_claims)} unsupported claim(s)"):
                for claim in run.unsupported_claims:
                    st.markdown(f"- {escape_markdown(claim)}")
        if run.question_shape in ("relational", "mixed"):
            _render_relational(run)
        _feedback(ctx, run)
    _record_answer(ctx, run)
    _render_versions(run)


def _render_citations(run: RunView) -> None:
    if not run.citations:
        return
    by_n = {c.n: c for c in run.citations}
    order = [n for n in cited_numbers(run.answer or "") if n in by_n]
    order += [n for n in sorted(by_n) if n not in order]
    st.caption("Sources (click a number to see the quote)")
    cols = st.columns(min(len(order), 8))
    for i, n in enumerate(order):
        citation = by_n[n]
        with cols[i % len(cols)].popover(f"[{n}]", width="stretch"):
            st.markdown(f"**{escape_markdown(citation.title)}**")
            st.caption(f"{citation.doc_id} · chunk {citation.chunk_id}")
            st.markdown("> " + escape_markdown(citation.quote).replace("\n", "\n> "))


def relational_rows(steps: Sequence[StepView]) -> list[dict[str, Any]]:
    """Table rows (people, decisions, action items, timeline) that steps put under "rows"."""
    rows: list[dict[str, Any]] = []
    for step in steps:
        raw = step.output.get("rows")
        if isinstance(raw, list):
            rows.extend(r for r in raw if isinstance(r, dict))
    return rows


_DATE_KEYS = ("date", "event_at", "decided_at", "due", "at")


def _render_relational(run: RunView) -> None:
    rows = relational_rows(run.steps)
    if rows:
        date_key = next((k for k in _DATE_KEYS if all(k in r for r in rows)), None)
        if date_key:
            st.markdown("**Timeline**")
            rows = sorted(rows, key=lambda r: str(r.get(date_key)))
        else:
            st.markdown("**Details**")
        st.dataframe(_with_links(rows), hide_index=True, width="stretch")
    elif run.findings:
        st.markdown("**Findings**")
        st.dataframe(_findings_rows(run), hide_index=True, width="stretch")


def _with_links(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add the source title from the current results so each row names its document."""
    results = st.session_state.get(state.RESULTS)
    titles = (
        {h.doc_id: h.title for h in results.hits} if isinstance(results, DocumentResults) else {}
    )
    return [
        {**row, "source": titles.get(str(row.get("doc_id")), row.get("doc_id", ""))} for row in rows
    ]


def _feedback(ctx: AccessContext, run: RunView) -> None:
    sent: set[str] = st.session_state.setdefault(state.RUN_FEEDBACK, set())
    if run.thread_id in sent:
        st.caption("Thanks for the feedback.")
        return
    if run.trace_id is None:
        return
    rating = st.feedback("thumbs", key=f"ka.run.feedback.{run.thread_id}")
    if rating is None:
        return
    trace_id = run.trace_id
    value: Literal[-1, 1] = 1 if rating == 1 else -1

    def send() -> bool:
        telemetry.record_feedback(trace_id, str(ctx.user_id), value)
        return True

    done = safe_call("record_feedback", send, user_id=str(ctx.user_id))
    if done:
        sent.add(run.thread_id)


def _record_answer(ctx: AccessContext, run: RunView) -> None:
    query_id = st.session_state.get(state.RUN_QUERY_ID)
    if query_id is None:
        return
    recorded: set[str] = st.session_state.setdefault(state.RUN_RECORDED, set())
    marker = f"{run.thread_id}:{len(run.steps)}"
    if marker in recorded:
        return
    safe_call(
        "record_answer",
        lambda: sessions.record_answer(query_id, ctx, run),
        user_id=str(ctx.user_id),
    )
    recorded.add(marker)
    st.session_state.pop(state.HISTORY_LOADED, None)


def _render_versions(run: RunView) -> None:
    versions: list[tuple[str, str]] = st.session_state.setdefault(state.RUN_VERSIONS, [])
    marker = f"{len(run.steps)}"
    if not any(m == marker for m, _ in versions):
        versions.append((marker, run.answer or ""))
    if len(versions) > 1:
        with st.expander(f"Versions ({len(versions)})", icon=":material/history:"):
            for i, (_, answer) in enumerate(versions, start=1):
                st.markdown(f"**Version {i}**")
                st.markdown(answer or "_empty_")


# --- jump to step (rewind) ---------------------------------------------------------------------


def _render_rewind(ctx: AccessContext, run: RunView) -> None:
    with st.expander("Jump to step", icon=":material/undo:"):
        prefix = f"ka.rewind.{run.thread_id}"
        if not st.toggle("Load steps", key=f"{prefix}.load"):
            st.caption("Pick an earlier step, edit it and resume from there.")
            return
        steps = safe_call(
            "list_steps",
            lambda: agent_workflow.list_steps(run.thread_id, ctx),
            user_id=str(ctx.user_id),
        )
        if not steps:
            st.caption("No steps to rewind to.")
            return
        by_id = {s.checkpoint_id: s for s in steps}
        checkpoint_id = st.selectbox(
            "Step",
            list(by_id),
            format_func=lambda cid: (
                f"{NODE_LABELS[by_id[cid].node]} · {by_id[cid].started_at:%H:%M:%S}"
                + (f" · {by_id[cid].summary}" if by_id[cid].summary else "")
            ),
            key=f"{prefix}.checkpoint",
        )
        patch: dict[str, Any] = {}
        rewritten = st.text_input(
            "New rewritten query (optional)", value="", key=f"{prefix}.rewritten"
        )
        if rewritten.strip():
            patch["rewritten_query"] = rewritten.strip()
        cats = st.multiselect(
            "Categories (optional)", [c.value for c in Category], key=f"{prefix}.categories"
        )
        if cats:
            patch["categories"] = cats
        extra = st.text_area("Other state edits (JSON, optional)", value="{}", key=f"{prefix}.json")
        try:
            parsed = json.loads(extra or "{}")
        except json.JSONDecodeError:
            parsed = None
            st.error("The JSON edits aren't valid.")
        if isinstance(parsed, dict):
            patch.update(parsed)
        go = st.button("Rewind and resume", key=f"{prefix}.go", disabled=parsed is None)
        if go and checkpoint_id is not None:
            status = safe_call(
                "rewind",
                lambda: agent_workflow.rewind(run.thread_id, checkpoint_id, ctx, patch=patch),
                user_id=str(ctx.user_id),
            )
            if status is not None:
                st.session_state[state.RUN_THREAD] = status.thread_id
                _after_status(status)
