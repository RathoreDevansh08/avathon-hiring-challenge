"""Primary filter bar + "More filters" expander + search-mode / visibility toggles.

Every widget writes a `ka.f.*` key; `filter_state.filters_from_state` turns them into
`SearchFilters`. Options and counts come from `retrieval.list_filter_options` (visible docs only).
"""

from collections.abc import Sequence
from typing import Any

import streamlit as st

from knowledge_assistant import retrieval
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval import (
    Category,
    DateKind,
    FacetValue,
    FilterOptions,
    Format,
    LinkType,
    Role,
    SearchMode,
    Sensitivity,
    SubType,
)
from knowledge_assistant.ui import filter_state as fs
from knowledge_assistant.ui import state
from knowledge_assistant.ui.errors import safe_call

SCOPE_LABELS = {"global": "Global", "team": "Team", "personal": "Personal"}


def load_options(ctx: AccessContext) -> FilterOptions:
    cached = st.session_state.get(state.FILTER_OPTIONS)
    if isinstance(cached, FilterOptions):
        return cached
    options = safe_call(
        "list_filter_options",
        lambda: retrieval.list_filter_options(ctx),
        user_id=str(ctx.user_id),
    )
    if options is None:
        return FilterOptions()
    st.session_state[state.FILTER_OPTIONS] = options
    return options


def facet_labels(options: FilterOptions) -> dict[str, str]:
    """id -> display label across every facet, for chips."""
    labels: dict[str, str] = {}
    for facets in (
        options.people,
        options.containers,
        options.teams,
        options.topics,
        options.entities,
        options.sub_types,
    ):
        labels.update({f.value: f.label for f in facets})
    return labels


def _facet_select(label: str, key: str, facets: Sequence[FacetValue], **kwargs: Any) -> None:
    by_value = {f.value: f for f in facets}
    # Keep values already chosen (e.g. set by a chip or pivot) selectable even without a facet.
    chosen = [str(v) for v in st.session_state.get(key, [])]
    values = list(by_value) + [v for v in chosen if v not in by_value]

    def fmt(value: str) -> str:
        facet = by_value.get(value)
        return f"{facet.label} ({facet.count})" if facet else value

    st.multiselect(label, values, format_func=fmt, key=key, **kwargs)


def _enum_select(label: str, key: str, values: Sequence[str]) -> None:
    st.multiselect(label, list(values), format_func=lambda v: v.replace("_", " "), key=key)


def _seed_defaults() -> None:
    st.session_state.setdefault(fs.SCOPE, "global")
    st.session_state.setdefault(fs.DATE_KIND, DateKind.EVENT.value)
    st.session_state.setdefault(fs.DATE_RANGE, ())
    st.session_state.setdefault(fs.RELATED_HOPS, 1)
    st.session_state.setdefault(state.MODE, "semantic")
    st.session_state.setdefault(state.TOP_K, 10)


def render_primary(options: FilterOptions) -> None:
    _seed_defaults()
    cols = st.columns([3, 3, 2, 2, 2])
    with cols[0]:
        _facet_select("Author", fs.AUTHORS, options.people, placeholder="Anyone")
    with cols[1]:
        st.date_input(
            "Date range",
            value=[],
            min_value=options.date_min,
            max_value=options.date_max,
            key=fs.DATE_RANGE,
        )
    with cols[2]:
        st.radio(
            "Scope",
            options=fs.SCOPES,
            format_func=lambda v: SCOPE_LABELS[v],
            key=fs.SCOPE,
            horizontal=True,
            help="Global: everything you can access · Team: your team's · Personal: yours",
        )
    with cols[3]:
        if options.formats:
            _facet_select("File format", fs.FORMATS, options.formats)
        else:
            _enum_select("File format", fs.FORMATS, [f.value for f in Format])
    with cols[4]:
        if options.categories:
            _facet_select("Category", fs.CATEGORIES, options.categories)
        else:
            _enum_select("Category", fs.CATEGORIES, [c.value for c in Category])


def render_more(options: FilterOptions) -> None:
    with st.expander("More filters", icon=":material/tune:", key="ka.f.more"):
        c1, c2, c3 = st.columns(3)
        with c1:
            _facet_select("Person", fs.PEOPLE, options.people)
            _enum_select("…in role", fs.PEOPLE_ROLES, [r.value for r in Role])
            st.selectbox(
                "Date kind (for the date range)",
                [k.value for k in DateKind],
                format_func=lambda v: v.replace("_", " "),
                key=fs.DATE_KIND,
            )
            if options.sub_types:
                _facet_select("Doc type", fs.SUB_TYPES, options.sub_types)
            else:
                _enum_select("Doc type", fs.SUB_TYPES, [s.value for s in SubType])
            st.text_input(
                "Source systems", key=fs.SOURCE_SYSTEMS, placeholder="e.g. outlook, github"
            )
        with c2:
            _facet_select(
                "Container (channel / repo / space / series)", fs.CONTAINERS, [*options.containers]
            )
            _facet_select("Team", fs.TEAMS, options.teams)
            _facet_select("Project / Organization / System", fs.ENTITIES, options.entities)
            _facet_select("Topic", fs.TOPICS, options.topics)
            _facet_select("Speaker", fs.SPEAKERS, options.people)
        with c3:
            _attribute_inputs()
            _enum_select("Sensitivity", fs.SENSITIVITY, [s.value for s in Sensitivity])
            st.checkbox("Latest version only", key=fs.LATEST_ONLY)
        st.markdown("**Related to a document**")
        r1, r2, r3 = st.columns([2, 3, 1])
        r1.text_input("Doc id", key=fs.RELATED_DOC, placeholder="e.g. ENT-CON-003")
        with r2:
            _enum_select("Link types (any if empty)", fs.RELATED_LINKS, [t.value for t in LinkType])
        r3.number_input("Hops", min_value=1, max_value=3, step=1, key=fs.RELATED_HOPS)
        st.markdown("**Search engine (advanced)**")
        a1, a2, a3, a4 = st.columns(4)
        a1.checkbox("Hybrid mode", key=state.HYBRID, help="Text + semantic + graph, fused")
        a2.checkbox("Rerank", key=state.RERANK)
        a3.checkbox("Graph expansion", key=state.GRAPH_EXPAND)
        a4.number_input("Results", min_value=1, max_value=50, step=1, key=state.TOP_K)
        st.button(
            "Clear all filters",
            key="ka.f.clear",
            on_click=fs.clear_filters,
            args=(st.session_state,),
        )


def _attribute_inputs() -> None:
    """Status / attribute filters for the chosen doc types (all when none is chosen)."""
    chosen = [SubType(v) for v in st.session_state.get(fs.SUB_TYPES, [])]
    keys = (
        list(dict.fromkeys(k for s in chosen for k in fs.ATTRS_BY_SUBTYPE.get(s, ())))
        if chosen
        else []
    )
    if not keys:
        st.caption("Pick a doc type to filter by its status attributes.")
    for key in keys:
        st.text_input(key, key=fs.attr_key(key), placeholder="value (comma = any of)")


def render_toggles() -> SearchMode:
    """Semantic/FTS (Hybrid when the advanced box is ticked) and Public/Private. Returns mode."""
    cols = st.columns([2, 2, 3])
    with cols[0]:
        st.radio(
            "Search mode",
            options=("semantic", "fts"),
            format_func=lambda v: {"semantic": "Semantic", "fts": "Full text"}[v],
            key=state.MODE,
            horizontal=True,
            disabled=bool(st.session_state.get(state.HYBRID)),
        )
    with cols[1]:
        st.toggle(
            "Public session",
            key=state.PUBLIC,
            help="Public sessions are listed for everyone; each viewer still sees only "
            "documents they can access.",
            on_change=_mark_visibility_changed,
        )
    with cols[2]:
        st.toggle("Session files only", key=fs.SESSION_FILES_ONLY)
    if st.session_state.get(state.HYBRID):
        return "hybrid"
    return "fts" if st.session_state.get(state.MODE) == "fts" else "semantic"


VISIBILITY_CHANGED = "ka.visibility_changed"


def _mark_visibility_changed() -> None:
    st.session_state[VISIBILITY_CHANGED] = True
