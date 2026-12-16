"""Home page: sidebar (sessions, history) and the main pane (filters, results, agent panel).

The sidebar renders first so its clicks can still prefill the main pane's widgets this run.
"""

import streamlit as st

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ui.components import (
    agent_panel,
    filter_bar,
    search,
    session_view,
    sidebar,
    uploads,
)


def render(ctx: AccessContext) -> None:
    sidebar.render(ctx)
    st.title("Enterprise Knowledge Assistant")
    session_view.render_new_session_form(ctx)
    session_view.render_viewed_session(ctx)
    options = filter_bar.load_options(ctx)
    filter_bar.render_primary(options)
    filter_bar.render_more(options)
    search.render(ctx)
    uploads.render(ctx)
    st.divider()
    agent_panel.render(ctx)
