"""Home page: sidebar (sessions, history) and the main pane (filters, results, agent panel)."""

import streamlit as st

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ui import gate


def render(ctx: AccessContext) -> None:
    with st.sidebar:
        st.markdown(f"**{ctx.display_name}**  \n`{ctx.username}`")
        st.button("Log out", key="ka.logout", on_click=gate.sign_out, icon=":material/logout:")
    st.title("Enterprise Knowledge Assistant")
