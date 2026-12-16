"""Streamlit entry point (`streamlit run src/knowledge_assistant/ui/app.py`). See spec/SPEC-ui.md.

Gate on every rerun: no token -> login page; otherwise resolve the session first and send the
user back to login when it has expired.
"""

import streamlit as st

from knowledge_assistant import identity
from knowledge_assistant.ui import gate
from knowledge_assistant.ui.views import home, login


def main() -> None:
    st.set_page_config(
        page_title="Enterprise Knowledge Assistant",
        page_icon=":material/travel_explore:",
        layout="wide",
    )
    if gate.current_token() is None:
        login.render()
        return
    ctx = gate.resolve_context()
    if ctx is None:
        if gate.current_token() is None:  # expired: state cleared, show login with the flash
            login.render()
        return  # otherwise a safe error was already shown
    try:
        home.render(ctx)
    except identity.SessionExpired:
        gate.expire()
        st.rerun()


main()
