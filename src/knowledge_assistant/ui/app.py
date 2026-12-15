"""Placeholder entry page: shows the platform health checks.

Scaffold from platform task T1.11 so the container has something to serve; the `ui` module
(spec/SPEC-ui.md) replaces this with the login and home pages.
"""

import streamlit as st

from knowledge_assistant.platform.health import default_checks, run_checks

st.set_page_config(page_title="Enterprise Knowledge Assistant", layout="centered")
st.title("Enterprise Knowledge Assistant")
st.caption("Platform status. The search and agent UI arrive with the ui module.")

include_llm = st.toggle("Include LLM ping", value=True)
with st.spinner("Checking services..."):
    results = run_checks(default_checks(include_llm=include_llm))

for result in results:
    icon = "✅" if result.ok else "❌"
    st.markdown(f"{icon} **{result.name}** — {result.detail}")

if all(result.ok for result in results):
    st.success("All services are ready.")
else:
    st.error("Some services are not ready. See the failing rows above.")
