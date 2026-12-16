"""Session-state keys (all namespaced `ka.*`) and the helpers that read or reset them.

Only widget values, ids and API results live in session state. The password never does: the
login form clears its fields on submit and only the opaque session token is kept.
"""

from collections.abc import MutableMapping
from typing import Any

PREFIX = "ka."

# --- auth --------------------------------------------------------------------------------------
AUTH = "ka.auth"  # the opaque session token (never the password)
FLASH = "ka.flash"  # one-shot message shown on the login page (e.g. "session expired")

# --- search session ----------------------------------------------------------------------------
SESSION_ID = "ka.session_id"  # the session new searches are recorded in (owned by the user)
VIEWED_SESSION = "ka.viewed_session"  # SessionView opened from history / public list
NEW_SESSION_PENDING = "ka.new_session_pending"
NEW_SESSION_VISIBILITY = "ka.new_session_visibility"
PUBLIC = "ka.public"  # Public / Private toggle

# --- query + results ---------------------------------------------------------------------------
QUERY = "ka.query"
MODE = "ka.mode"  # "semantic" | "fts"
HYBRID = "ka.hybrid"  # advanced: overrides MODE with "hybrid"
RERANK = "ka.rerank"
GRAPH_EXPAND = "ka.graph_expand"
TOP_K = "ka.top_k"
SEARCH_REQUESTED = "ka.search_requested"  # set by callbacks (pivot / prefill) to auto-search
RESULTS = "ka.results"  # DocumentResults of the last search
LAST_REQUEST = "ka.last_request"  # SearchRequest of the last search
SESSION_QUERY_ID = "ka.session_query_id"  # id returned by sessions.record_search
FILTER_OPTIONS = "ka.filter_options"
RELATED_PREFIX = "ka.related."  # + doc_id -> GraphResult

# --- sidebar lists -----------------------------------------------------------------------------
HISTORY_ITEMS = "ka.history.items"
HISTORY_CURSOR = "ka.history.cursor"
HISTORY_LOADED = "ka.history.loaded"
PUBLIC_ITEMS = "ka.public_list.items"
PUBLIC_CURSOR = "ka.public_list.cursor"
PUBLIC_LOADED = "ka.public_list.loaded"

# --- agent run ---------------------------------------------------------------------------------
RUN_THREAD = "ka.run.thread_id"
RUN_AUTO = "ka.run.auto_approve"
RUN_WHOLE_CORPUS = "ka.run.whole_corpus"
RUN_RECORDED = "ka.run.recorded"  # thread ids whose answer was recorded in the session
RUN_FEEDBACK = "ka.run.feedback"  # thread ids that already got feedback
RUN_VERSIONS = "ka.run.versions"  # earlier answers of the thread (rewind branches)
RUN_QUERY_ID = "ka.run.session_query_id"  # session query the run belongs to

# --- uploads -----------------------------------------------------------------------------------
SESSION_FILES = "ka.session_files"


def clear_user_state(state: MutableMapping[Any, Any]) -> None:
    """Forget everything that belongs to the signed-in user (logout / expiry)."""
    for key in [k for k in state if isinstance(k, str) and k.startswith(PREFIX)]:
        if key != FLASH:
            del state[key]


def reset_search_session(state: MutableMapping[Any, Any]) -> None:
    """Drop the current search session so the next search starts a new one."""
    for key in (
        SESSION_ID,
        VIEWED_SESSION,
        RESULTS,
        LAST_REQUEST,
        SESSION_QUERY_ID,
        RUN_THREAD,
        RUN_QUERY_ID,
        RUN_VERSIONS,
        SESSION_FILES,
        HISTORY_LOADED,
    ):
        state.pop(key, None)
