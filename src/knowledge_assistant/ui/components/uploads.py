"""Add a file to the current session (pdf/docx/md/txt, max 10 MB) -> sessions.add_session_file.

Uploaded files show as chips; the "Session files only" toggle (filter bar) limits search to them.
"""

import tempfile
from pathlib import Path, PurePath

import streamlit as st

from knowledge_assistant import sessions
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.sessions import SessionFileView
from knowledge_assistant.ui import state
from knowledge_assistant.ui.components.search import ensure_session
from knowledge_assistant.ui.errors import safe_call

ALLOWED_TYPES = ("pdf", "docx", "md", "txt")
MAX_BYTES = 10 * 1024 * 1024
UPLOADER_KEY = "ka.upload.file"
UPLOADED_IDS = "ka.upload.done"  # uploader file ids already ingested


def validate_upload(filename: str, size: int) -> str | None:
    """A user-facing reason the file is rejected, or None when it is acceptable."""
    suffix = PurePath(filename).suffix.lower().lstrip(".")
    if suffix not in ALLOWED_TYPES:
        return f"Only {', '.join(ALLOWED_TYPES)} files can be added."
    if size > MAX_BYTES:
        return "Files must be 10 MB or smaller."
    if size == 0:
        return "That file is empty."
    return None


def render(ctx: AccessContext) -> None:
    with st.expander("Add file to this session", icon=":material/upload_file:"):
        upload = st.file_uploader(
            "PDF, Word, Markdown or text · max 10 MB",
            type=list(ALLOWED_TYPES),
            key=UPLOADER_KEY,
        )
        done: set[str] = st.session_state.setdefault(UPLOADED_IDS, set())
        if upload is not None and upload.file_id not in done:
            problem = validate_upload(upload.name, upload.size)
            if problem:
                st.error(problem)
            else:
                _ingest(ctx, upload.name, upload.getvalue())
                done.add(upload.file_id)
        _chips()


def _ingest(ctx: AccessContext, filename: str, data: bytes) -> None:
    session_id = ensure_session(ctx, f"Files: {filename}")
    if session_id is None:
        return
    safe_name = PurePath(filename).name
    with tempfile.TemporaryDirectory(prefix="ka-upload-") as tmp:
        path = Path(tmp) / safe_name
        path.write_bytes(data)
        with st.spinner(f"Adding {safe_name}…"):
            view = safe_call(
                "add_session_file",
                lambda: sessions.add_session_file(session_id, ctx, path=path, filename=safe_name),
                user_id=str(ctx.user_id),
            )
    if view is not None:
        files: list[SessionFileView] = st.session_state.setdefault(state.SESSION_FILES, [])
        files.append(view)
        st.success(f"Added {safe_name}. Turn on “Session files only” to search just your files.")


def _chips() -> None:
    files: list[SessionFileView] = st.session_state.get(state.SESSION_FILES, [])
    if files:
        st.markdown(" ".join(f":blue-badge[📎 {f.filename}]" for f in files))
