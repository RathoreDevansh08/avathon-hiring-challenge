import re
from datetime import UTC, datetime
from uuid import UUID

import pytest

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import Format, SourceSystem, SubType
from knowledge_assistant.sessions import InvalidUpload
from knowledge_assistant.sessions.rules import (
    MAX_UPLOAD_BYTES,
    MAX_WINDOW_DAYS,
    check_window_days,
    upload_doc_id,
    upload_format,
    upload_meta,
)

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
SESSION_ID = UUID("10000000-0000-0000-0000-000000000001")
CTX = AccessContext(
    user_id=UUID("00000000-0000-0000-0000-00000000000a"),
    username="alice.example",
    person_id="person:alice.example",
    display_name="Alice Example",
    team_ids=frozenset({"ops", "legal-procurement"}),
    access_item_ids=frozenset({"general"}),
)


def test_check_window_days_bounds() -> None:
    assert check_window_days(7) == 7
    with pytest.raises(ValueError, match="window_days"):
        check_window_days(0)
    with pytest.raises(ValueError, match="window_days"):
        check_window_days(MAX_WINDOW_DAYS + 1)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("a.pdf", Format.PDF),
        ("B.DOCX", Format.DOCX),
        ("notes.md", Format.MD),
        ("x.txt", Format.TXT),
    ],
)
def test_upload_format_accepts_supported_types(filename: str, expected: Format) -> None:
    assert upload_format(filename, 10) == expected


def test_upload_format_rejects_unsupported_empty_and_oversized_files() -> None:
    with pytest.raises(InvalidUpload, match="unsupported"):
        upload_format("script.exe", 10)
    with pytest.raises(InvalidUpload, match="empty"):
        upload_format("a.md", 0)
    with pytest.raises(InvalidUpload, match="10 MB"):
        upload_format("a.md", MAX_UPLOAD_BYTES + 1)


def test_upload_doc_id_matches_source_meta_pattern_and_is_stable_per_session() -> None:
    first = upload_doc_id(SESSION_ID, 1)

    assert re.fullmatch(r"UPL-[A-Z]{3}-001", first)
    assert upload_doc_id(SESSION_ID, 1) == first
    assert upload_doc_id(SESSION_ID, 12).endswith("-012")


def test_upload_doc_id_rejects_out_of_range_numbers() -> None:
    with pytest.raises(InvalidUpload):
        upload_doc_id(SESSION_ID, 1000)


def test_upload_meta_is_a_session_scoped_upload() -> None:
    meta = upload_meta(
        doc_id="UPL-ABC-001",
        session_id=SESSION_ID,
        filename="Q3 notes.md",
        doc_format=Format.MD,
        ctx=CTX,
        now=T0,
    )

    assert meta.sub_type == SubType.SHAREPOINT_DOC.value
    assert meta.source_system == SourceSystem.UPLOAD
    assert meta.title == "Q3 notes"
    assert meta.access_item_ids == [f"session:{SESSION_ID}"]  # granted to nobody
    assert meta.owning_team == "legal-procurement"
    assert meta.people[0].person == "alice.example"
