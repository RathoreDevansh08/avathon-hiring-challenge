from datetime import UTC, datetime
from pathlib import Path

import pytest
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from knowledge_assistant.ingestion.errors import ParseError
from knowledge_assistant.ingestion.parsers import (
    assemble,
    parse_document,
    parse_html_text,
    parse_json_value,
    parse_markdown_text,
)
from knowledge_assistant.sample_data import Format


def test_markdown_sections_keep_heading_path() -> None:
    blocks = parse_markdown_text("# Runbook\nintro\n## Escalation\nCall on-call.\n# Other\nx")
    assert [b.section_path for b in blocks] == ["Runbook", "Runbook > Escalation", "Other"]
    assert blocks[1].text.startswith("## Escalation")


def test_markdown_transcript_lines_become_messages() -> None:
    text = (
        "# Sync\n"
        "Date: 2026-02-10\n"
        "Priya: Notice period is 90 days.\n"
        "Rahul Mehta: Agreed.\n"
        "**Anna:** I will draft the letter.\n"
    )
    blocks = parse_markdown_text(text)
    messages = [b for b in blocks if b.is_message]
    assert [b.speaker for b in messages] == ["Priya", "Rahul Mehta", "Anna"]
    assert not any(b.speaker == "Date" for b in blocks)


def test_assemble_offsets_match_text() -> None:
    doc = assemble(parse_markdown_text("# A\none\n\n# B\ntwo"))
    for positioned in doc.blocks:
        assert doc.text[positioned.char_start : positioned.char_end] == positioned.block.text


def test_json_email_thread_renders_speaker_headers() -> None:
    data = {
        "subject": "Voltix renewal",
        "messages": [
            {"from": "priya.nair@avathon.example", "sent_at": "2026-02-01T09:00:00Z", "body": "Hi"},
            {"from": {"name": "Rahul Mehta"}, "sent_at": "2026-02-02T10:00:00", "body": "Ok"},
        ],
    }
    blocks = parse_json_value(data)
    messages = [b for b in blocks if b.is_message]
    assert messages[0].text == "[priya.nair@avathon.example @ 2026-02-01T09:00:00+00:00] Hi"
    assert messages[1].speaker == "Rahul Mehta"
    assert messages[1].at == datetime(2026, 2, 2, 10, tzinfo=UTC)


def test_json_teams_nested_replies_are_flattened() -> None:
    data = {
        "channel": "grid-ops",
        "messages": [
            {
                "author": "anna.berg",
                "posted_at": "2026-01-01T08:00:00Z",
                "text": "Firmware?",
                "replies": [{"author": "rahul.mehta", "text": "Rolling out."}],
            },
        ],
    }
    blocks = parse_json_value(data)
    assert [b.speaker for b in blocks if b.is_message] == ["anna.berg", "rahul.mehta"]
    assert any("channel: grid-ops" in b.text for b in blocks)


def test_json_github_body_is_an_authored_message() -> None:
    data = {
        "title": "Fix reminders",
        "author": "lena",
        "created_at": "2026-03-01T00:00:00Z",
        "body": "Closes #37",
        "comments": [{"author": "omar", "body": "LGTM"}],
    }
    blocks = parse_json_value(data)
    assert [b.speaker for b in blocks if b.is_message] == ["lena", "omar"]


def test_html_keeps_headings_lists_and_tables() -> None:
    html = (
        "<html><body><h1>Space</h1><p>Intro <b>bold</b></p><h2>Steps</h2>"
        "<ul><li><p>one</p></li><li>two</li></ul>"
        "<table><tr><th>k</th><th>v</th></tr><tr><td>a</td><td>1</td></tr></table>"
        "<script>ignored()</script></body></html>"
    )
    blocks = parse_html_text(html)
    assert [b.section_path for b in blocks] == ["Space", "Space > Steps"]
    assert "Intro bold" in blocks[0].text
    assert "- one" in blocks[1].text
    assert "a | 1" in blocks[1].text
    assert "ignored" not in "".join(b.text for b in blocks)


def test_docx_headings_and_tables(tmp_path: Path) -> None:
    document = Document()
    document.add_heading("Master Services Agreement", level=1)
    document.add_paragraph("Notice period is 90 days.")
    document.add_heading("Fees", level=2)
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Annual fee"
    table.rows[0].cells[1].text = "120000 EUR"
    path = tmp_path / "c.docx"
    document.save(str(path))

    parsed = parse_document(path, Format.DOCX)
    paths = [b.block.section_path for b in parsed.blocks]
    assert paths == ["Master Services Agreement", "Master Services Agreement > Fees"]
    assert "Annual fee | 120000 EUR" in parsed.text


def test_pdf_pages(tmp_path: Path) -> None:
    path = tmp_path / "r.pdf"
    canvas = Canvas(str(path), pagesize=A4)
    canvas.drawString(72, 800, "Monthly ops report")
    canvas.showPage()
    canvas.drawString(72, 800, "Availability 99.2 percent")
    canvas.save()

    parsed = parse_document(path, Format.PDF)
    assert "Availability 99.2 percent" in parsed.text
    assert parsed.blocks[-1].block.section_path.startswith("page 2")


def test_corrupted_pdf_raises_parse_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"%PDF-1.7\nthis is not a pdf body")
    with pytest.raises(ParseError):
        parse_document(path, Format.PDF)


def test_empty_text_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("   \n", encoding="utf-8")
    with pytest.raises(ParseError):
        parse_document(path, Format.TXT)
