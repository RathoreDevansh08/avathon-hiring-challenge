"""Format parsers: content file -> normalized text + structural blocks (SPEC-ingestion "Parse").

Every parser yields `Block`s; `assemble` joins them with blank lines into the document text and
records each block's char offsets, which the chunker and citations rely on. Pure functions with no
DB access, so they can run in a process pool.
"""

import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from docx import Document as load_docx
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from selectolax.lexbor import LexborHTMLParser, LexborNode

from knowledge_assistant.ingestion.errors import ParseError
from knowledge_assistant.ingestion.models import Block, ParsedDoc, PositionedBlock
from knowledge_assistant.sample_data import Format

BLOCK_SEPARATOR = "\n\n"
SECTION_SEPARATOR = " > "

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
# "Priya Nair: ...", "**Priya:** ...", "- Rahul (10:05): ..."
_SPEAKER_LINE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*\*)?(?P<name>[A-Z][\w.'@-]*(?:\s+[A-Z][\w.'@-]*){0,3})(?:\*\*)?"
    r"\s*(?:\((?P<time>[^)]{1,25})\))?\s*(?:\*\*)?:(?:\*\*)?\s+(?P<body>\S.*)$"
)
# Field labels that look like "Name: value" but are not speakers.
_NOT_SPEAKERS = frozenset(
    {
        "action",
        "actions",
        "action items",
        "agenda",
        "absent",
        "absentees",
        "attendees",
        "cc",
        "date",
        "decision",
        "decisions",
        "due",
        "duration",
        "from",
        "location",
        "next steps",
        "note",
        "notes",
        "organizer",
        "outcome",
        "owner",
        "status",
        "subject",
        "summary",
        "time",
        "title",
        "to",
    }
)
_MIN_SPEAKER_LINES = 3

_MESSAGE_LIST_KEYS = ("messages", "comments", "posts", "replies", "thread", "conversation", "items")
_SPEAKER_KEYS = ("from", "author", "sender", "speaker", "user", "posted_by", "login", "name")
_TIME_KEYS = ("sent_at", "posted_at", "created_at", "timestamp", "date", "time", "at", "updated_at")
_BODY_KEYS = ("body", "text", "content", "message", "summary", "description")
_TITLE_KEYS = ("subject", "title", "name", "topic")
_PERSON_KEYS = ("email", "username", "login", "name", "display_name", "id")

_HTML_BLOCK_TAGS = frozenset(
    {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote", "tr", "dt", "dd"}
)
_HTML_SELECTOR = ",".join(sorted(_HTML_BLOCK_TAGS))


def parse_document(path: Path, fmt: Format) -> ParsedDoc:
    """Parse one content file. Raises `ParseError` if it can't be read or has no text."""
    try:
        blocks = list(_PARSERS[fmt](path))
    except ParseError:
        raise
    except Exception as exc:  # any library failure on a corrupt file is a per-doc parse error
        raise ParseError(f"{fmt.value} parse failed: {type(exc).__name__}: {exc}") from exc
    parsed = assemble(blocks)
    if not parsed.text.strip():
        raise ParseError(f"no extractable text in {path.name}")
    return parsed


def assemble(blocks: Iterable[Block]) -> ParsedDoc:
    """Join non-empty blocks with blank lines, recording each block's char span in the result."""
    parts: list[str] = []
    positioned: list[PositionedBlock] = []
    cursor = 0
    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        if parts:
            parts.append(BLOCK_SEPARATOR)
            cursor += len(BLOCK_SEPARATOR)
        parts.append(text)
        normalized = Block(text, block.section_path, block.speaker, block.at, block.is_message)
        positioned.append(PositionedBlock(normalized, cursor, cursor + len(text)))
        cursor += len(text)
    return ParsedDoc("".join(parts), tuple(positioned))


# --- markdown / plain text -------------------------------------------------------------------


def parse_markdown_text(text: str) -> list[Block]:
    """Sections split on `#` headings (heading kept in the section text, path = heading stack).

    When the text reads like a transcript (â‰¥ 3 `Name: ...` lines), those lines become message
    blocks with a raw speaker label.
    """
    sections: list[tuple[str, list[str]]] = []
    stack: list[tuple[int, str]] = []
    current: list[str] = []
    path = ""
    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading:
            if any(part.strip() for part in current):
                sections.append((path, current))
            level, title = len(heading.group(1)), heading.group(2).strip()
            stack = [(lvl, name) for lvl, name in stack if lvl < level] + [(level, title)]
            path = SECTION_SEPARATOR.join(name for _, name in stack)
            current = [line]
        else:
            current.append(line)
    if any(part.strip() for part in current):
        sections.append((path, current))

    transcript = sum(1 for _, lines in sections for line in lines if _speaker_of(line)) >= (
        _MIN_SPEAKER_LINES
    )
    blocks: list[Block] = []
    for section_path, lines in sections:
        if transcript:
            blocks.extend(_transcript_blocks(section_path, lines))
        else:
            blocks.append(Block("\n".join(lines), section_path))
    return blocks


def _speaker_of(line: str) -> re.Match[str] | None:
    match = _SPEAKER_LINE.match(line)
    if match and match.group("name").strip().lower() not in _NOT_SPEAKERS:
        return match
    return None


def _transcript_blocks(section_path: str, lines: Sequence[str]) -> Iterator[Block]:
    plain: list[str] = []
    message: list[str] = []
    speaker: str | None = None
    for line in lines:
        match = _speaker_of(line)
        if match:
            if message:
                yield Block("\n".join(message), section_path, speaker, None, True)
            elif plain:
                yield Block("\n".join(plain), section_path)
                plain = []
            speaker = match.group("name").strip()
            message = [line]
        elif message and line.strip():
            message.append(line)
        elif message:
            yield Block("\n".join(message), section_path, speaker, None, True)
            message, speaker = [], None
        else:
            plain.append(line)
    if message:
        yield Block("\n".join(message), section_path, speaker, None, True)
    if plain:
        yield Block("\n".join(plain), section_path)


def _parse_markdown(path: Path) -> list[Block]:
    return parse_markdown_text(path.read_text(encoding="utf-8"))


# --- json (email / teams / github) -----------------------------------------------------------


def parse_json_value(data: Any) -> list[Block]:
    """Render email/Teams/GitHub JSON as `[speaker @ time] body` message blocks.

    The schema is detected by key names, so connector variations (``from`` vs ``author``,
    ``sent_at`` vs ``created_at``, nested ``replies``) all work. Unknown shapes fall back to
    pretty-printed JSON so nothing is silently lost.
    """
    if isinstance(data, list):
        data = {"messages": data}
    if not isinstance(data, Mapping):
        return [Block(json.dumps(data, ensure_ascii=False))]

    blocks: list[Block] = []
    title = _first_str(data, _TITLE_KEYS)
    if title:
        blocks.append(Block(title, title))
    header = _header_lines(data)
    if header:
        blocks.append(Block("\n".join(header), title or ""))

    body = _first_str(data, _BODY_KEYS)
    if body:
        speaker = _person_label(data)
        at = _first_time(data)
        if speaker:
            blocks.append(Block(_render_message(speaker, at, body), title or "", speaker, at, True))
        else:
            blocks.append(Block(body, title or ""))

    for message in _iter_messages(data):
        blocks.append(_message_block(message, title or ""))

    if not any(block.text.strip() for block in blocks):
        return [Block(json.dumps(data, ensure_ascii=False, indent=2))]
    return blocks


def _header_lines(data: Mapping[str, Any]) -> list[str]:
    lines = []
    for key in ("channel", "team", "repo", "state", "labels", "milestone", "base_branch"):
        value = data.get(key)
        if isinstance(value, str | int) and str(value):
            lines.append(f"{key}: {value}")
        elif isinstance(value, list) and value and all(isinstance(v, str) for v in value):
            lines.append(f"{key}: {', '.join(value)}")
    return lines


def _iter_messages(data: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    for key in _MESSAGE_LIST_KEYS:
        items = data.get(key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, Mapping):
                    yield item
                    yield from _iter_messages(item)
            return


def _message_block(message: Mapping[str, Any], section: str) -> Block:
    speaker = _person_label(message)
    at = _first_time(message)
    body = _first_str(message, _BODY_KEYS) or ""
    return Block(_render_message(speaker, at, body), section, speaker, at, True)


def _render_message(speaker: str | None, at: datetime | None, body: str) -> str:
    when = f" @ {at.isoformat()}" if at else ""
    return f"[{speaker or 'unknown'}{when}] {body.strip()}"


def _person_label(data: Mapping[str, Any]) -> str | None:
    for key in _SPEAKER_KEYS:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, Mapping):
            label = _first_str(value, _PERSON_KEYS)
            if label:
                return label
    return None


def _first_str(data: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _first_time(data: Mapping[str, Any]) -> datetime | None:
    for key in _TIME_KEYS:
        value = data.get(key)
        if isinstance(value, str):
            parsed = parse_datetime(value)
            if parsed:
                return parsed
    return None


def parse_datetime(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _parse_json(path: Path) -> list[Block]:
    return parse_json_value(json.loads(path.read_text(encoding="utf-8")))


# --- html ------------------------------------------------------------------------------------


def parse_html_text(html: str) -> list[Block]:
    """Headings start sections; paragraphs, list items, rows etc. become section text."""
    tree = LexborHTMLParser(html)
    sections: list[tuple[str, list[str]]] = []
    stack: list[tuple[int, str]] = []
    path = ""
    current: list[str] = []
    for node in tree.css(_HTML_SELECTOR):
        if _has_block_ancestor(node):
            continue
        tag = node.tag or ""
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            title = node.text(deep=True, separator=" ", strip=True)
            if not title:
                continue
            if current:
                sections.append((path, current))
            level = int(tag[1])
            stack = [(lvl, name) for lvl, name in stack if lvl < level] + [(level, title)]
            path = SECTION_SEPARATOR.join(name for _, name in stack)
            current = [f"{'#' * level} {title}"]
            continue
        text = _html_block_text(node)
        if text:
            current.append(f"- {text}" if tag == "li" else text)
    if current:
        sections.append((path, current))
    if not sections:
        body = tree.body
        text = body.text(deep=True, separator=" ", strip=True) if body is not None else ""
        return [Block(text)]
    return [Block("\n".join(lines), section_path) for section_path, lines in sections]


def _html_block_text(node: LexborNode) -> str:
    if node.tag == "tr":
        cells = [cell.text(deep=True, separator=" ", strip=True) for cell in node.css("td,th")]
        return " | ".join(cell for cell in cells if cell)
    return node.text(deep=True, separator=" ", strip=True)


def _has_block_ancestor(node: LexborNode) -> bool:
    parent = node.parent
    while parent is not None:
        if parent.tag in _HTML_BLOCK_TAGS:
            return True
        parent = parent.parent
    return False


def _parse_html(path: Path) -> list[Block]:
    return parse_html_text(path.read_text(encoding="utf-8"))


# --- pdf -------------------------------------------------------------------------------------


def _parse_pdf(path: Path) -> list[Block]:
    reader = PdfReader(path, strict=True)
    blocks: list[Block] = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            blocks.extend(
                Block(block.text, _join_path(f"page {number}", block.section_path))
                for block in parse_markdown_text(text)
            )
    return blocks


def _join_path(prefix: str, path: str) -> str:
    return f"{prefix}{SECTION_SEPARATOR}{path}" if path else prefix


# --- docx ------------------------------------------------------------------------------------


def _parse_docx(path: Path) -> list[Block]:
    document = load_docx(str(path))
    sections: list[tuple[str, list[str]]] = []
    stack: list[tuple[int, str]] = []
    path_label = ""
    current: list[str] = []
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            current.extend(_table_rows(item))
            continue
        text = item.text.strip()
        if not text:
            continue
        level = _heading_level(item)
        if level is None:
            current.append(text)
            continue
        if current:
            sections.append((path_label, current))
        stack = [(lvl, name) for lvl, name in stack if lvl < level] + [(level, text)]
        path_label = SECTION_SEPARATOR.join(name for _, name in stack)
        current = [f"{'#' * level} {text}"]
    if current:
        sections.append((path_label, current))
    return [Block("\n".join(lines), section_path) for section_path, lines in sections]


def _heading_level(paragraph: Paragraph) -> int | None:
    style = paragraph.style
    name = (style.name or "") if style is not None else ""
    if name == "Title":
        return 1
    match = re.match(r"Heading (\d)", name)
    return int(match.group(1)) if match else None


def _table_rows(table: Table) -> list[str]:
    rows = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return rows


def _parse_text(path: Path) -> list[Block]:
    return parse_markdown_text(path.read_text(encoding="utf-8"))


_PARSERS = {
    Format.MD: _parse_markdown,
    Format.TXT: _parse_text,
    Format.JSON: _parse_json,
    Format.HTML: _parse_html,
    Format.PDF: _parse_pdf,
    Format.DOCX: _parse_docx,
}
