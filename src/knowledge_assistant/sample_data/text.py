"""Plain-text extraction for every corpus format (md, txt, html, json, pdf, docx).

The validator checks planted strings against this text, after whitespace normalisation.
"""

import json
import re
from pathlib import Path
from typing import Any

from docx import Document
from pypdf import PdfReader
from selectolax.lexbor import LexborHTMLParser

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Collapse whitespace so line wrapping in PDF/DOCX does not break verbatim checks."""
    return _WS.sub(" ", text).strip()


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".html":
        tree = LexborHTMLParser(path.read_text(encoding="utf-8"))
        body = tree.body or tree.root
        return body.text(separator="\n") if body is not None else ""
    if suffix == ".json":
        return "\n".join(_json_strings(json.loads(path.read_text(encoding="utf-8"))))
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        doc = Document(str(path))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.extend(cell.text for cell in row.cells)
        return "\n".join(parts)
    raise ValueError(f"unsupported format: {path.name}")


def _json_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for item in value.values() for s in _json_strings(item)]
    if isinstance(value, list):
        return [s for item in value for s in _json_strings(item)]
    return []
