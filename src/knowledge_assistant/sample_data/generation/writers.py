"""Format writers: a small block model rendered to md, html, docx and pdf; JSON written as-is."""

import html
import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument

from knowledge_assistant.sample_data.vocab import Format

# reportlab ships without type stubs (and adding types-reportlab is a dependency change), so its
# modules are loaded dynamically and used as `Any` at this one boundary.
_platypus: Any = importlib.import_module("reportlab.platypus")
_styles: Any = importlib.import_module("reportlab.lib.styles")
_pagesizes: Any = importlib.import_module("reportlab.lib.pagesizes")
_CM: float = float(importlib.import_module("reportlab.lib.units").cm)


@dataclass(frozen=True)
class Heading:
    text: str
    level: int = 2


@dataclass(frozen=True)
class Para:
    text: str


@dataclass(frozen=True)
class Bullets:
    items: list[str]


Block = Heading | Para | Bullets


@dataclass
class RichDoc:
    title: str
    blocks: list[Block] = field(default_factory=list)

    def heading(self, text: str, level: int = 2) -> None:
        self.blocks.append(Heading(text, level))

    def para(self, text: str) -> None:
        if text:
            self.blocks.append(Para(text))

    def paras(self, texts: list[str]) -> None:
        for text in texts:
            self.para(text)

    def bullets(self, items: list[str]) -> None:
        if items:
            self.blocks.append(Bullets(list(items)))

    def section(self, heading: str, texts: list[str]) -> None:
        texts = [t for t in texts if t]
        if texts:
            self.heading(heading)
            self.paras(texts)


def write(doc: RichDoc | dict[str, Any], fmt: Format, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(doc, dict):
        if fmt is not Format.JSON:
            raise ValueError(f"structured content must be JSON, not {fmt}")
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return
    writers = {
        Format.MD: _write_md,
        Format.HTML: _write_html,
        Format.DOCX: _write_docx,
        Format.PDF: _write_pdf,
    }
    if fmt not in writers:
        raise ValueError(f"no writer for {fmt} rich documents")
    writers[fmt](doc, path)


def _write_md(doc: RichDoc, path: Path) -> None:
    lines = [f"# {doc.title}", ""]
    for block in doc.blocks:
        if isinstance(block, Heading):
            lines += ["#" * block.level + f" {block.text}", ""]
        elif isinstance(block, Para):
            lines += [block.text, ""]
        else:
            lines += [f"- {item}" for item in block.items] + [""]
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _write_html(doc: RichDoc, path: Path) -> None:
    esc = html.escape
    out = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>{esc(doc.title)}</title></head><body>",
        f"<h1>{esc(doc.title)}</h1>",
    ]
    for block in doc.blocks:
        if isinstance(block, Heading):
            out.append(f"<h{block.level}>{esc(block.text)}</h{block.level}>")
        elif isinstance(block, Para):
            out.append(f"<p>{esc(block.text)}</p>")
        else:
            out.append("<ul>" + "".join(f"<li>{esc(i)}</li>" for i in block.items) + "</ul>")
    out.append("</body></html>")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _write_docx(doc: RichDoc, path: Path) -> None:
    document = DocxDocument()
    document.core_properties.title = doc.title
    document.core_properties.author = "Avathon"
    document.add_heading(doc.title, level=0)
    for block in doc.blocks:
        if isinstance(block, Heading):
            document.add_heading(block.text, level=min(block.level, 4))
        elif isinstance(block, Para):
            document.add_paragraph(block.text)
        else:
            for item in block.items:
                document.add_paragraph(item, style="List Bullet")
    document.save(str(path))


def _write_pdf(doc: RichDoc, path: Path) -> None:
    styles = _styles.getSampleStyleSheet()
    esc = html.escape
    story: list[Any] = [
        _platypus.Paragraph(esc(doc.title), styles["Title"]),
        _platypus.Spacer(1, 0.3 * _CM),
    ]
    for block in doc.blocks:
        if isinstance(block, Heading):
            story.append(_platypus.Paragraph(esc(block.text), styles["Heading2"]))
        elif isinstance(block, Para):
            story.append(_platypus.Paragraph(esc(block.text), styles["BodyText"]))
        else:
            items = [
                _platypus.ListItem(_platypus.Paragraph(esc(i), styles["BodyText"]))
                for i in block.items
            ]
            story.append(_platypus.ListFlowable(items, bulletType="bullet"))
    pdf = _platypus.SimpleDocTemplate(
        str(path),
        pagesize=_pagesizes.A4,
        title=doc.title,
        author="Avathon",
        invariant=1,
        leftMargin=2 * _CM,
        rightMargin=2 * _CM,
    )
    pdf.build(story)
