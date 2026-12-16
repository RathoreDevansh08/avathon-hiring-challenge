from datetime import UTC, datetime, timedelta

from knowledge_assistant.ingestion.chunker import (
    chunk_document,
    estimate_tokens,
    split_windows,
)
from knowledge_assistant.ingestion.models import Block
from knowledge_assistant.ingestion.parsers import assemble, parse_markdown_text


def _words(n: int, word: str = "word") -> str:
    return " ".join(f"{word}{i}" for i in range(n))


def test_small_sections_are_packed_into_one_chunk() -> None:
    doc = assemble(parse_markdown_text("# A\nalpha\n# B\nbeta"))
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].section_path == "A"
    assert chunks[0].text == doc.text


def test_long_section_is_split_with_overlap() -> None:
    doc = assemble([Block(_words(900), "Long")])
    chunks = chunk_document(doc)
    assert len(chunks) >= 3
    assert all(estimate_tokens(c.text) <= 400 for c in chunks)
    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    overlap = set(first_words) & set(second_words)
    assert 40 <= len(overlap) <= 50  # ~60 tokens
    assert all(c.section_path == "Long" for c in chunks)


def test_offsets_always_slice_the_text() -> None:
    doc = assemble([Block("# H\n" + _words(700), "H"), Block("tail", "T")])
    for chunk in chunk_document(doc):
        assert doc.text[chunk.char_start : chunk.char_end] == chunk.text
    assert [c.ord for c in chunk_document(doc)] == list(range(len(chunk_document(doc))))


def test_messages_grouped_by_five_with_speakers_and_last_time() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    blocks = [Block("Thread title", "T")] + [
        Block(f"[p{i % 3}] msg {i}", "T", f"p{i % 3}", start + timedelta(hours=i), True)
        for i in range(12)
    ]
    chunks = chunk_document(assemble(blocks))
    assert chunks[0].text == "Thread title"
    message_chunks = chunks[1:]
    assert len(message_chunks) == 3
    assert message_chunks[0].speakers == ("p0", "p1", "p2")
    assert message_chunks[0].event_at == start + timedelta(hours=4)
    assert message_chunks[-1].event_at == start + timedelta(hours=11)


def test_split_windows_covers_all_words() -> None:
    text = _words(1000)
    windows = split_windows(text, 0, len(text), 400, 60)
    assert windows[0][0] == 0
    assert windows[-1][1] == len(text)
