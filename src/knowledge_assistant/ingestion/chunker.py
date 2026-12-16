"""Structure-aware chunking (SPEC-ingestion "Chunk"). Pure: no I/O.

- Section documents: blocks (sections) are packed up to ~400 tokens; a block longer than that is
  split into ~400-token windows with 60-token overlap.
- Message documents (email, Teams, transcripts): chunks follow message groups of up to 5 messages
  (and ~400 tokens) and carry the group's speakers and the time of its last message.

Every chunk keeps `section_path` and char offsets into `ParsedDoc.text`, so `text` is always
exactly `doc.text[char_start:char_end]`.
"""

import math
import re
from collections.abc import Iterator, Sequence
from datetime import datetime

from knowledge_assistant.ingestion.models import ChunkDraft, ParsedDoc, PositionedBlock

CHUNK_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 60
MESSAGES_PER_CHUNK = 5
TOKENS_PER_WORD = 4 / 3  # rough English BPE ratio; good enough for packing decisions

_WORD = re.compile(r"\S+")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(_WORD.findall(text)) * TOKENS_PER_WORD)


def chunk_document(
    doc: ParsedDoc,
    *,
    max_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    messages_per_chunk: int = MESSAGES_PER_CHUNK,
) -> list[ChunkDraft]:
    if doc.is_message_based:
        spans = list(_message_chunks(doc, max_tokens, overlap_tokens, messages_per_chunk))
    else:
        spans = list(_section_chunks(doc, max_tokens, overlap_tokens))
    return [
        ChunkDraft(
            ord=ord_,
            text=doc.text[start:end],
            section_path=path,
            char_start=start,
            char_end=end,
            speakers=speakers,
            event_at=at,
        )
        for ord_, (start, end, path, speakers, at) in enumerate(spans)
    ]


_Span = tuple[int, int, str, tuple[str, ...], datetime | None]


def _section_chunks(doc: ParsedDoc, max_tokens: int, overlap_tokens: int) -> Iterator[_Span]:
    pack: list[PositionedBlock] = []
    pack_tokens = 0
    for block in doc.blocks:
        tokens = estimate_tokens(block.block.text)
        if tokens > max_tokens:
            if pack:
                yield _packed(pack)
                pack, pack_tokens = [], 0
            for start, end in split_windows(
                doc.text, block.char_start, block.char_end, max_tokens, overlap_tokens
            ):
                yield (start, end, block.block.section_path, (), None)
            continue
        if pack and pack_tokens + tokens > max_tokens:
            yield _packed(pack)
            pack, pack_tokens = [], 0
        pack.append(block)
        pack_tokens += tokens
    if pack:
        yield _packed(pack)


def _packed(pack: Sequence[PositionedBlock]) -> _Span:
    return (pack[0].char_start, pack[-1].char_end, pack[0].block.section_path, (), None)


def _message_chunks(
    doc: ParsedDoc, max_tokens: int, overlap_tokens: int, messages_per_chunk: int
) -> Iterator[_Span]:
    group: list[PositionedBlock] = []
    group_tokens = 0
    for block in doc.blocks:
        tokens = estimate_tokens(block.block.text)
        full = len(group) >= messages_per_chunk or (group and group_tokens + tokens > max_tokens)
        if group and (full or not block.block.is_message):
            yield _group(group)
            group, group_tokens = [], 0
        if tokens > max_tokens:
            speakers = (block.block.speaker,) if block.block.speaker else ()
            for start, end in split_windows(
                doc.text, block.char_start, block.char_end, max_tokens, overlap_tokens
            ):
                yield (start, end, block.block.section_path, speakers, block.block.at)
            continue
        if not block.block.is_message:
            yield (block.char_start, block.char_end, block.block.section_path, (), None)
            continue
        group.append(block)
        group_tokens += tokens
    if group:
        yield _group(group)


def _group(group: Sequence[PositionedBlock]) -> _Span:
    speakers: list[str] = []
    for block in group:
        if block.block.speaker and block.block.speaker not in speakers:
            speakers.append(block.block.speaker)
    times = [block.block.at for block in group if block.block.at is not None]
    return (
        group[0].char_start,
        group[-1].char_end,
        group[0].block.section_path,
        tuple(speakers),
        max(times) if times else None,
    )


def split_windows(
    text: str, start: int, end: int, max_tokens: int, overlap_tokens: int
) -> list[tuple[int, int]]:
    """Split `text[start:end]` into word windows of ~max_tokens overlapping by ~overlap_tokens."""
    words = [(m.start() + start, m.end() + start) for m in _WORD.finditer(text[start:end])]
    if not words:
        return []
    per_window = max(1, int(max_tokens / TOKENS_PER_WORD))
    overlap = min(per_window - 1, int(overlap_tokens / TOKENS_PER_WORD))
    step = per_window - overlap
    windows = []
    for first in range(0, len(words), step):
        last = min(first + per_window, len(words)) - 1
        windows.append((words[first][0], words[last][1]))
        if last == len(words) - 1:
            break
    return windows
