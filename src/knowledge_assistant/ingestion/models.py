"""Internal data shapes of the ingestion pipeline (public models live in api.py)."""

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any
from uuid import UUID


@dataclass(frozen=True)
class Block:
    """One structural unit of a parsed document: a section, a paragraph group or a message."""

    text: str
    section_path: str = ""
    speaker: str | None = None  # raw speaker label (name/email/username) for messages
    at: datetime | None = None  # message time
    is_message: bool = False


@dataclass(frozen=True)
class PositionedBlock:
    block: Block
    char_start: int
    char_end: int


@dataclass(frozen=True)
class ParsedDoc:
    """Normalized document text plus the blocks it was assembled from (with char offsets)."""

    text: str
    blocks: tuple[PositionedBlock, ...]

    @property
    def is_message_based(self) -> bool:
        return sum(1 for b in self.blocks if b.block.is_message) >= 2


@dataclass(frozen=True)
class ChunkDraft:
    ord: int
    text: str
    section_path: str
    char_start: int
    char_end: int
    speakers: tuple[str, ...] = ()  # raw speaker labels, resolved to person ids later
    event_at: datetime | None = None


# --- rows written to Postgres (DATA-MODEL Â§6) -------------------------------------------------


@dataclass(frozen=True)
class PersonRow:
    person_id: str
    display_name: str
    username: str | None = None
    email: str | None = None
    aliases: tuple[str, ...] = ()
    is_external: bool = False
    org_id: str | None = None
    team_id: str | None = None


@dataclass(frozen=True)
class EntityRow:
    entity_id: str
    type: str
    name: str
    aliases: tuple[str, ...] = ()
    provisional: bool = False


@dataclass(frozen=True)
class TopicRow:
    topic_id: str
    label: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class DocPersonRow:
    person_id: str
    role: str
    source: str
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DocEntityRow:
    entity_id: str
    role: str
    source: str
    confidence: float = 1.0


@dataclass(frozen=True)
class DocTopicRow:
    topic_id: str
    source: str
    confidence: float = 1.0


@dataclass(frozen=True)
class DocDateRow:
    kind: str
    at: datetime
    source: str


@dataclass(frozen=True)
class ActionItemRow:
    id: str
    text: str
    status: str
    span: tuple[int, int]
    owner_person_id: str | None = None
    due: date | None = None


@dataclass(frozen=True)
class DecisionRow:
    id: str
    text: str
    span: tuple[int, int]
    decided_by_person_id: str | None = None
    decided_at: datetime | None = None


@dataclass(frozen=True)
class MentionRow:
    ord: int
    text: str
    span: tuple[int, int]
    follow_up: bool = False


@dataclass(frozen=True)
class ChunkRow:
    chunk_id: str
    ord: int
    text: str
    section_path: str
    char_start: int
    char_end: int
    speakers: tuple[str, ...]
    event_at: datetime | None
    embedding: list[float]


@dataclass(frozen=True)
class DocumentRow:
    doc_id: str
    sub_type: str
    category: str
    title: str
    source_system: str
    source_url: str
    format: str
    language: str
    container_kind: str
    container_id: str
    owning_team: str
    sensitivity: str
    created_at: datetime
    updated_at: datetime
    event_at: datetime
    version: str | None
    thread_id: str | None
    series_id: str | None
    parent_id: str | None
    access_item_ids: tuple[str, ...]
    person_ids: tuple[str, ...]
    topic_ids: tuple[str, ...]
    entity_ids: tuple[str, ...]
    attributes: dict[str, Any]
    summary_1line: str | None
    content_hash: str
    owner_user_id: UUID | None
    session_id: UUID | None
    doc_embedding: list[float] | None
    supersedes: str | None = None
    reference_ids: tuple[str, ...] = ()
    attachment_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class DocumentWrite:
    """Everything a per-document replace writes, in one transaction."""

    document: DocumentRow
    chunks: tuple[ChunkRow, ...]
    people: tuple[DocPersonRow, ...]
    entities: tuple[DocEntityRow, ...]
    topics: tuple[DocTopicRow, ...]
    dates: tuple[DocDateRow, ...]
    action_items: tuple[ActionItemRow, ...] = ()
    decisions: tuple[DecisionRow, ...] = ()
    mentions: tuple[MentionRow, ...] = ()
    # registry rows that must exist first (provisional entities, unknown system people)
    new_people: tuple[PersonRow, ...] = ()
    new_entities: tuple[EntityRow, ...] = ()
    new_topics: tuple[TopicRow, ...] = ()


@dataclass(frozen=True)
class LinkRow:
    src_doc_id: str
    dst_doc_id: str
    type: str
    source: str
    confidence: float = 1.0
    evidence: str | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.src_doc_id, self.dst_doc_id, self.type)
