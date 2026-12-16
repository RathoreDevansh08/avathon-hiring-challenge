"""Document plans: what the generator must write for each corpus document.

A `DocPlan` carries the system metadata (rendered to the sidecar) and the *planted* content
(facts, doc mentions, decisions, action items, key dates) that the template inserts verbatim.
The LLM only contributes the surrounding prose, so ground truth stays exact.

Text fields may contain `[[<id>]]` placeholders (a username, `ext:<email>` contact id or entity
id). The renderer replaces each with a rotating alias so every name appears in several spellings.
"""

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from knowledge_assistant.sample_data.vocab import Format, LinkType, Sensitivity, SubType


@dataclass(frozen=True)
class P:
    """A person in a role on a document (sidecar `people`)."""

    person: str
    role: str
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Mention:
    """A textual reference to another document (no system reference).

    `link` is the link type the graph should recover: by rule from the type pair
    (DISCUSSES / IMPLEMENTS / REFERENCES) or FOLLOWS_UP for an explicit follow-up.
    """

    target: str
    text: str
    link: LinkType


@dataclass(frozen=True)
class Action:
    text: str  # rendered sentence, e.g. "[[priya.nair]] to send the notice by 2026-12-01"
    owner: str | None = None
    due: date | None = None


@dataclass(frozen=True)
class KeyDate:
    kind: str  # DateKind value: deadline | renewal | go_live | incident | review
    on: date
    text: str  # sentence that contains on.isoformat()


@dataclass
class DocPlan:
    doc_id: str
    sub_type: SubType
    title: str
    fmt: Format
    container: str  # access item id; the container kind is derived from the item kind
    owning_team: str
    people: list[P]
    event_at: datetime
    topics: list[str]
    brief: str  # name-free context for the LLM prose
    attributes: dict[str, Any]
    created_at: datetime | None = None
    updated_at: datetime | None = None
    extra_access: list[str] = field(default_factory=list)
    lead: list[str] = field(default_factory=list)  # templated opening lines
    facts: list[str] = field(default_factory=list)  # planted fact ids
    mentions: list[Mention] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    key_dates: list[KeyDate] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)  # templated closing lines / chit-chat
    thread_id: str | None = None
    series_id: str | None = None
    parent_id: str | None = None
    version: str | None = None
    supersedes: str | None = None
    attachments: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    sensitivity: Sensitivity = Sensitivity.INTERNAL
    source_system: str | None = None  # default derived from sub_type
    similar_to: list[str] = field(default_factory=list)  # planted near-duplicates


@dataclass(frozen=True)
class Fact:
    id: str
    text: str
