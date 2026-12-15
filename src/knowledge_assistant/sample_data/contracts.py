"""Source metadata contract (spec/DATA-MODEL.md §3) and the seed / ground-truth file models.

`SourceMeta` is what a real connector would deliver per document, as a sidecar `<file>.meta.json`.
It is a discriminated union on `sub_type`: common fields plus typed `attributes` per type.
`ingestion` accepts nothing else.
"""

from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from knowledge_assistant.sample_data.vocab import (
    AccessItemKind,
    ContainerKind,
    EntityType,
    Format,
    LinkType,
    Role,
    Sensitivity,
    SourceSystem,
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- common pieces -------------------------------------------------------------------------


class ContainerRef(_Frozen):
    kind: ContainerKind
    id: str


class PersonRole(_Frozen):
    person: str  # username, email, or external contact id `ext:<email>`
    role: Role
    attrs: dict[str, Any] = Field(
        default_factory=dict
    )  # e.g. {"attended": false, "required": true}


# --- per-type attributes (DATA-MODEL §2, last column) ---------------------------------------


class EmailAttributes(_Frozen):
    subject: str
    mailbox_group: str
    message_count: int = Field(ge=1)
    has_attachments: bool = False


class TeamsAttributes(_Frozen):
    channel: str
    team: str
    message_count: int = Field(ge=1)
    reply_count: int = Field(default=0, ge=0)


class MeetingAttributes(_Frozen):
    occurrence_no: int = Field(default=1, ge=1)
    duration_min: int = Field(ge=1)
    location: str = "Teams"
    agenda: list[str] = Field(default_factory=list)


class ContractAttributes(_Frozen):
    contract_type: Literal["msa", "sow", "nda", "maintenance", "license"]
    counterparty: str  # entity id, e.g. "org:voltix"
    value_amount: float | None = None
    currency: str | None = None
    effective_date: date
    expiry_date: date | None = None
    renewal_notice_days: int | None = None
    auto_renew: bool = False
    status: Literal["draft", "active", "expired", "terminated"]


class SopAttributes(_Frozen):
    status: Literal["draft", "active", "retired"]
    process_area: str
    review_due: date | None = None


class ReportAttributes(_Frozen):
    report_type: Literal["ops_monthly", "incident", "audit", "financial", "project_status"]
    period_start: date
    period_end: date
    kpis: dict[str, float] = Field(default_factory=dict)


class DesignDocAttributes(_Frozen):
    status: Literal["proposed", "approved", "superseded", "rejected"]
    components: list[str] = Field(default_factory=list)


class ReadmeAttributes(_Frozen):
    repo: str
    path: str = "README.md"


class IssueAttributes(_Frozen):
    repo: str
    number: int
    state: Literal["open", "closed"]
    labels: list[str] = Field(default_factory=list)
    milestone: str | None = None


class PullRequestAttributes(_Frozen):
    repo: str
    number: int
    state: Literal["open", "merged", "closed"]
    labels: list[str] = Field(default_factory=list)
    base_branch: str = "main"
    files_changed: list[str] = Field(default_factory=list)
    closes_issues: list[int] = Field(default_factory=list)


class SharePointAttributes(_Frozen):
    site: str
    folder_path: str


class ConfluenceAttributes(_Frozen):
    space: str
    page_path: str
    parent_page_id: str | None = None
    labels: list[str] = Field(default_factory=list)


# --- the union ---------------------------------------------------------------------------


class _MetaBase(_Frozen):
    doc_id: str = Field(pattern=r"^[A-Z]{3}-[A-Z]{3}-\d{3}$")  # e.g. COL-MTG-012
    title: str
    source_system: SourceSystem
    source_url: str
    format: Format
    container: ContainerRef
    access_item_ids: list[str] = Field(min_length=1)
    owning_team: str
    people: list[PersonRole] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime
    event_at: datetime
    thread_id: str | None = None
    series_id: str | None = None
    parent_id: str | None = None
    version: str | None = None
    supersedes: str | None = None
    attachments: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    language: str = "en"
    sensitivity: Sensitivity = Sensitivity.INTERNAL


class EmailMeta(_MetaBase):
    sub_type: Literal["email_thread"]
    attributes: EmailAttributes


class TeamsMeta(_MetaBase):
    sub_type: Literal["teams_thread"]
    attributes: TeamsAttributes


class MeetingMeta(_MetaBase):
    sub_type: Literal["meeting"]
    attributes: MeetingAttributes


class ContractMeta(_MetaBase):
    sub_type: Literal["contract"]
    attributes: ContractAttributes


class SopMeta(_MetaBase):
    sub_type: Literal["sop"]
    attributes: SopAttributes


class ReportMeta(_MetaBase):
    sub_type: Literal["report"]
    attributes: ReportAttributes


class DesignDocMeta(_MetaBase):
    sub_type: Literal["design_doc"]
    attributes: DesignDocAttributes


class ReadmeMeta(_MetaBase):
    sub_type: Literal["github_readme"]
    attributes: ReadmeAttributes


class IssueMeta(_MetaBase):
    sub_type: Literal["github_issue"]
    attributes: IssueAttributes


class PullRequestMeta(_MetaBase):
    sub_type: Literal["github_pr"]
    attributes: PullRequestAttributes


class SharePointMeta(_MetaBase):
    sub_type: Literal["sharepoint_doc"]
    attributes: SharePointAttributes


class ConfluenceMeta(_MetaBase):
    sub_type: Literal["confluence_page"]
    attributes: ConfluenceAttributes


SourceMeta = Annotated[
    EmailMeta
    | TeamsMeta
    | MeetingMeta
    | ContractMeta
    | SopMeta
    | ReportMeta
    | DesignDocMeta
    | ReadmeMeta
    | IssueMeta
    | PullRequestMeta
    | SharePointMeta
    | ConfluenceMeta,
    Field(discriminator="sub_type"),
]
SOURCE_META: TypeAdapter[SourceMeta] = TypeAdapter(SourceMeta)


# --- seed registries (data/seed/*.yaml) ------------------------------------------------------


class TeamSeed(_Frozen):
    id: str  # slug, e.g. "legal-procurement"
    name: str


class UserSeed(_Frozen):
    username: str
    display_name: str
    email: str
    team: str
    aliases: list[str] = Field(default_factory=list)
    restricted: bool = False  # demo: contractor-style limited access


class ExternalContactSeed(_Frozen):
    id: str  # "ext:<email>"
    name: str
    email: str
    org: str  # entity id, e.g. "org:voltix"
    aliases: list[str] = Field(default_factory=list)


class EntitySeed(_Frozen):
    id: str  # "<type>:<slug>", e.g. "org:voltix", "proj:atlas", "sys:inverter-firmware"
    type: EntityType
    name: str
    aliases: list[str] = Field(default_factory=list)


class AccessItemSeed(_Frozen):
    id: str
    kind: AccessItemKind
    name: str
    team: str | None = None


class SeedData(_Frozen):
    teams: list[TeamSeed]
    users: list[UserSeed]
    external_contacts: list[ExternalContactSeed]
    entities: list[EntitySeed]
    access_items: list[AccessItemSeed]
    user_access: dict[str, list[str]]  # username -> access item ids


# --- ground truth (used by ingestion tests and evaluation) ------------------------------------


class PlantedFact(_Frozen):
    id: str
    text: str  # must appear verbatim in every listed doc
    doc_ids: list[str] = Field(min_length=1)


class PlantedLink(_Frozen):
    src_doc_id: str
    dst_doc_id: str
    type: LinkType
    via: Literal["system", "mention"]  # mention = only discoverable by the extractor


class ExtractedActionItem(_Frozen):
    text: str
    owner: str | None = None  # canonical person id
    due: date | None = None


class ExtractionTruth(_Frozen):
    doc_id: str
    topics: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)  # canonical entity ids
    people_mentioned: list[str] = Field(default_factory=list)  # canonical person ids
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ExtractedActionItem] = Field(default_factory=list)
    key_dates: dict[str, date] = Field(default_factory=dict)  # DateKind value -> date
