"""Shared vocabulary from spec/DATA-MODEL.md §2–§5. Every module uses these, never raw strings.

Owned by `sample-data` (the lowest module that needs it). `ingestion` re-exports it for downstream
modules so they keep importing only from their declared dependencies.
"""

from enum import StrEnum


class Category(StrEnum):
    COLLABORATION = "collaboration"
    ENTERPRISE = "enterprise"
    KNOWLEDGE = "knowledge"


class SubType(StrEnum):
    EMAIL_THREAD = "email_thread"
    TEAMS_THREAD = "teams_thread"
    MEETING = "meeting"
    CONTRACT = "contract"
    SOP = "sop"
    REPORT = "report"
    DESIGN_DOC = "design_doc"
    GITHUB_README = "github_readme"
    GITHUB_ISSUE = "github_issue"
    GITHUB_PR = "github_pr"
    SHAREPOINT_DOC = "sharepoint_doc"
    CONFLUENCE_PAGE = "confluence_page"


CATEGORY_OF: dict[SubType, Category] = {
    SubType.EMAIL_THREAD: Category.COLLABORATION,
    SubType.TEAMS_THREAD: Category.COLLABORATION,
    SubType.MEETING: Category.COLLABORATION,
    SubType.CONTRACT: Category.ENTERPRISE,
    SubType.SOP: Category.ENTERPRISE,
    SubType.REPORT: Category.ENTERPRISE,
    SubType.DESIGN_DOC: Category.ENTERPRISE,
    SubType.GITHUB_README: Category.KNOWLEDGE,
    SubType.GITHUB_ISSUE: Category.KNOWLEDGE,
    SubType.GITHUB_PR: Category.KNOWLEDGE,
    SubType.SHAREPOINT_DOC: Category.KNOWLEDGE,
    SubType.CONFLUENCE_PAGE: Category.KNOWLEDGE,
}


class SourceSystem(StrEnum):
    OUTLOOK = "outlook"
    TEAMS = "teams"
    TEAMS_MEETINGS = "teams_meetings"
    SHAREPOINT = "sharepoint"
    CONFLUENCE = "confluence"
    GITHUB = "github"
    UPLOAD = "upload"


class Format(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    MD = "md"
    JSON = "json"
    HTML = "html"
    TXT = "txt"


class Role(StrEnum):
    AUTHOR = "author"
    CONTRIBUTOR = "contributor"
    LAST_EDITOR = "last_editor"
    SENDER = "sender"
    RECIPIENT = "recipient"
    CC = "cc"
    MENTIONED = "mentioned"
    PARTICIPANT = "participant"
    ORGANIZER = "organizer"
    ATTENDEE = "attendee"
    ABSENTEE = "absentee"
    PRESENTER = "presenter"
    OWNER = "owner"
    SIGNATORY = "signatory"
    APPROVER = "approver"
    REVIEWER = "reviewer"
    ASSIGNEE = "assignee"


ROLES_BY_SUBTYPE: dict[SubType, frozenset[Role]] = {
    SubType.EMAIL_THREAD: frozenset({Role.SENDER, Role.RECIPIENT, Role.CC, Role.MENTIONED}),
    SubType.TEAMS_THREAD: frozenset({Role.PARTICIPANT, Role.MENTIONED}),
    SubType.MEETING: frozenset(
        {Role.ORGANIZER, Role.ATTENDEE, Role.ABSENTEE, Role.PRESENTER, Role.MENTIONED}
    ),
    SubType.CONTRACT: frozenset({Role.OWNER, Role.SIGNATORY, Role.APPROVER}),
    SubType.SOP: frozenset({Role.OWNER, Role.AUTHOR, Role.APPROVER}),
    SubType.REPORT: frozenset({Role.AUTHOR, Role.REVIEWER}),
    SubType.DESIGN_DOC: frozenset({Role.AUTHOR, Role.REVIEWER, Role.APPROVER}),
    SubType.GITHUB_README: frozenset({Role.AUTHOR, Role.CONTRIBUTOR}),
    SubType.GITHUB_ISSUE: frozenset({Role.AUTHOR, Role.ASSIGNEE, Role.MENTIONED}),
    SubType.GITHUB_PR: frozenset({Role.AUTHOR, Role.REVIEWER, Role.ASSIGNEE, Role.MENTIONED}),
    SubType.SHAREPOINT_DOC: frozenset({Role.AUTHOR, Role.LAST_EDITOR}),
    SubType.CONFLUENCE_PAGE: frozenset({Role.AUTHOR, Role.CONTRIBUTOR, Role.LAST_EDITOR}),
}


class DateKind(StrEnum):
    CREATED = "created"
    UPDATED = "updated"
    EVENT = "event"
    EFFECTIVE = "effective"
    EXPIRY = "expiry"
    RENEWAL = "renewal"
    DUE = "due"
    REVIEW_DUE = "review_due"
    PERIOD_START = "period_start"
    PERIOD_END = "period_end"
    MERGED = "merged"
    DEADLINE = "deadline"
    GO_LIVE = "go_live"
    INCIDENT = "incident"


class LinkType(StrEnum):
    REFERENCES = "REFERENCES"
    ATTACHED = "ATTACHED"
    REPLY_TO = "REPLY_TO"
    IN_THREAD = "IN_THREAD"
    NEXT_IN_SERIES = "NEXT_IN_SERIES"
    SUPERSEDES = "SUPERSEDES"
    CLOSES = "CLOSES"
    DISCUSSES = "DISCUSSES"
    IMPLEMENTS = "IMPLEMENTS"
    FOLLOWS_UP = "FOLLOWS_UP"
    SIMILAR_TO = "SIMILAR_TO"


class EntityType(StrEnum):
    PROJECT = "project"
    ORG = "org"
    SYSTEM = "system"
    COMPONENT = "component"
    PRODUCT = "product"
    LOCATION = "location"


class EntityRole(StrEnum):
    SUBJECT = "subject"
    PARTY = "party"
    COUNTERPARTY = "counterparty"
    MENTIONED = "mentioned"


class ContainerKind(StrEnum):
    CHANNEL = "channel"
    MAILBOX_GROUP = "mailbox_group"
    MEETING_SERIES = "meeting_series"
    REPO = "repo"
    SHAREPOINT_FOLDER = "sharepoint_folder"
    CONFLUENCE_SPACE = "confluence_space"


class AccessItemKind(StrEnum):
    EMAIL_GROUP = "email_group"
    TEAMS_CHANNEL = "teams_channel"
    MEETING = "meeting"
    GITHUB_REPO = "github_repo"
    SHAREPOINT_FOLDER = "sharepoint_folder"
    CONFLUENCE_SPACE = "confluence_space"


class Sensitivity(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


class Provenance(StrEnum):
    SYSTEM = "system"
    EXTRACTED = "extracted"
    DERIVED = "derived"
