"""Compact constructors for `DocPlan`s, one per sub_type, used by the blueprint modules."""

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

from knowledge_assistant.sample_data.generation.model import DocPlan, Mention, P
from knowledge_assistant.sample_data.vocab import Format, LinkType, Sensitivity, SubType

CHANNEL_NAMES = {
    "chan-legal": "#legal-procurement",
    "chan-grid-ops": "#grid-ops",
    "chan-platform-eng": "#platform-eng",
    "chan-field-service": "#field-service",
    "chan-general": "#general",
}
TEAMS_TEAM_NAMES = {
    "chan-legal": "Avathon Legal & Procurement",
    "chan-grid-ops": "Avathon Grid Operations",
    "chan-platform-eng": "Avathon Platform Engineering",
    "chan-field-service": "Avathon Field Service",
    "chan-general": "Avathon",
}
REPO_NAMES = {
    "repo-forecast-engine": "avathon/forecast-engine",
    "repo-fieldops-app": "avathon/fieldops-app",
    "repo-contract-registry": "avathon/contract-registry",
}
SP_FOLDERS = {
    "sp-legal-contracts": "Legal/Contracts",
    "sp-gridops-reports": "GridOps/Reports",
    "sp-field-service": "FieldService/Docs",
    "sp-platform-docs": "Platform/Docs",
}
CF_SPACES = {"cf-platform": "PLAT", "cf-gridops": "GOPS", "cf-field": "FIELD"}


def ts(value: str) -> datetime:
    """'2026-02-03 09:30' -> aware UTC datetime."""
    return datetime.fromisoformat(value).replace(tzinfo=UTC)


def d(value: str) -> date:
    return date.fromisoformat(value)


def mention(target: str, text: str, link: LinkType) -> Mention:
    return Mention(target=target, text=text, link=link)


def discusses(target: str, text: str) -> Mention:
    return Mention(target, text, LinkType.DISCUSSES)


def implements(target: str, text: str) -> Mention:
    return Mention(target, text, LinkType.IMPLEMENTS)


def follows_up(target: str, text: str) -> Mention:
    return Mention(target, text, LinkType.FOLLOWS_UP)


def refers(target: str, text: str) -> Mention:
    return Mention(target, text, LinkType.REFERENCES)


def _roles(role: str, people: Sequence[str]) -> list[P]:
    return [P(person, role) for person in people]


def email(
    doc_id: str,
    title: str,
    box: str,
    team: str,
    sender: str,
    to: Sequence[str],
    at: str,
    topics: Sequence[str],
    brief: str,
    *,
    cc: Sequence[str] = (),
    mentioned: Sequence[str] = (),
    **kw: Any,
) -> DocPlan:
    people = [P(sender, "sender"), *_roles("recipient", to), *_roles("cc", cc)]
    people += _roles("mentioned", mentioned)
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.EMAIL_THREAD,
        title=title,
        fmt=Format.JSON,
        container=box,
        owning_team=team,
        people=people,
        event_at=ts(at),
        topics=list(topics),
        brief=brief,
        attributes={"subject": title, "mailbox_group": box},
        **kw,
    )


def teams(
    doc_id: str,
    title: str,
    chan: str,
    team: str,
    participants: Sequence[str],
    at: str,
    topics: Sequence[str],
    brief: str,
    *,
    mentioned: Sequence[str] = (),
    **kw: Any,
) -> DocPlan:
    people = _roles("participant", participants) + _roles("mentioned", mentioned)
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.TEAMS_THREAD,
        title=title,
        fmt=Format.JSON,
        container=chan,
        owning_team=team,
        people=people,
        event_at=ts(at),
        topics=list(topics),
        brief=brief,
        attributes={"channel": CHANNEL_NAMES[chan], "team": TEAMS_TEAM_NAMES[chan]},
        **kw,
    )


def meeting(
    doc_id: str,
    title: str,
    series: str,
    team: str,
    organizer: str,
    attendees: Sequence[str],
    at: str,
    occurrence: int,
    topics: Sequence[str],
    brief: str,
    *,
    agenda: Sequence[str],
    absentees: Sequence[str] = (),
    presenters: Sequence[str] = (),
    optional: Sequence[str] = (),
    mentioned: Sequence[str] = (),
    duration: int = 45,
    location: str = "Teams",
    **kw: Any,
) -> DocPlan:
    people = [P(organizer, "organizer")]
    people += [
        P(a, "attendee", {"required": a not in optional, "attended": True}) for a in attendees
    ]
    people += [P(a, "absentee", {"required": True, "attended": False}) for a in absentees]
    people += _roles("presenter", presenters) + _roles("mentioned", mentioned)
    start = ts(at)
    kw.setdefault("created_at", start - timedelta(days=6))
    kw.setdefault("updated_at", start + timedelta(minutes=duration + 20))
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.MEETING,
        title=title,
        fmt=Format.MD,
        container=series,
        owning_team=team,
        people=people,
        event_at=start,
        topics=list(topics),
        brief=brief,
        series_id=f"series-{series.removeprefix('mtg-')}",
        attributes={
            "occurrence_no": occurrence,
            "duration_min": duration,
            "location": location,
            "agenda": list(agenda),
        },
        **kw,
    )


def contract(
    doc_id: str,
    title: str,
    fmt: Format,
    kind: str,
    counterparty: str,
    effective: str,
    topics: Sequence[str],
    brief: str,
    *,
    owner: str,
    signatories: Sequence[str],
    approver: str,
    status: str,
    expiry: str | None = None,
    value: float | None = None,
    currency: str | None = "EUR",
    notice_days: int | None = None,
    auto_renew: bool = False,
    **kw: Any,
) -> DocPlan:
    eff = ts(f"{effective} 00:00")
    kw.setdefault("created_at", eff - timedelta(days=30))
    kw.setdefault("updated_at", eff - timedelta(days=5))
    kw.setdefault("sensitivity", Sensitivity.CONFIDENTIAL)
    people = [P(owner, "owner"), *_roles("signatory", signatories), P(approver, "approver")]
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.CONTRACT,
        title=title,
        fmt=fmt,
        container="sp-legal-contracts",
        owning_team="legal-procurement",
        people=people,
        event_at=eff,
        topics=list(topics),
        brief=brief,
        attributes={
            "contract_type": kind,
            "counterparty": counterparty,
            "value_amount": value,
            "currency": currency if value is not None else None,
            "effective_date": effective,
            "expiry_date": expiry,
            "renewal_notice_days": notice_days,
            "auto_renew": auto_renew,
            "status": status,
        },
        **kw,
    )


def sop(
    doc_id: str,
    title: str,
    fmt: Format,
    container: str,
    team: str,
    effective: str,
    topics: Sequence[str],
    brief: str,
    *,
    owner: str,
    author: str,
    approver: str,
    status: str,
    area: str,
    review_due: str | None,
    version: str,
    **kw: Any,
) -> DocPlan:
    eff = ts(f"{effective} 08:00")
    kw.setdefault("created_at", eff - timedelta(days=21))
    kw.setdefault("updated_at", eff + timedelta(days=2))
    system = "confluence" if container.startswith("cf-") else "sharepoint"
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.SOP,
        title=title,
        fmt=fmt,
        container=container,
        owning_team=team,
        people=[P(owner, "owner"), P(author, "author"), P(approver, "approver")],
        event_at=eff,
        topics=list(topics),
        brief=brief,
        version=version,
        source_system=system,
        attributes={"status": status, "process_area": area, "review_due": review_due},
        **kw,
    )


def report(
    doc_id: str,
    title: str,
    fmt: Format,
    container: str,
    team: str,
    kind: str,
    period: tuple[str, str],
    topics: Sequence[str],
    brief: str,
    *,
    authors: Sequence[str],
    reviewers: Sequence[str],
    kpis: dict[str, float],
    **kw: Any,
) -> DocPlan:
    end = ts(f"{period[1]} 00:00")
    kw.setdefault("created_at", end + timedelta(days=3))
    kw.setdefault("updated_at", end + timedelta(days=6))
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.REPORT,
        title=title,
        fmt=fmt,
        container=container,
        owning_team=team,
        people=_roles("author", authors) + _roles("reviewer", reviewers),
        event_at=end,
        topics=list(topics),
        brief=brief,
        attributes={
            "report_type": kind,
            "period_start": period[0],
            "period_end": period[1],
            "kpis": kpis,
        },
        **kw,
    )


def design(
    doc_id: str,
    title: str,
    container: str,
    team: str,
    at: str,
    topics: Sequence[str],
    brief: str,
    *,
    author: str,
    reviewers: Sequence[str],
    approver: str | None,
    status: str,
    components: Sequence[str],
    version: str,
    fmt: Format = Format.MD,
    **kw: Any,
) -> DocPlan:
    event = ts(at)
    kw.setdefault("created_at", event - timedelta(days=28))
    kw.setdefault("updated_at", event + timedelta(hours=4))
    people = [P(author, "author"), *_roles("reviewer", reviewers)]
    if approver:
        people.append(P(approver, "approver"))
    system = "confluence" if container.startswith("cf-") else "sharepoint"
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.DESIGN_DOC,
        title=title,
        fmt=fmt,
        container=container,
        owning_team=team,
        people=people,
        event_at=event,
        topics=list(topics),
        brief=brief,
        version=version,
        source_system=system,
        attributes={"status": status, "components": list(components)},
        **kw,
    )


def readme(
    doc_id: str,
    title: str,
    repo: str,
    at: str,
    topics: Sequence[str],
    brief: str,
    *,
    author: str,
    contributors: Sequence[str],
    path: str = "README.md",
    **kw: Any,
) -> DocPlan:
    event = ts(at)
    kw.setdefault("created_at", event - timedelta(days=200))
    kw.setdefault("updated_at", event)
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.GITHUB_README,
        title=title,
        fmt=Format.MD,
        container=repo,
        owning_team="platform-eng",
        people=[P(author, "author"), *_roles("contributor", contributors)],
        event_at=event,
        topics=list(topics),
        brief=brief,
        attributes={"repo": REPO_NAMES[repo], "path": path},
        **kw,
    )


def issue(
    doc_id: str,
    title: str,
    repo: str,
    number: int,
    opened: str,
    topics: Sequence[str],
    brief: str,
    *,
    author: str,
    assignees: Sequence[str],
    labels: Sequence[str],
    closed: str | None = None,
    milestone: str | None = None,
    mentioned: Sequence[str] = (),
    **kw: Any,
) -> DocPlan:
    opened_at = ts(opened)
    event = ts(closed) if closed else opened_at
    kw.setdefault("created_at", opened_at)
    kw.setdefault("updated_at", event + timedelta(hours=1))
    people = [P(author, "author"), *_roles("assignee", assignees), *_roles("mentioned", mentioned)]
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.GITHUB_ISSUE,
        title=title,
        fmt=Format.JSON,
        container=repo,
        owning_team="platform-eng",
        people=people,
        event_at=event,
        topics=list(topics),
        brief=brief,
        attributes={
            "repo": REPO_NAMES[repo],
            "number": number,
            "state": "closed" if closed else "open",
            "labels": list(labels),
            "milestone": milestone,
        },
        **kw,
    )


def pull(
    doc_id: str,
    title: str,
    repo: str,
    number: int,
    opened: str,
    topics: Sequence[str],
    brief: str,
    *,
    author: str,
    reviewers: Sequence[str],
    state: str,
    files: Sequence[str],
    closes: Sequence[int] = (),
    labels: Sequence[str] = (),
    assignees: Sequence[str] = (),
    mentioned: Sequence[str] = (),
    finished: str | None = None,
    **kw: Any,
) -> DocPlan:
    opened_at = ts(opened)
    event = ts(finished) if finished else opened_at
    kw.setdefault("created_at", opened_at)
    kw.setdefault("updated_at", event + timedelta(minutes=30))
    people = [P(author, "author"), *_roles("reviewer", reviewers), *_roles("assignee", assignees)]
    people += _roles("mentioned", mentioned)
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.GITHUB_PR,
        title=title,
        fmt=Format.JSON,
        container=repo,
        owning_team="platform-eng",
        people=people,
        event_at=event,
        topics=list(topics),
        brief=brief,
        attributes={
            "repo": REPO_NAMES[repo],
            "number": number,
            "state": state,
            "labels": list(labels),
            "base_branch": "main",
            "files_changed": list(files),
            "closes_issues": list(closes),
        },
        **kw,
    )


def sharepoint(
    doc_id: str,
    title: str,
    fmt: Format,
    folder: str,
    team: str,
    at: str,
    topics: Sequence[str],
    brief: str,
    *,
    author: str,
    last_editor: str,
    subfolder: str = "",
    version: str | None = "1.0",
    **kw: Any,
) -> DocPlan:
    event = ts(at)
    kw.setdefault("created_at", event - timedelta(days=14))
    kw.setdefault("updated_at", event)
    path = SP_FOLDERS[folder] + (f"/{subfolder}" if subfolder else "")
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.SHAREPOINT_DOC,
        title=title,
        fmt=fmt,
        container=folder,
        owning_team=team,
        people=[P(author, "author"), P(last_editor, "last_editor")],
        event_at=event,
        topics=list(topics),
        brief=brief,
        version=version,
        attributes={"site": f"avathon.sharepoint.example/sites/{team}", "folder_path": path},
        **kw,
    )


def confluence(
    doc_id: str,
    title: str,
    fmt: Format,
    space: str,
    team: str,
    at: str,
    topics: Sequence[str],
    brief: str,
    *,
    author: str,
    contributors: Sequence[str],
    last_editor: str,
    labels: Sequence[str] = (),
    page_path: str | None = None,
    parent: str | None = None,
    version: str | None = "1",
    **kw: Any,
) -> DocPlan:
    event = ts(at)
    kw.setdefault("created_at", event - timedelta(days=40))
    kw.setdefault("updated_at", event)
    people = [P(author, "author"), *_roles("contributor", contributors)]
    people.append(P(last_editor, "last_editor"))
    return DocPlan(
        doc_id=doc_id,
        sub_type=SubType.CONFLUENCE_PAGE,
        title=title,
        fmt=fmt,
        container=space,
        owning_team=team,
        people=people,
        event_at=event,
        topics=list(topics),
        brief=brief,
        version=version,
        parent_id=parent,
        attributes={
            "space": CF_SPACES[space],
            "page_path": page_path or f"/{CF_SPACES[space]}/{title}",
            "parent_page_id": parent,
            "labels": list(labels),
        },
        **kw,
    )
