"""Per-sub_type layouts: turn a plan's rendered pieces plus prose into a document body."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from knowledge_assistant.sample_data.generation.model import DocPlan
from knowledge_assistant.sample_data.generation.writers import RichDoc
from knowledge_assistant.sample_data.names import NameRegistry
from knowledge_assistant.sample_data.vocab import SubType

_SPEAKER = re.compile(r"^(?P<who>[^:]{2,40}):\s+(?P<text>.+)$")


def split_speaker(
    line: str, names: NameRegistry, participants: list[str]
) -> tuple[str | None, str]:
    """'Priya: text' -> ('priya.nair', 'text') when the speaker is a thread participant."""
    match = _SPEAKER.match(line)
    if match:
        speaker = names.resolve(match.group("who"))
        if speaker in participants:
            return speaker, match.group("text")
    return None, line


@dataclass(frozen=True)
class Pieces:
    """Every templated string of one doc, placeholders already rendered."""

    lead: list[str]
    facts: list[str]
    mentions: list[str]
    decisions: list[str]
    actions: list[str]
    key_dates: list[str]
    extra: list[str]
    prose: list[str]  # exactly 2 paragraphs

    @property
    def body(self) -> list[str]:
        return [*self.facts, *self.mentions, *self.key_dates]


Layout = Callable[[DocPlan, "Pieces", NameRegistry], RichDoc | dict[str, Any]]


def compose(plan: DocPlan, p: Pieces, names: NameRegistry) -> RichDoc | dict[str, Any]:
    builders: dict[SubType, Layout] = {
        SubType.EMAIL_THREAD: _email,
        SubType.TEAMS_THREAD: _teams,
        SubType.MEETING: _meeting,
        SubType.CONTRACT: _contract,
        SubType.SOP: _sop,
        SubType.REPORT: _report,
        SubType.DESIGN_DOC: _design,
        SubType.GITHUB_README: _readme,
        SubType.GITHUB_ISSUE: _issue,
        SubType.GITHUB_PR: _pull,
        SubType.SHAREPOINT_DOC: _page,
        SubType.CONFLUENCE_PAGE: _page,
    }
    return builders[plan.sub_type](plan, p, names)


def _who(plan: DocPlan, role: str) -> list[str]:
    return [pr.person for pr in plan.people if pr.role == role]


def _names(names: NameRegistry, ids: list[str]) -> str:
    return ", ".join(names.display(i) for i in ids) or "-"


def _address(names: NameRegistry, person: str) -> str:
    if person.startswith("ext:"):
        return person.removeprefix("ext:")
    return f"{person}@avathon.example"


def _outcomes(p: Pieces) -> list[str]:
    return [f"Decision: {d}" for d in p.decisions] + [f"Action: {a}" for a in p.actions]


def _email(plan: DocPlan, p: Pieces, names: NameRegistry) -> dict[str, Any]:
    sender = _who(plan, "sender")[0]
    to = _who(plan, "recipient")
    cc = _who(plan, "cc")
    first = names.forms[to[0]][1] if len(names.forms[to[0]]) > 1 else names.display(to[0])
    body = [f"Hi {first},", *p.lead, p.prose[0], *p.body, *_outcomes(p), *p.extra]
    body.append(f"Best regards,\n{names.display(sender)}")
    created = plan.created_at or plan.event_at
    messages = [
        {
            "from": _address(names, sender),
            "to": [_address(names, t) for t in to],
            "cc": [_address(names, c) for c in cc],
            "sent_at": created.isoformat(),
            "body": "\n\n".join(body),
        }
    ]
    if plan.event_at > created:
        messages.append(
            {
                "from": _address(names, to[0]),
                "to": [_address(names, sender)],
                "cc": [],
                "sent_at": plan.event_at.isoformat(),
                "body": f"Thanks. {p.prose[1]}\n\n{names.display(to[0])}",
            }
        )
    plan.attributes["message_count"] = len(messages)
    plan.attributes["has_attachments"] = bool(plan.attachments)
    return {
        "subject": plan.title,
        "mailbox": plan.attributes["mailbox_group"],
        "thread_id": plan.thread_id or plan.doc_id,
        "messages": messages,
    }


def _teams(plan: DocPlan, p: Pieces, names: NameRegistry) -> dict[str, Any]:
    participants = _who(plan, "participant")
    lines = [*p.lead, p.prose[0], *p.body, *_outcomes(p), *p.extra, p.prose[1]]
    created = plan.created_at or plan.event_at - timedelta(minutes=5 * (len(lines) - 1))
    messages = []
    for index, line in enumerate(lines):
        speaker, line = split_speaker(line, names, participants)
        author = speaker or participants[index % len(participants)]
        step = (plan.event_at - created) / max(len(lines) - 1, 1)
        messages.append(
            {
                "author": names.display(author),
                "author_id": author,
                "posted_at": (created + step * index).isoformat(),
                "text": line,
                "reply_to": 0 if index else None,
            }
        )
    plan.attributes["message_count"] = len(messages)
    plan.attributes["reply_count"] = len(messages) - 1
    return {
        "team": plan.attributes["team"],
        "channel": plan.attributes["channel"],
        "thread_id": plan.thread_id or plan.doc_id,
        "topic": plan.title,
        "messages": messages,
    }


def _meeting(plan: DocPlan, p: Pieces, names: NameRegistry) -> RichDoc:
    a = plan.attributes
    doc = RichDoc(plan.title)
    doc.para(f"Date: {plan.event_at:%Y-%m-%d %H:%M} UTC ({a['duration_min']} min, {a['location']})")
    doc.para(f"Organizer: {_names(names, _who(plan, 'organizer'))}")
    doc.para(f"Attendees: {_names(names, _who(plan, 'attendee'))}")
    if _who(plan, "absentee"):
        doc.para(f"Absent: {_names(names, _who(plan, 'absentee'))}")
    if _who(plan, "presenter"):
        doc.para(f"Presenters: {_names(names, _who(plan, 'presenter'))}")
    doc.heading("Agenda")
    doc.bullets(list(a["agenda"]))
    doc.section("Summary", [*p.lead, p.prose[0]])
    doc.section("Discussion", [*p.body, p.prose[1], *p.extra])
    if p.decisions:
        doc.heading("Decisions")
        doc.bullets(p.decisions)
    if p.actions:
        doc.heading("Action items")
        doc.bullets(p.actions)
    return doc


def _contract(plan: DocPlan, p: Pieces, names: NameRegistry) -> RichDoc:
    a = plan.attributes
    doc = RichDoc(plan.title)
    doc.para(f"Contract type: {a['contract_type'].upper()}. Status: {a['status']}.")
    doc.para(f"Parties: Avathon Inc and {names.display(a['counterparty'])}.")
    term = f"Effective date: {a['effective_date']}."
    if a.get("expiry_date"):
        term += f" Expiry date: {a['expiry_date']}."
    doc.para(term)
    doc.section("1. Background", [p.prose[0]])
    doc.section("2. Scope", p.lead)
    doc.section("3. Key terms", [*p.facts, *p.key_dates, *p.mentions])
    doc.section("4. General provisions", [p.prose[1], *p.extra])
    doc.heading("Signatures")
    doc.bullets([names.display(s) for s in _who(plan, "signatory")])
    doc.para(
        f"Approved by: {_names(names, _who(plan, 'approver'))}. "
        f"Contract owner: {_names(names, _who(plan, 'owner'))}."
    )
    return doc


def _sop(plan: DocPlan, p: Pieces, names: NameRegistry) -> RichDoc:
    a = plan.attributes
    doc = RichDoc(plan.title)
    doc.para(f"Version {plan.version} - status: {a['status']} - process area: {a['process_area']}.")
    doc.para(
        f"Process owner: {_names(names, _who(plan, 'owner'))}. Author: "
        f"{_names(names, _who(plan, 'author'))}. Approved by: "
        f"{_names(names, _who(plan, 'approver'))}."
    )
    doc.section("1. Purpose", [p.prose[0]])
    doc.heading("2. Procedure")
    doc.bullets([*p.lead, *p.facts, *p.key_dates])
    doc.section("3. Notes", [p.prose[1], *p.extra])
    doc.section("References", p.mentions)
    return doc


def _report(plan: DocPlan, p: Pieces, names: NameRegistry) -> RichDoc:
    a = plan.attributes
    doc = RichDoc(plan.title)
    doc.para(
        f"Reporting period: {a['period_start']} to {a['period_end']}. Type: "
        f"{a['report_type'].replace('_', ' ')}."
    )
    doc.para(
        f"Prepared by {_names(names, _who(plan, 'author'))}; reviewed by "
        f"{_names(names, _who(plan, 'reviewer'))}."
    )
    doc.section("Summary", [*p.lead, p.prose[0]])
    doc.heading("Key figures")
    doc.bullets([f"{k.replace('_', ' ')}: {v:g}" for k, v in a["kpis"].items()])
    doc.section("Findings", [*p.body, *_outcomes(p)])
    doc.section("Outlook", [p.prose[1], *p.extra])
    return doc


def _design(plan: DocPlan, p: Pieces, names: NameRegistry) -> RichDoc:
    a = plan.attributes
    doc = RichDoc(plan.title)
    doc.para(f"Status: {a['status']}. Version: {plan.version}.")
    doc.para(
        f"Author: {_names(names, _who(plan, 'author'))}. Reviewers: "
        f"{_names(names, _who(plan, 'reviewer'))}."
    )
    if _who(plan, "approver"):
        doc.para(f"Approver: {_names(names, _who(plan, 'approver'))}.")
    doc.section("Context", [*p.lead, p.prose[0]])
    doc.section("Design", p.body)
    doc.heading("Components")
    doc.bullets([names.display(c) if c in names.forms else c for c in a["components"]])
    if p.decisions:
        doc.heading("Decisions")
        doc.bullets(p.decisions)
    if p.actions:
        doc.heading("Action items")
        doc.bullets(p.actions)
    doc.section("Open questions", [p.prose[1], *p.extra])
    return doc


def _readme(plan: DocPlan, p: Pieces, names: NameRegistry) -> RichDoc:
    doc = RichDoc(
        plan.attributes["repo"].split("/")[-1]
        if plan.attributes["path"] == "README.md"
        else plan.title
    )
    doc.paras(p.lead)
    doc.section("Overview", [p.prose[0]])
    doc.section("Operations", [*p.facts, *p.key_dates])
    doc.section("Design", p.mentions)
    doc.section("Contributing", [p.prose[1], *p.extra])
    doc.para(f"Maintainers: {_names(names, _who(plan, 'author') + _who(plan, 'contributor'))}")
    return doc


def _issue(plan: DocPlan, p: Pieces, names: NameRegistry) -> dict[str, Any]:
    a = plan.attributes
    assignee = (_who(plan, "assignee") or _who(plan, "author"))[0]
    body = [*p.lead, p.prose[0], *p.body, *_outcomes(p), *p.extra]
    closed = a["state"] == "closed"
    return {
        "repo": a["repo"],
        "number": a["number"],
        "title": plan.title,
        "state": a["state"],
        "labels": a["labels"],
        "milestone": a["milestone"],
        "author": _who(plan, "author")[0],
        "assignees": _who(plan, "assignee"),
        "created_at": (plan.created_at or plan.event_at).isoformat(),
        "closed_at": plan.event_at.isoformat() if closed else None,
        "body": "\n\n".join(body),
        "comments": [{"author": assignee, "body": p.prose[1]}],
    }


def _pull(plan: DocPlan, p: Pieces, names: NameRegistry) -> dict[str, Any]:
    a = plan.attributes
    reviewer = _who(plan, "reviewer")[0]
    body = [*p.lead, p.prose[0], *p.body, *_outcomes(p), *p.extra]
    return {
        "repo": a["repo"],
        "number": a["number"],
        "title": plan.title,
        "state": a["state"],
        "labels": a["labels"],
        "author": _who(plan, "author")[0],
        "reviewers": _who(plan, "reviewer"),
        "assignees": _who(plan, "assignee"),
        "base": a["base_branch"],
        "files_changed": a["files_changed"],
        "closes": [f"#{n}" for n in a["closes_issues"]],
        "created_at": (plan.created_at or plan.event_at).isoformat(),
        "body": "\n\n".join(body),
        "reviews": [{"author": reviewer, "state": "approved", "body": p.prose[1]}],
    }


def _page(plan: DocPlan, p: Pieces, names: NameRegistry) -> RichDoc:
    doc = RichDoc(plan.title)
    editor = _who(plan, "last_editor")
    doc.para(
        f"Author: {_names(names, _who(plan, 'author'))}. Last edited by "
        f"{_names(names, editor)} on {plan.event_at:%Y-%m-%d}."
    )
    doc.section("Overview", [*p.lead, p.prose[0]])
    doc.section("Details", [*p.body, *_outcomes(p)])
    doc.section("Notes", [p.prose[1], *p.extra])
    return doc
