"""Generate the corpus: plans -> rendered files + sidecars + ground-truth YAML.

Run once (`python -m knowledge_assistant.sample_data generate`); the output is committed. Prose is
cached in `data/generation/prose_cache.json`, so a rerun is offline and byte-stable for text
formats, and an interrupted run resumes.
"""

import json
import re
import shutil
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import structlog
import yaml

from knowledge_assistant.platform import LLMClient
from knowledge_assistant.sample_data.contracts import SOURCE_META
from knowledge_assistant.sample_data.generation import (
    blueprint_collab,
    blueprint_enterprise,
    blueprint_knowledge,
)
from knowledge_assistant.sample_data.generation.facts import FACTS
from knowledge_assistant.sample_data.generation.layouts import Pieces, compose, split_speaker
from knowledge_assistant.sample_data.generation.model import DocPlan
from knowledge_assistant.sample_data.generation.prose import ProseSanitizer, ProseSource
from knowledge_assistant.sample_data.generation.writers import write
from knowledge_assistant.sample_data.loaders import (
    EXTRACTIONS_FILE,
    META_SUFFIX,
    PLANTED_FACTS_FILE,
    PLANTED_LINKS_FILE,
    RAW_DIR,
    SEED_DIR,
    load_seed,
)
from knowledge_assistant.sample_data.names import NameRegistry, PlaceholderRenderer
from knowledge_assistant.sample_data.text import extract_text, normalize
from knowledge_assistant.sample_data.vocab import (
    CATEGORY_OF,
    AccessItemKind,
    Category,
    ContainerKind,
    LinkType,
    SourceSystem,
    SubType,
)

log = structlog.get_logger(__name__)

PROSE_CACHE = Path("generation") / "prose_cache.json"

SOURCE_DIR: dict[SubType, str] = {
    SubType.EMAIL_THREAD: "collaboration/email_threads",
    SubType.TEAMS_THREAD: "collaboration/teams_channels",
    SubType.MEETING: "collaboration/meeting_summaries",
    SubType.CONTRACT: "enterprise/contracts",
    SubType.SOP: "enterprise/sops",
    SubType.REPORT: "enterprise/reports",
    SubType.DESIGN_DOC: "enterprise/design_docs",
    SubType.GITHUB_README: "knowledge/github",
    SubType.GITHUB_ISSUE: "knowledge/github",
    SubType.GITHUB_PR: "knowledge/github",
    SubType.SHAREPOINT_DOC: "knowledge/sharepoint",
    SubType.CONFLUENCE_PAGE: "knowledge/confluence",
}
DEFAULT_SYSTEM: dict[SubType, SourceSystem] = {
    SubType.EMAIL_THREAD: SourceSystem.OUTLOOK,
    SubType.TEAMS_THREAD: SourceSystem.TEAMS,
    SubType.MEETING: SourceSystem.TEAMS_MEETINGS,
    SubType.CONTRACT: SourceSystem.SHAREPOINT,
    SubType.SOP: SourceSystem.SHAREPOINT,
    SubType.REPORT: SourceSystem.SHAREPOINT,
    SubType.DESIGN_DOC: SourceSystem.CONFLUENCE,
    SubType.GITHUB_README: SourceSystem.GITHUB,
    SubType.GITHUB_ISSUE: SourceSystem.GITHUB,
    SubType.GITHUB_PR: SourceSystem.GITHUB,
    SubType.SHAREPOINT_DOC: SourceSystem.SHAREPOINT,
    SubType.CONFLUENCE_PAGE: SourceSystem.CONFLUENCE,
}
CONTAINER_KIND: dict[AccessItemKind, ContainerKind] = {
    AccessItemKind.EMAIL_GROUP: ContainerKind.MAILBOX_GROUP,
    AccessItemKind.TEAMS_CHANNEL: ContainerKind.CHANNEL,
    AccessItemKind.MEETING: ContainerKind.MEETING_SERIES,
    AccessItemKind.GITHUB_REPO: ContainerKind.REPO,
    AccessItemKind.SHAREPOINT_FOLDER: ContainerKind.SHAREPOINT_FOLDER,
    AccessItemKind.CONFLUENCE_SPACE: ContainerKind.CONFLUENCE_SPACE,
}
KIND_LABEL: dict[SubType, str] = {
    SubType.EMAIL_THREAD: "summarised email thread",
    SubType.TEAMS_THREAD: "Teams chat thread",
    SubType.MEETING: "meeting summary",
    SubType.CONTRACT: "contract",
    SubType.SOP: "standard operating procedure",
    SubType.REPORT: "report",
    SubType.DESIGN_DOC: "design document",
    SubType.GITHUB_README: "repository README",
    SubType.GITHUB_ISSUE: "GitHub issue",
    SubType.GITHUB_PR: "GitHub pull request",
    SubType.SHAREPOINT_DOC: "SharePoint document",
    SubType.CONFLUENCE_PAGE: "Confluence page",
}


class GenerationError(Exception):
    """The blueprint is inconsistent or a planted string did not survive rendering."""


def all_plans() -> list[DocPlan]:
    plans = [
        *blueprint_collab.emails(),
        *blueprint_collab.teams_threads(),
        *blueprint_collab.meetings(),
        *blueprint_enterprise.contracts(),
        *blueprint_enterprise.sops(),
        *blueprint_enterprise.reports(),
        *blueprint_enterprise.designs(),
        *blueprint_knowledge.github(),
        *blueprint_knowledge.sharepoint_docs(),
        *blueprint_knowledge.confluence_pages(),
    ]
    ids = [p.doc_id for p in plans]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise GenerationError(f"duplicate doc ids in blueprint: {duplicates}")
    return sorted(plans, key=lambda p: p.doc_id)


@dataclass
class GenerationResult:
    documents: int = 0
    llm_paragraphs: int = 0
    files: list[Path] = field(default_factory=list)


def generate(
    data_root: Path,
    llm_factory: Callable[[], LLMClient] | None,
    *,
    llm_interval_s: float = 0.0,
) -> GenerationResult:
    seed = load_seed(data_root / SEED_DIR)
    names = NameRegistry.from_seed(seed)
    access_kind = {item.id: item.kind for item in seed.access_items}
    banned = [form for form in names.all_surface_forms()]
    prose = ProseSource(
        data_root / PROSE_CACHE,
        ProseSanitizer(banned),
        llm_factory,
        min_interval_s=llm_interval_s,
    )
    renderer = PlaceholderRenderer(names)
    plans = all_plans()
    by_id = {p.doc_id: p for p in plans}

    raw_root = data_root / RAW_DIR
    if raw_root.exists():
        shutil.rmtree(raw_root)
    result = GenerationResult()
    truths: list[dict[str, Any]] = []
    for plan in plans:
        _check_plan(plan, by_id)
        pieces = _render_pieces(plan, renderer, prose)
        _default_dates(plan)
        content = compose(plan, pieces, names)
        path = raw_root / SOURCE_DIR[plan.sub_type] / f"{plan.doc_id}-{_slug(plan.title)}"
        path = path.with_name(f"{path.name}.{plan.fmt.value}")
        write(content, plan.fmt, path)
        meta = _meta(plan, access_kind)
        SOURCE_META.validate_python(meta)
        sidecar = path.with_name(path.name + META_SUFFIX)
        sidecar.write_text(_json(meta), encoding="utf-8")
        text = normalize(extract_text(path))
        _verify_planted(plan, pieces, text, names)
        truths.append(_truth(plan, pieces, text, names))
        result.documents += 1
        result.files.append(path)
        log.info("generate.doc", doc_id=plan.doc_id)

    _dump_yaml(data_root / PLANTED_FACTS_FILE, {"facts": _facts(plans)})
    _dump_yaml(data_root / PLANTED_LINKS_FILE, {"links": _links(plans)})
    _dump_yaml(data_root / EXTRACTIONS_FILE, {"documents": truths})
    return result


# --- rendering ---------------------------------------------------------------------------


def _render_pieces(plan: DocPlan, renderer: PlaceholderRenderer, prose: ProseSource) -> Pieces:
    r = renderer.render
    return Pieces(
        lead=[r(t) for t in plan.lead],
        facts=[FACTS[f] for f in plan.facts],
        mentions=[r(m.text) for m in plan.mentions],
        decisions=[r(t) for t in plan.decisions],
        actions=[r(a.text) for a in plan.actions],
        key_dates=[r(k.text) for k in plan.key_dates],
        extra=[r(t) for t in plan.extra],
        prose=prose.paragraphs(plan.doc_id, KIND_LABEL[plan.sub_type], plan.brief),
    )


def _default_dates(plan: DocPlan) -> None:
    if plan.created_at is None:
        if plan.sub_type is SubType.EMAIL_THREAD and plan.thread_id is None:
            plan.created_at = plan.event_at - timedelta(hours=3)
        elif plan.sub_type is SubType.TEAMS_THREAD:
            plan.created_at = plan.event_at - timedelta(minutes=40)
        else:
            plan.created_at = plan.event_at
    if plan.updated_at is None:
        plan.updated_at = plan.event_at + timedelta(minutes=2)


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48].rstrip("-")


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n"


def _source_url(plan: DocPlan, system: SourceSystem) -> str:
    base = {
        SourceSystem.OUTLOOK: "https://outlook.office.example/mail/",
        SourceSystem.TEAMS: "https://teams.example/l/message/",
        SourceSystem.TEAMS_MEETINGS: "https://teams.example/l/meeting/",
        SourceSystem.SHAREPOINT: "https://avathon.sharepoint.example/doc/",
        SourceSystem.CONFLUENCE: "https://avathon.atlassian.example/wiki/",
        SourceSystem.GITHUB: "https://github.example/",
    }[system]
    a = plan.attributes
    if plan.sub_type is SubType.GITHUB_ISSUE:
        return f"{base}{a['repo']}/issues/{a['number']}"
    if plan.sub_type is SubType.GITHUB_PR:
        return f"{base}{a['repo']}/pull/{a['number']}"
    if plan.sub_type is SubType.GITHUB_README:
        return f"{base}{a['repo']}/blob/main/{a['path']}"
    return f"{base}{plan.container}/{plan.doc_id}"


def _meta(plan: DocPlan, access_kind: dict[str, AccessItemKind]) -> dict[str, Any]:
    system = (
        SourceSystem(plan.source_system) if plan.source_system else DEFAULT_SYSTEM[plan.sub_type]
    )
    if plan.created_at is None or plan.updated_at is None:
        raise GenerationError(f"{plan.doc_id}: dates were not defaulted")
    return {
        "doc_id": plan.doc_id,
        "sub_type": plan.sub_type.value,
        "title": plan.title,
        "source_system": system.value,
        "source_url": _source_url(plan, system),
        "format": plan.fmt.value,
        "container": {
            "kind": CONTAINER_KIND[access_kind[plan.container]].value,
            "id": plan.container,
        },
        "access_item_ids": [plan.container, *plan.extra_access],
        "owning_team": plan.owning_team,
        "people": [
            {"person": p.person, "role": p.role, **({"attrs": p.attrs} if p.attrs else {})}
            for p in plan.people
        ],
        "created_at": plan.created_at.isoformat(),
        "updated_at": plan.updated_at.isoformat(),
        "event_at": plan.event_at.isoformat(),
        "thread_id": plan.thread_id,
        "series_id": plan.series_id,
        "parent_id": plan.parent_id,
        "version": plan.version,
        "supersedes": plan.supersedes,
        "attachments": plan.attachments,
        "references": plan.references,
        "language": "en",
        "sensitivity": plan.sensitivity.value,
        "attributes": plan.attributes,
    }


# --- consistency checks -------------------------------------------------------------------


def mention_link_type(src: SubType, dst: SubType) -> LinkType:
    """DATA-MODEL §5: the link type of a resolved mention, by (source, target) category."""
    src_cat, dst_cat = CATEGORY_OF[src], CATEGORY_OF[dst]
    if src_cat is Category.COLLABORATION and dst_cat is Category.ENTERPRISE:
        return LinkType.DISCUSSES
    if src_cat is Category.KNOWLEDGE and dst_cat is Category.ENTERPRISE:
        return LinkType.IMPLEMENTS
    return LinkType.REFERENCES


def _check_plan(plan: DocPlan, by_id: dict[str, DocPlan]) -> None:
    targets = [*plan.attachments, *plan.references, *plan.similar_to]
    targets += [t for t in (plan.supersedes, plan.parent_id) if t]
    for target in targets + [m.target for m in plan.mentions]:
        if target not in by_id:
            raise GenerationError(f"{plan.doc_id} links to unknown doc {target}")
    for mention in plan.mentions:
        if mention.target in plan.references or mention.target in plan.attachments:
            raise GenerationError(
                f"{plan.doc_id}: mention-only link {mention.target} is also a system reference"
            )
        expected = mention_link_type(plan.sub_type, by_id[mention.target].sub_type)
        if mention.link is not LinkType.FOLLOWS_UP and mention.link is not expected:
            raise GenerationError(
                f"{plan.doc_id} -> {mention.target}: {mention.link} breaks "
                f"the type-pair rule ({expected})"
            )
    for fact in plan.facts:
        if fact not in FACTS:
            raise GenerationError(f"{plan.doc_id}: unknown fact {fact}")


def _verify_planted(plan: DocPlan, pieces: Pieces, text: str, names: NameRegistry) -> None:
    participants = [p.person for p in plan.people if p.role == "participant"]
    planted = [
        *pieces.facts,
        *pieces.mentions,
        *pieces.decisions,
        *pieces.actions,
        *pieces.key_dates,
    ]
    for item in planted:
        if plan.sub_type is SubType.TEAMS_THREAD:
            item = split_speaker(item, names, participants)[1]
        if normalize(item) not in text:
            raise GenerationError(f"{plan.doc_id}: planted text lost in rendering: {item!r}")


# --- ground truth -----------------------------------------------------------------------


def _truth(plan: DocPlan, pieces: Pieces, text: str, names: NameRegistry) -> dict[str, Any]:
    return {
        "doc_id": plan.doc_id,
        "topics": list(plan.topics),
        "entities": names.mentioned_ids(text, "entity"),
        "people_mentioned": names.mentioned_ids(text, "person"),
        "decisions": pieces.decisions,
        "action_items": [
            {
                "text": rendered,
                "owner": action.owner,
                "due": action.due.isoformat() if action.due else None,
            }
            for rendered, action in zip(pieces.actions, plan.actions, strict=True)
        ],
        "key_dates": {k.kind: k.on.isoformat() for k in plan.key_dates},
    }


def _facts(plans: list[DocPlan]) -> list[dict[str, Any]]:
    docs: dict[str, list[str]] = defaultdict(list)
    for plan in plans:
        for fact in plan.facts:
            docs[fact].append(plan.doc_id)
    unused = sorted(set(FACTS) - set(docs))
    if unused:
        raise GenerationError(f"facts not planted in any doc: {unused}")
    return [{"id": f, "text": FACTS[f], "doc_ids": sorted(docs[f])} for f in FACTS]


def _links(plans: list[DocPlan]) -> list[dict[str, str]]:
    links: list[tuple[str, str, LinkType, str]] = []
    threads: dict[str, list[DocPlan]] = defaultdict(list)
    series: dict[str, list[DocPlan]] = defaultdict(list)
    issues = {
        (p.attributes["repo"], p.attributes["number"]): p.doc_id
        for p in plans
        if p.sub_type is SubType.GITHUB_ISSUE
    }
    for plan in plans:
        links += [(plan.doc_id, a, LinkType.ATTACHED, "system") for a in plan.attachments]
        links += [(plan.doc_id, r, LinkType.REFERENCES, "system") for r in plan.references]
        links += [(plan.doc_id, s, LinkType.SIMILAR_TO, "system") for s in plan.similar_to]
        links += [(plan.doc_id, m.target, m.link, "mention") for m in plan.mentions]
        if plan.supersedes:
            links.append((plan.doc_id, plan.supersedes, LinkType.SUPERSEDES, "system"))
        if plan.thread_id:
            threads[plan.thread_id].append(plan)
        if plan.series_id:
            series[plan.series_id].append(plan)
        for number in plan.attributes.get("closes_issues", []):
            issue_id = issues[(plan.attributes["repo"], number)]
            links.append((plan.doc_id, issue_id, LinkType.CLOSES, "system"))
    for members in threads.values():
        ordered = sorted(members, key=lambda p: p.event_at)
        for prev, doc in zip(ordered, ordered[1:], strict=False):
            links.append((doc.doc_id, prev.doc_id, LinkType.REPLY_TO, "system"))
            links.append((doc.doc_id, ordered[0].doc_id, LinkType.IN_THREAD, "system"))
    for members in series.values():
        ordered = sorted(members, key=lambda p: p.attributes["occurrence_no"])
        for doc, nxt in zip(ordered, ordered[1:], strict=False):
            links.append((doc.doc_id, nxt.doc_id, LinkType.NEXT_IN_SERIES, "system"))
    unique = sorted(set(links), key=lambda link: (link[2].value, link[0], link[1]))
    return [
        {"src_doc_id": s, "dst_doc_id": d, "type": t.value, "via": via} for s, d, t, via in unique
    ]


def _dump_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "# GENERATED by `python -m knowledge_assistant.sample_data generate`. Do not edit.\n"
    body = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=100)
    path.write_text(header + body, encoding="utf-8")
