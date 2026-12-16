"""Corpus validator: every check in SPEC-sample-data `validate`, plus the success criteria.

Collects problems instead of stopping at the first one, so one run shows everything to fix.
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from knowledge_assistant.sample_data import loaders
from knowledge_assistant.sample_data.contracts import (
    ExtractionTruth,
    PlantedFact,
    PlantedLink,
    SeedData,
    SourceMeta,
)
from knowledge_assistant.sample_data.names import NameRegistry
from knowledge_assistant.sample_data.text import extract_text, normalize
from knowledge_assistant.sample_data.vocab import (
    CATEGORY_OF,
    ROLES_BY_SUBTYPE,
    AccessItemKind,
    ContainerKind,
    LinkType,
    SubType,
)

# SPEC-sample-data corpus table: target count per <category>/<source>; validate allows +/-20%.
SOURCE_TARGETS: dict[str, int] = {
    "collaboration/email_threads": 40,
    "collaboration/teams_channels": 30,
    "collaboration/meeting_summaries": 20,
    "enterprise/contracts": 12,
    "enterprise/sops": 15,
    "enterprise/reports": 15,
    "enterprise/design_docs": 15,
    "knowledge/github": 25,
    "knowledge/sharepoint": 15,
    "knowledge/confluence": 15,
}
COUNT_TOLERANCE = 0.20
MIN_FACTS = 40
MIN_CROSS_CATEGORY_FACTS = 8
MIN_LINKS = 60
MIN_OUTCOME_DOCS = 20
MIN_FORMATS = 5
MIN_DOCS_PER_ROLE = 3
MIN_DOCS_PER_ATTRIBUTE = 3
MIN_ALIASES_USED = 2
MIN_LINKS_BY_TYPE: dict[LinkType, int] = {
    LinkType.ATTACHED: 5,
    LinkType.SUPERSEDES: 3,
    LinkType.CLOSES: 3,
    LinkType.DISCUSSES: 6,
    LinkType.IMPLEMENTS: 6,
    LinkType.FOLLOWS_UP: 4,
}
CONTAINER_FOR_ACCESS: dict[AccessItemKind, ContainerKind] = {
    AccessItemKind.EMAIL_GROUP: ContainerKind.MAILBOX_GROUP,
    AccessItemKind.TEAMS_CHANNEL: ContainerKind.CHANNEL,
    AccessItemKind.MEETING: ContainerKind.MEETING_SERIES,
    AccessItemKind.GITHUB_REPO: ContainerKind.REPO,
    AccessItemKind.SHAREPOINT_FOLDER: ContainerKind.SHAREPOINT_FOLDER,
    AccessItemKind.CONFLUENCE_SPACE: ContainerKind.CONFLUENCE_SPACE,
}


@dataclass
class LoadedDoc:
    path: Path
    meta: SourceMeta
    source: str  # "<category>/<source>"
    text: str = ""  # normalised plain text


@dataclass
class Corpus:
    docs: dict[str, LoadedDoc] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def load_corpus(raw_root: Path, *, with_text: bool = True) -> Corpus:
    """Parse every sidecar, recording (not raising) metadata and duplicate-id problems."""
    corpus = Corpus()
    if not raw_root.is_dir():
        corpus.errors.append(f"raw corpus directory missing: {raw_root}")
        return corpus
    for meta_path in loaders.iter_meta_files(raw_root):
        rel = meta_path.relative_to(raw_root)
        content = loaders.content_path_for(meta_path)
        if not content.is_file():
            corpus.errors.append(f"{rel}: content file missing")
            continue
        try:
            meta = loaders.parse_meta(meta_path)
        except ValidationError as exc:
            corpus.errors.append(f"{rel}: invalid metadata: {_first_error(exc)}")
            continue
        if meta.doc_id in corpus.docs:
            corpus.errors.append(f"{rel}: duplicate doc_id {meta.doc_id}")
            continue
        if content.suffix.lstrip(".") != meta.format.value:
            corpus.errors.append(f"{meta.doc_id}: format {meta.format} != file {content.name}")
        source = "/".join(rel.parts[:2])
        doc = LoadedDoc(path=content, meta=meta, source=source)
        if with_text:
            try:
                doc.text = normalize(extract_text(content))
            except Exception as exc:  # a corrupt file is a validation finding, not a crash
                corpus.errors.append(f"{meta.doc_id}: unreadable content ({type(exc).__name__})")
        corpus.docs[meta.doc_id] = doc
    return corpus


def run_checks(
    data_root: Path, *, eval_root: Path | None = None
) -> tuple[list[str], dict[str, int]]:
    """Run every check; returns (errors, counts by sub_type)."""
    errors: list[str] = []
    try:
        seed = loaders.load_seed(data_root / loaders.SEED_DIR)
    except (loaders.SampleDataError, ValidationError) as exc:
        return [f"seed: {exc}"], {}
    corpus = load_corpus(data_root / loaders.RAW_DIR)
    errors += corpus.errors
    names = NameRegistry.from_seed(seed)

    errors += check_seed(seed)
    errors += check_metadata(corpus, seed)
    errors += check_counts(corpus)
    errors += check_coverage(corpus)
    errors += check_alias_usage(corpus, names)

    facts = _load(lambda: loaders.load_planted_facts(data_root), "planted facts", errors)
    links = _load(lambda: loaders.load_planted_links(data_root), "planted links", errors)
    truth = _load(lambda: loaders.load_extraction_truth(data_root), "extractions", errors)
    errors += check_facts(facts, corpus)
    errors += check_links(links, corpus)
    errors += check_extractions(truth, corpus, names, _topic_ids(data_root))
    if eval_root is not None:
        errors += check_golden(eval_root, corpus, seed)

    counts = Counter(doc.meta.sub_type for doc in corpus.docs.values())
    return errors, dict(sorted(counts.items()))


# --- seed ---------------------------------------------------------------------------------


def check_seed(seed: SeedData) -> list[str]:
    errors: list[str] = []
    teams = {t.id for t in seed.teams}
    items = {a.id for a in seed.access_items}
    users = {u.username for u in seed.users}
    for user in seed.users:
        if user.team not in teams:
            errors.append(f"seed: user {user.username} has unknown team {user.team}")
        if len(user.aliases) < 1:
            errors.append(f"seed: user {user.username} has no aliases")
    for item in seed.access_items:
        if item.team is not None and item.team not in teams:
            errors.append(f"seed: access item {item.id} has unknown team {item.team}")
    entity_ids = {e.id for e in seed.entities}
    for contact in seed.external_contacts:
        if contact.org not in entity_ids:
            errors.append(f"seed: contact {contact.id} has unknown org {contact.org}")
        if contact.id != f"ext:{contact.email}":
            errors.append(f"seed: contact id {contact.id} must be ext:<email>")
    for username, granted in seed.user_access.items():
        if username not in users:
            errors.append(f"seed: user_access for unknown user {username}")
        errors += [f"seed: {username} granted unknown item {i}" for i in granted if i not in items]
    errors += [f"seed: user {u} has no access entry" for u in sorted(users - set(seed.user_access))]
    if not any(u.restricted for u in seed.users):
        errors.append("seed: no restricted user")
    return errors


# --- metadata -----------------------------------------------------------------------------


def check_metadata(corpus: Corpus, seed: SeedData) -> list[str]:
    errors: list[str] = []
    teams = {t.id for t in seed.teams}
    items = {a.id: a for a in seed.access_items}
    people = {u.username for u in seed.users} | {c.id for c in seed.external_contacts}
    entities = {e.id for e in seed.entities}
    for doc_id, doc in corpus.docs.items():
        m = doc.meta
        sub_type = SubType(m.sub_type)
        errors += [
            f"{doc_id}: unknown access item {a}" for a in m.access_item_ids if a not in items
        ]
        item = items.get(m.container.id)
        if item is None:
            errors.append(f"{doc_id}: unknown container {m.container.id}")
        elif CONTAINER_FOR_ACCESS[item.kind] != m.container.kind:
            errors.append(f"{doc_id}: container kind {m.container.kind} != item kind {item.kind}")
        if m.owning_team not in teams:
            errors.append(f"{doc_id}: unknown owning team {m.owning_team}")
        for person in m.people:
            if person.person not in people:
                errors.append(f"{doc_id}: unknown person {person.person}")
            if person.role not in ROLES_BY_SUBTYPE[sub_type]:
                errors.append(f"{doc_id}: role {person.role} invalid for {sub_type}")
        for target in [*m.attachments, *m.references, m.supersedes, m.parent_id]:
            if target is not None and target not in corpus.docs:
                errors.append(f"{doc_id}: links to unknown doc {target}")
        if m.sub_type == "contract" and m.attributes.counterparty not in entities:
            errors.append(f"{doc_id}: unknown counterparty {m.attributes.counterparty}")
        if m.sub_type == "design_doc":
            errors += [
                f"{doc_id}: unknown component {c}"
                for c in m.attributes.components
                if ":" in c and c not in entities
            ]
        errors += check_dates(doc)
    return errors


def check_dates(doc: LoadedDoc) -> list[str]:
    """`event_at` must be consistent with the type's own dates (DATA-MODEL §2)."""
    m = doc.meta
    errors: list[str] = []
    if m.created_at > m.updated_at:
        errors.append(f"{m.doc_id}: created_at after updated_at")
    if m.sub_type == "contract":
        if m.event_at.date() != m.attributes.effective_date:
            errors.append(f"{m.doc_id}: event_at must equal effective_date")
        expiry = m.attributes.expiry_date
        if expiry is not None and expiry < m.attributes.effective_date:
            errors.append(f"{m.doc_id}: expiry_date before effective_date")
    elif m.sub_type == "report":
        if m.event_at.date() != m.attributes.period_end:
            errors.append(f"{m.doc_id}: event_at must equal period_end")
        if m.attributes.period_start > m.attributes.period_end:
            errors.append(f"{m.doc_id}: period_start after period_end")
    elif m.sub_type == "sop":
        review_due = m.attributes.review_due
        if review_due is not None and review_due < m.event_at.date():
            errors.append(f"{m.doc_id}: review_due before the effective date")
    elif m.sub_type == "github_issue":
        if m.event_at < m.created_at:
            errors.append(f"{m.doc_id}: event_at (opened/closed) before created_at")
    elif not m.created_at <= m.event_at <= m.updated_at:
        errors.append(f"{m.doc_id}: event_at outside created_at..updated_at")
    return errors


def check_counts(corpus: Corpus) -> list[str]:
    errors: list[str] = []
    counts = Counter(doc.source for doc in corpus.docs.values())
    for source, target in SOURCE_TARGETS.items():
        low, high = target * (1 - COUNT_TOLERANCE), target * (1 + COUNT_TOLERANCE)
        if not low <= counts.get(source, 0) <= high:
            errors.append(f"count: {source} has {counts.get(source, 0)} docs, target {target}")
    errors += [f"count: unexpected source {s}" for s in sorted(set(counts) - set(SOURCE_TARGETS))]
    return errors


def check_coverage(corpus: Corpus) -> list[str]:
    """Every sub_type, >=5 formats, every role and attribute in >=3 docs of its type."""
    errors: list[str] = []
    metas = [doc.meta for doc in corpus.docs.values()]
    present = {SubType(m.sub_type) for m in metas}
    errors += [f"coverage: no {s} documents" for s in SubType if s not in present]
    formats = {m.format for m in metas}
    if len(formats) < MIN_FORMATS:
        errors.append(f"coverage: only {len(formats)} formats ({sorted(formats)})")
    role_docs: Counter[tuple[str, str]] = Counter()
    attr_docs: Counter[tuple[str, str]] = Counter()
    for m in metas:
        role_docs.update({(m.sub_type, p.role.value) for p in m.people})
        attr_docs.update((m.sub_type, k) for k, v in _set_fields(m.attributes))
    for sub_type, roles in ROLES_BY_SUBTYPE.items():
        for role in roles:
            n = role_docs[(sub_type.value, role.value)]
            if n < MIN_DOCS_PER_ROLE:
                errors.append(f"coverage: role {role} appears in {n} {sub_type} docs (< 3)")
    for m in {m.sub_type: m for m in metas}.values():
        for name in type(m.attributes).model_fields:
            n = attr_docs[(m.sub_type, name)]
            if n < MIN_DOCS_PER_ATTRIBUTE:
                errors.append(f"coverage: attribute {m.sub_type}.{name} set in {n} docs (< 3)")
    return errors


def check_alias_usage(corpus: Corpus, names: NameRegistry) -> list[str]:
    """Every person and entity is referred to by >= 2 different surface forms."""
    text = "\n".join(doc.text for doc in corpus.docs.values())
    errors = []
    for canonical in sorted(names.forms):
        used = names.forms_used(canonical, text)
        if len(used) < MIN_ALIASES_USED:
            errors.append(f"aliases: {canonical} used as {sorted(used)} (< 2 forms)")
    return errors


# --- ground truth -------------------------------------------------------------------------


def check_facts(facts: list[PlantedFact], corpus: Corpus) -> list[str]:
    errors: list[str] = []
    ids = [f.id for f in facts]
    errors += [f"facts: duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    cross = 0
    for fact in facts:
        needle = normalize(fact.text)
        categories = set()
        for doc_id in fact.doc_ids:
            doc = corpus.docs.get(doc_id)
            if doc is None:
                errors.append(f"facts: {fact.id} lists unknown doc {doc_id}")
                continue
            categories.add(CATEGORY_OF[SubType(doc.meta.sub_type)])
            if needle not in doc.text:
                errors.append(f"facts: {fact.id} not found verbatim in {doc_id}")
        cross += len(categories) >= 2
    if len(facts) < MIN_FACTS:
        errors.append(f"facts: {len(facts)} planted (< {MIN_FACTS})")
    if cross < MIN_CROSS_CATEGORY_FACTS:
        errors.append(f"facts: {cross} span 2+ categories (< {MIN_CROSS_CATEGORY_FACTS})")
    return errors


def check_links(links: list[PlantedLink], corpus: Corpus) -> list[str]:
    errors: list[str] = []
    docs = corpus.docs
    by_type = Counter(link.type for link in links)
    for link in links:
        label = f"links: {link.src_doc_id} -{link.type}-> {link.dst_doc_id}"
        src, dst = docs.get(link.src_doc_id), docs.get(link.dst_doc_id)
        if src is None or dst is None:
            errors.append(f"{label}: endpoint missing")
            continue
        explicit = {*src.meta.references, *src.meta.attachments}
        if link.via == "mention" and link.dst_doc_id in explicit:
            errors.append(f"{label}: mention-only link is also a system reference")
        if link.via == "system" and not _system_evidence(link, src.meta, dst.meta):
            errors.append(f"{label}: no system metadata backs this link")
    if len(links) < MIN_LINKS:
        errors.append(f"links: {len(links)} planted (< {MIN_LINKS})")
    errors += [f"links: no {t} links" for t in LinkType if by_type[t] == 0]
    for link_type, minimum in MIN_LINKS_BY_TYPE.items():
        if by_type[link_type] < minimum:
            errors.append(f"links: {by_type[link_type]} {link_type} (< {minimum})")
    return errors


def _system_evidence(link: PlantedLink, src: SourceMeta, dst: SourceMeta) -> bool:
    match link.type:
        case LinkType.ATTACHED:
            return dst.doc_id in src.attachments
        case LinkType.REFERENCES:
            return dst.doc_id in src.references
        case LinkType.SUPERSEDES:
            return src.supersedes == dst.doc_id
        case LinkType.REPLY_TO | LinkType.IN_THREAD:
            return src.thread_id is not None and src.thread_id == dst.thread_id
        case LinkType.NEXT_IN_SERIES:
            return src.series_id is not None and src.series_id == dst.series_id
        case LinkType.CLOSES:
            return (
                src.sub_type == "github_pr"
                and dst.sub_type == "github_issue"
                and dst.attributes.number in src.attributes.closes_issues
                and dst.attributes.repo == src.attributes.repo
            )
        case LinkType.SIMILAR_TO:
            return src.sub_type == dst.sub_type  # derived from embeddings; same-type near-dupes
        case _:
            return False


def check_extractions(
    truth: list[ExtractionTruth], corpus: Corpus, names: NameRegistry, topics: set[str]
) -> list[str]:
    errors: list[str] = []
    outcome_docs = 0
    for item in truth:
        doc = corpus.docs.get(item.doc_id)
        if doc is None:
            errors.append(f"extractions: unknown doc {item.doc_id}")
            continue
        text, label = doc.text, f"extractions: {item.doc_id}"
        if topics:
            errors += [f"{label}: unknown topic {t}" for t in item.topics if t not in topics]
        for canonical in [*item.entities, *item.people_mentioned]:
            if canonical not in names.forms:
                errors.append(f"{label}: unknown id {canonical}")
            elif not names.forms_used(canonical, text):
                errors.append(f"{label}: {canonical} is not mentioned in the text")
        for decision in item.decisions:
            if normalize(decision) not in text:
                errors.append(f"{label}: decision not verbatim: {decision[:60]!r}")
        for action in item.action_items:
            if normalize(action.text) not in text:
                errors.append(f"{label}: action item not verbatim: {action.text[:60]!r}")
            if action.owner is not None and action.owner not in names.forms:
                errors.append(f"{label}: unknown action owner {action.owner}")
        for kind, on in item.key_dates.items():
            if on.isoformat() not in text:
                errors.append(f"{label}: key date {kind}={on} not in text")
        outcome_docs += bool(item.decisions or item.action_items)
    if outcome_docs < MIN_OUTCOME_DOCS:
        errors.append(f"extractions: {outcome_docs} docs with decisions/actions (< 20)")
    return errors


# --- golden set (eval/*.yaml) -------------------------------------------------------------


def check_golden(eval_root: Path, corpus: Corpus, seed: SeedData) -> list[str]:
    """Relevant/forbidden doc ids exist; forbidden docs are really outside the user's ACL."""
    errors: list[str] = []
    access = {u: set(items) for u, items in seed.user_access.items()}
    for name in ("golden_queries.yaml", "out_of_scope.yaml"):
        path = eval_root / name
        if not path.is_file():
            continue
        entries = loaders.read_yaml(path) or []
        if isinstance(entries, dict):
            entries = entries.get("queries", [])
        for entry in entries:
            errors += _check_golden_entry(entry, corpus, access, name)
    return errors


def _check_golden_entry(
    entry: dict[str, Any], corpus: Corpus, access: dict[str, set[str]], source: str
) -> list[str]:
    label = f"golden {source}: {entry.get('id')}"
    user = entry.get("as_user")
    if user not in access:
        return [f"{label}: unknown as_user {user}"]
    errors: list[str] = []
    for doc_id in entry.get("relevant_doc_ids", {}) or {}:
        doc = corpus.docs.get(doc_id)
        if doc is None:
            errors.append(f"{label}: unknown relevant doc {doc_id}")
        elif not set(doc.meta.access_item_ids) & access[user]:
            errors.append(f"{label}: relevant doc {doc_id} is not accessible to {user}")
    for doc_id in entry.get("forbidden_doc_ids", []) or []:
        doc = corpus.docs.get(doc_id)
        if doc is None:
            errors.append(f"{label}: unknown forbidden doc {doc_id}")
        elif set(doc.meta.access_item_ids) & access[user]:
            errors.append(f"{label}: forbidden doc {doc_id} IS accessible to {user}")
    return errors


# --- helpers ------------------------------------------------------------------------------


def _set_fields(model: BaseModel) -> Iterable[tuple[str, Any]]:
    for name in type(model).model_fields:
        value = getattr(model, name)
        if value is not None and value != [] and value != {}:
            yield name, value


def _topic_ids(data_root: Path) -> set[str]:
    path = data_root / "scenario.yaml"
    if not path.is_file():
        return set()
    scenario = loaders.read_yaml(path) or {}
    return {str(t["id"]) for t in scenario.get("topics", [])}


def _load[T](fn: Callable[[], list[T]], label: str, errors: list[str]) -> list[T]:
    try:
        return fn()
    except (loaders.SampleDataError, ValidationError) as exc:
        errors.append(f"{label}: {exc}")
        return []


def _first_error(exc: ValidationError) -> str:
    first = exc.errors()[0]
    location = ".".join(str(part) for part in first["loc"])
    return f"{location}: {first['msg']}"


def counts_by_source(corpus: Corpus) -> dict[str, int]:
    grouped: dict[str, int] = defaultdict(int)
    for doc in corpus.docs.values():
        grouped[doc.source] += 1
    return dict(sorted(grouped.items()))
