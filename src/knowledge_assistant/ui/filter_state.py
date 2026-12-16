"""Filter widgets <-> `SearchFilters`, plus removable chips. Pure: no streamlit import.

The filter bar, the "More filters" expander and the chips the agent extracts (HITL#1) all read
and write the same widget keys, so typed and clicked filters are the same thing.
"""

from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any
from uuid import UUID

from knowledge_assistant.retrieval import (
    AttrKey,
    Category,
    DateFilter,
    DateKind,
    Format,
    LinkType,
    PersonFilter,
    RelatedFilter,
    Role,
    Scope,
    SearchFilters,
    Sensitivity,
    SubType,
)

# "Author" in the primary bar means whoever created the item, whatever the source calls it.
AUTHOR_ROLES: tuple[Role, ...] = (Role.AUTHOR, Role.SENDER, Role.ORGANIZER, Role.OWNER)

SCOPES: tuple[Scope, ...] = ("global", "team", "personal")

# Status / attribute filters offered for the chosen doc type (DATA-MODEL §2 allow-list).
ATTRS_BY_SUBTYPE: dict[SubType, tuple[AttrKey, ...]] = {
    SubType.CONTRACT: ("contract.status", "contract.contract_type", "contract.counterparty"),
    SubType.SOP: ("sop.status", "sop.process_area"),
    SubType.REPORT: ("report.report_type",),
    SubType.DESIGN_DOC: ("design_doc.status",),
    SubType.GITHUB_README: ("github.repo",),
    SubType.GITHUB_ISSUE: ("github.state", "github.labels", "github.repo"),
    SubType.GITHUB_PR: ("github.state", "github.labels", "github.repo"),
    SubType.CONFLUENCE_PAGE: ("confluence.space", "confluence.labels"),
}
ALL_ATTR_KEYS: tuple[AttrKey, ...] = tuple(
    dict.fromkeys(key for keys in ATTRS_BY_SUBTYPE.values() for key in keys)
)

# --- widget keys -------------------------------------------------------------------------------
AUTHORS = "ka.f.authors"
DATE_RANGE = "ka.f.date_range"
DATE_KIND = "ka.f.date_kind"
SCOPE = "ka.f.scope"
FORMATS = "ka.f.formats"
CATEGORIES = "ka.f.categories"
PEOPLE = "ka.f.people"
PEOPLE_ROLES = "ka.f.people_roles"
SUB_TYPES = "ka.f.sub_types"
SOURCE_SYSTEMS = "ka.f.source_systems"  # comma-separated text
CONTAINERS = "ka.f.containers"
TEAMS = "ka.f.teams"
ENTITIES = "ka.f.entities"
TOPICS = "ka.f.topics"
SPEAKERS = "ka.f.speakers"
ATTR_PREFIX = "ka.f.attr."  # + AttrKey -> comma-separated text
SENSITIVITY = "ka.f.sensitivity"
LATEST_ONLY = "ka.f.latest_only"
RELATED_DOC = "ka.f.related_doc"
RELATED_LINKS = "ka.f.related_links"
RELATED_HOPS = "ka.f.related_hops"
DOC_IDS = "ka.f.doc_ids"  # set only by chips / pivots, no widget
SESSION_FILES_ONLY = "ka.f.session_files_only"

LIST_KEYS = (
    AUTHORS,
    FORMATS,
    CATEGORIES,
    PEOPLE,
    PEOPLE_ROLES,
    SUB_TYPES,
    CONTAINERS,
    TEAMS,
    ENTITIES,
    TOPICS,
    SPEAKERS,
    SENSITIVITY,
    RELATED_LINKS,
    DOC_IDS,
)


def attr_key(key: AttrKey) -> str:
    return ATTR_PREFIX + key


def split_csv(text: object) -> list[str]:
    if not isinstance(text, str):
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def date_range(value: object) -> tuple[date | None, date | None]:
    """Normalise a `st.date_input` range value (empty, one date or two) to (from, to)."""
    if isinstance(value, date):
        return value, None
    if isinstance(value, Sequence) and not isinstance(value, str):
        dates = [d for d in value if isinstance(d, date)]
        if len(dates) >= 2:
            return dates[0], dates[1]
        if len(dates) == 1:
            return dates[0], None
    return None, None


def _strs(state: Mapping[Any, Any], key: str) -> list[str]:
    value = state.get(key)
    if not isinstance(value, list | tuple):
        return []
    return [str(v) for v in value]


def filters_from_state(state: Mapping[Any, Any], *, session_id: UUID | None) -> SearchFilters:
    """Build the `SearchFilters` the widgets currently describe."""
    people = [PersonFilter(person_id=p, roles=list(AUTHOR_ROLES)) for p in _strs(state, AUTHORS)]
    roles = [Role(r) for r in _strs(state, PEOPLE_ROLES)]
    people += [PersonFilter(person_id=p, roles=roles) for p in _strs(state, PEOPLE)]

    dates: list[DateFilter] = []
    start, end = date_range(state.get(DATE_RANGE))
    if start or end:
        kind = DateKind(str(state.get(DATE_KIND) or DateKind.EVENT))
        dates.append(DateFilter(kind=kind, from_=start, to=end))

    attributes: dict[AttrKey, str | list[str]] = {}
    for key in ALL_ATTR_KEYS:
        values = split_csv(state.get(attr_key(key)))
        if values:
            attributes[key] = values[0] if len(values) == 1 else values

    related: RelatedFilter | None = None
    related_doc = str(state.get(RELATED_DOC) or "").strip()
    if related_doc:
        related = RelatedFilter(
            doc_id=related_doc,
            link_types=[LinkType(v) for v in _strs(state, RELATED_LINKS)],
            hops=int(state.get(RELATED_HOPS) or 1),
        )

    scope = state.get(SCOPE)
    return SearchFilters(
        people=people,
        dates=dates,
        scope=scope if scope in SCOPES else "global",
        formats=[Format(v) for v in _strs(state, FORMATS)],
        categories=[Category(v) for v in _strs(state, CATEGORIES)],
        sub_types=[SubType(v) for v in _strs(state, SUB_TYPES)],
        source_systems=split_csv(state.get(SOURCE_SYSTEMS)),
        containers=_strs(state, CONTAINERS),
        teams=_strs(state, TEAMS),
        topics=_strs(state, TOPICS),
        entities=_strs(state, ENTITIES),
        speakers=_strs(state, SPEAKERS),
        attributes=attributes,
        sensitivity=[Sensitivity(v) for v in _strs(state, SENSITIVITY)],
        latest_only=bool(state.get(LATEST_ONLY)),
        related=related,
        doc_ids=_strs(state, DOC_IDS),
        session_id=session_id if state.get(SESSION_FILES_ONLY) else None,
    )


def apply_filters_to_state(filters: SearchFilters, state: MutableMapping[Any, Any]) -> None:
    """Write `filters` into the widget keys (call only from callbacks, before widgets render).

    Lossy where the widgets are coarser than the model: all non-author people share one role
    list, and only the first date filter is shown.
    """
    authors = [p.person_id for p in filters.people if set(p.roles) == set(AUTHOR_ROLES)]
    others = [p for p in filters.people if set(p.roles) != set(AUTHOR_ROLES)]
    state[AUTHORS] = authors
    state[PEOPLE] = [p.person_id for p in others]
    state[PEOPLE_ROLES] = list(dict.fromkeys(r.value for p in others for r in p.roles))
    if filters.dates:
        first = filters.dates[0]
        state[DATE_KIND] = first.kind.value
        state[DATE_RANGE] = tuple(d for d in (first.from_, first.to) if d is not None)
    else:
        state[DATE_RANGE] = ()
    state[SCOPE] = filters.scope
    state[FORMATS] = [v.value for v in filters.formats]
    state[CATEGORIES] = [v.value for v in filters.categories]
    state[SUB_TYPES] = [v.value for v in filters.sub_types]
    state[SOURCE_SYSTEMS] = ", ".join(filters.source_systems)
    state[CONTAINERS] = list(filters.containers)
    state[TEAMS] = list(filters.teams)
    state[TOPICS] = list(filters.topics)
    state[ENTITIES] = list(filters.entities)
    state[SPEAKERS] = list(filters.speakers)
    for key in ALL_ATTR_KEYS:
        value = filters.attributes.get(key)
        state[attr_key(key)] = ", ".join(value) if isinstance(value, list) else (value or "")
    state[SENSITIVITY] = [v.value for v in filters.sensitivity]
    state[LATEST_ONLY] = filters.latest_only
    state[RELATED_DOC] = filters.related.doc_id if filters.related else ""
    state[RELATED_LINKS] = [v.value for v in filters.related.link_types] if filters.related else []
    state[RELATED_HOPS] = filters.related.hops if filters.related else 1
    state[DOC_IDS] = list(filters.doc_ids)
    state[SESSION_FILES_ONLY] = filters.session_id is not None


def clear_filters(state: MutableMapping[Any, Any]) -> None:
    apply_filters_to_state(SearchFilters(), state)


# --- chips -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Chip:
    key: str  # "<field>" or "<field>:<value>"; feed back into `remove_chip`
    label: str


_LIST_FIELDS: tuple[tuple[str, str], ...] = (
    ("formats", "Format"),
    ("categories", "Category"),
    ("sub_types", "Type"),
    ("source_systems", "Source"),
    ("containers", "In"),
    ("teams", "Team"),
    ("topics", "Topic"),
    ("entities", "About"),
    ("speakers", "Speaker"),
    ("sensitivity", "Sensitivity"),
    ("doc_ids", "Doc"),
)


def _label(value: str, labels: Mapping[str, str]) -> str:
    return labels.get(value, value)


def filter_chips(filters: SearchFilters, labels: Mapping[str, str] | None = None) -> list[Chip]:
    """One removable chip per active filter value. `labels` maps ids to display names."""
    names = labels or {}
    chips: list[Chip] = []
    for person in filters.people:
        roles = "/".join(r.value for r in person.roles) or "any role"
        chips.append(
            Chip(f"people:{person.person_id}", f"{_label(person.person_id, names)} · {roles}")
        )
    for i, d in enumerate(filters.dates):
        span = f"{d.from_ or '…'} → {d.to or '…'}"
        chips.append(Chip(f"dates:{i}", f"{d.kind.value} {span}"))
    if filters.scope != "global":
        chips.append(Chip("scope", f"Scope: {filters.scope}"))
    for field, title in _LIST_FIELDS:
        for value in getattr(filters, field):
            text = str(value.value if hasattr(value, "value") else value)
            chips.append(Chip(f"{field}:{text}", f"{title}: {_label(text, names)}"))
    for key, value in filters.attributes.items():
        shown = ", ".join(value) if isinstance(value, list) else value
        chips.append(Chip(f"attributes:{key}", f"{key} = {shown}"))
    if filters.latest_only:
        chips.append(Chip("latest_only", "Latest version only"))
    if filters.related is not None:
        links = ",".join(lt.value for lt in filters.related.link_types) or "any link"
        chips.append(
            Chip(
                "related",
                f"Related to {_label(filters.related.doc_id, names)} "
                f"({links}, ≤{filters.related.hops} hops)",
            )
        )
    if filters.session_id is not None:
        chips.append(Chip("session_id", "Session files only"))
    return chips


def remove_chip(filters: SearchFilters, chip_key: str) -> SearchFilters:
    """`filters` without the value the chip stands for."""
    field, _, value = chip_key.partition(":")
    data = filters.model_copy(deep=True)
    if field == "people":
        data.people = [p for p in data.people if p.person_id != value]
    elif field == "dates":
        data.dates = [d for i, d in enumerate(data.dates) if str(i) != value]
    elif field == "scope":
        data.scope = "global"
    elif field == "attributes":
        data.attributes = {k: v for k, v in data.attributes.items() if k != value}
    elif field == "latest_only":
        data.latest_only = False
    elif field == "related":
        data.related = None
    elif field == "session_id":
        data.session_id = None
    elif field in {name for name, _ in _LIST_FIELDS}:
        kept = [v for v in getattr(data, field) if str(getattr(v, "value", v)) != value]
        setattr(data, field, kept)
    return data
