from datetime import date
from typing import Any
from uuid import uuid4

from knowledge_assistant.retrieval import (
    Category,
    DateFilter,
    DateKind,
    Format,
    LinkType,
    PersonFilter,
    RelatedFilter,
    Role,
    SearchFilters,
    Sensitivity,
    SubType,
)
from knowledge_assistant.ui import filter_state as fs


def test_empty_widgets_give_default_filters() -> None:
    assert fs.filters_from_state({}, session_id=None) == SearchFilters()


def test_primary_bar_widgets_map_to_search_filters() -> None:
    state: dict[str, Any] = {
        fs.AUTHORS: ["person:priya.nair"],
        fs.DATE_RANGE: (date(2026, 1, 1), date(2026, 3, 31)),
        fs.DATE_KIND: "expiry",
        fs.SCOPE: "team",
        fs.FORMATS: ["pdf"],
        fs.CATEGORIES: ["enterprise"],
    }

    filters = fs.filters_from_state(state, session_id=None)

    assert filters.people == [
        PersonFilter(person_id="person:priya.nair", roles=list(fs.AUTHOR_ROLES))
    ]
    assert filters.dates == [
        DateFilter(kind=DateKind.EXPIRY, from_=date(2026, 1, 1), to=date(2026, 3, 31))
    ]
    assert filters.scope == "team"
    assert filters.formats == [Format.PDF]
    assert filters.categories == [Category.ENTERPRISE]


def test_more_filters_cover_attributes_related_and_session_files() -> None:
    session_id = uuid4()
    state: dict[str, Any] = {
        fs.PEOPLE: ["person:rahul.mehta"],
        fs.PEOPLE_ROLES: ["attendee"],
        fs.SUB_TYPES: ["github_pr"],
        fs.attr_key("github.state"): "open",
        fs.attr_key("github.labels"): "billing, backend",
        fs.SOURCE_SYSTEMS: "github",
        fs.SENSITIVITY: ["internal"],
        fs.LATEST_ONLY: True,
        fs.RELATED_DOC: "ENT-DES-001",
        fs.RELATED_LINKS: ["IMPLEMENTS"],
        fs.RELATED_HOPS: 2,
        fs.SESSION_FILES_ONLY: True,
    }

    filters = fs.filters_from_state(state, session_id=session_id)

    assert filters.people == [PersonFilter(person_id="person:rahul.mehta", roles=[Role.ATTENDEE])]
    assert filters.sub_types == [SubType.GITHUB_PR]
    assert filters.attributes == {"github.state": "open", "github.labels": ["billing", "backend"]}
    assert filters.source_systems == ["github"]
    assert filters.sensitivity == [Sensitivity.INTERNAL]
    assert filters.latest_only is True
    assert filters.related == RelatedFilter(
        doc_id="ENT-DES-001", link_types=[LinkType.IMPLEMENTS], hops=2
    )
    assert filters.session_id == session_id


def test_session_id_is_only_set_when_session_files_only_is_on() -> None:
    assert fs.filters_from_state({}, session_id=uuid4()).session_id is None


def test_apply_then_read_round_trips() -> None:
    original = SearchFilters(
        people=[
            PersonFilter(person_id="person:priya.nair", roles=list(fs.AUTHOR_ROLES)),
            PersonFilter(person_id="person:anna.berg", roles=[Role.ATTENDEE]),
        ],
        dates=[DateFilter(kind=DateKind.EVENT, from_=date(2026, 2, 1), to=date(2026, 2, 7))],
        scope="personal",
        formats=[Format.MD],
        categories=[Category.COLLABORATION],
        sub_types=[SubType.MEETING],
        containers=["chan:grid-ops"],
        topics=["outage-handling"],
        entities=["org:voltix"],
        speakers=["person:anna.berg"],
        attributes={"sop.status": "active"},
        latest_only=True,
        related=RelatedFilter(doc_id="ENT-CON-003", hops=2),
        doc_ids=["COL-MTG-001"],
    )
    state: dict[str, Any] = {}

    fs.apply_filters_to_state(original, state)

    assert fs.filters_from_state(state, session_id=None) == original


def test_date_range_accepts_every_date_input_shape() -> None:
    d1, d2 = date(2026, 1, 1), date(2026, 1, 2)
    assert fs.date_range(()) == (None, None)
    assert fs.date_range((d1,)) == (d1, None)
    assert fs.date_range((d1, d2)) == (d1, d2)
    assert fs.date_range(d1) == (d1, None)
    assert fs.date_range(None) == (None, None)


def test_chips_list_every_active_filter_with_labels() -> None:
    filters = SearchFilters(
        people=[PersonFilter(person_id="person:priya.nair", roles=[Role.SENDER])],
        scope="team",
        sub_types=[SubType.EMAIL_THREAD],
        attributes={"contract.status": "active"},
        latest_only=True,
    )

    chips = fs.filter_chips(filters, {"person:priya.nair": "Priya Nair"})

    assert [c.label for c in chips] == [
        "Priya Nair · sender",
        "Scope: team",
        "Type: email_thread",
        "contract.status = active",
        "Latest version only",
    ]


def test_removing_a_chip_drops_only_that_value() -> None:
    filters = SearchFilters(
        people=[PersonFilter(person_id="person:a"), PersonFilter(person_id="person:b")],
        formats=[Format.PDF, Format.MD],
        dates=[DateFilter(kind=DateKind.DUE, to=date(2026, 6, 1))],
        related=RelatedFilter(doc_id="X"),
        scope="team",
    )

    after = fs.remove_chip(filters, "formats:pdf")
    after = fs.remove_chip(after, "people:person:a")
    after = fs.remove_chip(after, "dates:0")
    after = fs.remove_chip(after, "related")
    after = fs.remove_chip(after, "scope")

    assert after == SearchFilters(people=[PersonFilter(person_id="person:b")], formats=[Format.MD])
    assert filters.formats == [Format.PDF, Format.MD]  # original untouched


def test_every_chip_can_be_removed() -> None:
    filters = SearchFilters(
        people=[PersonFilter(person_id="person:a")],
        dates=[DateFilter(kind=DateKind.EVENT, from_=date(2026, 1, 1))],
        scope="personal",
        formats=[Format.PDF],
        categories=[Category.KNOWLEDGE],
        sub_types=[SubType.SOP],
        source_systems=["github"],
        containers=["repo:billing"],
        teams=["team:grid"],
        topics=["t"],
        entities=["org:voltix"],
        speakers=["person:b"],
        attributes={"sop.status": "active"},
        sensitivity=[Sensitivity.CONFIDENTIAL],
        latest_only=True,
        related=RelatedFilter(doc_id="D"),
        doc_ids=["D2"],
        session_id=uuid4(),
    )

    for chip in fs.filter_chips(filters):
        filters = fs.remove_chip(filters, chip.key)

    assert filters == SearchFilters()
