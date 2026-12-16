from datetime import UTC, datetime, timedelta
from typing import Any

from knowledge_assistant.ingestion.linking import (
    DocInfo,
    DocMatcher,
    compute_links,
    diff_links,
    mention_link_type,
    series_links,
    similarity_links,
    system_links,
    thread_links,
    works_on,
)
from knowledge_assistant.ingestion.models import LinkRow, MentionRow
from knowledge_assistant.sample_data import LinkType, SubType

T0 = datetime(2026, 2, 1, tzinfo=UTC)


def _doc(doc_id: str, sub_type: SubType, title: str = "", days: int = 0, **kw: Any) -> DocInfo:
    return DocInfo(doc_id, sub_type, title or doc_id, T0 + timedelta(days=days), **kw)


def test_type_pair_rule() -> None:
    assert mention_link_type(SubType.TEAMS_THREAD, SubType.CONTRACT) is LinkType.DISCUSSES
    assert mention_link_type(SubType.MEETING, SubType.GITHUB_README) is LinkType.DISCUSSES
    assert mention_link_type(SubType.GITHUB_README, SubType.DESIGN_DOC) is LinkType.IMPLEMENTS
    assert mention_link_type(SubType.CONFLUENCE_PAGE, SubType.SOP) is LinkType.IMPLEMENTS
    assert mention_link_type(SubType.CONTRACT, SubType.SOP) is LinkType.REFERENCES
    assert mention_link_type(SubType.EMAIL_THREAD, SubType.MEETING) is LinkType.REFERENCES
    assert mention_link_type(SubType.GITHUB_PR, SubType.GITHUB_ISSUE) is LinkType.REFERENCES


def test_follow_up_only_to_an_earlier_doc() -> None:
    later, earlier = T0 + timedelta(days=2), T0
    follow = mention_link_type(
        SubType.EMAIL_THREAD, SubType.MEETING, follow_up=True, src_at=later, dst_at=earlier
    )
    assert follow is LinkType.FOLLOWS_UP
    not_follow = mention_link_type(
        SubType.EMAIL_THREAD, SubType.CONTRACT, follow_up=True, src_at=earlier, dst_at=later
    )
    assert not_follow is LinkType.DISCUSSES


def test_system_links_including_closes() -> None:
    issue = _doc(
        "KNW-GHI-037", SubType.GITHUB_ISSUE, attributes={"repo": "avathon/billing", "number": 37}
    )
    pr = _doc(
        "KNW-GHP-041",
        SubType.GITHUB_PR,
        attributes={"repo": "avathon/billing", "number": 41, "closes_issues": [37, 99]},
        reference_ids=("KNW-GHI-037", "MISSING-001"),
    )
    sop2 = _doc("ENT-SOP-002", SubType.SOP, supersedes="ENT-SOP-001")
    sop1 = _doc("ENT-SOP-001", SubType.SOP)
    email = _doc("COL-EML-001", SubType.EMAIL_THREAD, attachment_ids=("ENT-SOP-002",))
    docs = {d.doc_id: d for d in (issue, pr, sop2, sop1, email)}
    keys = {link.key for d in docs.values() for link in system_links(d, docs)}
    assert keys == {
        ("KNW-GHP-041", "KNW-GHI-037", "REFERENCES"),
        ("KNW-GHP-041", "KNW-GHI-037", "CLOSES"),
        ("ENT-SOP-002", "ENT-SOP-001", "SUPERSEDES"),
        ("COL-EML-001", "ENT-SOP-002", "ATTACHED"),
    }


def test_thread_and_series_order() -> None:
    a = _doc("COL-EML-001", SubType.EMAIL_THREAD, days=0, thread_id="t1")
    b = _doc("COL-EML-002", SubType.EMAIL_THREAD, days=1, thread_id="t1")
    c = _doc("COL-EML-003", SubType.EMAIL_THREAD, days=2, thread_id="t1")
    assert {link.key for link in thread_links([c, a, b])} == {
        ("COL-EML-002", "COL-EML-001", "REPLY_TO"),
        ("COL-EML-003", "COL-EML-002", "REPLY_TO"),
        ("COL-EML-002", "COL-EML-001", "IN_THREAD"),
        ("COL-EML-003", "COL-EML-001", "IN_THREAD"),
    }
    m1 = _doc(
        "COL-MTG-001", SubType.MEETING, days=5, series_id="s", attributes={"occurrence_no": 1}
    )
    m2 = _doc(
        "COL-MTG-002", SubType.MEETING, days=1, series_id="s", attributes={"occurrence_no": 2}
    )
    m3 = _doc(
        "COL-MTG-003", SubType.MEETING, days=9, series_id="s", attributes={"occurrence_no": 3}
    )
    links = series_links([m3, m2, m1])
    assert [link.key for link in links] == [
        ("COL-MTG-001", "COL-MTG-002", "NEXT_IN_SERIES"),
        ("COL-MTG-002", "COL-MTG-003", "NEXT_IN_SERIES"),
    ]
    assert all(link.source == "derived" for link in links)


def test_similarity_top3_above_threshold() -> None:
    pairs = [
        ("A", d, s) for d, s in [("B", 0.99), ("C", 0.9), ("D", 0.88), ("E", 0.86), ("F", 0.5)]
    ]
    links = similarity_links(pairs)
    assert [link.dst_doc_id for link in links] == ["B", "C", "D"]
    assert links[0].type == "SIMILAR_TO"


def _matcher(docs: list[DocInfo]) -> DocMatcher:
    aliases = {"voltix": "org:voltix", "atlas": "proj:atlas"}

    def entities_in(text: str) -> set[str]:
        return {eid for alias, eid in aliases.items() if alias in text.lower()}

    return DocMatcher(docs, entities_in=entities_in)


def test_doc_matcher_resolution_order() -> None:
    contract_old = _doc(
        "ENT-CON-001", SubType.CONTRACT, "Voltix MSA 2024", days=-400, entity_ids=("org:voltix",)
    )
    contract = _doc(
        "ENT-CON-003",
        SubType.CONTRACT,
        "Voltix maintenance agreement",
        days=-10,
        entity_ids=("org:voltix",),
    )
    design = _doc("ENT-DES-002", SubType.DESIGN_DOC, "Renewal reminder service design")
    issue = _doc(
        "KNW-GHI-037",
        SubType.GITHUB_ISSUE,
        "Reminder emails fail",
        attributes={"repo": "avathon/billing", "number": 37},
    )
    src = _doc(
        "KNW-GHP-041",
        SubType.GITHUB_PR,
        "Fix reminders",
        attributes={"repo": "avathon/billing", "number": 41},
    )
    matcher = _matcher([contract_old, contract, design, issue, src])

    def match(text: str) -> str | None:
        found = matcher.match(text, src)
        return found.doc_id if found else None

    assert match("see ENT-DES-002") == "ENT-DES-002"
    assert match("fixes #37") == "KNW-GHI-037"
    assert match("the Renewal Reminder Service design") == "ENT-DES-002"
    assert match("the Voltix contract") == "ENT-CON-003"  # latest earlier one
    assert match("the weather") is None
    assert match("Fix reminders") is None  # never itself


def test_compute_links_types_mentions_and_diff() -> None:
    contract = _doc(
        "ENT-CON-003", SubType.CONTRACT, "Voltix maintenance agreement", entity_ids=("org:voltix",)
    )
    readme = _doc("KNW-GHR-001", SubType.GITHUB_README, "billing README", days=3)
    thread = _doc("COL-TMS-017", SubType.TEAMS_THREAD, "notice clause", days=5)
    meeting = _doc("COL-MTG-012", SubType.MEETING, "Voltix renewal sync #3", days=1)
    email = _doc("COL-EML-020", SubType.EMAIL_THREAD, "Re: renewal", days=6)
    docs = [contract, readme, thread, meeting, email]
    mentions = {
        "COL-TMS-017": [MentionRow(0, "the Voltix contract", (0, 19))],
        "KNW-GHR-001": [MentionRow(0, "ENT-CON-003", (0, 11))],
        "COL-EML-020": [MentionRow(0, "Voltix renewal sync #3", (0, 22), follow_up=True)],
    }
    links = compute_links(docs, mentions, [("ENT-CON-003", "KNW-GHR-001", 0.9)], _matcher(docs))
    keys = {link.key for link in links}
    assert ("COL-TMS-017", "ENT-CON-003", "DISCUSSES") in keys
    assert ("KNW-GHR-001", "ENT-CON-003", "IMPLEMENTS") in keys
    assert ("COL-EML-020", "COL-MTG-012", "FOLLOWS_UP") in keys
    assert ("ENT-CON-003", "KNW-GHR-001", "SIMILAR_TO") in keys
    discusses = next(link for link in links if link.type == "DISCUSSES")
    assert (discusses.source, discusses.evidence) == ("extracted", "the Voltix contract")

    current = [
        LinkRow(
            "COL-TMS-017", "ENT-CON-003", "DISCUSSES", "extracted", 0.7501, "the Voltix contract"
        ),
        LinkRow("X", "Y", "REFERENCES", "system"),
    ]
    removed, upserted = diff_links(current, links)
    assert [link.key for link in removed] == [("X", "Y", "REFERENCES")]
    assert ("COL-TMS-017", "ENT-CON-003", "DISCUSSES") not in {link.key for link in upserted}


def test_works_on_needs_two_docs() -> None:
    rows = [
        ("person:a", "proj:atlas", "D1"),
        ("person:a", "proj:atlas", "D2"),
        ("person:a", "proj:atlas", "D2"),
        ("person:b", "proj:atlas", "D1"),
    ]
    assert works_on(rows) == [("person:a", "proj:atlas", 2)]
