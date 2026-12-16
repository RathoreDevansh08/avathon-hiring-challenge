from datetime import UTC, date, datetime
from typing import Any

from knowledge_assistant.ingestion.graph_store import (
    SCHEMA_STATEMENTS,
    build_documents,
    build_registry,
    build_works_on,
    diff_projection,
    lucene_query,
)

AT = datetime(2026, 2, 10, 9, tzinfo=UTC)

MEETING = {
    "doc_id": "COL-MTG-012",
    "sub_type": "meeting",
    "category": "collaboration",
    "title": "Voltix renewal sync #3",
    "source_url": "https://teams/m/12",
    "container_kind": "meeting_series",
    "container_id": "series-voltix-renewal",
    "owning_team": "legal-procurement",
    "event_at": AT,
    "is_latest": True,
    "thread_id": None,
    "access_item_ids": ["mtg-voltix-renewal"],
    "entity_ids": ["org:voltix", "proj:atlas"],
    "attributes": {"occurrence_no": 3},
    "session_id": None,
}
CONTRACT = {
    **MEETING,
    "doc_id": "ENT-CON-003",
    "sub_type": "contract",
    "category": "enterprise",
    "title": "Voltix maintenance agreement",
    "container_kind": "sharepoint_folder",
    "container_id": "sp-legal",
    "access_item_ids": ["sp-legal"],
    "entity_ids": ["org:voltix"],
    "attributes": {"status": "active"},
}
ALIASES = {
    "org:voltix": ["org", "Voltix Ltd", "Voltix"],
    "proj:atlas": ["project", "Project Atlas", "Atlas"],
}


def _rows() -> dict[str, list[dict[str, Any]]]:
    return {
        "documents": [MEETING, CONTRACT],
        "doc_people": [
            {
                "doc_id": "COL-MTG-012",
                "person_id": "person:priya.nair",
                "role": "organizer",
                "attrs": {},
                "source": "system",
            },
            {
                "doc_id": "COL-MTG-012",
                "person_id": "person:rahul.mehta",
                "role": "attendee",
                "attrs": {"required": True, "attended": True},
                "source": "system",
            },
            {
                "doc_id": "COL-MTG-012",
                "person_id": "person:lena.k",
                "role": "attendee",
                "attrs": {"attended": False},
                "source": "system",
            },
            {
                "doc_id": "COL-MTG-012",
                "person_id": "person:anna.berg",
                "role": "absentee",
                "attrs": {},
                "source": "system",
            },
            {
                "doc_id": "COL-MTG-012",
                "person_id": "person:omar",
                "role": "mentioned",
                "attrs": {},
                "source": "extracted",
            },
            {
                "doc_id": "ENT-CON-003",
                "person_id": "ext:j.okafor@voltix.example",
                "role": "signatory",
                "attrs": {},
                "source": "system",
            },
        ],
        "doc_entities": [
            {
                "doc_id": "COL-MTG-012",
                "entity_id": "org:voltix",
                "role": "mentioned",
                "source": "extracted",
                "confidence": 0.9,
            },
            {
                "doc_id": "COL-MTG-012",
                "entity_id": "proj:atlas",
                "role": "mentioned",
                "source": "extracted",
                "confidence": 0.9,
            },
            {
                "doc_id": "COL-MTG-012",
                "entity_id": "proj:atlas",
                "role": "subject",
                "source": "derived",
                "confidence": 0.9,
            },
            {
                "doc_id": "ENT-CON-003",
                "entity_id": "org:voltix",
                "role": "counterparty",
                "source": "system",
                "confidence": 1.0,
            },
        ],
        "doc_topics": [
            {
                "doc_id": "COL-MTG-012",
                "topic_id": "contract-renewal",
                "source": "extracted",
                "confidence": 0.95,
            },
        ],
        "action_items": [
            {
                "id": "COL-MTG-012:ai:1",
                "doc_id": "COL-MTG-012",
                "text": "Send Voltix the notice letter",
                "owner_person_id": "person:anna.berg",
                "due": date(2026, 2, 20),
                "status": "open",
            },
        ],
        "decisions": [
            {
                "id": "COL-MTG-012:dec:1",
                "doc_id": "COL-MTG-012",
                "text": "Keep Atlas scope",
                "decided_by_person_id": None,
                "decided_at": AT,
            },
        ],
        "doc_links": [
            {
                "src_doc_id": "COL-MTG-012",
                "dst_doc_id": "ENT-CON-003",
                "type": "DISCUSSES",
                "source": "extracted",
                "confidence": 0.75,
            },
        ],
        "containers": [
            {"container_id": "series-voltix-renewal", "container_kind": "meeting_series"},
            {"container_id": "sp-legal", "container_kind": "sharepoint_folder"},
        ],
    }


def test_document_projection_nodes_and_edges() -> None:
    projection = build_documents(_rows(), ALIASES)
    labels = projection.label_counts()
    assert labels["Document"] == 2
    assert labels["Meeting"] == 1 and labels["Contract"] == 1
    assert labels["ActionItem"] == 1 and labels["Decision"] == 1
    edges = projection.edge_sets()
    assert edges["ORGANIZED"] == {("person:priya.nair", "COL-MTG-012")}
    assert edges["ATTENDED"] == {("person:rahul.mehta", "COL-MTG-012")}
    assert edges["INVITED"] == {
        ("person:lena.k", "COL-MTG-012"),
        ("person:anna.berg", "COL-MTG-012"),
    }
    assert edges["MENTIONS_PERSON"] == {("COL-MTG-012", "person:omar")}
    assert edges["SIGNED"] == {("ext:j.okafor@voltix.example", "ENT-CON-003")}
    assert edges["PARTY"] == {("ENT-CON-003", "org:voltix")}
    assert edges["MENTIONS_ORG"] == {("COL-MTG-012", "org:voltix")}
    assert ("COL-MTG-012", "proj:atlas") in edges["ABOUT"]
    assert edges["HAS_TOPIC"] == {("COL-MTG-012", "contract-renewal")}
    assert edges["IN"] == {("COL-MTG-012", "series-voltix-renewal"), ("ENT-CON-003", "sp-legal")}
    assert edges["VISIBLE_VIA"] == {
        ("COL-MTG-012", "mtg-voltix-renewal"),
        ("ENT-CON-003", "sp-legal"),
    }
    assert edges["HAS_ACTION"] == {("COL-MTG-012", "COL-MTG-012:ai:1")}
    assert edges["ASSIGNED_TO"] == {("COL-MTG-012:ai:1", "person:anna.berg")}
    assert edges["DECIDED"] == {("COL-MTG-012", "COL-MTG-012:dec:1")}
    # outcome ABOUT: Voltix (org) in the action item, Atlas (project) in the decision
    assert ("COL-MTG-012:ai:1", "org:voltix") in edges["ABOUT"]
    assert ("COL-MTG-012:dec:1", "proj:atlas") in edges["ABOUT"]
    assert edges["DISCUSSES"] == {("COL-MTG-012", "ENT-CON-003")}


def test_properties_carry_acl_and_strongest_role() -> None:
    projection = build_documents(_rows(), ALIASES)
    docs = next(
        rows
        for key, rows in projection.nodes.items()
        if key.label == "Document" and key.extra_labels == ("Meeting",)
    )
    meeting = docs["COL-MTG-012"]
    assert meeting["access_item_ids"] == ["mtg-voltix-renewal"]
    assert meeting["event_at"] == AT
    actions = next(rows for key, rows in projection.nodes.items() if key.label == "ActionItem")
    assert actions["COL-MTG-012:ai:1"]["access_item_ids"] == ["mtg-voltix-renewal"]
    about = next(
        rows
        for key, rows in projection.rels.items()
        if key.type == "ABOUT" and key.src[0] == "Document"
    )
    assert about[("COL-MTG-012", "proj:atlas")]["role"] == "subject"
    attended = next(rows for key, rows in projection.rels.items() if key.type == "ATTENDED")
    assert attended[("person:rahul.mehta", "COL-MTG-012")]["required"] is True


def test_registry_projection() -> None:
    projection = build_registry(
        people=[
            {
                "person_id": "person:priya.nair",
                "display_name": "Priya Nair",
                "aliases": ["Priya"],
                "is_external": False,
                "team_id": "legal-procurement",
                "org_id": None,
            },
            {
                "person_id": "ext:j@voltix.example",
                "display_name": "J",
                "aliases": [],
                "is_external": True,
                "team_id": None,
                "org_id": "org:voltix",
            },
        ],
        entities=[
            {
                "entity_id": "org:voltix",
                "type": "org",
                "name": "Voltix Ltd",
                "aliases": ["VLX"],
                "provisional": False,
            }
        ],
        topics=[{"topic_id": "contract-renewal", "label": "Contract renewal", "aliases": []}],
        topic_degree={"contract-renewal": 4},
    )
    edges = projection.edge_sets()
    assert edges["MEMBER_OF"] == {("person:priya.nair", "legal-procurement")}
    assert edges["WORKS_FOR"] == {("ext:j@voltix.example", "org:voltix")}
    labels = projection.label_counts()
    assert labels["Organization"] == 1 and labels["Entity"] == 1
    topics = next(rows for key, rows in projection.nodes.items() if key.label == "Topic")
    assert topics["contract-renewal"]["degree"] == 4
    people = next(rows for key, rows in projection.nodes.items() if key.label == "Person")
    assert people["person:priya.nair"]["aliases_text"] == "Priya"


def test_drift_detection() -> None:
    expected = build_documents(_rows(), ALIASES)
    expected.merge(build_works_on([("person:priya.nair", "proj:atlas", 2)]))
    labels = expected.label_counts()
    edges = expected.edge_sets()
    assert diff_projection(expected, labels, edges) == []

    broken_edges = {**edges, "ORGANIZED": set()}
    broken_labels = {**labels, "Document": 1}
    drift = diff_projection(expected, broken_labels, broken_edges)
    assert any(line.startswith("nodes :Document:") for line in drift)
    assert any(line.startswith("edges :ORGANIZED:") and "1 missing" in line for line in drift)


def test_schema_has_required_indexes() -> None:
    text = "\n".join(SCHEMA_STATEMENTS)
    assert "FULLTEXT INDEX docTitles" in text
    assert "FULLTEXT INDEX names" in text
    assert "ON (n.event_at)" in text and "ON (n.sub_type)" in text and "ON (n.due)" in text
    assert "FOR (n:Document) REQUIRE n.doc_id IS UNIQUE" in text


def test_lucene_query_escapes_specials() -> None:
    assert lucene_query('Voltix (VLX) "Ltd"') == 'Voltix \\(VLX\\) \\"Ltd\\"'
    assert lucene_query("Atlas AND OR") == "Atlas"
