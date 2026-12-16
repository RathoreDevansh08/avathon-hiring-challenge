"""Pure parts of the orchestration: discovery, row assembly, coverage. No services needed."""

import json
import shutil
from pathlib import Path
from uuid import uuid4

from knowledge_assistant.ingestion.extraction import OutcomeExtraction, verify_extraction
from knowledge_assistant.ingestion.resolve import (
    Registry,
    Resolver,
    entities_from_seed,
    load_vocabulary,
    people_from_seed,
)
from knowledge_assistant.ingestion.service import (
    build_document_write,
    discover,
    field_coverage,
    mean_vector,
    prepare_document,
)
from knowledge_assistant.platform import FakeEmbedder
from knowledge_assistant.sample_data import Format, SeedData

CORPUS = Path(__file__).resolve().parents[2] / "fixtures" / "corpus"


def _resolver() -> Resolver:
    seed = SeedData.model_validate_json((CORPUS / "seed.json").read_text(encoding="utf-8"))
    registry = Registry(people_from_seed(seed), entities_from_seed(seed), load_vocabulary())
    return Resolver(registry, embedder=FakeEmbedder(8))


def test_discover_validates_every_sidecar(tmp_path: Path) -> None:
    found = discover(CORPUS / "raw")
    assert len(found) == 11
    assert all(item.error is None and item.meta is not None for item in found)
    assert {item.meta.doc_id for item in found if item.meta} >= {"FIX-MTG-001", "FIX-SPD-001"}

    shutil.copytree(CORPUS / "raw" / "enterprise", tmp_path / "enterprise")
    (tmp_path / "bad.md").write_text("x", encoding="utf-8")
    (tmp_path / "bad.md.meta.json").write_text(json.dumps({"doc_id": "nope"}), encoding="utf-8")
    (tmp_path / "orphan.md.meta.json").write_text(
        (CORPUS / "raw/enterprise/sops/fix_sop_001.md.meta.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    errors = {item.sidecar.name: item.error for item in discover(tmp_path) if item.error}
    assert errors["bad.md.meta.json"].startswith("invalid metadata")
    assert errors["orphan.md.meta.json"] == "content file not found"


def test_build_document_write_for_the_meeting() -> None:
    path = CORPUS / "raw/collaboration/meeting_summaries/fix_mtg_001.md"
    meta = next(d.meta for d in discover(CORPUS / "raw") if d.path == path)
    assert meta is not None
    prepared = prepare_document(path, Format.MD)
    replies = json.loads((CORPUS / "extractions.json").read_text(encoding="utf-8"))
    extraction = OutcomeExtraction.model_validate(replies["FIX-MTG-001"])
    verified = verify_extraction(extraction, prepared.parsed.text)
    embeddings = FakeEmbedder(8).embed([c.text for c in prepared.chunks], kind="passage")

    write = build_document_write(
        meta,
        doc_id=meta.doc_id,
        digest="abc",
        drafts=prepared.chunks,
        embeddings=embeddings,
        verified=verified,
        resolver=_resolver(),
    )
    doc = write.document
    assert (doc.category, doc.series_id, doc.access_item_ids) == (
        "collaboration",
        "fx-series-renewal",
        ("fx-mtg-renewal",),
    )
    assert set(doc.person_ids) == {"person:fx.mira", "person:fx.tomas", "person:fx.ines"}
    assert doc.topic_ids == ("contract-renewal",)
    assert "org:fixvolt" in doc.entity_ids
    assert doc.doc_embedding is not None and len(doc.doc_embedding) == 8
    assert [(a.owner_person_id, str(a.due)) for a in write.action_items] == [
        ("person:fx.tomas", "2026-02-20")
    ]
    assert [d.decided_by_person_id for d in write.decisions] == ["person:fx.mira"]
    assert ("due", "extracted") in {(d.kind, d.source) for d in write.dates}
    assert any(c.speakers == ("person:fx.mira", "person:fx.tomas") for c in write.chunks)
    assert [m.text for m in write.mentions] == ["the FixVolt contract"]
    assert write.new_entities == () and write.new_people == ()


def test_upload_has_no_access_items_and_unknown_people_are_registered() -> None:
    path = CORPUS / "raw/enterprise/sops/fix_sop_001.md"
    meta = next(d.meta for d in discover(CORPUS / "raw") if d.path == path)
    assert meta is not None
    meta = meta.model_copy(
        update={"people": [*meta.people, meta.people[0].model_copy(update={"person": "new.guy"})]}
    )
    prepared = prepare_document(path, Format.MD)
    verified = verify_extraction(OutcomeExtraction(), prepared.parsed.text)
    session = uuid4()
    write = build_document_write(
        meta,
        doc_id="UPL-1",
        digest="d",
        drafts=prepared.chunks,
        embeddings=FakeEmbedder(8).embed([c.text for c in prepared.chunks], kind="passage"),
        verified=verified,
        resolver=_resolver(),
        owner_user_id=uuid4(),
        session_id=session,
    )
    assert write.document.access_item_ids == ()
    assert write.document.session_id == session
    assert [p.person_id for p in write.new_people] == ["person:new.guy"]
    assert len(write.document.topic_ids) == 1  # nearest-topic fallback when none extracted


def test_field_coverage_and_mean_vector() -> None:
    rows = [
        {
            "sub_type": "meeting",
            "roles": ["organizer", "attendee"],
            "date_kinds": ["event"],
            "attributes": {"agenda": ["x"], "location": "Teams"},
            "n_topics": 1,
            "n_entities": 0,
            "n_chunks": 2,
        },
        {
            "sub_type": "meeting",
            "roles": ["organizer"],
            "date_kinds": ["event", "due"],
            "attributes": {"agenda": [], "location": "Teams"},
            "n_topics": 1,
            "n_entities": 1,
            "n_chunks": 1,
        },
    ]
    coverage = field_coverage(rows)["meeting"]
    assert coverage["role:organizer"] == 100.0
    assert coverage["role:attendee"] == 50.0
    assert coverage["role:presenter"] == 0.0
    assert coverage["attr:agenda"] == 50.0
    assert coverage["date:due"] == 50.0
    assert coverage["entities"] == 50.0
    assert mean_vector([[1.0, 0.0], [0.0, 1.0]]) == [0.7071067811865475, 0.7071067811865475]
    assert mean_vector([]) is None
