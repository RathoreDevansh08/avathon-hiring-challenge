"""Validator checks on the tiny fixture root. Corpus-wide minimums (counts, >=40 facts, ...) are
expected to fail there, so these tests look for specific messages rather than `ok`."""

import json
from pathlib import Path

import yaml

from knowledge_assistant.sample_data import load_seed
from knowledge_assistant.sample_data.contracts import PlantedLink
from knowledge_assistant.sample_data.validator import (
    check_golden,
    check_links,
    check_seed,
    load_corpus,
    run_checks,
)

CONTRACT_SIDECAR = "raw/enterprise/contracts/ENT-CON-001.md.meta.json"


def _errors(data_root: Path) -> list[str]:
    errors, _ = run_checks(data_root)
    return errors


def _edit_meta(data_root: Path, **changes: object) -> None:
    path = data_root / CONTRACT_SIDECAR
    meta = json.loads(path.read_text())
    meta.update(changes)
    path.write_text(json.dumps(meta))


def test_fixture_passes_all_reference_and_verbatim_checks(data_root: Path) -> None:
    errors = _errors(data_root)

    local = [e for e in errors if e.split(":")[0] in {"ENT-CON-001", "COL-TMS-001", "seed"}]
    assert local == []
    assert not any(e.startswith("facts: f1") for e in errors)
    assert not any("extractions: ENT-CON-001" in e for e in errors)


def test_counts_by_sub_type(data_root: Path) -> None:
    _, counts = run_checks(data_root)

    assert counts == {"contract": 1, "teams_thread": 1}


def test_unknown_access_item_and_person_are_reported(data_root: Path) -> None:
    _edit_meta(
        data_root,
        access_item_ids=["sp-nowhere"],
        people=[{"person": "ghost", "role": "owner"}],
    )

    errors = _errors(data_root)

    assert "ENT-CON-001: unknown access item sp-nowhere" in errors
    assert "ENT-CON-001: unknown person ghost" in errors


def test_role_invalid_for_sub_type(data_root: Path) -> None:
    _edit_meta(data_root, people=[{"person": "priya.nair", "role": "attendee"}])

    assert "ENT-CON-001: role attendee invalid for contract" in _errors(data_root)


def test_event_at_must_match_effective_date(data_root: Path) -> None:
    _edit_meta(data_root, event_at="2025-05-01T00:00:00Z", updated_at="2025-05-01T00:00:00Z")

    assert "ENT-CON-001: event_at must equal effective_date" in _errors(data_root)


def test_duplicate_doc_ids(data_root: Path) -> None:
    folder = data_root / "raw/enterprise/contracts"
    (folder / "copy.md").write_text("x")
    (folder / "copy.md.meta.json").write_text((folder / "ENT-CON-001.md.meta.json").read_text())

    assert any("duplicate doc_id ENT-CON-001" in e for e in _errors(data_root))


def test_invalid_metadata_is_collected_not_raised(data_root: Path) -> None:
    _edit_meta(data_root, sub_type="spreadsheet")

    assert any("invalid metadata" in e for e in _errors(data_root))


def test_missing_planted_fact_text(data_root: Path) -> None:
    (data_root / "raw/enterprise/contracts/ENT-CON-001.md").write_text("nothing here")

    assert "facts: f1 not found verbatim in ENT-CON-001" in _errors(data_root)


def test_extraction_items_must_be_verbatim(data_root: Path) -> None:
    truth = {"documents": [{"doc_id": "ENT-CON-001", "decisions": ["never said"]}]}
    (data_root / "ground_truth/extractions.yaml").write_text(yaml.safe_dump(truth))

    assert any("decision not verbatim" in e for e in _errors(data_root))


def test_mention_link_must_not_be_a_system_reference(data_root: Path) -> None:
    link = PlantedLink(
        src_doc_id="ENT-CON-001", dst_doc_id="COL-TMS-001", type="REFERENCES", via="mention"
    )
    sidecar = data_root / CONTRACT_SIDECAR
    meta = json.loads(sidecar.read_text())
    meta["references"] = ["COL-TMS-001"]
    sidecar.write_text(json.dumps(meta))
    corpus = load_corpus(data_root / "raw")

    errors = check_links([link], corpus)

    assert any("mention-only link is also a system reference" in e for e in errors)


def test_system_link_needs_metadata_evidence(data_root: Path) -> None:
    corpus = load_corpus(data_root / "raw")
    link = PlantedLink(
        src_doc_id="COL-TMS-001", dst_doc_id="ENT-CON-001", type="ATTACHED", via="system"
    )

    assert any("no system metadata" in e for e in check_links([link], corpus))


def test_link_endpoint_missing(data_root: Path) -> None:
    corpus = load_corpus(data_root / "raw")
    link = PlantedLink(
        src_doc_id="COL-TMS-001", dst_doc_id="ENT-CON-999", type="DISCUSSES", via="mention"
    )

    assert any("endpoint missing" in e for e in check_links([link], corpus))


def test_seed_requires_a_restricted_user(data_root: Path) -> None:
    users = yaml.safe_load((data_root / "seed/users.yaml").read_text())
    for user in users["users"]:
        user["restricted"] = False
    (data_root / "seed/users.yaml").write_text(yaml.safe_dump(users))

    assert "seed: no restricted user" in check_seed(load_seed(data_root / "seed"))


def test_golden_forbidden_doc_must_be_inaccessible(data_root: Path, tmp_path: Path) -> None:
    eval_root = tmp_path / "eval"
    eval_root.mkdir()
    probes = [
        {"id": "GQ-ACL-01", "as_user": "marco.silva", "forbidden_doc_ids": ["COL-TMS-001"]},
        {"id": "GQ-ACL-02", "as_user": "marco.silva", "forbidden_doc_ids": ["ENT-CON-001"]},
        {"id": "GQ-ENT-01", "as_user": "marco.silva", "relevant_doc_ids": {"ENT-CON-001": 2}},
    ]
    (eval_root / "golden_queries.yaml").write_text(yaml.safe_dump(probes))
    corpus = load_corpus(data_root / "raw")

    errors = check_golden(eval_root, corpus, load_seed(data_root / "seed"))

    assert any("GQ-ACL-01: forbidden doc COL-TMS-001 IS accessible" in e for e in errors)
    assert not any("GQ-ACL-02" in e for e in errors)
    assert any("GQ-ENT-01: relevant doc ENT-CON-001 is not accessible" in e for e in errors)
