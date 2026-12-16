import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from knowledge_assistant.sample_data import (
    LinkType,
    iter_corpus,
    load_extraction_truth,
    load_planted_facts,
    load_planted_links,
    load_seed,
)
from knowledge_assistant.sample_data.loaders import SampleDataError, content_path_for


def test_load_seed_parses_every_registry(data_root: Path) -> None:
    seed = load_seed(data_root / "seed")

    assert [t.id for t in seed.teams] == ["legal"]
    assert {u.username for u in seed.users} == {"priya.nair", "marco.silva"}
    assert [u.username for u in seed.users if u.restricted] == ["marco.silva"]
    assert seed.external_contacts[0].org == "org:voltix"
    assert seed.entities[0].aliases == ["VLX"]
    assert seed.user_access["marco.silva"] == ["chan-legal"]


def test_load_seed_missing_file_raises(data_root: Path) -> None:
    (data_root / "seed" / "teams.yaml").unlink()

    with pytest.raises(SampleDataError, match="teams.yaml"):
        load_seed(data_root / "seed")


def test_iter_corpus_yields_content_path_and_typed_meta(data_root: Path) -> None:
    docs = list(iter_corpus(data_root / "raw"))

    assert [d.meta.doc_id for d in docs] == ["COL-TMS-001", "ENT-CON-001"]
    contract = next(d for d in docs if d.meta.sub_type == "contract")
    assert contract.path.name == "ENT-CON-001.md"
    assert contract.meta.attributes.counterparty == "org:voltix"


def test_iter_corpus_rejects_invalid_sidecar(data_root: Path) -> None:
    sidecar = data_root / "raw/enterprise/contracts/ENT-CON-001.md.meta.json"
    meta = json.loads(sidecar.read_text())
    meta["doc_id"] = "bad-id"
    sidecar.write_text(json.dumps(meta))

    with pytest.raises(ValidationError):
        list(iter_corpus(data_root / "raw"))


def test_iter_corpus_requires_content_file(data_root: Path) -> None:
    (data_root / "raw/enterprise/contracts/ENT-CON-001.md").unlink()

    with pytest.raises(SampleDataError, match="without content"):
        list(iter_corpus(data_root / "raw"))


def test_ground_truth_loaders(data_root: Path) -> None:
    facts = load_planted_facts(data_root)
    links = load_planted_links(data_root)
    truth = load_extraction_truth(data_root)

    assert facts[0].doc_ids == ["ENT-CON-001", "COL-TMS-001"]
    assert links[0].type is LinkType.DISCUSSES and links[0].via == "mention"
    assert truth[0].decisions == ["renew for 24 months."]


def test_content_path_for_strips_sidecar_suffix() -> None:
    assert content_path_for(Path("a/b/x.pdf.meta.json")) == Path("a/b/x.pdf")
