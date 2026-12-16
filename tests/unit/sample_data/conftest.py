"""A tiny self-consistent data root (seed + 2 docs + ground truth) for loader/validator tests."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

SEED: dict[str, Any] = {
    "teams.yaml": {"teams": [{"id": "legal", "name": "Legal"}]},
    "users.yaml": {
        "users": [
            {
                "username": "priya.nair",
                "display_name": "Priya Nair",
                "email": "priya.nair@avathon.example",
                "team": "legal",
                "aliases": ["Priya", "P. Nair"],
            },
            {
                "username": "marco.silva",
                "display_name": "Marco Silva",
                "email": "marco.silva@avathon.example",
                "team": "legal",
                "aliases": ["Marco"],
                "restricted": True,
            },
        ]
    },
    "external_contacts.yaml": {
        "external_contacts": [
            {
                "id": "ext:j.okafor@voltix.example",
                "name": "Joy Okafor",
                "email": "j.okafor@voltix.example",
                "org": "org:voltix",
                "aliases": ["Joy"],
            }
        ]
    },
    "entities.yaml": {
        "entities": [{"id": "org:voltix", "type": "org", "name": "Voltix Ltd", "aliases": ["VLX"]}]
    },
    "access_items.yaml": {
        "access_items": [
            {"id": "sp-legal", "kind": "sharepoint_folder", "name": "Legal", "team": "legal"},
            {"id": "chan-legal", "kind": "teams_channel", "name": "#legal", "team": "legal"},
        ]
    },
    "user_access.yaml": {
        "user_access": {"priya.nair": ["sp-legal", "chan-legal"], "marco.silva": ["chan-legal"]}
    },
}

FACT = "The Voltix agreement needs 90 days written notice."


def _common(doc_id: str, container: dict[str, str], when: str) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "title": doc_id,
        "source_url": f"https://example/{doc_id}",
        "container": container,
        "access_item_ids": [container["id"]],
        "owning_team": "legal",
        "created_at": when,
        "updated_at": when,
        "event_at": when,
    }


CONTRACT_META: dict[str, Any] = {
    **_common(
        "ENT-CON-001", {"kind": "sharepoint_folder", "id": "sp-legal"}, "2025-04-01T00:00:00Z"
    ),
    "sub_type": "contract",
    "source_system": "sharepoint",
    "format": "md",
    "people": [{"person": "priya.nair", "role": "owner"}],
    "attributes": {
        "contract_type": "maintenance",
        "counterparty": "org:voltix",
        "effective_date": "2025-04-01",
        "expiry_date": "2027-03-31",
        "status": "active",
    },
}
TEAMS_META: dict[str, Any] = {
    **_common("COL-TMS-001", {"kind": "channel", "id": "chan-legal"}, "2026-08-25T15:40:00Z"),
    "sub_type": "teams_thread",
    "source_system": "teams",
    "format": "json",
    "people": [{"person": "priya.nair", "role": "participant"}],
    "attributes": {"channel": "#legal", "team": "Legal", "message_count": 1},
}


def write_data_root(root: Path) -> Path:
    seed = root / "seed"
    seed.mkdir(parents=True)
    for name, payload in SEED.items():
        (seed / name).write_text(yaml.safe_dump(payload), encoding="utf-8")
    contracts = root / "raw" / "enterprise" / "contracts"
    teams = root / "raw" / "collaboration" / "teams_channels"
    contracts.mkdir(parents=True)
    teams.mkdir(parents=True)
    (contracts / "ENT-CON-001.md").write_text(
        f"# Voltix\n\nParties: Avathon and Voltix Ltd ({'VLX'}).\n\n{FACT}\n\n"
        "Decision: renew for 24 months.\n",
        encoding="utf-8",
    )
    (contracts / "ENT-CON-001.md.meta.json").write_text(json.dumps(CONTRACT_META))
    messages = {"messages": [{"author": "Priya Nair", "text": f"Priya here. {FACT}"}]}
    (teams / "COL-TMS-001.json").write_text(json.dumps(messages))
    (teams / "COL-TMS-001.json.meta.json").write_text(json.dumps(TEAMS_META))
    facts = {"facts": [{"id": "f1", "text": FACT, "doc_ids": ["ENT-CON-001", "COL-TMS-001"]}]}
    (root / "planted_facts.yaml").write_text(yaml.safe_dump(facts), encoding="utf-8")
    links = {
        "links": [
            {
                "src_doc_id": "COL-TMS-001",
                "dst_doc_id": "ENT-CON-001",
                "type": "DISCUSSES",
                "via": "mention",
            }
        ]
    }
    (root / "planted_links.yaml").write_text(yaml.safe_dump(links), encoding="utf-8")
    truth = {
        "documents": [
            {
                "doc_id": "ENT-CON-001",
                "topics": ["contract-renewal"],
                "entities": ["org:voltix"],
                "decisions": ["renew for 24 months."],
            }
        ]
    }
    (root / "ground_truth").mkdir()
    (root / "ground_truth" / "extractions.yaml").write_text(yaml.safe_dump(truth))
    return root


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    return write_data_root(tmp_path / "data")
