from datetime import UTC, datetime
from typing import Any

from knowledge_assistant.ingestion.metadata import (
    attributes_json,
    category_of,
    content_hash,
    system_dates,
    system_entities,
    system_people,
)
from knowledge_assistant.sample_data import SOURCE_META, SourceMeta


def _meta(sub_type: str, attributes: dict[str, Any], **extra: Any) -> SourceMeta:
    base: dict[str, Any] = {
        "doc_id": "ENT-CON-003",
        "sub_type": sub_type,
        "title": "Voltix maintenance agreement",
        "source_system": "sharepoint",
        "source_url": "https://example/doc",
        "format": "pdf",
        "container": {"kind": "sharepoint_folder", "id": "sp-legal"},
        "access_item_ids": ["sp-legal"],
        "owning_team": "legal-procurement",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-02T00:00:00Z",
        "event_at": "2026-01-15T00:00:00Z",
        "attributes": attributes,
    }
    base.update(extra)
    return SOURCE_META.validate_python(base)


CONTRACT = {
    "contract_type": "maintenance",
    "counterparty": "org:voltix",
    "effective_date": "2026-01-15",
    "expiry_date": "2027-01-14",
    "renewal_notice_days": 90,
    "auto_renew": True,
    "status": "active",
}


def test_contract_dates_cover_every_kind() -> None:
    dates = {(d.kind, d.at, d.source) for d in system_dates(_meta("contract", CONTRACT))}
    assert ("effective", datetime(2026, 1, 15, tzinfo=UTC), "system") in dates
    assert ("expiry", datetime(2027, 1, 14, tzinfo=UTC), "system") in dates
    assert ("renewal", datetime(2027, 1, 14, tzinfo=UTC), "system") in dates
    assert ("deadline", datetime(2026, 10, 16, tzinfo=UTC), "derived") in dates
    assert {"created", "updated", "event"} <= {kind for kind, _, _ in dates}


def test_report_and_merged_pr_dates() -> None:
    report = _meta(
        "report",
        {"report_type": "ops_monthly", "period_start": "2026-01-01", "period_end": "2026-01-31"},
    )
    kinds = {d.kind for d in system_dates(report)}
    assert {"period_start", "period_end"} <= kinds

    pr = _meta(
        "github_pr",
        {"repo": "avathon/billing", "number": 41, "state": "merged", "closes_issues": [37]},
        doc_id="KNW-GHP-041",
        source_system="github",
        format="json",
        container={"kind": "repo", "id": "repo-billing"},
    )
    assert "merged" in {d.kind for d in system_dates(pr)}
    assert category_of(pr) == "knowledge"


def test_people_roles_are_mapped_once_with_attrs() -> None:
    meta = _meta(
        "contract",
        CONTRACT,
        people=[
            {"person": "priya.nair", "role": "owner"},
            {"person": "priya.nair", "role": "owner"},
            {"person": "ext:j.okafor@voltix.example", "role": "signatory", "attrs": {"x": 1}},
        ],
    )
    rows = system_people(meta, lambda raw: raw if raw.startswith("ext:") else f"person:{raw}")
    assert [(r.person_id, r.role, r.attrs) for r in rows] == [
        ("person:priya.nair", "owner", {}),
        ("ext:j.okafor@voltix.example", "signatory", {"x": 1}),
    ]


def test_counterparty_entity_and_attributes() -> None:
    meta = _meta("contract", CONTRACT)
    rows = system_entities(meta, lambda ref, _type: ref)
    assert [(r.entity_id, r.role, r.source) for r in rows] == [
        ("org:voltix", "counterparty", "system")
    ]
    assert attributes_json(meta)["renewal_notice_days"] == 90


def test_content_hash_changes_with_meta() -> None:
    a = _meta("contract", CONTRACT)
    b = _meta("contract", {**CONTRACT, "status": "expired"})
    assert content_hash(b"x", a) == content_hash(b"x", a)
    assert content_hash(b"x", a) != content_hash(b"x", b)
    assert content_hash(b"x", a) != content_hash(b"y", a)
