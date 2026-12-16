"""System metadata (sidecar `SourceMeta`) -> Postgres rows. Pure functions, no I/O.

Maps every role, date and attribute a source system delivers onto DATA-MODEL §6 so system field
coverage is 100%.
"""

import hashlib
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from knowledge_assistant.ingestion.models import DocDateRow, DocEntityRow, DocPersonRow
from knowledge_assistant.sample_data import (
    CATEGORY_OF,
    DateKind,
    EntityRole,
    Provenance,
    SourceMeta,
    SubType,
)


def content_hash(content: bytes, meta: SourceMeta) -> str:
    """sha256 over the file bytes and its canonical metadata (SPEC-ingestion "Idempotent")."""
    digest = hashlib.sha256(content)
    digest.update(b"\x00")
    digest.update(meta.model_dump_json().encode("utf-8"))
    return digest.hexdigest()


def category_of(meta: SourceMeta) -> str:
    return CATEGORY_OF[SubType(meta.sub_type)].value


def attributes_json(meta: SourceMeta) -> dict[str, Any]:
    return meta.attributes.model_dump(mode="json")


def at_midnight(value: date) -> datetime:
    return datetime.combine(value, time.min, tzinfo=UTC)


def system_people(meta: SourceMeta, person_id_for: Callable[[str], str]) -> list[DocPersonRow]:
    """One row per (person, role); the first occurrence wins if a sidecar repeats a pair."""
    rows: dict[tuple[str, str], DocPersonRow] = {}
    for entry in meta.people:
        person_id = person_id_for(entry.person)
        key = (person_id, entry.role.value)
        if key not in rows:
            rows[key] = DocPersonRow(
                person_id, entry.role.value, Provenance.SYSTEM.value, dict(entry.attrs)
            )
    return list(rows.values())


def system_dates(meta: SourceMeta) -> list[DocDateRow]:
    system = Provenance.SYSTEM.value
    rows = [
        DocDateRow(DateKind.CREATED.value, meta.created_at, system),
        DocDateRow(DateKind.UPDATED.value, meta.updated_at, system),
        DocDateRow(DateKind.EVENT.value, meta.event_at, system),
    ]
    if meta.sub_type == "contract":
        contract = meta.attributes
        rows.append(
            DocDateRow(DateKind.EFFECTIVE.value, at_midnight(contract.effective_date), system)
        )
        if contract.expiry_date is not None:
            expiry = at_midnight(contract.expiry_date)
            rows.append(DocDateRow(DateKind.EXPIRY.value, expiry, system))
            if contract.auto_renew or contract.renewal_notice_days is not None:
                rows.append(DocDateRow(DateKind.RENEWAL.value, expiry, system))
            if contract.renewal_notice_days is not None:
                notice = expiry - timedelta(days=contract.renewal_notice_days)
                rows.append(DocDateRow(DateKind.DEADLINE.value, notice, Provenance.DERIVED.value))
    elif meta.sub_type == "sop":
        rows.append(DocDateRow(DateKind.EFFECTIVE.value, meta.event_at, system))
        if meta.attributes.review_due is not None:
            review_due = at_midnight(meta.attributes.review_due)
            rows.append(DocDateRow(DateKind.REVIEW_DUE.value, review_due, system))
    elif meta.sub_type == "report":
        report = meta.attributes
        rows.append(
            DocDateRow(DateKind.PERIOD_START.value, at_midnight(report.period_start), system)
        )
        rows.append(DocDateRow(DateKind.PERIOD_END.value, at_midnight(report.period_end), system))
    elif meta.sub_type == "github_pr" and meta.attributes.state == "merged":
        rows.append(DocDateRow(DateKind.MERGED.value, meta.event_at, system))
    return dedupe_dates(rows)


def dedupe_dates(rows: list[DocDateRow]) -> list[DocDateRow]:
    seen: dict[tuple[str, datetime], DocDateRow] = {}
    for row in rows:
        seen.setdefault((row.kind, row.at), row)
    return list(seen.values())


def system_entity_refs(meta: SourceMeta) -> list[tuple[str, str, str | None]]:
    """(name-or-id, role, entity type hint) the source system states: counterparties, components."""
    if meta.sub_type == "contract":
        return [(meta.attributes.counterparty, EntityRole.COUNTERPARTY.value, "org")]
    if meta.sub_type == "design_doc":
        subject = EntityRole.SUBJECT.value
        return [(component, subject, "component") for component in meta.attributes.components]
    return []


def system_entities(
    meta: SourceMeta, entity_id_for: Callable[[str, str | None], str | None]
) -> list[DocEntityRow]:
    rows: dict[tuple[str, str], DocEntityRow] = {}
    for ref, role, type_hint in system_entity_refs(meta):
        entity_id = entity_id_for(ref, type_hint)
        if entity_id is not None:
            rows.setdefault(
                (entity_id, role), DocEntityRow(entity_id, role, Provenance.SYSTEM.value)
            )
    return list(rows.values())
