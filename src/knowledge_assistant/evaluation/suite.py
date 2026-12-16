"""Load golden-query / out-of-scope YAML files into `GoldenQuery` objects.

Accepted shapes: a top-level list of entries, or a mapping with an optional `defaults` mapping
(merged under every entry) and the entries under `queries` / `probes` (or the first list value).
Entries may give `relevant_doc_ids` as a list (every doc graded 2) or as `{doc_id: grade}`.
Without an explicit `kind`, ids containing `-OOS-` are out-of-scope probes and ids containing
`-ACL-` are ACL probes.
"""

from collections.abc import Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from knowledge_assistant.evaluation.models import GoldenQuery

PRIMARY_GRADE = 2
_ENTRY_KEYS = ("queries", "probes")


class SuiteError(ValueError):
    """The suite file is missing, malformed or has invalid / duplicate entries."""


def _entries(raw: object, path: Path) -> tuple[list[Any], dict[str, Any]]:
    if isinstance(raw, list):
        return raw, {}
    if isinstance(raw, dict):
        defaults = raw.get("defaults") or {}
        if not isinstance(defaults, dict):
            raise SuiteError(f"{path}: 'defaults' must be a mapping")
        for key in _ENTRY_KEYS:
            if isinstance(raw.get(key), list):
                return raw[key], defaults
        for key, value in raw.items():
            if key != "defaults" and isinstance(value, list):
                return value, defaults
    raise SuiteError(f"{path}: expected a list of queries or a mapping with a 'queries' list")


def _infer_kind(entry: dict[str, Any]) -> str:
    query_id = str(entry.get("id", "")).upper()
    if "-OOS-" in query_id:
        return "out_of_scope"
    if "-ACL-" in query_id:
        return "acl_probe"
    return "in_scope"


def normalize_entry(entry: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """Merge defaults, drop null fields, grade list-form relevant docs and infer `kind`."""
    merged = {key: value for key, value in {**defaults, **entry}.items() if value is not None}
    relevant = merged.get("relevant_doc_ids")
    if isinstance(relevant, list):
        merged["relevant_doc_ids"] = {str(doc_id): PRIMARY_GRADE for doc_id in relevant}
    merged.setdefault("kind", _infer_kind(merged))
    return merged


def parse_suite(raw: object, path: Path) -> list[GoldenQuery]:
    """Validate already-parsed YAML content; `path` is only used in error messages."""
    entries, defaults = _entries(raw, path)
    queries: list[GoldenQuery] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise SuiteError(f"{path}: entry {index} is not a mapping")
        try:
            query = GoldenQuery.model_validate(normalize_entry(entry, defaults))
        except ValidationError as exc:
            raise SuiteError(f"{path}: entry {entry.get('id', index)!s} is invalid: {exc}") from exc
        if query.id in seen:
            raise SuiteError(f"{path}: duplicate query id {query.id}")
        seen.add(query.id)
        queries.append(query)
    return queries


def load_suite(path: Path) -> list[GoldenQuery]:
    """Read and validate one suite file."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SuiteError(f"cannot read suite {path}: {exc}") from exc
    return parse_suite(raw, path)


def select_queries(suite: Sequence[GoldenQuery], patterns: Sequence[str]) -> list[GoldenQuery]:
    """Queries whose id matches any glob pattern (case-sensitive); all when no patterns."""
    if not patterns:
        return list(suite)
    return [q for q in suite if any(fnmatchcase(q.id, pattern) for pattern in patterns)]


def merge_suites(suites: Sequence[Sequence[GoldenQuery]]) -> list[GoldenQuery]:
    """Concatenate suites, rejecting ids that appear in more than one."""
    merged: list[GoldenQuery] = []
    seen: set[str] = set()
    for suite in suites:
        for query in suite:
            if query.id in seen:
                raise SuiteError(f"duplicate query id across suites: {query.id}")
            seen.add(query.id)
            merged.append(query)
    return merged
