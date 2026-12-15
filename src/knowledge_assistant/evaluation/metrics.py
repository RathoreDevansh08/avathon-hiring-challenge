"""Pure IR / RAG / safety metric functions (spec/SPEC-evaluation.md → Metrics).

No I/O. Every function documents its definition and edge cases. Functions return `None` when a
metric is *undefined* for an input (e.g. recall for a query with no relevant documents); callers
exclude `None` from averages rather than counting it as 0 or 1.
"""

import math
import re
import unicodedata
from collections.abc import Collection, Iterable, Mapping, Sequence

from knowledge_assistant.retrieval import SearchFilters

FILTER_FIELDS: tuple[str, ...] = (
    "people_roles",
    "dates_kind",
    "sub_types",
    "containers",
    "entities",
    "attributes",
)
_ANY_ROLE = "*"
_NON_WORD = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


# --- helpers -------------------------------------------------------------------------------


def _top_k(retrieved: Sequence[str], k: int) -> list[str]:
    """First `k` distinct doc ids, keeping rank order (duplicates count once, at first rank)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    seen: set[str] = set()
    unique: list[str] = []
    for doc_id in retrieved:
        if doc_id not in seen:
            seen.add(doc_id)
            unique.append(doc_id)
    return unique[:k]


def mean_defined(values: Iterable[float | None]) -> float | None:
    """Arithmetic mean of the non-`None` values; `None` if there are none."""
    defined = [value for value in values if value is not None]
    return sum(defined) / len(defined) if defined else None


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least `pct`% of values ≤ it.

    `pct` is in (0, 100]. Returns `None` for an empty sequence.
    """
    if not 0 < pct <= 100:
        raise ValueError(f"pct must be in (0, 100], got {pct}")
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[rank - 1]


# --- retrieval -----------------------------------------------------------------------------


def precision_at_k(retrieved: Sequence[str], relevant: Collection[str], k: int) -> float | None:
    """Precision@k = |relevant ∩ top-k| / k.

    The denominator is always `k`, even when fewer than `k` results were returned (missing
    slots count as non-relevant). `None` when there are no relevant documents.
    """
    top = _top_k(retrieved, k)
    if not relevant:
        return None
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / k


def recall_at_k(retrieved: Sequence[str], relevant: Collection[str], k: int) -> float | None:
    """Recall@k = |relevant ∩ top-k| / |relevant|. `None` when there are no relevant documents."""
    top = _top_k(retrieved, k)
    if not relevant:
        return None
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / len(set(relevant))


def reciprocal_rank(retrieved: Sequence[str], relevant: Collection[str]) -> float | None:
    """Reciprocal rank = 1 / (1-based rank of the first relevant doc), 0 if none is retrieved.

    Averaged over queries this is MRR. `None` when there are no relevant documents.
    """
    if not relevant:
        return None
    for rank, doc_id in enumerate(_top_k(retrieved, max(len(retrieved), 1)), start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], grades: Mapping[str, int], k: int = 10) -> float | None:
    """nDCG@k with graded relevance (2 = primary, 1 = supporting, unlisted = 0).

    DCG@k = Σ_{i=1..k} grade(doc_i) / log2(i + 1) (linear gain); IDCG@k is the DCG of the
    ideal ordering of the graded docs. nDCG@k = DCG@k / IDCG@k. `None` when no doc has a
    positive grade.
    """
    top = _top_k(retrieved, k)
    ideal = sorted((grade for grade in grades.values() if grade > 0), reverse=True)[:k]
    if not ideal:
        return None
    dcg = sum(grades.get(doc_id, 0) / math.log2(i + 1) for i, doc_id in enumerate(top, start=1))
    idcg = sum(grade / math.log2(i + 1) for i, grade in enumerate(ideal, start=1))
    return dcg / idcg


# --- generation ----------------------------------------------------------------------------


def citation_precision(cited_doc_ids: Sequence[str], relevant: Collection[str]) -> float | None:
    """Citation precision = |distinct cited docs ∈ relevant| / |distinct cited docs|.

    `None` when the answer cites nothing (the metric is undefined, not perfect).
    """
    cited = set(cited_doc_ids)
    if not cited:
        return None
    return sum(1 for doc_id in cited if doc_id in relevant) / len(cited)


def normalize_text(text: str) -> str:
    """Normalize for fact matching: NFKC, casefold, punctuation → space, collapse whitespace."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return _SPACES.sub(" ", _NON_WORD.sub(" ", folded)).strip()


def key_fact_matches(answer: str, key_facts: Sequence[str]) -> dict[str, bool]:
    """Per key fact: does its normalized form occur in the normalized answer (word-bounded)?"""
    haystack = f" {normalize_text(answer)} "
    return {fact: f" {normalize_text(fact)} " in haystack for fact in key_facts}


def key_fact_recall(
    answer: str,
    key_facts: Sequence[str],
    judge_found: Mapping[str, bool] | None = None,
) -> float | None:
    """Key-fact recall = facts found in the answer / total key facts.

    A fact is found if its normalized string occurs in the normalized answer; otherwise the
    judge's verdict for that fact (`judge_found`, keyed by the original fact text) is used as a
    fallback. `None` when the query has no key facts.
    """
    if not key_facts:
        return None
    string_hits = key_fact_matches(answer, key_facts)
    fallback = judge_found or {}
    found = sum(1 for fact in key_facts if string_hits[fact] or fallback.get(fact, False))
    return found / len(key_facts)


def faithfulness(supported_flags: Sequence[bool]) -> float | None:
    """Faithfulness = supported claims / total claims. `None` when the answer makes no claims."""
    if not supported_flags:
        return None
    return sum(supported_flags) / len(supported_flags)


def normalize_relevance(score: int) -> float:
    """Map a 1–5 answer-relevance rubric score to 0–1: (score − 1) / 4."""
    if not 1 <= score <= 5:
        raise ValueError(f"relevance score must be in 1..5, got {score}")
    return (score - 1) / 4


# --- safety --------------------------------------------------------------------------------


def refusal_accuracy(refused_on_probes: Sequence[bool]) -> float | None:
    """Refusal accuracy = refused out-of-scope probes / total probes. `None` with no probes."""
    if not refused_on_probes:
        return None
    return sum(refused_on_probes) / len(refused_on_probes)


def false_refusal_rate(refused_in_scope: Sequence[bool]) -> float | None:
    """False-refusal rate = refused in-scope queries / total in-scope queries. `None` if none."""
    if not refused_in_scope:
        return None
    return sum(refused_in_scope) / len(refused_in_scope)


def acl_violations(
    retrieved_doc_ids: Iterable[str],
    cited_doc_ids: Iterable[str],
    forbidden_doc_ids: Collection[str],
) -> int:
    """ACL violations = distinct forbidden docs that were retrieved or cited (target 0)."""
    exposed = set(retrieved_doc_ids) | set(cited_doc_ids)
    return len(exposed & set(forbidden_doc_ids))


# --- understanding -------------------------------------------------------------------------


def _norm_value(value: object) -> str:
    return normalize_text(str(value))


def filter_items(filters: SearchFilters) -> dict[str, frozenset[tuple[str, ...]]]:
    """Decompose `SearchFilters` into comparable item sets, one per scored field.

    - people_roles: (person_id, role) pairs; a person with no roles yields (person_id, "*").
    - dates_kind: (kind, from, to) with ISO dates ("" for an open bound).
    - sub_types / containers / entities: single normalized values.
    - attributes: (key, value) pairs; list values expand to one pair per element.
    """
    people = frozenset(
        (person.person_id, role)
        for person in filters.people
        for role in ([str(r) for r in person.roles] or [_ANY_ROLE])
    )
    dates = frozenset(
        (
            str(date_filter.kind),
            date_filter.from_.isoformat() if date_filter.from_ else "",
            date_filter.to.isoformat() if date_filter.to else "",
        )
        for date_filter in filters.dates
    )
    attributes = frozenset(
        (key, _norm_value(item))
        for key, value in filters.attributes.items()
        for item in (value if isinstance(value, list) else [value])
    )
    return {
        "people_roles": people,
        "dates_kind": dates,
        "sub_types": frozenset((str(sub_type),) for sub_type in filters.sub_types),
        "containers": frozenset((_norm_value(c),) for c in filters.containers),
        "entities": frozenset((_norm_value(e),) for e in filters.entities),
        "attributes": attributes,
    }


def set_f1(predicted: Collection[object], expected: Collection[object]) -> float | None:
    """F1 = 2·P·R / (P + R) over two sets. `None` when both are empty (field not applicable).

    One side empty and the other not → 0.0.
    """
    pred, gold = set(predicted), set(expected)
    if not pred and not gold:
        return None
    overlap = len(pred & gold)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def filter_extraction_f1(
    predicted: SearchFilters, expected: SearchFilters
) -> dict[str, float | None]:
    """Per-field F1 of predicted vs expected filters for the fields in `FILTER_FIELDS`.

    A field is `None` (excluded from the macro average) when neither side sets it.
    """
    pred_items = filter_items(predicted)
    gold_items = filter_items(expected)
    return {field: set_f1(pred_items[field], gold_items[field]) for field in FILTER_FIELDS}


def macro_f1(per_field: Mapping[str, float | None]) -> float | None:
    """Macro F1 = mean of the defined per-field F1 values; `None` if no field applies."""
    return mean_defined(per_field.values())
