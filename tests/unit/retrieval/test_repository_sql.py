"""SQL shape of the ranking statements (compiled only, never executed)."""

from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from knowledge_assistant.retrieval.repository import (
    HNSW_EF_SEARCH,
    HNSW_ITERATIVE_SCAN,
    _distance,
    tsquery,
)
from knowledge_assistant.retrieval.schema import chunks


def _compile(stmt: Any) -> str:
    return str(stmt.compile(dialect=postgresql.dialect()))


def test_hnsw_settings_are_transaction_local_constants() -> None:
    assert str(HNSW_EF_SEARCH) == "SET LOCAL hnsw.ef_search = 80"
    assert str(HNSW_ITERATIVE_SCAN) == "SET LOCAL hnsw.iterative_scan = relaxed_order"


def test_fts_uses_websearch_tsquery_with_english_config_and_bound_query() -> None:
    sql = _compile(select(chunks.c.chunk_id).where(chunks.c.tsv.bool_op("@@")(tsquery("x' OR 1"))))
    assert "websearch_to_tsquery('english'::regconfig, %(q)s)" in sql
    assert "x' OR 1" not in sql


def test_semantic_uses_cosine_distance_operator_with_bound_vector() -> None:
    sql = _compile(select(chunks.c.chunk_id).order_by(_distance([0.0] * 384)))
    assert "chunks.embedding <=> %(qvec)s" in sql
