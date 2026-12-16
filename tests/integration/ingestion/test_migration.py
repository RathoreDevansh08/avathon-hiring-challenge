"""Migration 0004 creates every `docs` table and index from DATA-MODEL §6."""

import pytest
from sqlalchemy import Engine, text

pytestmark = pytest.mark.integration

EXPECTED_TABLES = {
    "documents",
    "people",
    "entities",
    "topics",
    "doc_people",
    "doc_entities",
    "doc_topics",
    "doc_dates",
    "doc_links",
    "action_items",
    "decisions",
    "chunks",
    "doc_mentions",
    "extraction_cache",
}


def test_all_docs_tables_exist(migrated_engine: Engine) -> None:
    with migrated_engine.connect() as conn:
        tables = set(
            conn.execute(text("SELECT tablename FROM pg_tables WHERE schemaname = 'docs'"))
            .scalars()
            .all()
        )
    assert tables >= EXPECTED_TABLES


def test_vector_and_search_indexes(migrated_engine: Engine) -> None:
    with migrated_engine.connect() as conn:
        indexes = dict(
            conn.execute(
                text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'docs'")
            ).all()
        )
    hnsw = indexes["chunks_embedding_hnsw"]
    assert "hnsw" in hnsw
    assert "vector_cosine_ops" in hnsw
    assert "m='16'" in hnsw
    assert "ef_construction='64'" in hnsw
    assert "gin (tsv)" in indexes["chunks_tsv_gin"]
    assert "gin (speakers)" in indexes["chunks_speakers_gin"]
    assert "jsonb_path_ops" in indexes["documents_attributes_gin"]
    for column in ("access_item_ids", "person_ids", "topic_ids", "entity_ids"):
        assert f"gin ({column})" in indexes[f"documents_{column}_gin"]
    assert "(kind, at)" in indexes["doc_dates_kind_at"]
    assert "(person_id, role)" in indexes["doc_people_person_role"]
    assert "(owner_person_id, status, due)" in indexes["action_items_owner_status_due"]


def test_chunk_tsv_is_generated(migrated_engine: Engine) -> None:
    with migrated_engine.connect() as conn:
        generated = conn.execute(
            text(
                "SELECT is_generated FROM information_schema.columns "
                "WHERE table_schema = 'docs' AND table_name = 'chunks' AND column_name = 'tsv'"
            )
        ).scalar_one()
    assert generated == "ALWAYS"
