"""Read-only SQLAlchemy Core mirror of the `docs` schema (spec/DATA-MODEL.md §6).

The schema is owned and migrated by `ingestion`; retrieval never creates or alters these tables.
Only the columns retrieval reads are typed precisely; names match DATA-MODEL §6 exactly.
"""

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    Integer,
    MetaData,
    Table,
    Text,
)
from sqlalchemy.dialects.postgresql import ARRAY, INT4RANGE, JSONB, TSVECTOR, UUID

EMBEDDING_DIM = 384

metadata = MetaData(schema="docs")

documents = Table(
    "documents",
    metadata,
    Column("doc_id", Text, primary_key=True),
    Column("sub_type", Text),
    Column("category", Text),
    Column("title", Text),
    Column("source_system", Text),
    Column("source_url", Text),
    Column("format", Text),
    Column("language", Text),
    Column("container_kind", Text),
    Column("container_id", Text),
    Column("owning_team", Text),
    Column("sensitivity", Text),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    Column("event_at", DateTime(timezone=True)),
    Column("version", Text),
    Column("is_latest", Boolean),
    Column("thread_id", Text),
    Column("series_id", Text),
    Column("parent_id", Text),
    Column("access_item_ids", ARRAY(Text)),
    Column("person_ids", ARRAY(Text)),
    Column("topic_ids", ARRAY(Text)),
    Column("entity_ids", ARRAY(Text)),
    Column("attributes", JSONB),
    Column("summary_1line", Text),
    Column("content_hash", Text),
    Column("owner_user_id", UUID(as_uuid=True)),
    Column("session_id", UUID(as_uuid=True)),
    Column("ingested_at", DateTime(timezone=True)),
)

people = Table(
    "people",
    metadata,
    Column("person_id", Text, primary_key=True),
    Column("username", Text),
    Column("display_name", Text),
    Column("email", Text),
    Column("aliases", ARRAY(Text)),
    Column("is_external", Boolean),
    Column("org_id", Text),
    Column("team_id", Text),
)

entities = Table(
    "entities",
    metadata,
    Column("entity_id", Text, primary_key=True),
    Column("type", Text),
    Column("name", Text),
    Column("aliases", ARRAY(Text)),
    Column("provisional", Boolean),
)

topics = Table(
    "topics",
    metadata,
    Column("topic_id", Text, primary_key=True),
    Column("label", Text),
    Column("aliases", ARRAY(Text)),
)

doc_people = Table(
    "doc_people",
    metadata,
    Column("doc_id", Text, primary_key=True),
    Column("person_id", Text, primary_key=True),
    Column("role", Text, primary_key=True),
    Column("attrs", JSONB),
    Column("source", Text),
)

doc_entities = Table(
    "doc_entities",
    metadata,
    Column("doc_id", Text),
    Column("entity_id", Text),
    Column("role", Text),
    Column("source", Text),
    Column("confidence", Float),
)

doc_topics = Table(
    "doc_topics",
    metadata,
    Column("doc_id", Text),
    Column("topic_id", Text),
    Column("source", Text),
    Column("confidence", Float),
)

doc_dates = Table(
    "doc_dates",
    metadata,
    Column("doc_id", Text),
    Column("kind", Text),
    Column("at", DateTime(timezone=True)),
    Column("source", Text),
)

doc_links = Table(
    "doc_links",
    metadata,
    Column("src_doc_id", Text, primary_key=True),
    Column("dst_doc_id", Text, primary_key=True),
    Column("type", Text, primary_key=True),
    Column("source", Text),
    Column("confidence", Float),
    Column("evidence", Text),
)

action_items = Table(
    "action_items",
    metadata,
    Column("id", Text, primary_key=True),
    Column("doc_id", Text),
    Column("text", Text),
    Column("owner_person_id", Text),
    Column("due", Date),
    Column("status", Text),
    Column("span", INT4RANGE),
)

decisions = Table(
    "decisions",
    metadata,
    Column("id", Text, primary_key=True),
    Column("doc_id", Text),
    Column("text", Text),
    Column("decided_by_person_id", Text),
    Column("decided_at", DateTime(timezone=True)),
    Column("span", INT4RANGE),
)

chunks = Table(
    "chunks",
    metadata,
    Column("chunk_id", Text, primary_key=True),
    Column("doc_id", Text),
    Column("ord", Integer),
    Column("text", Text),
    Column("section_path", Text),
    Column("char_start", Integer),
    Column("char_end", Integer),
    Column("speakers", ARRAY(Text)),
    Column("event_at", DateTime(timezone=True)),
    Column("embedding", Vector(EMBEDDING_DIM)),
    Column("tsv", TSVECTOR),
)
