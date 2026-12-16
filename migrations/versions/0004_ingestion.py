"""ingestion: docs schema (documents, registries, links, outcomes, chunks) and indexes

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-15

Implements spec/DATA-MODEL.md §6. Additions beyond §6 (all additive):
- `documents.doc_embedding vector(384)`: mean of chunk embeddings, used only for SIMILAR_TO.
- `documents.supersedes`, `reference_ids`, `attachment_ids`: the sidecar's system link fields
  (DATA-MODEL §3), so every doc link and the Neo4j projection can be rebuilt from Postgres.
- `docs.doc_mentions`: evidence-checked doc mentions per doc, so mention links can be recomputed
  when their target arrives later without re-running the LLM.
- `docs.extraction_cache`: LLM extraction output cached by `content_hash`.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = """
CREATE TABLE IF NOT EXISTS docs.documents (
    doc_id          text PRIMARY KEY,
    sub_type        text NOT NULL,
    category        text NOT NULL,
    title           text NOT NULL,
    source_system   text NOT NULL,
    source_url      text NOT NULL,
    format          text NOT NULL,
    language        text NOT NULL DEFAULT 'en',
    container_kind  text NOT NULL,
    container_id    text NOT NULL,
    owning_team     text NOT NULL,
    sensitivity     text NOT NULL,
    created_at      timestamptz NOT NULL,
    updated_at      timestamptz NOT NULL,
    event_at        timestamptz NOT NULL,
    version         text,
    is_latest       boolean NOT NULL DEFAULT true,
    thread_id       text,
    series_id       text,
    parent_id       text,
    access_item_ids text[] NOT NULL DEFAULT '{}',
    person_ids      text[] NOT NULL DEFAULT '{}',
    topic_ids       text[] NOT NULL DEFAULT '{}',
    entity_ids      text[] NOT NULL DEFAULT '{}',
    attributes      jsonb NOT NULL DEFAULT '{}'::jsonb,
    summary_1line   text,
    content_hash    text NOT NULL,
    owner_user_id   uuid,
    session_id      uuid,
    ingested_at     timestamptz NOT NULL DEFAULT now(),
    doc_embedding   vector(384),
    supersedes      text,
    reference_ids   text[] NOT NULL DEFAULT '{}',
    attachment_ids  text[] NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS docs.people (
    person_id    text PRIMARY KEY,
    username     text,
    display_name text NOT NULL,
    email        text,
    aliases      text[] NOT NULL DEFAULT '{}',
    is_external  boolean NOT NULL DEFAULT false,
    org_id       text,
    team_id      text
);

CREATE TABLE IF NOT EXISTS docs.entities (
    entity_id   text PRIMARY KEY,
    type        text NOT NULL,
    name        text NOT NULL,
    aliases     text[] NOT NULL DEFAULT '{}',
    provisional boolean NOT NULL DEFAULT false
);

CREATE TABLE IF NOT EXISTS docs.topics (
    topic_id text PRIMARY KEY,
    label    text NOT NULL,
    aliases  text[] NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS docs.doc_people (
    doc_id    text NOT NULL REFERENCES docs.documents (doc_id) ON DELETE CASCADE,
    person_id text NOT NULL REFERENCES docs.people (person_id) ON DELETE CASCADE,
    role      text NOT NULL,
    attrs     jsonb NOT NULL DEFAULT '{}'::jsonb,
    source    text NOT NULL,
    PRIMARY KEY (doc_id, person_id, role)
);

CREATE TABLE IF NOT EXISTS docs.doc_entities (
    doc_id     text NOT NULL REFERENCES docs.documents (doc_id) ON DELETE CASCADE,
    entity_id  text NOT NULL REFERENCES docs.entities (entity_id) ON DELETE CASCADE,
    role       text NOT NULL,
    source     text NOT NULL,
    confidence real NOT NULL DEFAULT 1.0,
    PRIMARY KEY (doc_id, entity_id, role)
);

CREATE TABLE IF NOT EXISTS docs.doc_topics (
    doc_id     text NOT NULL REFERENCES docs.documents (doc_id) ON DELETE CASCADE,
    topic_id   text NOT NULL REFERENCES docs.topics (topic_id) ON DELETE CASCADE,
    source     text NOT NULL,
    confidence real NOT NULL DEFAULT 1.0,
    PRIMARY KEY (doc_id, topic_id)
);

CREATE TABLE IF NOT EXISTS docs.doc_dates (
    doc_id text NOT NULL REFERENCES docs.documents (doc_id) ON DELETE CASCADE,
    kind   text NOT NULL,
    at     timestamptz NOT NULL,
    source text NOT NULL,
    PRIMARY KEY (doc_id, kind, at)
);

CREATE TABLE IF NOT EXISTS docs.doc_links (
    src_doc_id text NOT NULL REFERENCES docs.documents (doc_id) ON DELETE CASCADE,
    dst_doc_id text NOT NULL REFERENCES docs.documents (doc_id) ON DELETE CASCADE,
    type       text NOT NULL,
    source     text NOT NULL,
    confidence real NOT NULL DEFAULT 1.0,
    evidence   text,
    PRIMARY KEY (src_doc_id, dst_doc_id, type)
);

CREATE TABLE IF NOT EXISTS docs.action_items (
    id              text PRIMARY KEY,
    doc_id          text NOT NULL REFERENCES docs.documents (doc_id) ON DELETE CASCADE,
    text            text NOT NULL,
    owner_person_id text REFERENCES docs.people (person_id) ON DELETE SET NULL,
    due             date,
    status          text NOT NULL DEFAULT 'open',
    span            int4range NOT NULL
);

CREATE TABLE IF NOT EXISTS docs.decisions (
    id                   text PRIMARY KEY,
    doc_id               text NOT NULL REFERENCES docs.documents (doc_id) ON DELETE CASCADE,
    text                 text NOT NULL,
    decided_by_person_id text REFERENCES docs.people (person_id) ON DELETE SET NULL,
    decided_at           timestamptz,
    span                 int4range NOT NULL
);

CREATE TABLE IF NOT EXISTS docs.chunks (
    chunk_id     text PRIMARY KEY,
    doc_id       text NOT NULL REFERENCES docs.documents (doc_id) ON DELETE CASCADE,
    ord          integer NOT NULL,
    text         text NOT NULL,
    section_path text NOT NULL DEFAULT '',
    char_start   integer NOT NULL,
    char_end     integer NOT NULL,
    speakers     text[] NOT NULL DEFAULT '{}',
    event_at     timestamptz,
    embedding    vector(384) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(text, ''))) STORED
);

CREATE TABLE IF NOT EXISTS docs.doc_mentions (
    doc_id    text NOT NULL REFERENCES docs.documents (doc_id) ON DELETE CASCADE,
    ord       integer NOT NULL,
    text      text NOT NULL,
    span      int4range NOT NULL,
    follow_up boolean NOT NULL DEFAULT false,
    PRIMARY KEY (doc_id, ord)
);

CREATE TABLE IF NOT EXISTS docs.extraction_cache (
    content_hash   text PRIMARY KEY,
    schema_version text NOT NULL,
    model          text NOT NULL,
    payload        jsonb NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now()
);
"""

INDEXES = """
CREATE INDEX IF NOT EXISTS documents_access_item_ids_gin
    ON docs.documents USING gin (access_item_ids);
CREATE INDEX IF NOT EXISTS documents_person_ids_gin ON docs.documents USING gin (person_ids);
CREATE INDEX IF NOT EXISTS documents_topic_ids_gin ON docs.documents USING gin (topic_ids);
CREATE INDEX IF NOT EXISTS documents_entity_ids_gin ON docs.documents USING gin (entity_ids);
CREATE INDEX IF NOT EXISTS documents_attributes_gin
    ON docs.documents USING gin (attributes jsonb_path_ops);
CREATE INDEX IF NOT EXISTS documents_category_event_at ON docs.documents (category, event_at);
CREATE INDEX IF NOT EXISTS documents_sub_type_event_at ON docs.documents (sub_type, event_at);
CREATE INDEX IF NOT EXISTS documents_container_id ON docs.documents (container_id);
CREATE INDEX IF NOT EXISTS documents_owning_team ON docs.documents (owning_team);
CREATE INDEX IF NOT EXISTS documents_session_id ON docs.documents (session_id);
CREATE INDEX IF NOT EXISTS doc_dates_kind_at ON docs.doc_dates (kind, at);
CREATE INDEX IF NOT EXISTS doc_people_person_role ON docs.doc_people (person_id, role);
CREATE INDEX IF NOT EXISTS doc_entities_entity_id ON docs.doc_entities (entity_id);
CREATE INDEX IF NOT EXISTS doc_topics_topic_id ON docs.doc_topics (topic_id);
CREATE INDEX IF NOT EXISTS doc_links_dst ON docs.doc_links (dst_doc_id, type);
CREATE INDEX IF NOT EXISTS action_items_owner_status_due
    ON docs.action_items (owner_person_id, status, due);
CREATE INDEX IF NOT EXISTS action_items_doc_id ON docs.action_items (doc_id);
CREATE INDEX IF NOT EXISTS decisions_doc_id ON docs.decisions (doc_id);
CREATE INDEX IF NOT EXISTS chunks_doc_id_ord ON docs.chunks (doc_id, ord);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON docs.chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON docs.chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_speakers_gin ON docs.chunks USING gin (speakers);
"""

# Children first so foreign keys never block the drop.
DROP_ORDER = (
    "extraction_cache",
    "doc_mentions",
    "chunks",
    "decisions",
    "action_items",
    "doc_links",
    "doc_dates",
    "doc_topics",
    "doc_entities",
    "doc_people",
    "topics",
    "entities",
    "people",
    "documents",
)


def _statements(script: str) -> list[str]:
    return [statement.strip() for statement in script.split(";") if statement.strip()]


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS docs")
    for statement in _statements(TABLES) + _statements(INDEXES):
        op.execute(statement)


def downgrade() -> None:
    for table in DROP_ORDER:
        op.execute(f"DROP TABLE IF EXISTS docs.{table} CASCADE")
