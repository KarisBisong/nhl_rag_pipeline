-- Vector store schema. Runs automatically the first time the pgvector
-- container starts; safe to re-run (everything is IF NOT EXISTS).
--
--   documents          one narrative per game, rendered from raw play-by-play
--   chunks             retrieval units cut from each document
--   embedding_indexes  registry of embedding indexes (one table each); exactly one is active
--   emb_<model>_<ts>   per-index vector tables, created by the pipeline (nhl_rag/db.py)

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id            text PRIMARY KEY,          -- game_<game_id>
    game_id           bigint      NOT NULL,
    game_date         date        NOT NULL,
    away_team         text        NOT NULL,      -- abbreviation, e.g. VGK
    home_team         text        NOT NULL,
    -- lineage back to the lake
    source_key        text        NOT NULL,      -- R2 key of the play-by-play file
    source_etag       text        NOT NULL,      -- R2 ETag; a new ETag means the file changed
    pulled_at         timestamptz,               -- from the R2 object's metadata
    -- change detection
    renderer_version  text        NOT NULL,
    content_hash      text        NOT NULL,      -- sha256 of text
    text              text        NOT NULL,
    updated_at        timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id          text PRIMARY KEY,          -- <doc_id>:<section>:<part>, stable across re-chunks
    doc_id            text        NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    chunk_index       int         NOT NULL,
    section           text        NOT NULL,      -- summary, period_1, overtime, ...
    text              text        NOT NULL,
    content_hash      text        NOT NULL,      -- sha256 of text; drives re-embedding
    word_count        int         NOT NULL,
    chunker_version   text        NOT NULL,
    updated_at        timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chunks_doc_id_idx ON chunks (doc_id);

CREATE TABLE IF NOT EXISTS embedding_indexes (
    index_name        text PRIMARY KEY,          -- table name, e.g. emb_bge_small_en_v1_5_20261210t1400
    model_name        text        NOT NULL,
    dim               int         NOT NULL,
    status            text        NOT NULL CHECK (status IN ('building', 'active', 'retired')),
    created_at        timestamptz NOT NULL DEFAULT now(),
    activated_at      timestamptz
);
-- At most one active index at a time.
CREATE UNIQUE INDEX IF NOT EXISTS embedding_indexes_one_active
    ON embedding_indexes (status) WHERE status = 'active';
