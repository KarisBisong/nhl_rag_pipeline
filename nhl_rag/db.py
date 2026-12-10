"""Vector store access (Postgres + pgvector).

Embedding indexes are versioned: each one is its own table, listed in
embedding_indexes, and exactly one is 'active' (the one search reads).
A new model is built into a new 'building' table while the old index keeps
serving; when it covers every chunk, activate_index() swaps them in one
transaction. That is the zero-downtime re-embed.
"""

import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from nhl_rag.embedding import MODELS


@contextmanager
def connect():
    """Open a Postgres connection with pgvector types registered.

    Use it as `with db.connect() as conn:`. Callers commit; the connection
    closes when the block ends.
    """
    with psycopg.connect(os.environ["PG_DSN"]) as conn:
        register_vector(conn)
        yield conn


# ---------- documents and chunks ----------

def document_versions(conn) -> dict[str, tuple[str, str]]:
    """source_key -> (source_etag, renderer_version) for every stored document."""
    rows = conn.execute("select source_key, source_etag, renderer_version from documents").fetchall()
    return {key: (etag, version) for key, etag, version in rows}


def upsert_document(conn, doc: dict) -> bool:
    """Insert or update a document. Returns True if its text changed."""
    # Read the old hash first, to report whether the text actually changed.
    row = conn.execute(
        "select content_hash from documents where doc_id = %s", (doc["doc_id"],)
    ).fetchone()
    conn.execute(
        """
        insert into documents (doc_id, game_id, game_date, away_team, home_team, source_key,
                               source_etag, pulled_at, renderer_version, content_hash, text)
        values (%(doc_id)s, %(game_id)s, %(game_date)s, %(away_team)s, %(home_team)s, %(source_key)s,
                %(source_etag)s, %(pulled_at)s, %(renderer_version)s, %(content_hash)s, %(text)s)
        on conflict (doc_id) do update set
            source_key = excluded.source_key, source_etag = excluded.source_etag,
            pulled_at = excluded.pulled_at, renderer_version = excluded.renderer_version,
            content_hash = excluded.content_hash, text = excluded.text, updated_at = now()
        """,
        doc,
    )
    return row is None or row[0] != doc["content_hash"]


def delete_documents_not_in(conn, source_keys: set[str]) -> int:
    """Remove documents whose source file is gone from the lake. Chunks and
    embeddings go with them (ON DELETE CASCADE)."""
    rows = conn.execute("select doc_id, source_key from documents").fetchall()
    gone = [doc_id for doc_id, key in rows if key not in source_keys]
    if gone:
        conn.execute("delete from documents where doc_id = any(%s)", (gone,))
    return len(gone)


def documents_needing_chunks(conn, chunker_version: str) -> list[tuple]:
    """(doc_id, text, away_team, home_team, game_date) for documents with no
    chunks, chunks from an older chunker version, or chunks older than the document."""
    return conn.execute(
        """
        select d.doc_id, d.text, d.away_team, d.home_team, d.game_date
        from documents d
        where not exists (
            select 1 from chunks c
            where c.doc_id = d.doc_id
              and c.chunker_version = %s
              and c.updated_at >= d.updated_at
        )
        """,
        (chunker_version,),
    ).fetchall()


def replace_chunks(conn, doc_id: str, chunks: list[dict]) -> dict[str, int]:
    """Make the doc's chunks exactly `chunks`. Unchanged chunks keep their
    content_hash, so their embeddings stay valid and are not recomputed."""
    # Current chunks of this document: chunk_id -> content_hash.
    existing = dict(
        conn.execute("select chunk_id, content_hash from chunks where doc_id = %s", (doc_id,)).fetchall()
    )
    # Delete chunks that no longer exist (e.g. a section got shorter and lost a part).
    new_ids = {c["chunk_id"] for c in chunks}
    stale = [cid for cid in existing if cid not in new_ids]
    if stale:
        conn.execute("delete from chunks where chunk_id = any(%s)", (stale,))
    # Upsert every chunk, counting the ones whose text is new or different.
    changed = 0
    for c in chunks:
        if existing.get(c["chunk_id"]) != c["content_hash"]:
            changed += 1
        conn.execute(
            """
            insert into chunks (chunk_id, doc_id, chunk_index, section, text,
                                content_hash, word_count, chunker_version)
            values (%(chunk_id)s, %(doc_id)s, %(chunk_index)s, %(section)s, %(text)s,
                    %(content_hash)s, %(word_count)s, %(chunker_version)s)
            on conflict (chunk_id) do update set
                section = excluded.section, text = excluded.text, content_hash = excluded.content_hash,
                word_count = excluded.word_count, chunker_version = excluded.chunker_version,
                updated_at = now()
            """,
            {**c, "doc_id": doc_id},
        )
    return {"changed": changed, "unchanged": len(chunks) - changed, "deleted": len(stale)}


# ---------- embedding indexes ----------

def _safe_ident(name: str) -> sql.Identifier:
    """Index names become table names in SQL, so only allow the emb_<letters/digits/_> pattern."""
    if not re.fullmatch(r"emb_[a-z0-9_]+", name):
        raise ValueError(f"Bad index name: {name}")
    return sql.Identifier(name)


def new_index_name(model_name: str) -> str:
    """Table name for a new index: emb_<model>_<UTC timestamp>, e.g. emb_bge_small_en_v1_5_20261210t140000."""
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    return f"emb_{slug}_{datetime.now(timezone.utc):%Y%m%dt%H%M%S}"


def create_index(conn, model_name: str) -> str:
    """Create an empty 'building' index for a model and return its table name."""
    name = new_index_name(model_name)
    dim = MODELS[model_name].dim
    ident = _safe_ident(name)
    # The vector table: one row per chunk.
    conn.execute(
        sql.SQL(
            """
            create table {t} (
                chunk_id    text PRIMARY KEY REFERENCES chunks (chunk_id) ON DELETE CASCADE,
                chunk_hash  text        NOT NULL,   -- chunks.content_hash at embed time
                embedding   vector({dim}) NOT NULL,
                embedded_at timestamptz NOT NULL DEFAULT now()
            )
            """
        ).format(t=ident, dim=sql.Literal(dim))
    )
    # HNSW index for fast approximate nearest-neighbour search by cosine distance.
    conn.execute(
        sql.SQL("create index {i} on {t} using hnsw (embedding vector_cosine_ops)").format(
            i=sql.Identifier(f"{name}_hnsw"), t=ident
        )
    )
    # Register it as 'building': search won't use it until it is activated.
    conn.execute(
        "insert into embedding_indexes (index_name, model_name, dim, status) values (%s, %s, %s, 'building')",
        (name, model_name, dim),
    )
    return name


def get_index(conn, status: str) -> tuple[str, str] | None:
    """(index_name, model_name) of the newest index with this status, if any."""
    return conn.execute(
        "select index_name, model_name from embedding_indexes where status = %s order by created_at desc limit 1",
        (status,),
    ).fetchone()


def pending_chunks(conn, index_name: str) -> list[tuple[str, str, str]]:
    """(chunk_id, text, content_hash) for chunks missing from the index or
    whose text changed since they were embedded."""
    return conn.execute(
        sql.SQL(
            """
            select c.chunk_id, c.text, c.content_hash
            from chunks c
            left join {t} e on e.chunk_id = c.chunk_id
            where e.chunk_id is null or e.chunk_hash <> c.content_hash
            order by c.chunk_id
            """
        ).format(t=_safe_ident(index_name))
    ).fetchall()


def upsert_embeddings(conn, index_name: str, rows: list[tuple[str, str, list[float]]]) -> None:
    """Write (chunk_id, chunk_hash, vector) rows into an index, replacing old vectors."""
    import numpy as np

    with conn.cursor() as cur:
        cur.executemany(
            sql.SQL(
                """
                insert into {t} (chunk_id, chunk_hash, embedding) values (%s, %s, %s)
                on conflict (chunk_id) do update set
                    chunk_hash = excluded.chunk_hash, embedding = excluded.embedding, embedded_at = now()
                """
            ).format(t=_safe_ident(index_name)),
            [(cid, h, np.array(v, dtype=np.float32)) for cid, h, v in rows],
        )


def index_coverage(conn, index_name: str) -> dict[str, int]:
    """How many chunks the index covers, misses, or has stale vectors for."""
    total, embedded, stale = conn.execute(
        sql.SQL(
            """
            select count(*),
                   count(e.chunk_id),
                   count(*) filter (where e.chunk_id is not null and e.chunk_hash <> c.content_hash)
            from chunks c left join {t} e on e.chunk_id = c.chunk_id
            """
        ).format(t=_safe_ident(index_name))
    ).fetchone()
    return {"chunks": total, "embedded": embedded, "missing": total - embedded, "stale": stale}


def activate_index(conn, index_name: str) -> None:
    """Make index_name the one search reads, retiring the previous one, atomically."""
    with conn.transaction():
        conn.execute(
            "update embedding_indexes set status = 'retired' where status = 'active' and index_name <> %s",
            (index_name,),
        )
        conn.execute(
            "update embedding_indexes set status = 'active', activated_at = now() where index_name = %s",
            (index_name,),
        )


# ---------- search ----------

def search(conn, index_name: str, query_vector: list[float], k: int) -> list[dict]:
    """The k chunks closest to the query vector, with their game and lake lineage.

    `<=>` is pgvector's cosine distance, so score = 1 - distance
    (1.0 means identical direction).
    """
    import numpy as np

    rows = conn.execute(
        sql.SQL(
            """
            select c.chunk_id, c.section, c.text,
                   1 - (e.embedding <=> %(q)s) as score,
                   d.doc_id, d.game_id, d.game_date, d.away_team, d.home_team,
                   d.source_key, d.pulled_at
            from {t} e
            join chunks c on c.chunk_id = e.chunk_id
            join documents d on d.doc_id = c.doc_id
            order by e.embedding <=> %(q)s
            limit %(k)s
            """
        ).format(t=_safe_ident(index_name)),
        {"q": np.array(query_vector, dtype=np.float32), "k": k},
    ).fetchall()
    cols = ["chunk_id", "section", "text", "score", "doc_id", "game_id", "game_date",
            "away_team", "home_team", "source_key", "pulled_at"]
    return [dict(zip(cols, r)) for r in rows]
