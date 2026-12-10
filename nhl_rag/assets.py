"""The RAG data pipeline as Dagster assets.

    nhl_play_by_play_raw  (R2, from nhldata_integrations_clickhouse)
    marts/fct_standings_daily  (ClickHouse, from nhldata_integrations_clickhouse)
            │
            ▼
    game_documents   raw JSON -> one narrative per game   (skips files whose ETag is unchanged)
            ▼
    game_chunks      narrative -> section chunks          (skips documents already chunked)
            ▼
    game_embeddings  chunks -> vectors in pgvector        (skips chunks whose hash is unchanged)

Every step is incremental and idempotent: re-running with no new data does
no work, and each run's metadata reports how much it skipped.
"""

import os
import time

import dagster as dg

from nhl_rag import db, lake, warehouse
from nhl_rag.chunking import CHUNKER_VERSION, MAX_WORDS, chunk_document
from nhl_rag.embedding import embed_documents
from nhl_rag.narrative import (
    RENDERER_VERSION, content_hash, context_title, render, sections_from_text, team_names_from_text,
)

# Upstream assets owned by the warehouse repo. Declared here so Dagster draws
# the cross-repo lineage; this repo never materializes them.
play_by_play_raw = dg.AssetSpec(
    "nhl_play_by_play_raw",
    group_name="shared_lake",
    description="Raw NHL play-by-play JSON in R2 (nhl/play_by_play/), written by nhldata_integrations_clickhouse.",
)
standings_mart = dg.AssetSpec(
    ["marts", "fct_standings_daily"],
    group_name="shared_warehouse",
    description="Daily team standings in ClickHouse, built by nhldata_integrations_clickhouse.",
)

# Retry transient failures (R2, ClickHouse, Postgres) up to 3 times: after 30s, 60s, then 120s.
RETRY_POLICY = dg.RetryPolicy(max_retries=3, delay=30, backoff=dg.Backoff.EXPONENTIAL)
# Chunks embedded and committed together. A crash loses at most one batch.
EMBED_BATCH = 256


@dg.asset(group_name="rag", deps=[play_by_play_raw, standings_mart], retry_policy=RETRY_POLICY)
def game_documents(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    """One narrative document per finished game, rendered from the lake and
    enriched with each team's record from the warehouse."""
    # Step 1: list every play-by-play file in the lake (cheap: keys and ETags only).
    objects = lake.list_play_by_play()

    with db.connect() as conn:
        # Step 2: decide which files need work by comparing with what's stored.
        known = db.document_versions(conn)
        # Only download files that are new, changed (new ETag), or were
        # rendered by an older renderer version.
        todo = [o for o in objects if known.get(o.key) != (o.etag, RENDERER_VERSION)]
        # Step 3: download those files: (lake object, play-by-play JSON, pulled_at).
        games = [(o, *lake.read_json(o.key)) for o in todo]

        # Step 4: fetch both teams' records for every game date, in one query.
        try:
            standings = warehouse.standings_on([pbp["gameDate"] for _, pbp, _ in games])
        except Exception as exc:  # warehouse down: still render, just without records
            context.log.warning(f"Standings unavailable, rendering without records: {exc}")
            standings = {}

        # Step 5: render each game into a narrative and upsert it.
        text_changed = 0
        for obj, pbp, pulled_at in games:
            teams = (pbp["awayTeam"]["abbrev"], pbp["homeTeam"]["abbrev"])
            game_standings = {
                t: standings[(pbp["gameDate"], t)] for t in teams if (pbp["gameDate"], t) in standings
            }
            text, _ = render(pbp, game_standings)
            text_changed += db.upsert_document(conn, {
                "doc_id": f"game_{pbp['id']}",
                "game_id": pbp["id"],
                "game_date": pbp["gameDate"],
                "away_team": teams[0],
                "home_team": teams[1],
                "source_key": obj.key,
                "source_etag": obj.etag,
                "pulled_at": pulled_at,
                "renderer_version": RENDERER_VERSION,
                "content_hash": content_hash(text),
                "text": text,
            })

        # Step 6: remove documents whose file is no longer in the lake.
        deleted = db.delete_documents_not_in(conn, {o.key for o in objects})
        conn.commit()

    context.log.info(f"{len(objects)} files in lake, {len(todo)} new/changed, {text_changed} documents changed")
    return dg.MaterializeResult(metadata={
        "files_in_lake": len(objects),
        "files_skipped_unchanged": len(objects) - len(todo),
        "files_processed": len(todo),
        "documents_text_changed": text_changed,
        "documents_deleted": deleted,
        "games_with_standings": sum(
            1 for _, pbp, _ in games
            if (pbp["gameDate"], pbp["homeTeam"]["abbrev"]) in standings
        ),
        "renderer_version": RENDERER_VERSION,
    })


@dg.asset(group_name="rag", deps=[game_documents])
def game_chunks(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    """Section-aware chunks with a context header on each."""
    totals = {"changed": 0, "unchanged": 0, "deleted": 0}
    with db.connect() as conn:
        # Only documents that are new, changed, or chunked by an older chunker.
        docs = db.documents_needing_chunks(conn, CHUNKER_VERSION)
        # Rebuild sections from the stored text, chunk them, and sync the chunks table.
        for doc_id, text, away, home, game_date in docs:
            header = context_title(away, home, game_date, *team_names_from_text(text, away, home))
            chunks = chunk_document(doc_id, header, sections_from_text(text))
            for k, v in db.replace_chunks(conn, doc_id, chunks).items():
                totals[k] += v
        conn.commit()

    context.log.info(f"Chunked {len(docs)} documents: {totals}")
    return dg.MaterializeResult(metadata={
        "documents_chunked": len(docs),
        "chunks_changed": totals["changed"],
        "chunks_unchanged": totals["unchanged"],
        "chunks_deleted": totals["deleted"],
        "chunker_version": CHUNKER_VERSION,
    })


def embed_pending(conn, index_name: str, model_name: str, log) -> dict:
    """Embed every chunk the index is missing or has a stale vector for."""
    pending = db.pending_chunks(conn, index_name)
    started = time.monotonic()
    for i in range(0, len(pending), EMBED_BATCH):
        batch = pending[i : i + EMBED_BATCH]
        vectors = embed_documents(model_name, [text for _, text, _ in batch])
        db.upsert_embeddings(conn, index_name, [(cid, h, v) for (cid, _, h), v in zip(batch, vectors)])
        conn.commit()  # commit per batch: a crash mid-run keeps finished batches
        log.info(f"{index_name}: embedded {min(i + EMBED_BATCH, len(pending))}/{len(pending)}")
    return {"embedded": len(pending), "seconds": round(time.monotonic() - started, 1)}


@dg.asset(group_name="rag", deps=[game_chunks])
def game_embeddings(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    """Vectors for every chunk, in the active index (and in any index being built)."""
    with db.connect() as conn:
        # Step 1: find the active index, or create the first one on the very first run.
        active = db.get_index(conn, "active")
        bootstrap = active is None
        if bootstrap:  # first run: build and activate the first index
            model = os.environ.get("EMBEDDING_MODEL", "bge-small-en-v1.5")
            active = (db.create_index(conn, model), model)
            conn.commit()

        # Step 2: embed only the chunks that are new or changed.
        index_name, model_name = active
        result = embed_pending(conn, index_name, model_name, context.log)
        coverage = db.index_coverage(conn, index_name)
        if bootstrap:
            db.activate_index(conn, index_name)

        # Keep a reindex in progress caught up, so it is complete when it's switched to.
        building = db.get_index(conn, "building")
        if building:
            embed_pending(conn, *building, context.log)
        conn.commit()

    return dg.MaterializeResult(metadata={
        "active_index": index_name,
        "embedding_model": model_name,
        "chunks_embedded": result["embedded"],
        "chunks_skipped_unchanged": coverage["chunks"] - result["embedded"],
        "embed_seconds": result["seconds"],
        "total_chunks": coverage["chunks"],
    })


# ---------- data quality checks ----------

@dg.asset_check(asset=game_chunks, description="No empty chunks; none over the model's size budget.")
def chunks_are_well_formed() -> dg.AssetCheckResult:
    """Fails if any chunk is blank, any chunk is over MAX_WORDS, or any document has no chunks."""
    with db.connect() as conn:
        empty, oversized, docs_without_chunks = conn.execute(
            """
            select
                (select count(*) from chunks where length(trim(text)) = 0),
                (select count(*) from chunks where word_count > %s),
                (select count(*) from documents d
                 where not exists (select 1 from chunks c where c.doc_id = d.doc_id))
            """,
            (MAX_WORDS,),
        ).fetchone()
    return dg.AssetCheckResult(
        passed=empty == 0 and oversized == 0 and docs_without_chunks == 0,
        metadata={"empty": empty, "oversized": oversized, "documents_without_chunks": docs_without_chunks},
    )


@dg.asset_check(asset=game_embeddings, description="Active index has a current vector for every chunk.")
def active_index_is_complete() -> dg.AssetCheckResult:
    """Fails if any chunk has no vector in the active index, or a vector from older text."""
    with db.connect() as conn:
        active = db.get_index(conn, "active")
        if active is None:
            return dg.AssetCheckResult(passed=False, metadata={"error": "no active index"})
        coverage = db.index_coverage(conn, active[0])
    return dg.AssetCheckResult(
        passed=coverage["missing"] == 0 and coverage["stale"] == 0,
        metadata={"index": active[0], **coverage},
    )


# ---------- re-embedding with a new model (zero downtime) ----------

class ReindexConfig(dg.Config):
    """Run config for reindex_job: which model to build the new index with."""

    model_name: str  # a key of nhl_rag.embedding.MODELS, e.g. "bge-base-en-v1.5"


@dg.op(retry_policy=RETRY_POLICY)
def build_and_switch_index(context: dg.OpExecutionContext, config: ReindexConfig) -> None:
    """Build a new index with another model while the current one keeps
    serving, verify it covers every chunk, then switch search to it."""
    with db.connect() as conn:
        # Step 1: reuse an unfinished index for this model, or start a new one.
        building = db.get_index(conn, "building")
        if building and building[1] == config.model_name:
            index_name = building[0]  # resume an interrupted reindex
        else:
            index_name = db.create_index(conn, config.model_name)
            conn.commit()

        # Step 2: embed every chunk. The current index keeps serving search meanwhile.
        result = embed_pending(conn, index_name, config.model_name, context.log)
        # Step 3: only switch if the new index covers every chunk with current vectors.
        coverage = db.index_coverage(conn, index_name)
        if coverage["missing"] or coverage["stale"]:
            raise dg.Failure(f"{index_name} incomplete, not switching: {coverage}")
        # Step 4: switch search to the new index and retire the old one, in one transaction.
        previous = db.get_index(conn, "active")
        db.activate_index(conn, index_name)
        conn.commit()

    context.add_output_metadata({
        "new_index": index_name,
        "previous_index": previous[0] if previous else None,
        "chunks_embedded": result["embedded"],
        "embed_seconds": result["seconds"],
    })
