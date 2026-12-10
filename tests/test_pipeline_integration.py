"""End-to-end run of the pipeline against a real Postgres + pgvector.

The lake (R2), warehouse (ClickHouse) and embedding model are faked, so the
test checks this repo's logic: incremental skips, change detection, index
versioning and switchover, deletes, search.

Runs only when PG_DSN_TEST points at an empty database that has sql/schema.sql
applied, e.g. the compose container:
    PG_DSN_TEST=postgresql://rag:change-me@localhost:5433/rag pytest
"""

import copy
import hashlib
import json
import os
from pathlib import Path

import dagster as dg
import pytest

from nhl_rag import assets, db
from nhl_rag.lake import LakeObject

pytestmark = pytest.mark.skipif(not os.environ.get("PG_DSN_TEST"), reason="PG_DSN_TEST not set")

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "play_by_play_2026020486.json").read_text())
KEY = "nhl/play_by_play/season=20262027/2026020486.json"


def fake_embed(model_name, texts):
    """Deterministic 384-dim unit vectors from the text's hash."""
    out = []
    for t in texts:
        raw = hashlib.sha256((model_name + t).encode()).digest() * 12  # 384 bytes
        v = [b / 255 - 0.5 for b in raw[:384]]
        norm = sum(x * x for x in v) ** 0.5
        out.append([x / norm for x in v])
    return out


class FakeLake:
    """In-memory stand-in for the R2 lake. The ETag is an MD5 of the content, like S3's."""

    def __init__(self):
        self.files = {}  # key -> (etag, json)

    def put(self, key, data):
        """Add or overwrite a file (a changed file gets a new ETag)."""
        self.files[key] = (hashlib.md5(json.dumps(data, sort_keys=True).encode()).hexdigest(), data)

    def list_play_by_play(self):
        return [LakeObject(k, etag) for k, (etag, _) in self.files.items()]

    def read_json(self, key):
        return copy.deepcopy(self.files[key][1]), "2026-12-09T11:00:05+00:00"


@pytest.fixture
def lake(monkeypatch):
    """Empty the test database, then swap the lake, warehouse and model for fakes."""
    os.environ["PG_DSN"] = os.environ["PG_DSN_TEST"]
    with db.connect() as conn:  # start from an empty store
        for (name,) in conn.execute("select index_name from embedding_indexes").fetchall():
            conn.execute(f'drop table if exists "{name}"')
        conn.execute("truncate embedding_indexes, chunks, documents cascade")
        conn.commit()
    fake = FakeLake()
    monkeypatch.setattr(assets.lake, "list_play_by_play", fake.list_play_by_play)
    monkeypatch.setattr(assets.lake, "read_json", fake.read_json)
    monkeypatch.setattr(assets.warehouse, "standings_on", lambda dates: {
        ("2026-12-08", "VGK"): {"record": "18-8-3", "points": 39, "division_name": "Pacific",
                                "division_rank": 2, "last_10_record": "6-3-1", "streak": "W2"},
    })
    monkeypatch.setattr(assets, "embed_documents", fake_embed)
    monkeypatch.setenv("EMBEDDING_MODEL", "bge-small-en-v1.5")
    return fake


def run_pipeline():
    """Run the three assets in order and return each one's metadata."""
    ctx = dg.build_asset_context()
    docs = assets.game_documents(ctx).metadata
    chunks = assets.game_chunks(ctx).metadata
    emb = assets.game_embeddings(ctx).metadata
    return docs, chunks, emb


def test_pipeline_end_to_end(lake):
    """First run, no-op re-run, a correction, search, reindex, and a deletion, in sequence."""
    lake.put(KEY, FIXTURE)

    # 1. First run: everything is new.
    docs, chunks, emb = run_pipeline()
    assert docs["files_processed"] == 1 and docs["documents_text_changed"] == 1
    assert docs["games_with_standings"] == 0  # standings exist for VGK only, not MTL (home)
    assert chunks["chunks_changed"] == 5
    assert emb["chunks_embedded"] == 5
    first_index = emb["active_index"]
    assert assets.active_index_is_complete().passed
    assert assets.chunks_are_well_formed().passed

    # 2. Re-run with nothing new: no work at any step.
    docs, chunks, emb = run_pipeline()
    assert docs["files_processed"] == 0 and docs["files_skipped_unchanged"] == 1
    assert chunks["documents_chunked"] == 0
    assert emb["chunks_embedded"] == 0 and emb["chunks_skipped_unchanged"] == 5

    # 3. NHL corrects a period-2 goal (adds an assist): only that chunk is re-embedded.
    corrected = copy.deepcopy(FIXTURE)
    next(p for p in corrected["plays"] if p["eventId"] == 7)["details"]["assist2PlayerId"] = 2
    lake.put(KEY, corrected)
    docs, chunks, emb = run_pipeline()
    assert docs["files_processed"] == 1 and docs["documents_text_changed"] == 1
    assert chunks["chunks_changed"] == 1 and chunks["chunks_unchanged"] == 4
    assert emb["chunks_embedded"] == 1

    # 4. Search returns the chunk with lineage back to the lake file.
    with db.connect() as conn:
        target = conn.execute("select text from chunks where chunk_id = 'game_2026020486:period_2:0'").fetchone()[0]
        hits = db.search(conn, first_index, fake_embed("bge-small-en-v1.5", [target])[0], k=3)
    assert hits[0]["chunk_id"] == "game_2026020486:period_2:0"
    assert "assisted by Shea Theodore and Mark Stone" in hits[0]["text"]
    assert hits[0]["source_key"] == KEY and hits[0]["score"] > 0.99

    # 5. Reindex with another model: new index goes active, old one is retired.
    from nhl_rag.definitions import reindex_job

    out = reindex_job.execute_in_process(
        run_config={"ops": {"build_and_switch_index": {"config": {"model_name": "all-MiniLM-L6-v2"}}}}
    )
    assert out.success
    with db.connect() as conn:
        statuses = dict(conn.execute("select index_name, status from embedding_indexes").fetchall())
        new_index = db.get_index(conn, "active")
    assert statuses[first_index] == "retired"
    assert new_index[1] == "all-MiniLM-L6-v2" and new_index[0] != first_index
    assert assets.active_index_is_complete().passed

    # 6. File removed from the lake: document, chunks and vectors are all removed.
    lake.files.clear()
    docs, _, emb = run_pipeline()
    assert docs["documents_deleted"] == 1
    assert emb["total_chunks"] == 0
    with db.connect() as conn:
        assert db.index_coverage(conn, new_index[0])["embedded"] == 0
