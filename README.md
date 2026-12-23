# NHL RAG Pipeline

A **retrieval data pipeline** that turns raw NHL play-by-play data into a searchable vector index. It covers the AI data engineering side of RAG (retrieval-augmented generation): ingestion, chunking, embedding, versioning, freshness, data quality and evals.

![Animated NHL RAG pipeline](docs/nhl-rag-pipeline.svg)

It is built on top of [nhldata_integrations_clickhouse](https://github.com/KarisBisong/nhldata_integrations_clickhouse), which owns extraction. This repo never calls the NHL API: it reads the raw files that pipeline lands in the shared R2 lake and the standings it models in the ClickHouse warehouse.

```mermaid
flowchart LR
    subgraph WH["nhldata_integrations_clickhouse"]
        API["NHL API"] --> R2[("R2 lake<br/>nhl/play_by_play/")]
        R2 --> CH[("ClickHouse<br/>marts.fct_standings_daily")]
    end
    subgraph RAG["nhl_rag_pipeline (this repo)"]
        D["game_documents<br/>JSON → narrative"] --> C["game_chunks<br/>section chunks"]
        C --> E["game_embeddings<br/>bge-small, local"]
        E --> PG[("Postgres + pgvector<br/>versioned indexes")]
        PG --> S["/search API"]
        PG --> EV["evals<br/>hit@k, MRR"]
    end
    R2 --> D
    CH -->|"records entering<br/>the game"| D
```

## What it demonstrates

| Concept | How it's done here |
|---|---|
| **Unstructured data from structured sources** | Each game's play-by-play JSON is rendered into a readable narrative (summary, each period, overtime), enriched with both teams' records from the warehouse. Rendering is deterministic, so text only changes when the data does. |
| **Incremental at every step** | `game_documents` only downloads lake files whose **ETag** changed. `game_chunks` only re-chunks changed documents. `game_embeddings` only embeds chunks whose **content hash** changed. A re-run with no new data does no work. |
| **Structure-aware chunking** | One chunk per game section, split at line boundaries if over 250 words. Each chunk starts with a **context header** (`Vegas Golden Knights (VGK) at Montréal Canadiens (MTL), December 8, 2026 (2026-12-08) - Period 2`) so it still makes sense once retrieved on its own. |
| **Stable chunk IDs** | IDs come from section, not position (`game_2026020486:period_2:0`). A scoring correction in period 2 re-embeds 1 chunk, not the whole game. |
| **Versioned indexes, zero-downtime re-embed** | Each embedding model gets its own index table. `reindex_job` builds a new one while the old one keeps serving, checks it covers every chunk, then switches in one transaction. |
| **Sync with the source** | A file removed from the lake removes its document, chunks and vectors (`ON DELETE CASCADE`). Renderer/chunker version bumps re-process everything affected. |
| **Lineage** | Every search result carries its game, the R2 key of the raw file and when it was pulled. In Dagster, the graph runs across both repos: `nhl_play_by_play_raw` → `game_documents` → `game_chunks` → `game_embeddings`. |
| **Data quality checks** | Dagster asset checks: no empty or oversized chunks, every document chunked, active index has a current vector for every chunk. |
| **Retrieval evals** | Questions generated from raw ground truth (not from the rendered text), scored as hit@1, hit@5, game@5 and MRR, saved per index for comparison. |

## Stack

| Layer | Tool |
|---|---|
| Orchestration | Dagster (schedule, asset checks, cross-repo lineage) |
| Lake / warehouse (shared) | Cloudflare R2, ClickHouse |
| Embeddings | `BAAI/bge-small-en-v1.5` via sentence-transformers, run locally (no API key, no cost) |
| Vector store | Postgres 17 + pgvector, HNSW index, cosine distance |
| Serving | FastAPI |
| Tests | pytest, including an end-to-end run against real pgvector |

## How it runs

The warehouse repo runs at **6:00** Toronto time and lands last night's play-by-play. This repo's `rag_daily_job` runs at **6:30**:

1. **`game_documents`**: lists `nhl/play_by_play/` in R2, downloads only new or changed files, renders each game, upserts documents. Removes documents whose file is gone.
2. **`game_chunks`**: re-chunks documents that changed. Chunks whose text didn't change keep their hash.
3. **`game_embeddings`**: embeds chunks missing from the active index or whose hash changed. On the first run it creates and activates the first index.

Each run's metadata in Dagster shows what was processed and skipped (`files_skipped_unchanged`, `chunks_skipped_unchanged`, `embed_seconds`, ...).

### Switching embedding models

```
dagster job execute -m nhl_rag.definitions -j reindex_job \
  -c <(echo 'ops: {build_and_switch_index: {config: {model_name: bge-base-en-v1.5}}}')
```

Or launch `reindex_job` from the Dagster UI Launchpad with the same config. It builds `emb_bge_base_en_v1_5_<timestamp>` while search keeps using the current index, verifies 100% coverage, then makes it active and retires the old one. Run the eval before and after to compare. Models available: see `MODELS` in `nhl_rag/embedding.py`.

## Vector store schema

| Table | Grain | Key columns |
|---|---|---|
| `documents` | one per game | `source_key`, `source_etag`, `pulled_at` (lineage); `renderer_version`, `content_hash` (change detection) |
| `chunks` | one per game section (or part) | `chunk_id` = `<doc_id>:<section>:<part>`, `content_hash`, `word_count`, `chunker_version` |
| `embedding_indexes` | one per index | `model_name`, `dim`, `status` (`building` / `active` / `retired`); at most one active |
| `emb_<model>_<timestamp>` | one per chunk | `chunk_hash` (hash at embed time; mismatch = stale), `embedding vector(dim)` with HNSW |

## Running it locally

**Requirements:** Docker, Python 3.12, and the warehouse repo set up and running (same R2 bucket; ClickHouse up for standings). The first run downloads the embedding model (~130 MB).

**1. In the warehouse repo, land some games** (the daily job pulls yesterday; backfill a few dates from the Dagster UI by materializing `nhl_play_by_play_raw` with config `game_date: "2026-12-08"`).

**2. Configure.** Copy `.env.example` to `.env` and set the Postgres password. R2 and ClickHouse credentials are read from the warehouse repo's `.env` (`../nhldata_integrations_clickhouse/.env`), so they live in one place.

**3. Start pgvector** (port 5433, so it doesn't clash with the warehouse repo's Postgres). The schema is applied on first start.
```
docker compose up -d
```

**4. Install.**
```
python3.12 -m venv .venv && source .venv/bin/activate
```
```
pip install -r requirements.txt
```

**5. Run the pipeline:** open http://localhost:3000 and materialize the `rag` group (or wait for the 6:30 schedule).
```
dagster dev -m nhl_rag.definitions -p 3001
```
(Port 3001 so it can run alongside the warehouse repo's Dagster on 3000.)

**6. Search.**
```
uvicorn nhl_rag.api:app --reload
```
```
curl "localhost:8000/search?q=who+scored+the+overtime+winner+for+montreal&k=3"
```

**7. Evaluate retrieval.**
```
python -m evals.build_eval_set --games 40
```
```
python -m evals.run_eval
```

**Tests:**
```
pytest                                   # unit tests
PG_DSN_TEST=postgresql://rag:<pw>@localhost:5433/rag pytest   # + end-to-end against pgvector (use an empty database)
```

## Project structure

```
nhl_rag_pipeline/
├── compose.yaml              # pgvector container (port 5433)
├── requirements.txt          # pinned dependencies
├── sql/schema.sql            # documents, chunks, embedding_indexes
├── nhl_rag/
│   ├── definitions.py        # Dagster entry point: jobs, schedule, checks
│   ├── assets.py             # game_documents → game_chunks → game_embeddings, checks, reindex op
│   ├── narrative.py          # play-by-play JSON → narrative text (RENDERER_VERSION)
│   ├── chunking.py           # section-aware chunker (CHUNKER_VERSION)
│   ├── embedding.py          # local models registry
│   ├── db.py                 # pgvector access, index versioning, search
│   ├── lake.py               # R2 reads (shared lake)
│   ├── warehouse.py          # ClickHouse reads (shared warehouse)
│   └── api.py                # FastAPI /search, /health
├── evals/
│   ├── build_eval_set.py     # questions from raw ground truth
│   └── run_eval.py           # hit@1, hit@5, game@5, MRR per index
└── tests/
    ├── test_narrative_and_chunking.py
    └── test_pipeline_integration.py
```

## Results

First run, December 2026: 39 games (2026-12-04 to 2026-12-09), 165 chunks, 122 eval questions (`evals/eval_set.jsonl`), model `bge-small-en-v1.5`.

### Retrieval

| Chunker | Context header | hit@1 | hit@5 | game@5 | MRR |
|---|---|---|---|---|---|
| v1 | `OTT at MTL, 2026-12-06 - Period 3` | 32% | 38% | 99% | 0.34 |
| v2 | `Ottawa Senators (OTT) at Montréal Canadiens (MTL), December 6, 2026 (2026-12-06) - Period 3` | 44% | **100%** | 100% | 0.65 |

By question type (hit@5, v1 → v2): who won 100% → 100%, first goal 5% → 100%, penalty 15% → 100%, overtime winner 0% → 100%.

**What changed:** with v1, search almost always found the right game (game@5 99%) but returned its summary instead of the period holding the answer. Questions name teams in full ("the Senators at the Canadiens on December 6, 2026"), and only the summary chunk contained full names. Putting full names and a written-out date in every chunk's header fixed it.

**What's left:** hit@1 is 44% because every period chunk of a game now shares the same header, so they score alike. Re-ranking (see roadmap) is the next lever.

### Incremental processing

| Change | Documents re-rendered | Text changed | Chunks re-embedded |
|---|---|---|---|
| First run | 39 | 39 | 165 of 165 |
| Re-run, no new data | 0 | 0 | 0 |
| Renderer v2 (shootout bug fix) | 39 | 2 | **2 of 165** |
| Chunker v2 (new headers) | 0 | 0 | 165 of 165 (every header changed) |

The renderer v2 fix: shootout sections said "No goals or penalties" right above the shootout goal. Only the two shootout games' text changed, so only their two shootout chunks were re-embedded.

### Data coverage

14 of the 39 games have team records in their documents: the warehouse has standings for 2026-12-04 and 2026-12-08 only. The other games render without records, as designed.

## Roadmap

- [x] **Chunker v2:** full team names and a spelled-out date in the context header. hit@5 went from 38% to 100% (see Results).
- [ ] **Hybrid search:** combine pgvector with Postgres full-text search (BM25-style) and compare on the eval set.
- [ ] **Metadata filtering:** extract team and date from the question and filter before vector search.
- [ ] **Re-ranking:** a cross-encoder over the top 20 results.
- [ ] **Answer generation:** an LLM answers from the retrieved chunks with citations to `chunk_id`.
- [ ] **Freshness metric:** minutes from file landing in R2 to searchable.
