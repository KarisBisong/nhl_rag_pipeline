"""Thin search API over the active embedding index.

    uvicorn nhl_rag.api:app --reload
    curl "localhost:8000/search?q=who+scored+in+overtime+for+montreal&k=3"

Returns the matching chunks plus lineage (game, lake file, pull time) so any
answer built on them can be traced back to the raw data.
"""

from fastapi import FastAPI, HTTPException, Query

from nhl_rag import db
from nhl_rag.embedding import embed_query

# The web app; uvicorn serves it.
app = FastAPI(title="NHL RAG search")


def run_search(q: str, k: int) -> dict:
    """Embed the question with the active index's model and return the top k chunks."""
    with db.connect() as conn:
        active = db.get_index(conn, "active")
        if active is None:
            raise HTTPException(503, "No active index yet. Run rag_daily_job first.")
        index_name, model_name = active
        hits = db.search(conn, index_name, embed_query(model_name, q), k)
    return {"query": q, "index": index_name, "model": model_name, "results": hits}


@app.get("/search")
def search(q: str = Query(..., min_length=3), k: int = Query(5, ge=1, le=20)) -> dict:
    """GET /search?q=...&k=5: q is the question (3+ characters), k the number of results (1-20)."""
    return run_search(q, k)


@app.get("/health")
def health() -> dict:
    """GET /health: which index is active, row counts, and how complete the index is."""
    with db.connect() as conn:
        active = db.get_index(conn, "active")
        counts = conn.execute("select (select count(*) from documents), (select count(*) from chunks)").fetchone()
        coverage = db.index_coverage(conn, active[0]) if active else None
    return {
        "active_index": active[0] if active else None,
        "documents": counts[0],
        "chunks": counts[1],
        "coverage": coverage,
    }
