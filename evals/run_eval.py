"""Score retrieval on the eval set against the active index (or a named one).

Metrics, overall and per question type:
    hit@1, hit@5   the chunk with the answer is the top result / in the top 5
    game@5         a chunk from the right game is in the top 5
    mrr            mean reciprocal rank of the answer chunk (0 if not in top k)

Results are saved to evals/results/<index>.json, so runs with different
models or chunkers can be compared side by side.

    python -m evals.run_eval
    python -m evals.run_eval --index emb_bge_base_en_v1_5_20261212t140000
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from nhl_rag import db
from nhl_rag.embedding import embed_query

HERE = Path(__file__).parent
K = 5  # results retrieved per question


def score(questions: list[dict], ranked: list[list[dict]]) -> dict:
    """Compute the metrics from each question's ranked search results.

    Returns {"all": {...}, "<question type>": {...}}, each with n and the
    average of every metric.
    """
    groups = defaultdict(list)
    for q, hits in zip(questions, ranked):
        # Rank of the answer chunk (1 = top result), or None if it wasn't retrieved.
        chunk_ids = [h["chunk_id"] for h in hits]
        rank = chunk_ids.index(q["expected_chunk_id"]) + 1 if q["expected_chunk_id"] in chunk_ids else None
        row = {
            "hit@1": rank == 1,
            "hit@5": rank is not None and rank <= 5,
            "game@5": any(h["doc_id"] == q["expected_doc_id"] for h in hits[:5]),
            "mrr": 1 / rank if rank else 0.0,
        }
        groups["all"].append(row)
        groups[q["type"]].append(row)
    # Average each metric within each group.
    return {
        name: {"n": len(rows), **{m: round(sum(r[m] for r in rows) / len(rows), 3) for m in rows[0]}}
        for name, rows in groups.items()
    }


def main():
    """Run every eval question through search, score it, save and print the results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", help="index table to evaluate (default: the active one)")
    args = parser.parse_args()

    questions = [json.loads(line) for line in (HERE / "eval_set.jsonl").read_text().splitlines()]
    # Pick the index (and its model, which the questions must be embedded with), then search.
    with db.connect() as conn:
        if args.index:
            model = conn.execute(
                "select model_name from embedding_indexes where index_name = %s", (args.index,)
            ).fetchone()[0]
            index = args.index
        else:
            index, model = db.get_index(conn, "active")
        ranked = [db.search(conn, index, embed_query(model, q["question"]), K) for q in questions]

    # Save to evals/results/<index>.json and print a table.
    results = {"index": index, "model": model, "questions": len(questions), "metrics": score(questions, ranked)}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{index}.json").write_text(json.dumps(results, indent=2))

    print(f"{index} ({model}), {len(questions)} questions\n")
    print(f"{'type':<16}{'n':>5}{'hit@1':>8}{'hit@5':>8}{'game@5':>8}{'mrr':>8}")
    for name, m in sorted(results["metrics"].items(), key=lambda kv: kv[0] != "all"):
        print(f"{name:<16}{m['n']:>5}{m['hit@1']:>8.0%}{m['hit@5']:>8.0%}{m['game@5']:>8.0%}{m['mrr']:>8.2f}")


if __name__ == "__main__":
    main()
