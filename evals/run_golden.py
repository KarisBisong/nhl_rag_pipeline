"""Pass/fail checks on 20 hand-written questions (golden_set.jsonl).

Complements run_eval.py, which averages metrics over generated questions.
These cover what the generator can't: slang, multi-chunk questions, false
premises, questions with no answer. Facts come from the NHL API's score
endpoint, not from this repo's rendered text.

Two checks per case:
    retrieval   the needed chunk(s) are in the top k. k is 3 for one-chunk
                questions: most games only have 4 chunks, so top 5 passes
                almost any time the right game is found.
    answer      regexes over an LLM's answer. PENDING until --answers is given.
                Unanswerable questions must say "not in the documents".

    python -m evals.run_golden
    python -m evals.run_golden --answers answers.jsonl   # {"id": "N01", "answer": "..."} per line

Exits 1 if any check fails, so it can gate CI.
"""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
PASS, FAIL, PENDING, NA = "PASS", "FAIL", "PENDING", "n/a"
K = 5

# Dates are removed before matching, so "December 8" can't satisfy a check for the number 8.
DATES = re.compile(
    r"\d{4}-\d{2}-\d{2}|\bdec(?:ember|\.)?\s+\d{1,2}\b(?:(?:,\s*|\s+and\s+|,\s*and\s+)\d{1,2}\b(?!\s*-))*(?:,?\s*\d{4})?",
    re.IGNORECASE,
)


def load() -> list[dict]:
    """The golden cases, one dict per line of golden_set.jsonl."""
    return [json.loads(line) for line in (HERE / "golden_set.jsonl").read_text(encoding="utf-8").splitlines()]


def check_retrieval(case: dict, hits: list[dict]) -> str:
    """Whether the ranked hits contain what the case needs in its top k."""
    want = case["retrieve"]
    if want is None:
        return NA
    top = hits[: want["k"]]
    ids = {h["chunk_id"] for h in top}
    if "any" in want:
        ok = bool(ids & set(want["any"]))
    elif "all" in want:
        ok = set(want["all"]) <= ids
    else:
        ok = any(h["doc_id"] == want["doc"] for h in top)
    return PASS if ok else FAIL


def check_answer(case: dict, answer: str | None) -> str:
    """Every `match` regex must be found and no `not_match` regex may be."""
    if answer is None:
        return PENDING
    text = DATES.sub(" ", answer.replace("\u2019", "'"))
    rules = case["answer"]
    ok = all(re.search(p, text, re.IGNORECASE) for p in rules["match"])
    ok = ok and not any(re.search(p, text, re.IGNORECASE) for p in rules.get("not_match", []))
    return PASS if ok else FAIL


def main() -> int:
    """Search every question, check it, print a table and save the results."""
    # Imported here so the checks above can be tested without a database or model.
    from nhl_rag import db
    from nhl_rag.embedding import embed_query

    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", type=Path, help="JSONL of LLM answers: id, answer")
    args = parser.parse_args()
    cases = load()
    answers = {}
    if args.answers:
        rows = [json.loads(x) for x in args.answers.read_text(encoding="utf-8").splitlines() if x.strip()]
        answers = {r["id"]: r["answer"] for r in rows}
        missing = [c["id"] for c in cases if c["id"] not in answers]
        if missing:
            sys.exit(f"No answer for: {', '.join(missing)}")

    results = []
    with db.connect() as conn:
        active = db.get_index(conn, "active")
        if active is None:
            sys.exit("No active index yet. Run rag_daily_job first.")
        index, model = active
        for c in cases:
            hits = db.search(conn, index, embed_query(model, c["question"]), K)
            results.append({
                "id": c["id"], "group": c["group"], "tests": c["tests"],
                "retrieval": check_retrieval(c, hits), "answer": check_answer(c, answers.get(c["id"])),
                "top": [h["chunk_id"] for h in hits],
            })

    (HERE / "results").mkdir(exist_ok=True)
    out = {"index": index, "model": model, "cases": results}
    (HERE / "results" / f"golden_{index}.json").write_text(json.dumps(out, indent=2))

    print(f"{index} ({model})\n\n{'id':<5}{'retrieval':<11}{'answer':<9}tests")
    for r in results:
        print(f"{r['id']:<5}{r['retrieval']:<11}{r['answer']:<9}{r['tests']}")
        if r["retrieval"] == FAIL:
            print(f"{'':<5}got: {', '.join(r['top'])}")
    for check in ("retrieval", "answer"):
        scored = [r[check] for r in results if r[check] in (PASS, FAIL)]
        print(f"\n{check}: {scored.count(PASS)}/{len(scored)} passed" if scored else f"\n{check}: pending")
    return int(any(FAIL in (r["retrieval"], r["answer"]) for r in results))


if __name__ == "__main__":
    sys.exit(main())
