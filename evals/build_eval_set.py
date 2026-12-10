"""Build a retrieval eval set from ground truth in the lake.

Questions are generated from the raw play-by-play JSON, not from the rendered
narratives, so the eval set is independent of the renderer and chunker it
measures. Each question names the chunk that holds the answer.

Phrasing deliberately differs from the chunk text (team names instead of
abbreviations, spelled-out dates) so it tests retrieval, not string matching.

    python -m evals.build_eval_set --games 40
"""

import argparse
import json
import random
from datetime import date
from pathlib import Path

from nhl_rag import db, lake
from nhl_rag.narrative import PENALTY_NAMES

# Where the questions are written, one JSON object per line.
OUT = Path(__file__).parent / "eval_set.jsonl"


def _nice_date(iso: str) -> str:
    """"2026-12-08" -> "December 8, 2026" (phrased differently from the chunk text on purpose)."""
    d = date.fromisoformat(iso)
    return f"{d:%B} {d.day}, {d.year}"


def _section(desc: dict) -> str:
    """The chunk section key a period maps to (same rule as narrative._section_key)."""
    return {"OT": "overtime", "SO": "shootout"}.get(desc.get("periodType"), f"period_{desc.get('number')}")


def questions_for_game(pbp: dict) -> list[dict]:
    """Up to 4 questions for one game, each pointing at the chunk that answers it:
    who won (summary), first goal, overtime winner, and a penalty.
    """
    away, home = pbp["awayTeam"], pbp["homeTeam"]
    name = {away["id"]: away["commonName"]["default"], home["id"]: home["commonName"]["default"]}
    opponent = {away["id"]: name[home["id"]], home["id"]: name[away["id"]]}
    when = _nice_date(pbp["gameDate"])
    doc_id = f"game_{pbp['id']}"
    matchup = f"the {name[away['id']]} at the {name[home['id']]}"
    # Every game gets a "who won" question, answered by the summary chunk.
    qs = [{
        "type": "result",
        "question": f"Who won when the {name[away['id']]} visited the {name[home['id']]} on {when}?",
        "expected_chunk_id": f"{doc_id}:summary:0",
    }]

    # Goal questions (shootout goals excluded): the first goal, and the overtime winner if any.
    goals = [p for p in pbp.get("plays", []) if p.get("typeDescKey") == "goal"
             and p.get("periodDescriptor", {}).get("periodType") != "SO"]
    if goals:
        first = goals[0]
        qs.append({
            "type": "first_goal",
            "question": f"Who opened the scoring in {matchup} on {when}?",
            "expected_chunk_id": f"{doc_id}:{_section(first['periodDescriptor'])}:0",
        })
        last = goals[-1]
        if last["periodDescriptor"].get("periodType") == "OT":
            qs.append({
                "type": "overtime_winner",
                "question": f"Who scored the overtime winner in {matchup} on {when}?",
                "expected_chunk_id": f"{doc_id}:overtime:0",
            })

    # Penalty question: the game's first penalty whose name we know.
    penalties = [p for p in pbp.get("plays", []) if p.get("typeDescKey") == "penalty"
                 and p["details"].get("descKey") in PENALTY_NAMES]
    if penalties:
        pen = penalties[0]
        team = pen["details"].get("eventOwnerTeamId")
        if team in name:
            qs.append({
                "type": "penalty",
                "question": f"Which {name[team]} player was called for "
                            f"{PENALTY_NAMES[pen['details']['descKey']]} against the {opponent[team]} on {when}?",
                "expected_chunk_id": f"{doc_id}:{_section(pen['periodDescriptor'])}:0",
            })

    for q in qs:
        q["expected_doc_id"] = doc_id
    return qs


def main():
    """Sample games from the vector store, build their questions from the raw lake files, write OUT."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=40, help="games to sample")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    with db.connect() as conn:
        keys = [k for (k,) in conn.execute("select source_key from documents order by source_key").fetchall()]
    random.Random(args.seed).shuffle(keys)  # fixed seed: same sample every run

    questions = []
    for key in keys[: args.games]:
        pbp, _ = lake.read_json(key)
        questions += questions_for_game(pbp)

    with OUT.open("w") as f:
        for i, q in enumerate(questions):
            f.write(json.dumps({"id": i, **q}) + "\n")
    print(f"Wrote {len(questions)} questions from {min(args.games, len(keys))} games to {OUT}")


if __name__ == "__main__":
    main()
