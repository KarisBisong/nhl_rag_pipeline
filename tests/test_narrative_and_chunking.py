"""Unit tests for rendering, chunking and the eval set. No database needed."""

import copy
import json
from pathlib import Path

from nhl_rag.chunking import MAX_WORDS, chunk_document
from nhl_rag.narrative import content_hash, render, title

# Synthetic game: real game ID, team IDs and API field names, made-up events
# (it ends in overtime so the overtime and penalty paths are covered).
FIXTURE = Path(__file__).parent / "fixtures" / "play_by_play_2026020486.json"
STANDINGS = {
    "VGK": {"record": "18-8-3", "points": 39, "division_name": "Pacific",
            "division_rank": 2, "last_10_record": "6-3-1", "streak": "W2"},
}


def load():
    """The fixture game's play-by-play JSON, freshly parsed."""
    return json.loads(FIXTURE.read_text())


def test_render_is_deterministic():
    """Same input, same text: otherwise every run would look like a change."""
    pbp = load()
    assert render(pbp, STANDINGS)[0] == render(pbp, STANDINGS)[0]


def test_render_contains_key_facts():
    """Score, goals, penalties, standings and sections all appear as expected."""
    text, sections = render(load(), STANDINGS)
    assert "Final score: VGK 2, MTL 3. Canadiens beat the Golden Knights in overtime." in text
    assert "05:12 GOAL MTL: Cole Caufield (wrist shot), assisted by Nick Suzuki and Lane Hutson" in text
    assert "PENALTY VGK: Mark Stone, hooking, 2 min, drawn by Juraj Slafkovsky." in text
    assert "18-8-3, 39 pts, #2 in the Pacific" in text  # standings from the warehouse
    assert [s["key"] for s in sections] == ["summary", "period_1", "period_2", "period_3", "overtime"]


def test_shootout_section():
    """A shootout goal is listed without an "empty period" line; a shootout
    with no goals still gets one. Shootouts have no shots line."""
    pbp = load()
    goal = copy.deepcopy(next(p for p in pbp["plays"] if p.get("typeDescKey") == "goal"))
    goal["periodDescriptor"] = {"number": 5, "periodType": "SO"}
    goal["timeInPeriod"] = "00:00"

    pbp_with_goal = copy.deepcopy(pbp)
    pbp_with_goal["plays"].append(goal)
    shootout = render(pbp_with_goal, None)[1][-1]
    assert shootout["key"] == "shootout"
    assert len(shootout["lines"]) == 1 and " GOAL " in shootout["lines"][0]

    no_goal = copy.deepcopy(goal)
    no_goal["typeDescKey"] = "missed-shot"
    pbp_no_goal = copy.deepcopy(pbp)
    pbp_no_goal["plays"].append(no_goal)
    assert render(pbp_no_goal, None)[1][-1]["lines"] == ["No goals or penalties."]


def test_render_without_standings():
    """With the warehouse unavailable, the document still renders, just without records."""
    text, _ = render(load(), None)
    assert "Records shown" not in text
    assert "Vegas Golden Knights (VGK) at Montréal Canadiens (MTL)." in text


def test_chunks_have_context_header_and_stable_ids():
    """One chunk per section, IDs from section names, each with the game header and within size."""
    pbp = load()
    _, sections = render(pbp, STANDINGS)
    chunks = chunk_document("game_2026020486", title(pbp), sections)
    assert [c["chunk_id"] for c in chunks] == [
        "game_2026020486:summary:0", "game_2026020486:period_1:0", "game_2026020486:period_2:0",
        "game_2026020486:period_3:0", "game_2026020486:overtime:0",
    ]
    for c in chunks:
        assert c["text"].startswith(
            "Vegas Golden Knights (VGK) at Montréal Canadiens (MTL), December 8, 2026 (2026-12-08) - "
        )
        assert c["text"].strip()
        assert c["word_count"] <= MAX_WORDS
        assert c["content_hash"] == content_hash(c["text"])


def test_header_from_stored_text_matches_header_from_json():
    """The pipeline builds headers from stored documents; they must match the
    header built from raw JSON, with or without standings in the matchup line."""
    from nhl_rag.narrative import context_title, team_names_from_text

    pbp = load()
    for standings in (STANDINGS, None):
        text, _ = render(pbp, standings)
        names = team_names_from_text(text, "VGK", "MTL")
        assert names == ("Vegas Golden Knights", "Montréal Canadiens")
        assert context_title("VGK", "MTL", "2026-12-08", *names) == title(pbp)
    # Unparseable text falls back to abbreviations.
    assert context_title("VGK", "MTL", "2026-12-08", *team_names_from_text("x", "VGK", "MTL")) == \
        "VGK at MTL, December 8, 2026 (2026-12-08)"


def test_scoring_correction_changes_only_affected_chunk():
    """A scoring change in period 2 must change only the period 2 chunk, so
    only that chunk gets re-embedded."""
    pbp = load()
    _, sections = render(pbp, STANDINGS)
    before = {c["chunk_id"]: c["content_hash"] for c in chunk_document("g", title(pbp), sections)}

    corrected = copy.deepcopy(pbp)
    goal = next(p for p in corrected["plays"] if p["eventId"] == 7)
    goal["details"]["assist2PlayerId"] = 2  # NHL adds a second assist after review
    _, sections = render(corrected, STANDINGS)
    after = {c["chunk_id"]: c["content_hash"] for c in chunk_document("g", title(corrected), sections)}

    changed = {cid for cid in before if before[cid] != after[cid]}
    assert changed == {"g:period_2:0"}


def test_long_section_is_split_at_line_boundaries():
    """An oversized section splits into labeled parts that rejoin to the original lines."""
    lines = [f"Line {i}: " + "word " * 40 for i in range(20)]
    chunks = chunk_document("g", "A at B, 2026-01-01", [{"key": "period_1", "title": "Period 1", "lines": lines}])
    assert len(chunks) > 1
    assert all(c["word_count"] <= MAX_WORDS for c in chunks)
    assert "(part 1 of" in chunks[0]["text"]
    joined = "\n".join(c["text"].split("\n", 1)[1] for c in chunks)
    assert joined == "\n".join(lines)  # nothing lost or duplicated


def test_sections_round_trip_through_stored_text():
    """sections_from_text(text) gives back exactly the sections render produced."""
    from nhl_rag.narrative import sections_from_text

    text, sections = render(load(), STANDINGS)
    assert sections_from_text(text) == sections


def test_eval_questions_point_at_chunks_that_exist():
    """Every eval question targets a real chunk, and the scorer gives 100% / 0% at the extremes."""
    from evals.build_eval_set import questions_for_game
    from evals.run_eval import score

    pbp = load()
    _, sections = render(pbp, STANDINGS)
    chunk_ids = {c["chunk_id"] for c in chunk_document("game_2026020486", title(pbp), sections)}
    qs = questions_for_game(pbp)
    assert {q["type"] for q in qs} == {"result", "first_goal", "overtime_winner", "penalty"}
    assert all(q["expected_chunk_id"] in chunk_ids for q in qs)
    assert "December 8, 2026" in qs[0]["question"] and "VGK" not in qs[0]["question"]

    # A perfect ranking scores 100%; a ranking that misses scores 0.
    perfect = [[{"chunk_id": q["expected_chunk_id"], "doc_id": q["expected_doc_id"]}] for q in qs]
    assert score(qs, perfect)["all"]["hit@1"] == 1.0
    miss = [[{"chunk_id": "x", "doc_id": "y"}] for _ in qs]
    assert score(qs, miss)["all"]["mrr"] == 0.0
