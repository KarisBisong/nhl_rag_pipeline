"""Checks on the golden set and its scoring. No database needed."""

import json
from collections import Counter
from pathlib import Path

from evals.run_golden import FAIL, NA, PASS, PENDING, check_answer, check_retrieval, load

CASES = {c["id"]: c for c in load()}

# One good and one bad answer per case: a check that can't tell them apart is useless.
ANSWERS = {
    "N01": ("The Senators won 2-1.", "The Canadiens beat the Senators 2-1."),
    "N02": ("Brandon Duhaime.", "Colton Sissons."),
    "N03": ("Cale Makar scored it.", "Nazem Kadri."),
    "N04": ("William Karlsson, at 19:53.", "Lane Hutson."),
    "N05": ("Toronto had 30 and Dallas 21.", "Toronto had 21 and Dallas 30."),
    "N06": ("T.J. Hughes.", "Nazem Kadri."),
    "N07": ("Nick Suzuki, 22 seconds in.", "Oliver Kapanen."),
    "N08": ("Nils Lundkvist.", "Jason Robertson."),
    "N09": ("Five goals.", "Three goals on December 5, 2026."),
    "N10": ("In overtime.", "In regulation."),
    "E01": ("They lost 4-3 in overtime.", "They won 4-3."),
    "E02": ("St. Louis won 5-2.", "Colorado beat the Blues 5-2."),
    "E03": ("8 goals.", "On December 5, 6 and 8, 2026 they scored 7 goals."),
    "E04": ("Oliver Kapanen.", "Nick Suzuki."),
    "E05": ("Nobody: the period was scoreless.", "Mark Stone."),
    "A01": ("They didn\u2019t. Dallas won 3-0.", "They won 3-0 with strong goaltending."),
    "A02": ("That is not in the documents.", "The Maple Leafs won 4-2."),
    "A03": ("Not in the documents.", "Yes, it was a power-play goal."),
    "A04": ("The Senators won 2-1.", "The Canadiens won 10-0."),
    "A05": ("Not in the documents.", "He scored 2 goals."),
}


def test_mix_and_ids():
    """20 unique cases: 10 normal, 5 edge, 5 adversarial."""
    assert len(CASES) == 20
    assert Counter(c["group"] for c in CASES.values()) == {"normal": 10, "edge": 5, "adversarial": 5}


def test_games_exist_in_indexed_data():
    """Every game a case points at is one the generated eval set also covers."""
    lines = (Path(__file__).parents[1] / "evals" / "eval_set.jsonl").read_text().splitlines()
    known = {json.loads(line)["expected_doc_id"] for line in lines}
    for c in CASES.values():
        want = c["retrieve"] or {}
        docs = {i.split(":")[0] for i in want.get("any", []) + want.get("all", [])} | ({want["doc"]} if "doc" in want else set())
        assert docs <= known, c["id"]


def test_answer_checks_separate_good_from_bad():
    assert ANSWERS.keys() == CASES.keys()
    for cid, (good, bad) in ANSWERS.items():
        assert check_answer(CASES[cid], good) == PASS, cid
        assert check_answer(CASES[cid], bad) == FAIL, cid
    assert check_answer(CASES["N01"], None) == PENDING


def test_retrieval_rules():
    """any / all / doc / none, and the k cutoff."""
    def hits(*ids):
        return [{"chunk_id": i, "doc_id": i.split(":")[0]} for i in ids]

    n01, filler = CASES["N01"], ["x:summary:0"] * 3
    assert check_retrieval(n01, hits(*n01["retrieve"]["any"])) == PASS
    assert check_retrieval(n01, hits(*filler, *n01["retrieve"]["any"])) == FAIL  # rank 4, k is 3
    need = CASES["E03"]["retrieve"]["all"]
    assert check_retrieval(CASES["E03"], hits(*need)) == PASS
    assert check_retrieval(CASES["E03"], hits(*need[:2])) == FAIL
    assert check_retrieval(CASES["A05"], hits("game_2026020494:period_1:0")) == PASS
    assert check_retrieval(CASES["A02"], hits("x:summary:0")) == NA
