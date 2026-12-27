"""The rows of scripts/separating_rivals.py (#15122)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import separating_rivals as sr  # noqa: E402

from openinterpretability.core.records import answer_records as ar  # noqa: E402
from tests.test_answer_records import _claim, _measures  # noqa: E402
from tests.test_answer_separating import _separating  # noqa: E402


def test_the_rows_give_the_verdict_each_patch_and_each_separating_prompt():
    reading = ar.SeparatingReading(
        top="f", given=True, patched_top="f",
        claim_answer={"clean": -5.0, "patched": -2.00004, "corrupted": -1.0},
        rival_answer={"clean": -4.0, "patched": -4.5, "corrupted": -6.0},
    )  # fmt: skip
    measures = _measures(separating={"aycd": reading})
    got = sr.rows("r.json", "toy", _claim(), _separating(), measures, ar.AnswerPolicy())
    verdict, *patches, separating, probes = got
    assert [r["table"] for r in got] == ["verdict", *["patch"] * 3, "separating", "probes"]
    assert verdict["status"] == "VERIFIED" and verdict["probes"] == "9 of 10"
    assert [(p["writer"], p["share"], p["separating"]) for p in patches] == [
        ("proposer", 0.8, False), ("reviewer", 0.7, True), ("reviewer", 0.6, False)]  # fmt: skip
    assert separating["moved"] == 3.0 and separating["claim_predicts"] == "f"
    assert separating["claim_answer"]["patched"] == -2.0  # rounded
    assert probes["corrupted"] == ["aycd", "azcd"]
