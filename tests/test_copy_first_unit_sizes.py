"""Tests for scripts/copy_first_unit_sizes.py (#5555)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from copy_first_unit_sizes import summary  # noqa: E402


def _row(differ: bool, copy: bool, right: bool, rank: int, seventy: bool) -> dict:
    return {"differ": differ, "copy": copy, "right": right, "right_rank": rank,
            "seventy_wrong_copy": seventy}  # fmt: skip


def test_summary_counts_copies_and_right_answers_apart_by_kind():
    rows = [
        _row(True, True, False, 4, True),
        _row(True, False, True, 1, True),
        _row(True, False, False, 9, True),
        _row(True, True, False, 7, False),
        _row(False, True, True, 1, False),
    ]
    out = summary(rows)
    assert out["different_units"] == {"prompts": 4, "copies": 2, "right": 1}
    assert out["same_unit"] == {"prompts": 1, "copies": 1, "right": 1}
    assert out["seventy_wrong_copies"] == {
        "prompts": 3,
        "still_copied": 1,
        "now_right": 1,
        "median_right_rank": 4,
    }


def test_summary_gives_no_median_when_no_prompt_was_a_seventy_wrong_copy():
    out = summary([_row(True, True, False, 3, False)])
    assert out["seventy_wrong_copies"] == {
        "prompts": 0,
        "still_copied": 0,
        "now_right": 0,
        "median_right_rank": None,
    }
