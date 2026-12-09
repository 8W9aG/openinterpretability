"""``scripts/development_reprobe.py``: the failures after step 16,000 on a second probe set."""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
_SPEC = importlib.util.spec_from_file_location(
    "development_reprobe", Path(__file__).parents[1] / "scripts" / "development_reprobe.py"
)
dr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dr)

STEPS = (16_000, 32_000, 64_000, 143_000)


def _rows(slug, specificities):
    return [{"table": "pole", "slug": slug, "step": st, "specificity": sp, "sensitivity": 1.0}
            for st, sp in zip(STEPS, specificities, strict=True)]  # fmt: skip


def test_compare_counts_the_failures_that_repeat_on_the_second_set():
    a, b, c = "M/L1/N1-positive", "M/L2/N2-positive", "M/L3/N3-positive"
    # a fails at 32,000 by 1 and at 64,000 by 15. b holds at all steps, so it is left out.
    # c passes at 32,000 and fails at 64,000 by 1.
    first = (_rows(a, (0.9, 0.75, 0.05, 0.8)) + _rows(b, (0.9,) * 4)
             + _rows(c, (0.9, 0.8, 0.75, 0.8)) + [{"table": "loss"}])  # fmt: skip
    # On the second set, a repeats only the deep failure. It fails at the final step by 2.
    # c fails at the first step and flips at 32,000. It repeats at 64,000 and holds at the end.
    second = _rows(a, (0.8, 0.8, 0.4, 0.7)) + _rows(c, (0.7, 0.75, 0.75, 0.8))
    result = dr.compare(first, second)
    assert [p["slug"] for p in result["poles"]] == [a, c]
    assert result["failures"] == [(a, 32_000, 1, 0), (a, 64_000, 15, 8), (c, 64_000, 1, 1)]
    assert result["counts"] == {
        "poles": 2, "failures": 3, "repeat": 2, "near": 2, "near_repeat": 1,
        "passes": 1, "flip": 1,
        "final_poles": 1, "final_failures": 1, "final_repeat": 1, "final_near": 1,
        "final_near_repeat": 1, "final_passes": 1, "final_flip": 1,
        "second_fails_at_first": 1, "second_fails_at_final": 1,
    }  # fmt: skip
    row = "| L1/N1+ | holds / holds | 1 / holds | 15 / 8 | holds / 2 |"
    assert dr.table(result).splitlines()[2] == row


def test_a_pole_with_no_second_set_is_left_out():
    first = _rows("M/L1/N1-positive", (0.9, 0.75, 0.9, 0.8))
    assert dr.compare(first, [])["poles"] == []
