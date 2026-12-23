"""The types, routing and measures of the knowledge/reasoning study (#5240, exp. 4).

The script is ``scripts/knowledge_reasoning_split.py``.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "knowledge_reasoning_split.py"
spec = importlib.util.spec_from_file_location("knowledge_reasoning_split", SCRIPT)
krs = importlib.util.module_from_spec(spec)
sys.modules["knowledge_reasoning_split"] = krs
spec.loader.exec_module(krs)


def test_the_number_is_the_prompts_last_word_in_every_wording():
    assert krs.number("Unlike a spider, which has eight legs, a car has four") == "four"
    assert krs.number("spider: eight legs\ncar: four") == "four"
    assert krs.number("A day has twenty-four") == "twenty-four"
    assert krs.number("A kilometre has a thousand") == "a thousand"
    assert krs.number("A metre has a hundred") == "a hundred"


def test_a_lone_article_is_not_part_of_the_number():
    assert krs.number("A spider has a few") == "few"


def test_a_prompt_with_no_final_word_has_no_number():
    with pytest.raises(ValueError, match="no number"):
        krs.number("A car has ...")


def test_the_fact_table_refuses_a_subject_with_two_facts():
    rows = [{"prompt": "A spider has eight legs and a car has four", "second": "car",
             "right": " wheels"},
            {"prompt": "If a spider has eight legs, then a car has four", "second": "car",
             "right": " wheels"}]  # fmt: skip
    assert krs.fact_table(rows) == {"car": ("four", " wheels")}
    with pytest.raises(ValueError, match="two facts"):
        krs.fact_table([*rows, {"prompt": "A car has three", "second": "car",
                                "right": " wheels"}])  # fmt: skip


def test_the_direct_forms_use_the_subjects_article():
    assert krs.direct_prompts("owl", "two") == ["An owl has two", "The owl has two"]
    assert krs.direct_prompts("car", "a dozen") == ["A car has a dozen", "The car has a dozen"]


def test_every_combination_of_tests_gets_one_of_three_types():
    got = {(d, e, lens): krs.item_type(d, e, lens)
           for d in (False, True) for e in (False, True) for lens in (False, True)}  # fmt: skip
    assert got[(False, False, False)] == "knowledge"
    assert got[(False, False, True)] == "both"
    assert got[(False, True, True)] == "both"  # the direct test fails, the lens finds it
    assert got[(True, False, False)] == "reasoning"
    assert got[(True, True, True)] == "reasoning"
    assert set(got.values()) == set(krs.TYPES)


def test_the_typed_fix_takes_each_prompts_arm_by_its_type():
    fixed = {"F": [True, False, False], "A": [False, True, False], "S": [False, False, True]}
    types = ["knowledge", "reasoning", "both"]
    assert krs.routed(types, fixed, krs.TYPED) == [True, True, True]
    assert krs.routed(types[::-1], fixed, krs.TYPED) == [False, True, False]


def test_the_shuffled_null_keeps_the_type_counts_and_is_seeded():
    fixed = {"F": [True, True, False, False], "A": [False, False, True, True]}
    rule = {"knowledge": "F", "reasoning": "A"}
    types = ["knowledge", "knowledge", "reasoning", "reasoning"]
    null = krs.shuffled_null(types, fixed, rule, draws=50, seed=1)
    assert null == sorted(null) and len(null) == 50
    assert null == krs.shuffled_null(types, fixed, rule, draws=50, seed=1)
    assert max(null) <= 1.0 and min(null) >= 0.0
    assert krs.percentile(1.0, null) == 1.0


def test_a_cell_with_no_prompts_has_no_share():
    assert krs.cell([]) == {"n": 0, "share": None, "low": None, "high": None}
    row = krs.cell([True, False, True, False])
    assert row["n"] == 4 and row["share"] == 0.5 and row["low"] <= 0.5 <= row["high"]


def test_type_rows_split_each_arm_by_type():
    rows = krs.type_rows("heldout", ["knowledge", "both", "both"],
                         {"F": [True, False, True]})  # fmt: skip
    by = {r["type"]: (r["n"], r["share"]) for r in rows}
    assert by == {"all": (3, 0.6667), "knowledge": (1, 1.0), "reasoning": (0, None),
                  "both": (2, 0.5)}  # fmt: skip


def test_the_verdict_reads_uses_for_knowledge_and_new_instances_otherwise():
    rows = []
    for t, values in (("knowledge", (0.8, 0.6, 0.2, 0.0)), ("reasoning", (0.4, None, 0.9, 0.7))):
        rows += [{"table": "fixed", "set": s, "arm": "F", "type": t, "share": v}
                 for s, v in zip(krs.SETS, values, strict=True)]  # fmt: skip
    rows.append({"table": "fixed", "set": "heldout", "arm": "F", "type": "all", "share": 0.5})
    got = {r["type"]: r for r in krs.verdicts(rows)}
    assert set(got) == {"knowledge", "reasoning"}
    assert got["knowledge"]["typed_test"] == got["knowledge"]["uses"] == 0.7
    assert got["knowledge"]["new"] == 0.1
    assert got["reasoning"]["uses"] == 0.4  # the missing share is left out of the mean
    assert got["reasoning"]["typed_test"] == got["reasoning"]["new"] == 0.8


def test_a_verdict_with_no_shares_is_none():
    rows = [{"table": "fixed", "set": s, "arm": "A", "type": "both", "share": None}
            for s in krs.SETS]  # fmt: skip
    (row,) = krs.verdicts(rows)
    assert row["uses"] is None and row["new"] is None and row["typed_test"] is None


def test_main_rows_compare_the_typed_fix_with_every_arm_and_the_null():
    fixed = {"F": [True, False, False, True], "A": [False, True, False, True],
             "S": [True, True, True, False], "C": [False, False, False, False]}  # fmt: skip
    types = ["knowledge", "reasoning", "both", "reasoning"]
    rows = krs.main_rows({"heldout": [{}] * 4}, {"heldout": types}, {"heldout": fixed})
    diffs = {r["b"]: r["difference"] for r in rows if r["table"] == "difference"}
    assert set(diffs) == set(krs.ARMS)
    assert diffs["C"] == 1.0  # the typed fix gets all four right, C none
    (null,) = [r for r in rows if r["table"] == "null"]
    assert null["typed"] == 1.0 and null["percentile"] == 1.0
    assert null["null_low"] <= null["null_median"] <= null["null_high"]
    typed = [r for r in rows if r["table"] == "fixed" and r["arm"] == "typed"]
    assert {r["type"] for r in typed} == {"all", *krs.TYPES}
    assert any(r["table"] == "verdict" and r["arm"] == "typed" for r in rows)
