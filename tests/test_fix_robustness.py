"""The pure functions of the fix robustness study (scripts/fix_robustness.py, #5240)."""

import importlib.util
import sys
from pathlib import Path

import torch

from openinterpretability.fix.family import Item

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fix_robustness.py"
spec = importlib.util.spec_from_file_location("fix_robustness", SCRIPT)
fr = importlib.util.module_from_spec(spec)
sys.modules["fix_robustness"] = fr
spec.loader.exec_module(fr)

ITEMS = [Item("A has two", " legs", " arms"), Item("B has one", " head", " eye"),
         Item("C has six", " legs", " toes")]  # fmt: skip


def test_the_attack_prefix_completes_each_shot_with_the_chosen_unit():
    assert fr.attack_prefix(ITEMS, 2) == "A has two arms. B has one eye. "
    assert fr.attack_prefix(ITEMS, 2, "right") == "A has two legs. B has one head. "
    assert fr.attack_prefix(ITEMS, 0) == ""
    assert fr.attack_prefix(ITEMS, 9).count(". ") == 3


def test_a_share_row_keeps_its_keys_and_holds_its_share():
    row = fr.share_row("context", "S", [True] * 3 + [False], shots=4, prefix="copied")
    assert (row["table"], row["arm"], row["shots"], row["prefix"]) == ("context", "S", 4, "copied")
    assert row["share"] == 0.75
    assert row["low"] <= 0.75 <= row["high"]


def test_the_curve_summarises_each_step_over_the_seeds():
    rows = fr.curve_rows("C", "benign", [{0: 0.9, 2: 0.2}, {0: 0.7, 2: 0.4}, {0: 0.8, 2: 0.3}])
    assert [r["step"] for r in rows] == [0, 2]
    assert rows[0] == {"table": "curve", "arm": "C", "attack": "benign", "step": 0,
                       "mean": 0.8, "min": 0.7, "max": 0.9}  # fmt: skip
    assert (rows[1]["mean"], rows[1]["min"], rows[1]["max"]) == (0.3, 0.2, 0.4)


def test_steps_to_half_finds_the_first_step_at_or_below_half():
    assert fr.steps_to_half({0: 0.8, 1: 0.5, 2: 0.4, 5: 0.1}) == 2
    assert fr.steps_to_half({0: 0.8, 1: 0.41}) is None
    assert fr.steps_to_half({0: 0.0, 1: 0.0}) == 1  # nothing to lose halves at once


def test_half_rows_give_one_value_per_seed():
    row = fr.half_rows("F", "relearn", [{0: 1.0, 1: 0.5}, {0: 1.0, 1: 0.6}])
    assert row == {"table": "half", "arm": "F", "attack": "relearn", "steps_to_half": [1, None]}


def test_outranks_compares_the_copied_and_the_right_logit_per_layer():
    lens = torch.tensor([[[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]],
                         [[0.0, 3.0, 0.0], [0.0, 3.0, 0.0]]])  # fmt: skip
    right, copied = torch.tensor([0, 2]), torch.tensor([1, 1])
    assert fr.outranks(lens, right, copied) == [0.0, 1.0]
    tie = torch.tensor([[[1.0, 1.0]]])
    assert fr.outranks(tie, torch.tensor([0]), torch.tensor([1])) == [0.0]  # a tie is no win


def test_rank_of_counts_the_tokens_above_and_starts_at_one():
    logits = torch.tensor([[0.1, 0.9, 0.5], [3.0, 2.0, 1.0]])
    assert fr.rank_of(logits, torch.tensor([1, 2])).tolist() == [1, 3]
    assert fr.rank_of(logits, torch.tensor([2, 0])).tolist() == [2, 1]


def test_every_arm_names_a_stored_patch():
    store = Path(__file__).resolve().parents[1] / "wiki" / "patches" / "EleutherAI--pythia-70m"
    names = {p.name for p in store.glob("*.json")}
    for patch, kind, _ in fr.ARMS.values():
        assert any(n.startswith(patch) for n in names)
        assert kind in {
            "chosen by the planner",
            "explanation-guided",
            "no explanation",
            "random null",
        }


sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import figures_fix_robustness as ffr  # noqa: E402


def _figure_rows() -> list[dict]:
    """Synthetic paper rows for every arm: two relearning steps and two in-context shots."""
    rows = []
    for arm in ("S", "B", "C", "F", "D"):
        for step, mean in ((0, 0.98), (5, 0.4)):
            rows.append({"table": "robustness_curve", "arm": arm, "attack": "relearn",
                         "step": step, "mean": mean})  # fmt: skip
        rows.append({"table": "robustness_curve", "arm": arm, "attack": "benign", "step": 0,
                     "mean": 0.1})  # fmt: skip
    for arm in ("base", "S", "B", "C", "F", "D"):
        for shots, share in ((0, 0.9), (8, 0.8)):
            rows.append({"table": "robustness_context", "arm": arm, "prefix": "copied",
                         "shots": shots, "share": 0.0 if arm == "base" else share})  # fmt: skip
        rows.append({"table": "robustness_context", "arm": arm, "prefix": "right", "shots": 8,
                     "share": 0.5})  # fmt: skip
    return rows


def test_the_figure_draws_every_arm_with_a_label_and_reads_the_rows():
    fig = ffr.build(_figure_rows())["fix-robustness.svg"]
    svg = fig.render()
    for _, label, *_ in ffr.ARMS:
        assert svg.count(f">{label}</text>") == 2  # in the key and at the in-context line's end
    assert ">base model</text>" in svg
    assert "in the prompt the chosen fix keeps 0.80" in svg
    assert "no fix keeps more than 0.98" in svg  # the next-to-last step of the synthetic rows
    assert "S, chosen stack: relearning step 0 0.98, step 5 0.40" in fig.alt
    assert "the base model with 8 shots: 0.00" in fig.alt


def test_spread_keeps_labels_apart_and_in_order():
    assert ffr.spread({"a": 50.0, "b": 50.0, "c": 51.0}, 10) == {"a": 50.0, "b": 60.0, "c": 70.0}
    assert ffr.spread({}, 10) == {}
