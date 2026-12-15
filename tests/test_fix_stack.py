"""Tests of stacks of fix arms (``openinterpretability/fix/stack.py``, #5220)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from openinterpretability.fix import measures as fm
from openinterpretability.fix import plan as fp
from openinterpretability.fix import stack as fs
from openinterpretability.fix import wordings as fw
from openinterpretability.fix.family import checked
from tests.conftest import VOCAB
from tests.test_fix_plan import LAYOUT, files, runner, stores  # noqa: F401

LADDER = [fp.Rung("E", "prefix"), fp.Rung("F", "closed"), fp.Rung("B", "trained"),
          fp.Rung("H", "table"), fp.Rung("A", "trained")]  # fmt: skip
ORDER = [r.name for r in LADDER]


def _fit(rung, rank, fold, generality, interference, base=None, draft="d"):
    row = {"rung": rung, "kind": {"F": "closed", "H": "table"}.get(rung, "trained"),
           "rank": rank, "fold": fold, "mu": fp.MU, "replicate": 0, "control": rung == "A",
           "generality": generality, "interference": interference,
           "draft": f"{draft}{fold}"}  # fmt: skip
    return {**row, "base": base} if base else row


def _done(*rows):
    return {fp.row_key(r): r for r in rows}


def test_plan_rows_name_a_stack_by_its_base_and_give_it_no_gated_point():
    fits = [_fit("B", 1, 0, 0.5, 0.1, base="F-full"),
            {**_fit("B", 1, 0, 0.4, 0.05, base="F-full"), "mu": fp.REFIT_MU},
            _fit("B", 1, 0, 0.6, 0.2)]  # fmt: skip
    rows = fp.plan_rows(fits)
    assert [(r["setting"], r["rung"]) for r in rows] == [("F-full+B-r1-mu1", "B"),
                                                         ("B-r1-mu1", "B")]  # fmt: skip
    assert rows[0]["generality"] == 0.5


def test_next_base_needs_a_patch_on_every_fold():
    rows = [{"setting": "F", "generality": 0.4, "interference": 0.01, "draft": "f"},
            {"setting": "F", "generality": 0.4, "interference": 0.01, "draft": None}]  # fmt: skip
    assert fs.next_base(rows) is None
    assert fs.next_base([]) is None


def test_run_stacks_builds_on_the_knee_until_the_floor_or_the_arm_limit():
    done = _done(_fit("F", None, 0, 0.3, 0.001), _fit("F", None, 1, 0.3, 0.001),
                 _fit("B", 1, 0, 0.9, 0.2), _fit("B", 1, 1, 0.9, 0.2))  # fmt: skip
    calls = []

    def fit(base, draft, rung, rank, fold):
        calls.append((base, draft, rung.name, rank, fold))
        gain = {"B": 0.35, "H": 0.25}[rung.name] * fs.arms(base)
        return _fit(rung.name, rank, fold, 0.3 + gain, 0.002 * fs.arms(base), base=base)

    rows = list(fs.run_stacks(LADDER, ORDER, (1, 4), fit, done, floor=0.8, max_arms=3))
    # Round 1 builds on F-full with B (rank 1 only) and H; the control A never stacks.
    assert calls[:4] == [("F-full", "d0", "B", 1, 0), ("F-full", "d1", "B", 1, 1),
                         ("F-full", "d0", "H", None, 0),
                         ("F-full", "d1", "H", None, 1)]  # fmt: skip
    # The new knee is a stack. Round 2 adds only the rungs after its last arm.
    assert calls[4:] == [("F-full+B-r1-mu1", "d0", "H", None, 0),
                         ("F-full+B-r1-mu1", "d1", "H", None, 1)]  # fmt: skip
    assert all(fs.arms(r["base"]) <= 2 for r in rows) and len(rows) == len(calls)
    # A second run finds every row done and fits nothing.
    calls.clear()
    assert list(fs.run_stacks(LADDER, ORDER, (1,), fit, done, floor=0.8)) == [] and not calls


def test_run_stacks_skips_a_fit_that_leaves_nothing_to_do():
    done = _done(_fit("F", None, 0, 0.3, 0.001), _fit("B", 1, 0, 0.9, 0.2))
    rows = list(fs.run_stacks(LADDER, ORDER, (1,), lambda *a: None, done, n_folds=1))
    assert rows == [] and len(done) == 2


def test_run_stacks_does_nothing_when_the_knee_reaches_the_floor():
    done = _done(_fit("F", None, 0, 0.85, 0.001), _fit("B", 1, 0, 0.9, 0.2))
    assert list(fs.run_stacks(LADDER, ORDER, (1,), lambda *a: 1 / 0, done, n_folds=1)) == []


def _ctx(runner, files, tmp_path):  # noqa: F811
    torch.manual_seed(1)
    return fp.Context(runner, "m", fw.read_wordings(*files), LAYOUT,
                      torch.randint(1, VOCAB, (4, 8)), torch.randint(1, VOCAB, (20, 8)),
                      [torch.randint(1, VOCAB, (2, 8))], tmp_path / "plan", 2)  # fmt: skip


def test_leftovers_are_the_train_prompts_still_wrong(runner, files, tmp_path):  # noqa: F811
    ctx = _ctx(runner, files, tmp_path)
    fam = fw.fit_family(ctx.wordings, ctx.folds[0])
    left = fs.leftovers(runner.model, runner.tokenizer, fam, [])
    right = fm.share_right(runner.model, runner.tokenizer,
                           [{"prompt": i.prompt, "right": i.right} for i in fam.train])  # fmt: skip
    assert len(left.train) == round(len(fam.train) * (1 - right)) and left.retain == fam.retain


def test_fit_stacked_measures_the_base_and_the_new_arm_as_one_draft(runner, files, tmp_path):  # noqa: F811
    ctx = _ctx(runner, files, tmp_path)
    rungs = {r.name: r for r in fp.ladder(LAYOUT, 2, 2, n_heads=2)}
    base = fp.fit_one(ctx, rungs["B"], 1, 0, fp.MU, 0)  # it fits no train prompt
    row = fs.fit_stacked(ctx, "B-r1-mu1", base["draft"], rungs["H"], None, 0)
    assert row["base"] == "B-r1-mu1" and row["rung"] == "H" and row["n_left"] == base["n_fit"]
    assert row["draft"].endswith("-on-B-r1-mu1-stack.json") and row["control"] is False
    stack = json.loads(Path(row["draft"]).read_text())
    alone = json.loads(Path(base["draft"]).read_text())
    assert stack["ops"][: len(alone["ops"])] == alone["ops"]
    assert [o["type"] for o in stack["ops"][len(alone["ops"]) :]] == ["table"]
    assert stack["message"]["arm"] == "B-r1-f0-s0-mu1+H-rfull-f0-s0-mu1-on-B-r1-mu1"
    # The row's measure is that of the combined draft.
    ops = checked(Path(row["draft"]), runner.model)[1]
    assert row["interference"] == fm.text_change(runner.model, ctx.test, ops)


def test_fit_stacked_gives_no_row_when_the_base_fits_every_prompt(runner, files, tmp_path,  # noqa: F811
                                                                  monkeypatch):  # fmt: skip
    ctx = _ctx(runner, files, tmp_path)
    rungs = {r.name: r for r in fp.ladder(LAYOUT, 2, 2, n_heads=2)}
    base = fp.fit_one(ctx, rungs["F"], 1, 0, fp.MU, 0)
    monkeypatch.setattr(fs, "leftovers", lambda m, t, fam, ops: fs.replace(fam, train=[]))
    assert fs.fit_stacked(ctx, "F-r1", base["draft"], rungs["H"], None, 0) is None
