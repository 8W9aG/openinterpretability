"""``scripts/base_instruct_joint.py``: the poles of every layer patched at once (#6693)."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location(
    "base_instruct_joint", _SCRIPTS / "base_instruct_joint.py"
)
bij = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bij)

POLES = {0: [(0, "positive")], 2: [(1, "negative")]}


def _conv(width: int = 6):
    acts = {k: torch.full((4, width), float(k + 1)) for k in POLES}
    return {"ids": torch.zeros(1, 4, dtype=torch.long), "start": 2, "target": torch.zeros(4, 3),
            "inst": acts, "other": {k: -v for k, v in acts.items()},
            "base_acts": {k: torch.zeros(4, width) for k in POLES}}  # fmt: skip


def _runner(log):
    def run(ids, interventions):
        act = torch.zeros(ids.shape[0], ids.shape[1], 6)
        log.append({k: f(act) for k, f in interventions.items()})
        return torch.zeros(ids.shape[0], ids.shape[1], 3)

    return SimpleNamespace(run_with_interventions=run)


def test_into_base_patches_every_layer_in_one_row_and_keeps_the_reference():
    log: list = []
    rows = bij.joint_into_base(_runner(log), _conv(), POLES)
    names = [r["condition"] for r in rows]
    assert names == ["verified", *[f"random{d}" for d in range(5)], "other", "none"]
    assert {r["design"] for r in rows} == {"into_base"} and rows[-1]["kl"] == (0.0, 0.0)
    (seen,) = log  # one pass holds every row
    assert sorted(seen) == [0, 2]
    assert seen[0][0, 0, 0] == 1.0 and seen[2][0, 0, 0] == 0.0  # the positive pole of layer 0
    assert seen[2][0, 0, 1] == 0.0  # the negative pole takes only the source's negative part
    assert seen[0][-1, 0, 0] == 0.0  # the last row, ``none``, is left alone


def test_into_instruct_puts_every_layer_at_base_except_the_chosen_poles():
    log: list = []
    rows = bij.joint_into_instruct(_runner(log), _conv(), POLES)
    assert [r["condition"] for r in rows][-2:] == ["other", "base"]
    (seen,) = log
    assert sorted(seen) == [0, 2]
    # The input activation is zero, as is the base activation: a kept pole shows the source.
    assert seen[0][0, 0, 0] == 1.0 and seen[0][0, 0, 1] == 0.0
    assert (seen[0][-1] == 0).all() and (seen[2][-1] == 0).all()  # ``base``: no pole kept
    assert seen[0][-2, 0, 0] == 0.0  # ``other`` keeps the other conversation's negative part


def test_the_random_poles_are_those_of_the_single_layer_run():
    from base_instruct_measure import conditions

    named = bij._named(POLES, _conv()["inst"])
    assert "all" not in named and named["verified"] == POLES
    assert named["random2"][2] == conditions(POLES[2], 6, 2)["random2"]
