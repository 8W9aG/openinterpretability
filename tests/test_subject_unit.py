"""The new-subject prompts and the matched null of scripts/subject_unit.py (#13748)."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from openinterpretability.patches.schema import Op

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("subject_unit", SCRIPTS / "subject_unit.py")
su = importlib.util.module_from_spec(spec)
sys.modules["subject_unit"] = su
spec.loader.exec_module(su)

import subject_unit_pairs as sp  # noqa: E402


class _Tokenizer:
    """A tokenizer whose words are one token, except the units it is told to split."""

    def __init__(self, split: set[str]):
        self.split = split
        self.ids = {}

    def encode(self, text, add_special_tokens=False):
        """Each text gets its own fixed id from 3 up, not one from ``hash`` (#13829)."""
        if text.strip() in self.split:
            return [1, 2]
        return [self.ids.setdefault(text, len(self.ids) + 3)]


def test_candidates_drop_multi_token_units_and_family_pairs():
    rows = sp.candidates(_Tokenizer({"prongs"}))
    assert not any("prongs" in (r["right"], r["copied"]) for r in rows)
    assert {r["group"] for r in rows} == set(su.GROUPS)
    old = {f[0] for f in sp.cf.facts()}
    assert not any(r["first"] in old and r["second"] in old for r in rows)
    single = [r for r in rows if r["group"] == "single"]
    assert all(r["first"] is None and r["copied"] is None for r in single)
    assert {r["wording"] for r in rows} == {"single", *sp.cfw.templates(sp.cf.facts())}
    unit = next(r for r in rows if r["group"] == "new_unit")
    assert unit["right"].strip() not in {f[2] for f in sp.cf.facts()}


def _op(a, b, kind="lowrank_add"):
    params = {"A": a, "B": b} if kind == "lowrank_add" else {"factor": 2.0}
    return ("ref", Op(op_id="x", type=kind, targets=["blocks.0.attn.W_O"], params=params))


def test_null_keeps_shapes_and_the_norm_of_the_change():
    a, b = torch.randn(2, 5).tolist(), torch.randn(3, 2).tolist()
    ((ref, op),) = su.null_ops([_op(a, b)], seed=0)
    ra, rb = torch.tensor(op.params["A"]), torch.tensor(op.params["B"])
    assert ref == "ref" and ra.shape == (2, 5) and rb.shape == (3, 2)
    before = (torch.tensor(b) @ torch.tensor(a)).norm()
    assert float((rb @ ra).norm()) == pytest.approx(float(before), rel=1e-4)
    assert not torch.allclose(ra, torch.tensor(a))
    ((_, again),) = su.null_ops([_op(a, b)], seed=0)
    assert again.params["A"] == op.params["A"]


def test_null_refuses_an_op_that_is_not_low_rank():
    with pytest.raises(ValueError, match="lowrank_add"):
        su.null_ops([_op(None, None, "scale")], seed=0)


def test_rows_round_trip_and_read_keeps_one_table(tmp_path):
    path = tmp_path / "x.jsonl"
    su.write_rows(path, [{"table": "a", "v": 1}, {"table": "b", "v": 2}])
    assert su.read_rows(path, "b") == [{"table": "b", "v": 2}]
