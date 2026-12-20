"""The prompts, the core and the patch ops of scripts/addition_skill_parts.py (#13748)."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from openinterpretability.patches.readers import compiled_term

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "addition_skill_parts", SCRIPTS / "addition_skill_parts.py"
)
ad = importlib.util.module_from_spec(spec)
sys.modules["addition_skill_parts"] = ad
spec.loader.exec_module(ad)


class _Tokenizer:
    """One token for each text, except the texts it is told to split.

    Each text gets its own fixed id, from 3 up, so that two texts never share an id
    and no id is a split id. An id from ``hash(text)`` changes with ``PYTHONHASHSEED``
    and can collide (#13829).
    """

    def __init__(self, split=()):
        self.split = set(split)
        self.ids = {}

    def encode(self, text, add_special_tokens=False):
        if text.strip() in self.split:
            return [1, 2]
        return [self.ids.setdefault(text, len(self.ids) + 3)]


def test_the_splits_share_no_phrasing_and_hold_the_issues_hard_negative():
    train = {ad.fill(f, t, 2, 2) for f, t in ad.TRAIN + ad.HARD_TRAIN}
    heldout = {ad.fill(f, t, 2, 2) for f, t in ad.HELDOUT + ad.HARD_HELDOUT}
    assert not train & heldout
    assert "Two plus two people" in heldout
    assert len(ad.prompts(ad.TRAIN)) == 100 * len(ad.TRAIN)


def test_every_prompt_names_its_operands_in_its_own_form():
    for row in ad.prompts(ad.TRAIN + ad.HELDOUT):
        a, b = row["a"], row["b"]
        names = (ad.WORDS[a], ad.WORDS[b]) if row["form"] == "words" else (str(a), str(b))
        text = row["prompt"].lower()
        assert all(n in text for n in names), row["prompt"]
        assert row["sum"] == a + b


def test_answer_ids_give_each_sum_in_both_forms_and_refuse_a_split_sum():
    ids = ad.answer_ids(_Tokenizer())
    assert len(ids["digits"]) == len(ids["words"]) == 19
    assert len(set(ids["digits"]) | set(ids["words"])) == 38
    with pytest.raises(ValueError, match="a words sum is more than one token"):
        ad.answer_ids(_Tokenizer({"eighteen"}))


def test_the_compiled_core_is_right_on_all_100_pairs_with_a_sure_read():
    eye = torch.eye(10) * 50.0
    zeros = torch.zeros(10, 10)
    read = [{"W": torch.cat([eye, zeros], 1), "b": torch.zeros(10)},
            {"W": torch.cat([zeros, eye], 1), "b": torch.zeros(10)}]  # fmt: skip
    pairs = torch.tensor([[a, b] for a in range(10) for b in range(10)])
    x = torch.cat([torch.eye(10)[pairs[:, 0]], torch.eye(10)[pairs[:, 1]]], 1)
    out = compiled_term([x], read, ad.addition_table(), torch.eye(19))
    assert torch.equal(out.argmax(-1), pairs.sum(1))


def test_the_ops_carry_the_skills_parts_and_its_gate():
    torch.manual_seed(0)
    read = [{"W": torch.randn(10, 4), "b": torch.randn(10)} for _ in range(2)]
    op = ad.compiled_op(read, torch.randn(19, 4), gate="gate")
    assert (op.type, op.targets, op.gate) == ("compiled", [ad.TARGET], "gate")
    assert op.params["inputs"] == list(ad.INPUTS)
    assert op.params["table"] == ad.addition_table().tolist()
    shuffled = ad.compiled_op(read, torch.randn(19, 4), table=torch.zeros(10, 10, dtype=torch.long))
    assert shuffled.gate is None and shuffled.params["table"][9][9] == 0
    gate = ad.gate_op(3, torch.ones(4), -1.0, 0.5)
    assert gate.params["function"]["input"] == "blocks.3.hook_resid_post"
    assert (gate.params["output"], gate.params["threshold"]) == ("hard", 0.5)
    assert [r for r, _ in ad.refs(gate, op)] == ["addition:gate", "addition:add"]


def test_batches_hold_texts_of_one_length_at_their_places():
    tok = _Tokenizer(split={"b", "d"})
    got = ad.batches(tok, ["a", "b", "c", "d", "e"], size=2)
    places = sorted(i for indices, _ in got for i in indices)
    assert places == [0, 1, 2, 3, 4]
    for indices, ids in got:
        assert len(indices) <= 2 and ids.shape[0] == len(indices)
        assert ids.shape[1] == (2 if indices[0] in (1, 3) else 1)
    assert sorted(ids.shape[1] for _, ids in got) == [1, 1, 2]


def test_a_fitted_probe_reads_raw_states_and_the_gate_scores_them():
    torch.manual_seed(0)
    y = torch.arange(40) % 2
    x = torch.randn(40, 3) * 0.1 + 5.0
    x[:, 1] += y * 2.0  # only the second feature tells the classes apart
    probe = ad.fit_probe(x, y, 2)
    assert probe["W"].shape == (2, 3) and probe["b"].shape == (2,)
    assert ((x @ probe["W"].t() + probe["b"]).argmax(-1) == y).all()
    w, b = probe["W"][1] - probe["W"][0], float(probe["b"][1] - probe["b"][0])
    gate = ad.gate_op(2, w, b, 0.0)
    assert torch.equal(ad.gate_scores(gate, x) > 0, y.bool())
