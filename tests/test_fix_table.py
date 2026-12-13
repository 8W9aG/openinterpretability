"""Tests of arm H, the written side table (#13278)."""

from __future__ import annotations

import json

import torch

from openinterpretability.fix import family as ff
from openinterpretability.fix import gated as fg
from openinterpretability.fix import table as ft
from openinterpretability.patches.apply import applied
from tests.conftest import VOCAB
from tests.test_fix_plan import LAYOUT, runner  # noqa: F401  (the fixture, used by name)


def test_the_radius_keeps_both_negative_groups_out():
    keys = torch.eye(4)[:2]
    right = torch.tensor([[1.0, 0.2, 0, 0]] + [[0, 0, 1.0, 0]] * 19)  # one right copy is near
    corpus = torch.tensor([[0, 0.9, 0.5, 0]] + [[0, 0, 0, 1.0]] * 19)
    r = ft.radius_for(keys, right, corpus)
    assert r == max(fg.cut(ft.best_cosine(right, keys)), fg.cut(ft.best_cosine(corpus, keys)))
    assert (ft.best_cosine(right, keys) > r).float().mean() <= 0.05
    assert (ft.best_cosine(corpus, keys) > r).float().mean() <= 0.05


def test_fit_table_writes_one_entry_per_fit_prompt_and_its_patch_applies(runner, tmp_path):  # noqa: F811
    train = [ff.Item(f"a{c} has", "y", "x") for c in "bcdef"]
    family = ff.Family(train, [], [ff.Item(f"q{c} has", "q", "q") for c in "bcd"])
    fit = ft.fit_table(runner, family, LAYOUT, torch.randint(1, VOCAB, (6, 8)))
    ((hook, keys, values, radius),) = fit.ops
    assert fit.arm == "H" and fit.kind == "table" and hook == "blocks.1.hook_resid_post"
    assert keys.shape == (5, 32) and values.shape == (5, 32) and -1.0 <= radius <= 1.0
    assert fit.settings == {"layer": 1, "radius": round(radius, 6), "entries": 5}
    path = tmp_path / "h.json"
    path.write_text(json.dumps(ff.draft(fit, "m@abc", family)))
    patch, ops = ff.checked(path, runner.model)
    assert [op.type for op in patch.ops] == ["table"] and patch.ops[0].params["input"] == hook
    states = fg.last_states(runner.model, runner.tokenizer, [i.prompt for i in train], hook)
    torch.testing.assert_close(states, keys)  # each fit prompt's key is its own state
    ids, mask, last = ff.encode(runner.tokenizer, [i.prompt for i in train], "cpu")
    with torch.no_grad():
        base = runner.model(input_ids=ids, attention_mask=mask).logits
        with applied(runner.model, ops):
            fixed = runner.model(input_ids=ids, attention_mask=mask).logits
    rows = torch.arange(len(train))
    assert not torch.allclose(fixed[rows, last], base[rows, last])  # each key hits itself
