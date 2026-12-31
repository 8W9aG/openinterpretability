"""The figure data of an explanation: a head's reading, and the groups and hubs (#4479)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from openinterpretability import explain as ex
from openinterpretability.explain.explain_figure_data import _groups, figure_data, head_strength
from tests.test_explain import PROMPT, gpt2, gpt2_means  # noqa: F401  (fixtures)


def test_a_heads_reading_is_its_outputs_distance_from_its_mean(gpt2, gpt2_means):  # noqa: F811
    result = ex.explain(gpt2, "tiny", PROMPT, gpt2_means, {}, top=50, edges=0)
    head = next(u for u in result.poles if u.pole == ex.HEAD)
    result.poles = [head, *[u for u in result.poles if u is not head]]  # the head is read
    planned = SimpleNamespace(blocked_units=[])
    data = figure_data(gpt2, gpt2_means, result, {}, planned)
    reading = data.reading[head.label]
    assert len(reading) == len(data.tokens)
    encoded = gpt2.encode(PROMPT)
    with torch.no_grad():
        _, _, outputs = ex._captured(gpt2, encoded, True)
    out = outputs[head.layer][0].float()
    width = out.shape[-1] // gpt2.n_heads
    cols = slice(head.neuron * width, (head.neuron + 1) * width)
    expected = head_strength(out[:, cols], gpt2_means.heads[head.layer], cols)
    assert reading == pytest.approx([round(float(v), 4) for v in expected], abs=1e-4)
    assert data.coverage is None and data.random_draws == []


def test_the_answers_log_probability_with_and_without_the_explained_units(
    gpt2,  # noqa: F811
    gpt2_means,  # noqa: F811
):
    """The answer can be outside the table's top tokens, so it has its own numbers (#15497)."""
    token, planned = 3, SimpleNamespace(blocked_units=[])
    result = ex.explain(gpt2, "tiny", PROMPT, gpt2_means, {}, token=token, top=5, edges=0)

    def logprob(hooks):
        logits = ex.logits_with(gpt2, PROMPT, hooks, result.position)
        return float(torch.log_softmax(logits, -1)[token])

    data = figure_data(gpt2, gpt2_means, result, {}, planned)
    assert data.answer_logprob == pytest.approx(logprob({}), abs=1e-5)
    assert data.answer_logprob_ablated == data.answer_logprob  # nothing is explained yet

    result.order = [(u, a, s, i < 20) for i, (u, a, s, _) in enumerate(result.order)]
    units = sorted(u for u, _, _, done in result.order if done)
    data = figure_data(gpt2, gpt2_means, result, {}, planned)
    ablated = logprob(ex.mean_ablation(units, gpt2_means, gpt2))
    assert data.answer_logprob_ablated == pytest.approx(ablated, abs=1e-5)
    assert data.answer_logprob_ablated != data.answer_logprob
    assert data.answer_logprob == round(data.answer_logprob, 6)


def _pole(layer, neuron, hub=None):
    return ex.PoleAttribution(layer, neuron, "positive", 1.0, 1.0, status="VERIFIED", hub=hub)


def test_groups_hold_their_top_units_and_hubs_name_their_center():
    top, other = _pole(1, 2, hub={"hub": "quote hub"}), _pole(2, 5)
    group = SimpleNamespace(kind="circuit", name="C1", status="VERIFIED")
    empty = SimpleNamespace(kind="circuit", name="C2", status="REJECTED")
    unknown = SimpleNamespace(kind="superposition", name="S9", status="VERIFIED")
    result = SimpleNamespace(poles=[top, other], groups=[group, empty, unknown])
    defs = [SimpleNamespace(kind="circuit", name="C1", units=[top.key, (0, 0, "positive")]),
            SimpleNamespace(kind="circuit", name="C2", units=[(0, 0, "positive")])]  # fmt: skip
    assert _groups(result, defs) == [
        {"name": "C1", "kind": "circuit", "status": "VERIFIED", "members": ["L1/N2+"]},
        {"name": "quote hub", "kind": "hub", "status": "VERIFIED", "members": ["L1/N2+"]},
    ]
