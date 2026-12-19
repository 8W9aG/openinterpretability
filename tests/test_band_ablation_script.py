"""The band ablation of scripts/band_ablation.py (#7327), with a made-up runner."""

import doctest
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import band_ablation as ba  # noqa: E402
import band_ablation_summary as bas  # noqa: E402


class FakeRunner:
    """A one-layer "model": the activations are the token IDs scaled, the logits a fixed map.

    Layer 0's activation at a token with ID ``t`` is ``[t / 10, -t / 10]``. The logits at each
    position are ``act @ W``, so an intervention on the activations changes the logits.
    """

    device = torch.device("cpu")

    def __init__(self):
        self.weight = torch.tensor([[1.0, 0.0, -1.0], [0.0, 2.0, 1.0]])

    def _act(self, ids):
        """The layer's activations, ``[windows, tokens, 2]``."""
        x = ids.float() / 10
        return torch.stack([x, -x], -1)

    def layer_activations(self, ids, layers):
        """The activations of ``layers`` (only layer 0)."""
        return {0: self._act(ids)}

    def run_with_interventions(self, inputs, interventions=None):
        """The logits, after the layer-0 intervention when one is given."""
        act = self._act(inputs["input_ids"])
        if interventions:
            act = interventions[0](act)
        return act @ self.weight


def test_doctests_pass():
    """Every docstring example of the two scripts runs and gives its output."""
    for module in (ba, bas):
        assert doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE).failed == 0


def test_band_zero_ablations_add_up_to_the_pole_zero_ablation():
    """Zeroing each band in turn changes disjoint tokens, and together they zero the pole."""
    act = torch.tensor([[0.01, 7.0], [0.1, 7.0], [0.3, 7.0], [0.9, 7.0], [-0.5, 7.0]])
    total = torch.zeros_like(act)
    for band in range(len(ba.BANDS)):
        out = ba.band_ablation(0, "positive", band, 1.0, 0.0)(act)
        assert torch.equal(out[:, 1], act[:, 1])  # the other neuron never changes
        total += act - out
    assert torch.allclose(total[:, 0], act[:, 0].clamp(min=0))


def test_band_ablation_keeps_the_other_pole():
    """A negative-pole ablation leaves the positive part of the neuron as it was."""
    act = torch.tensor([[0.4], [-0.4]])
    out = ba.band_ablation(0, "negative", 2, 1.0, 0.3)(act)
    assert out[:, 0].tolist() == pytest.approx([0.4, -0.3])


def test_layer_max_and_band_means():
    """The max of each pole, and each band's mean and count, over the windows."""
    runner = FakeRunner()
    ids = torch.tensor([[1, 2, 10], [0, 4, 6]])
    maxes = ba.layer_max(runner, ids, 0, batch=1)
    assert maxes["positive"].tolist() == pytest.approx([1.0, 0.0])
    assert maxes["negative"].tolist() == pytest.approx([0.0, 1.0])
    means, counts = ba.layer_band_means(runner, ids, 0, "positive", maxes["positive"], batch=1)
    # Neuron 0's max is 1.0. Its parts by band: 0.0; then 0.1 and 0.2; then 0.4; then 0.6 and 1.0.
    assert counts[:, 0].tolist() == [1, 2, 1, 2]
    assert means[:, 0].tolist() == pytest.approx([0.0, 0.15, 0.4, 0.8])
    assert counts[:, 1].tolist() == [6, 0, 0, 0]  # a zero max puts every token in band 0
    assert means[:, 1].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])


def test_effect_is_zero_when_clean_and_positive_when_ablated():
    """The clean model has no KL from itself; an ablation that changes logits has some."""
    runner = FakeRunner()
    ids = torch.tensor([[1, 2, 0], [2, 1, 1]])
    ref = ba.clean_reference(runner, ids, batch=1)
    kl, loss = ba.effect(runner, ids, 1, ref, None)
    assert kl == 0.0 and loss > 0
    fn = ba.band_ablation(0, "positive", 3, 0.2, 0.0)  # zero the parts at 0.5 of max or more
    kl2, loss2 = ba.effect(runner, ids, 1, ref, {0: fn})
    assert kl2 > 0 and loss2 != loss


def test_split_windows_keeps_documents_apart():
    """No document gives windows to both sides, and too few documents is an error."""
    docs = [list(range(100 * d, 100 * d + 6)) for d in range(5)]
    test, other = ba.split_windows(docs, 2, 3, seed=1)
    held_docs = {int(w[0]) // 100 for w in test.tolist()}
    other_docs = {int(w[0]) // 100 for w in other.tolist()}
    assert not held_docs & other_docs
    assert len(test) == 3 and len(other) == 12
    with pytest.raises(ValueError, match="no window after"):
        ba.split_windows(docs[:1], 2, 3, seed=1)


def test_bootstrap_with_no_effect_is_none():
    """With every band effect zero, no resample has a share."""
    assert bas.bootstrap([{"kl": [0.0, 0.0, 0.0, 0.0]}], draws=5) is None


def test_record_maxes_reads_and_writes_the_cache(tmp_path, monkeypatch):
    """The first call builds the maxes and writes the cache; the second reads only the cache."""
    import openinterpretability.coverage as coverage

    lead = SimpleNamespace(record=SimpleNamespace(submission=SimpleNamespace(max_activation=-0.5)))
    calls = []

    def standings(model, wiki_dir):
        """One VERIFIED negative pole."""
        calls.append(model)
        yield 2, 7, "negative", SimpleNamespace(lead=lead)

    monkeypatch.setattr(coverage, "verified_standings", standings)
    cache = tmp_path / "poles.json"
    assert ba.record_maxes(tmp_path, cache) == {(2, 7, "negative"): 0.5}
    assert ba.record_maxes(tmp_path, cache) == {(2, 7, "negative"): 0.5}
    assert calls == [ba.MODEL]
    assert ba.record_maxes(tmp_path) == {(2, 7, "negative"): 0.5}  # no cache: builds again
    assert len(calls) == 2


def test_summary_command_prints_one_row_per_set_and_layer(tmp_path):
    """The summary of a VERIFIED row with a record entry has three sets, each with two layers."""
    base = {"layer": 1, "kl": [1.0, 0.0, 0.0, 1.0], "dloss": [0.0, 0.0, 0.0, 1.0],
            "kl_zero": [0.0, 1.0, 1.0, 2.0], "dloss_zero": [0.0, 0.0, 0.0, 1.0],
            "kl_full": 2.0, "tokens": [5, 3, 1, 1]}  # fmt: skip
    rows = [base | {"set": "random"},
            base | {"set": "verified", "record": {k: base[k] for k in (*bas.EFFECTS, "tokens")}
                    | {"kl": [0.0, 0.0, 0.0, 1.0]}}]  # fmt: skip
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = CliRunner().invoke(ba.cli, ["summary", str(path)])
    assert result.exit_code == 0, result.output
    out = [json.loads(line) for line in result.output.splitlines()]
    assert {(o["set"], o["layer"]) for o in out} == {
        (s, layer) for s in ("random", "verified", "verified, record max") for layer in (1, "all")
    }
    by = {(o["set"], o["layer"]): o for o in out}
    assert by[("verified", "all")]["kl_share"] == 0.5
    assert by[("verified, record max", "all")]["kl_share"] == 0.0
    assert by[("random", 1)]["kl_zero_share"] == 0.25
