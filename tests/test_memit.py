"""MEMIT's edits, the batched ROME fit and the growth arms (#15703), on a tiny GPT-NeoX."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import memit  # noqa: E402
import memit_sequence as ms  # noqa: E402
import rome_fit  # noqa: E402
import rome_growth  # noqa: E402
import rome_keep  # noqa: E402
import rome_sequence as rs  # noqa: E402

FACT = ("Paris", " is in", " Spain")


class _Tokenizer:
    """One token for each word, with fixed ids."""

    def __init__(self):
        self.words = {}

    def __call__(self, text):
        return {"input_ids": [self.words.setdefault(w, len(self.words) + 1) for w in text.split()]}


@pytest.fixture(scope="module")
def model():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(0)
    config = GPTNeoXConfig(vocab_size=40, hidden_size=16, intermediate_size=24,
                           num_hidden_layers=4, num_attention_heads=2,
                           max_position_embeddings=64)  # fmt: skip
    return GPTNeoXForCausalLM(config).double().eval().requires_grad_(False)


@pytest.fixture
def setting():
    windows = [torch.randint(1, 40, (12, 16), generator=torch.Generator().manual_seed(1))]
    tokenizer = _Tokenizer()
    return tokenizer, windows, rome_keep.contexts(tokenizer, windows, FACT[0])


def _cov():
    x = torch.randn(200, 24, generator=torch.Generator().manual_seed(2)).double()
    return x.T @ x / 200


def test_the_batched_fit_is_romes_fit(model, setting):
    tokenizer, _, ctxs = setting
    key, value = rome_keep.fit_value(model, tokenizer, ctxs, FACT, 2)
    got = rome_fit.fit(model, tokenizer, ctxs, FACT, 2)
    assert torch.allclose(got["key"], key)
    assert torch.allclose(got["out"] + got["delta"], value, rtol=1e-4, atol=1e-6)
    assert got["limit"] == pytest.approx(4 * float(got["out"].norm()))


def test_a_fixed_limit_holds_delta(model, setting):
    tokenizer, _, ctxs = setting
    got = rome_fit.fit(model, tokenizer, ctxs, FACT, 2, limit=0.01)
    assert got["limit"] == 0.01 and float(got["delta"].norm()) == pytest.approx(0.01)


def test_prompts_batch_by_length_and_subject_position(setting):
    tokenizer, _, ctxs = setting
    batches = rome_fit.prompt_batches(tokenizer, ctxs, FACT[1], "cpu")
    assert sorted((tuple(ids.shape), pos) for ids, pos in batches) == [((5, 8), 5), ((5, 13), 10)]


def test_memit_of_one_layer_with_no_lambda_is_rome(model, setting):
    tokenizer, _, ctxs = setting
    cov, name = _cov(), rome_keep.param_name(2)
    change = memit.zero_change(model, [2])
    memit.edit_fact(model, tokenizer, ctxs, FACT, [2], {2: memit.factor(cov)}, 0.0, change,
                    cap="output")  # fmt: skip
    key, value = rome_keep.fit_value(model, tokenizer, ctxs, FACT, 2)
    block = rome_keep.down(model, 2)
    lam, u = rome_keep.rome_update(block.weight, block.bias, cov, key, value)
    assert torch.allclose(change[name], torch.outer(lam, u), rtol=1e-3, atol=1e-5)


def test_memit_over_three_layers_reaches_its_target_and_restores_the_model(model, setting):
    tokenizer, _, ctxs = setting
    layers, before = [0, 1, 2], {k: v.clone() for k, v in model.state_dict().items()}
    chols = {lay: memit.factor(_cov()) for lay in layers}
    batches = rome_fit.prompt_batches(tokenizer, ctxs, FACT[1], "cpu")
    block = model.gpt_neox.layers[2]
    start = rome_fit.read_at(model, block, batches, output=True)
    goal = start + rome_fit.fit(model, tokenizer, ctxs, FACT, 2)["delta"]
    change = memit.zero_change(model, layers)
    parts = memit.edit_fact(model, tokenizer, ctxs, FACT, layers, chols, 0.0, change, "output")
    assert len(parts) == 3
    assert torch.allclose(parts[0][0], (goal - start) / 3, atol=1e-6)  # an equal share first
    with memit.changed(model, change):
        end = rome_fit.read_at(model, block, batches, output=True)
    # The last layer writes all that remains, up to the spread of the keys over the prompts.
    assert float((goal - end).norm()) < 0.05 * float((goal - start).norm())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_memits_own_cap_scales_with_the_hidden_state(monkeypatch, model, setting):
    tokenizer, _, ctxs = setting
    limits, fit = [], memit.fit
    monkeypatch.setattr(memit, "fit", lambda *a: limits.append(a[5]) or fit(*a))
    chols = {2: memit.factor(_cov())}
    for cap in memit.CAPS:
        memit.edit_fact(model, tokenizer, ctxs, FACT, [2], chols, 0.0,
                        memit.zero_change(model, [2]), cap)  # fmt: skip
    batches = rome_fit.prompt_batches(tokenizer, ctxs, FACT[1], "cpu")
    hidden = rome_fit.read_at(model, model.gpt_neox.layers[2], batches, output=True)
    assert limits == [pytest.approx(0.75 * float(hidden.norm())), None]


def test_a_resumed_memit_sequence_is_the_whole_one(model, setting):
    tokenizer, windows, _ = setting
    facts = [FACT, ("Rome", " is in", " Peru")]
    chols, saved = {lay: memit.factor(_cov()) for lay in (1, 2)}, []
    whole = memit.fit_sequence(model, tokenizer, facts, windows, [1, 2], chols, 1.0,
                               save=lambda e: saved.append(len(e)))  # fmt: skip
    assert saved == [1, 2]
    more = memit.fit_sequence(model, tokenizer, facts, windows, [1, 2], chols, 1.0, whole[:1])
    assert torch.allclose(more[1][1][0], whole[1][1][0], rtol=1e-3, atol=1e-5)


def _parts():
    k = torch.tensor([1.0, 0.0])
    return [(torch.tensor([3.0, 0.0]), torch.tensor([1.0, 0.0]), k),
            (torch.tensor([0.0, 4.0]), torch.tensor([0.5, 0.0]), k)]  # fmt: skip


def test_deltas_at_sums_the_edits_and_matches_each_layers_norm():
    names = [rome_keep.param_name(lay) for lay in (1, 2)]
    edits = [_parts(), _parts(), _parts()]
    got = memit.deltas_at(edits, [1, 2], (0, 1, 3), "memit", 5)
    assert sorted(got) == [0, 2]  # the indices of 1 and 3 edits
    assert torch.equal(got[2][names[0]], 3 * torch.outer(*_parts()[0][:2]))
    null = memit.deltas_at(edits, [1, 2], (1,), "random", 5)[0]
    assert float(null[names[0]].norm()) == pytest.approx(3.0)
    assert float(null[names[1]].norm()) == pytest.approx(2.0)
    # The last layer's null is the draw of a sequence that edits that layer alone.
    alone = rs.deltas([_parts()[1]], "random", 5)[0]
    assert torch.equal(null[names[1]], alone)
    assert not torch.allclose(null[names[0]] / 3, null[names[1]] / 2)


def test_memit_fact_rows_give_the_norm_over_layers():
    row = memit.fact_rows([FACT], [_parts()])[0]
    assert row["edit_norm"] == pytest.approx(13**0.5, abs=1e-5)
    assert (row["layer_norms"], row["written"], row["object"]) == ([3.0, 2.0], [1.0, 0.5], "Spain")
    assert row["resid_norms"] == [3.0, 4.0]


def test_distance_over_several_layers():
    delta = {"a": torch.full((1, 1), 3.0), "b": torch.full((1, 1), 4.0)}
    weight = {"a": torch.full((1, 1), 6.0), "b": torch.full((1, 1), 8.0)}
    assert rs.distance(delta, weight) == pytest.approx(0.5)


def test_run_checkpoints_takes_several_layers(monkeypatch, tmp_path):
    seen = []

    def checkpoint(env, kind, n, delta, facts):
        seen.append((kind, n, float(delta["a"].sum())))
        return [{"table": "checkpoint", "condition": kind, "edits": n, "keeps_above": 1,
                 "keeps_below": 2, "distance": 0.0, "retention": 0.0, "loss": 3.0}]  # fmt: skip

    monkeypatch.setattr(rs, "checkpoint", checkpoint)
    env = {"weight": {"a": torch.ones(1, 1)}, "fields": {"editor": "memit", "null_seed": 1},
           "deltas": lambda edits, kind, seed: {1: {"a": torch.full((1, 1), 7.0)}}}  # fmt: skip
    assert rs.run_checkpoints(env, [], [], [], tmp_path / "r.jsonl", [0, 2], None)
    assert seen == [("memit", 0, 0.0), ("memit", 2, 7.0), ("random", 0, 0.0), ("random", 2, 7.0)]


def test_checkpoint_takes_a_change_by_parameter_name(monkeypatch, model):
    def run_condition(runner, batches, records, base, state, change, fields):
        assert change == {"a": 0}
        return [dict(fields)]

    monkeypatch.setattr(rs, "run_condition", run_condition)
    monkeypatch.setattr(rs, "distance", lambda delta, weight: 0.0)
    monkeypatch.setattr(rs, "changed", lambda m, change: memit.changed(m, {}))
    runner = type("R", (), {"model": model, "tokenizer": _Tokenizer()})()
    env = {"runner": runner, "batches": [torch.ones(1, 3, dtype=torch.long)], "records": [],
           "base": None, "state": None, "weight": {}}  # fmt: skip
    assert rs.checkpoint(env, "memit", 0, {"a": 0}, [])[0]["condition"] == "memit"


def test_growth_splits_each_norm_and_the_arms_differ(monkeypatch, model, setting):
    monkeypatch.setattr(rome_fit, "V_STEPS", 2)  # the split holds at any number of steps
    tokenizer, windows, _ = setting
    facts, chol = [FACT, ("Rome", " is in", " Peru")] * 5, memit.factor(_cov())
    arms = {}
    for arm in ("alone", "sequence", "fixed"):
        limits = [r["limit"] for r in arms["alone"]] if arm == "fixed" else None
        arms[arm] = rome_growth.grow(model, tokenizer, facts, windows, chol, arm, limits, 2)
    for r in arms["sequence"]:
        assert r["edit_norm"] == pytest.approx(r["resid_norm"] * r["key_gain"], rel=1e-3)
        assert r["clamped"] == (r["resid_norm"] >= 0.999 * r["limit"])
    assert all(isinstance(r["hit"], bool) for rows in arms.values() for r in rows)
    assert arms["alone"][0]["edit_norm"] == arms["alone"][2]["edit_norm"]  # no earlier edits
    assert arms["sequence"][0]["edit_norm"] == arms["alone"][0]["edit_norm"]
    assert arms["sequence"][2]["edit_norm"] != arms["alone"][2]["edit_norm"]
    assert [r["limit"] for r in arms["fixed"]] == [r["limit"] for r in arms["alone"]]


def test_moments_are_cached(monkeypatch, tmp_path, model):
    reads = []
    monkeypatch.setattr(ms, "sample_windows",
                        lambda tok, n: reads.append(n) or [torch.ones(1, 2)] * 4)  # fmt: skip
    monkeypatch.setattr(ms, "second_moment", lambda m, windows, layer: _cov())
    chols, ctx = ms.load_moments(model, None, [0, 1], tmp_path / "c")
    again, _ = ms.load_moments(model, None, [0, 1], tmp_path / "c")
    assert len(reads) == 1 and len(ctx) == 3 and torch.equal(chols[1], again[1])


def test_the_pilot_prints_each_lambdas_share(monkeypatch, capsys):
    monkeypatch.setattr(ms, "fit_sequence", lambda *a: [_parts()])
    rows = ms.pilot(None, None, [FACT], [], [1, 2], {})
    assert [r["lambda"] for r in rows] == list(ms.LADDER)
    assert rows[0]["written_mean"] == 0.75 and rows[0]["written_min"] == 0.5
    assert capsys.readouterr().out.count("pilot") == len(ms.LADDER)


def test_only_the_asked_neurons_records_are_read(monkeypatch, tmp_path):
    root = tmp_path / "experiments" / "m" / "L1"
    for name in ("N4-positive", "N4-negative", "N42-positive"):
        (root / name).mkdir(parents=True)
        (root / name / "a.json").write_text("{}")
    (tmp_path / "errata.jsonl").write_text("")
    seen = []

    def verified(wiki, model):
        seen.extend(sorted(str(p.relative_to(wiki)) for p in wiki.rglob("*") if p.is_file()))
        record = SimpleNamespace(submission=SimpleNamespace(
            identifier=SimpleNamespace(slug="m/L1/N4-positive")))  # fmt: skip
        return [record]

    monkeypatch.setattr(ms, "verified_records", verified)
    assert len(ms.load_records(tmp_path, {"m/L1/N4-positive"})) == 1
    assert seen == ["errata.jsonl", "experiments/m/L1/N4-negative/a.json",
                    "experiments/m/L1/N4-positive/a.json"]  # fmt: skip
    with pytest.raises(ValueError, match="N42-positive"):
        ms.load_records(tmp_path, {"m/L1/N4-positive", "m/L1/N42-positive"})


@pytest.mark.parametrize("cap", ["hidden", "output"])
def test_held_limit_uses_the_base_for_each_edit(model, setting, cap, monkeypatch):
    tokenizer, windows, ctxs = setting
    batches = rome_fit.prompt_batches(tokenizer, ctxs, FACT[1], "cpu")
    module = model.gpt_neox.layers[2] if cap == "hidden" else rome_keep.down(model, 2)
    base = rome_fit.read_at(model, module, batches, output=True)
    limits = []

    def capture(*args):
        limits.append(args[-1])
        return {"delta": torch.ones_like(base)}

    monkeypatch.setattr(memit, "fit", capture)
    chols = {2: memit.factor(_cov())}
    memit.fit_sequence(
        model, tokenizer, [FACT, FACT], windows, [2], chols, 0.0, cap=cap, hold_scale=0.5
    )
    expected = 0.5 * (0.75 if cap == "hidden" else 4) * float(base.norm())
    assert limits == pytest.approx([expected, expected])


def test_progress_counts_only_new_edits(tmp_path, monkeypatch, capsys):
    path = tmp_path / "edits.pt"
    monkeypatch.setattr(ms.time, "monotonic", lambda: 70)
    ms.progress_writer(path, 10, 1, 4)([1, 2])
    assert torch.load(path) == [1, 2]
    assert "edit 2/4, about 2.0 min left" in capsys.readouterr().err
