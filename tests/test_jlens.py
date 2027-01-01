from types import SimpleNamespace

import pytest
import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.readouts import jlens
from openinterpretability.harness.readouts.jlens import (
    direction_lens,
    transported_direction,
    vocabulary_lens,
)
from tests.conftest import D_MODEL, N_LAYERS, FakeTokenizer

IDS = torch.tensor([[1, 5, 7, 2, 9], [3, 3, 8, 1, 4]])


def exact_transport(runner, ids, layer, direction):
    """Return the quantity that the lens estimates, by autograd.

    That is d/dε of Σ_t' h_final,t', with ε·direction added at every position. It is
    divided by the number of (t ≤ t') pairs.
    """
    eps = torch.zeros((), requires_grad=True)
    captured = []
    module = runner.final_norm() or runner.model.get_output_embeddings()
    handle = module.register_forward_pre_hook(lambda _m, args: captured.append(args[0]))
    try:
        with (
            torch.enable_grad(),
            runner.hooks(output_interventions={layer: lambda out: out + eps * direction}),
        ):
            runner.forward(runner.encode(ids))
            total = captured[-1].sum(dim=(0, 1))  # [d_model]
            rows = [
                torch.autograd.grad(total[i], eps, retain_graph=True)[0] for i in range(len(total))
            ]
    finally:
        handle.remove()
    seq = ids.shape[1]
    pairs = ids.shape[0] * seq * (seq + 1) // 2
    return torch.stack(rows) / pairs


@pytest.mark.parametrize("layer", [0, 1])
def test_finite_difference_matches_autograd(toy_model, layer):
    runner = NeuronHookRunner(toy_model)
    direction = runner.neuron_output_direction(layer, 3)
    estimate = transported_direction(runner, IDS, layer, direction)
    exact = exact_transport(runner, IDS, layer, direction)
    torch.testing.assert_close(estimate, exact, atol=1e-4, rtol=1e-3)


def test_last_layer_jacobian_is_scaled_identity(toy_model):
    """Nothing follows the last MLP, so both lenses agree.

    J_{t,t'} is I when t' = t, and 0 for later t'. So the average over (t <= t') pairs is
    I * 2/(seq+1).
    """
    runner = NeuronHookRunner(toy_model)
    direction = runner.neuron_output_direction(N_LAYERS - 1, 3)
    transported = transported_direction(runner, IDS, N_LAYERS - 1, direction)
    seq = IDS.shape[1]
    torch.testing.assert_close(transported, direction * 2 / (seq + 1), atol=1e-4, rtol=1e-3)


def test_vocabulary_lens(toy_runner):
    lens = vocabulary_lens(toy_runner, ["hello world", "abc"], N_LAYERS - 1, 3, "positive", k=4)
    assert lens.overlap == 1.0 and lens.direction_cosine == pytest.approx(1.0, abs=1e-4)
    assert lens.logit_promoted == lens.jacobian_promoted
    assert lens.prompts == 2
    for side in ("logit_promoted", "logit_suppressed", "jacobian_promoted", "jacobian_suppressed"):
        assert len(getattr(lens, f"{side}_z")) == 4
    assert lens.jacobian_promoted_z == sorted(lens.jacobian_promoted_z, reverse=True)
    assert lens.jacobian_promoted_z[0] > 0 > lens.jacobian_suppressed_z[0]
    assert lens.jacobian_suppressed_z == sorted(lens.jacobian_suppressed_z)

    early = vocabulary_lens(toy_runner, ["hello world", "abc"], 0, 3, "positive", k=4)
    assert -1 <= early.direction_cosine <= 1 and len(early.jacobian_promoted) == 4

    neg = vocabulary_lens(toy_runner, ["hello world"], N_LAYERS - 1, 3, "negative", k=4)
    assert neg.logit_promoted == lens.logit_suppressed  # the negative pole writes −w


def test_gpt2_uses_final_layernorm(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2)
    assert runner.final_norm() is tiny_gpt2.transformer.ln_f
    direction = runner.neuron_output_direction(0, 7)
    estimate = transported_direction(runner, IDS, 0, direction)
    exact = exact_transport(runner, IDS, 0, direction)
    torch.testing.assert_close(estimate, exact, atol=1e-4, rtol=1e-3)
    assert estimate.shape == (32,) and D_MODEL == 8


def test_jlens_exact_norm_decode_rounding_clamping_and_defaults(toy_model, monkeypatch):
    assert jlens._rounded(torch.tensor([1.0 / 3.0])) == [0.3333]

    ln = torch.nn.LayerNorm(4)
    with torch.no_grad():
        ln.weight.copy_(torch.tensor([2.0, 3.0, 4.0, 5.0]))
    v = torch.tensor([1.0, 2.0, 4.0, 9.0])
    got = jlens._through_final_norm(SimpleNamespace(final_norm=lambda: ln), v)
    torch.testing.assert_close(got, (v - v.mean()) * ln.weight.detach())

    unembed = torch.tensor([[1.0, 0.0], [1.2, 0.0], [1.4, 0.0], [1.8, 0.0]], dtype=torch.float32)
    fake_runner = SimpleNamespace(
        final_norm=lambda: None,
        model=SimpleNamespace(get_output_embeddings=lambda: SimpleNamespace(weight=unembed)),
    )
    seen_dev = []

    class SpyVec:
        def __init__(self, t):
            self._t = t

        def float(self):
            return self

        def to(self, dev):
            seen_dev.append(dev)
            return self._t.to(dev)

    top, bottom, kurt, top_z, bot_z = jlens._decode(
        fake_runner, SpyVec(torch.tensor([1.0, 0.0])), k=2
    )
    scores = unembed @ torch.tensor([1.0, 0.0])
    z = (scores - scores.mean()) / scores.std()
    assert seen_dev == [unembed.device]
    assert top == [3, 2] and bottom == [0, 1]
    assert kurt == pytest.approx(float((z**4).mean()))
    assert top_z == jlens._rounded(z[top]) and bot_z == jlens._rounded(z[bottom])

    runner = NeuronHookRunner(toy_model, FakeTokenizer())
    pos = vocabulary_lens(runner, ["abc"], N_LAYERS - 1, 3, "positive")
    assert len(pos.logit_promoted) == 10
    w_pos = runner.neuron_output_direction(N_LAYERS - 1, 3).float()
    want_top = (toy_model.lm_head.weight.detach().float() @ w_pos).topk(10).indices.tolist()
    assert pos.logit_promoted == [runner.tokenizer.decode([i]) for i in want_top]

    tokless = NeuronHookRunner(toy_model)
    no_tok = direction_lens(tokless, IDS, N_LAYERS - 1, w_pos)
    assert len(no_tok.logit_promoted) == 10
    assert no_tok.logit_promoted == [str(i) for i in want_top]

    # Exact rounding & clamping on overlap, cosine, kurtosis, and device cast.
    decode_results = iter(
        [
            ([0, 1, 2], [3, 4, 5], 2.123456, [1.0, 0.5, 0.1], [-1.0, -0.5, -0.1]),
            ([0, 6, 7], [3, 8, 9], 3.987654, [1.0, 0.5, 0.1], [-1.0, -0.5, -0.1]),
        ]
    )
    monkeypatch.setattr(jlens, "_decode", lambda r, vec, k: next(decode_results))
    monkeypatch.setattr(
        jlens, "transported_direction", lambda r, p, layer, d: torch.empty(8, device="meta")
    )
    seen_cos = []

    def fake_cos(a, b, dim=0):
        seen_cos.append(a.device.type)
        return torch.tensor(1.0 / 3.0)

    monkeypatch.setattr(torch.nn.functional, "cosine_similarity", fake_cos)
    lens_mid = direction_lens(runner, ["ab"], 0, w_pos, k=3)
    assert seen_cos == ["meta"]
    assert lens_mid.overlap == 0.3333
    assert lens_mid.direction_cosine == 0.333333
    assert lens_mid.logit_kurtosis == 2.1235
    assert lens_mid.jacobian_kurtosis == 3.9877

    for raw, want in ((1.5, 1.0), (-1.5, -1.0)):
        monkeypatch.setattr(
            jlens,
            "_decode",
            lambda r, vec, k: ([0], [1], 1.0, [1.0], [-1.0]),
        )
        monkeypatch.setattr(
            torch.nn.functional, "cosine_similarity", lambda a, b, dim=0, val=raw: torch.tensor(val)
        )
        assert direction_lens(runner, ["ab"], 0, w_pos, k=1).direction_cosine == want
