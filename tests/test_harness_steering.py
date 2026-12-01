from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.identifiers import FeatureIdentifier, HeadIdentifier
from openinterpretability.core.schemas import NeuronIdentifier
from openinterpretability.harness import steering
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.steering import steering_interventions, steering_samples
from openinterpretability.harness.units import FeatureUnit, HeadUnit, NeuronUnit
from tests.conftest import N_LAYERS, FakeTokenizer

UNIT = NeuronUnit(
    NeuronIdentifier(model_name="toy", layer=N_LAYERS - 1, neuron_idx=4, pole="positive")
)


def greedy_ids(runner, ids, steps):
    seq = torch.tensor([ids])
    for _ in range(steps):
        seq = torch.cat([seq, runner.forward({"input_ids": seq})[:, -1:].argmax(-1)], dim=1)
    return seq[0, len(ids) :].tolist()


def test_a_continuation_stops_before_the_end_of_text_token(toy_model):
    runner = NeuronHookRunner(toy_model, FakeTokenizer())
    ids = runner.tokenizer.encode("abc")
    tokens = greedy_ids(runner, ids, 4)
    # Make the second generated token the end of text, so the text keeps only the first.
    tokenizer = FakeTokenizer()
    tokenizer.eos_token_id = tokens[1]
    runner = NeuronHookRunner(toy_model, tokenizer)
    samples = steering_samples(runner, UNIT, 1.0, prompts=("abc",), max_new_tokens=4)
    first = tokens[: tokens.index(tokens[1])]
    assert samples.samples[0].baseline == tokenizer.decode(first)


def test_steering_samples_need_a_tokenizer(toy_model):
    with pytest.raises(ValueError) as exc:
        steering_samples(NeuronHookRunner(toy_model), UNIT, 1.0)
    assert str(exc.value) == "steering samples need a tokenizer"


def test_steering_interventions_match_activation_device_and_dtype():
    ablate = torch.tensor([False, True])
    clamp = torch.tensor([float("nan"), 2.0], dtype=torch.float32)

    neuron_iv = steering_interventions(None, UNIT, ablate, clamp)
    steer = neuron_iv["interventions"][UNIT.ident.layer]
    act = torch.empty(2, 3, 6, device="meta", dtype=torch.float64)
    steered = steer(act)
    assert steered.device.type == "meta" and steered.dtype == torch.float64

    feat_id = FeatureIdentifier(model_name="toy", layer=0, dictionary="d", feature_idx=1)
    fake_dict = SimpleNamespace(
        w_dec=torch.empty(2, 4, device="meta", dtype=torch.float32),
        feature=lambda x, f: torch.empty(2, 3, device="meta", dtype=torch.float64),
    )

    class MetaFeatureUnit(FeatureUnit):
        def dictionary(self, runner):
            return fake_dict

    f_unit = MetaFeatureUnit(feat_id, SimpleNamespace(input_site="mlp_out"))
    feat_iv = steering_interventions(None, f_unit, ablate, clamp)
    _, steer_latent = feat_iv["dictionary_interventions"][0]
    out = torch.empty(2, 3, 4, device="meta", dtype=torch.float16)
    steered_out = steer_latent(torch.empty(2, 3, 4, device="meta"), out)
    assert steered_out.device.type == "meta" and steered_out.dtype == torch.float16


def test_steering_samples_head_error_ablate_mask_and_encode_kwargs(toy_model, monkeypatch):
    head = HeadUnit(HeadIdentifier(model_name="toy", layer=0, head_idx=0), torch.zeros(4))
    runner = NeuronHookRunner(toy_model, FakeTokenizer())
    with pytest.raises(ValueError) as exc:
        steering_samples(runner, head, 1.0)
    assert str(exc.value) == "HeadUnit has no clamped-high setting to steer with"

    seen = {}
    real_iv = steering.steering_interventions

    def spy_iv(r, unit, ablate, clamp):
        seen["runner"] = r
        seen["ablate"] = ablate.tolist()
        return real_iv(r, unit, ablate, clamp)

    class SpyTokenizer(FakeTokenizer):
        def __init__(self):
            self.kwargs = []

        def encode(self, text, **kwargs):
            self.kwargs.append(kwargs)
            return super().encode(text)

    tok = SpyTokenizer()
    runner2 = NeuronHookRunner(toy_model, tok)
    monkeypatch.setattr(steering, "steering_interventions", spy_iv)
    steering_samples(runner2, UNIT, 1.0, prompts=("ab",), multiples=(1.0, 2.0), max_new_tokens=1)
    assert seen == {"runner": runner2, "ablate": [False, True, False, False]}
    assert tok.kwargs == [{"add_special_tokens": True}]
