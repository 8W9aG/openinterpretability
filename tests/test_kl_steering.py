from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.analysis.steering import (
    KLSteeredSet,
    KLSteeredTexts,
    SteeringSamples,
)
from openinterpretability.core.schemas import HeadIdentifier, NeuronIdentifier
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching import kl_steering
from openinterpretability.harness.patching.kl_steering import (
    OUTPUT_PROMPTS,
    TARGET_KLS,
    TOLERANCE,
    _next_log_probs,
    calibrate_offsets,
    kl_steered_texts,
    offset_interventions,
)
from openinterpretability.harness.patching.steering import _continue
from openinterpretability.harness.units import FeatureUnit, HeadUnit, NeuronUnit
from tests.conftest import N_LAYERS, FakeTokenizer

PROMPTS = ("abc", "hello there")


def unit(pole, layer=N_LAYERS - 1, idx=4):
    return NeuronUnit(NeuronIdentifier(model_name="toy", layer=layer, neuron_idx=idx, pole=pole))


def kl(runner, u, ids, offset):
    base = _next_log_probs(runner, ids, torch.zeros(1), u)
    steered = _next_log_probs(runner, ids, torch.tensor([offset]), u)
    return float((base.exp() * (base - steered)).sum())


def test_defaults_are_two_sizes_in_both_signs_on_three_prompts():
    assert TARGET_KLS == (-0.5, -0.25, 0.25, 0.5)
    assert len(OUTPUT_PROMPTS) == 3


@pytest.mark.parametrize("pole", ["positive", "negative"])
def test_the_offset_is_added_toward_the_pole_in_each_row(pole):
    act = torch.zeros(3, 2, 6)
    act[..., 4] = 1.0
    iv = offset_interventions(None, unit(pole), torch.tensor([0.0, 2.0, -0.5]))
    out = iv["interventions"][N_LAYERS - 1](act)
    sign = 1.0 if pole == "positive" else -1.0
    expected = torch.tensor([1.0, 1.0 + 2.0 * sign, 1.0 - 0.5 * sign])
    torch.testing.assert_close(out[..., 4], expected[:, None].expand(3, 2))
    assert act[..., 4].eq(1.0).all()  # the input is not changed in place
    assert out[..., :4].eq(0).all() and out[..., 5].eq(0).all()


def test_a_latent_adds_the_offset_times_its_decoder_direction():
    from openinterpretability.core.identifiers import FeatureIdentifier

    w_dec = torch.tensor([[1.0, 0.0], [0.5, -2.0]])
    ident = FeatureIdentifier(model_name="toy", layer=0, dictionary="d", feature_idx=1)

    class Unit(FeatureUnit):
        def dictionary(self, runner):
            return SimpleNamespace(steps=w_dec, write=lambda x, moved: moved)

    latent = Unit(ident, SimpleNamespace(input_site="mlp_out"))
    iv = offset_interventions(None, latent, torch.tensor([0.0, 2.0]))
    site, steer = iv["dictionary_interventions"][0]
    assert site == "mlp_out"
    out = steer(None, torch.ones(2, 3, 2, dtype=torch.float16))
    assert out.dtype == torch.float16
    torch.testing.assert_close(out[0], torch.ones(3, 2, dtype=torch.float16))
    torch.testing.assert_close(out[1], torch.tensor([[2.0, -3.0]] * 3, dtype=torch.float16))


def test_a_head_has_no_offset_and_no_texts(toy_runner):
    head = HeadUnit(HeadIdentifier(model_name="toy", layer=0, head_idx=0), torch.zeros(4))
    assert offset_interventions(toy_runner, head, torch.zeros(1)) is None
    with pytest.raises(ValueError) as exc:
        kl_steered_texts(toy_runner, head, 1.0)
    assert str(exc.value) == "HeadUnit has no direction to steer along"


def test_a_head_has_no_next_token_log_probs(toy_runner):
    head = HeadUnit(HeadIdentifier(model_name="toy", layer=0, head_idx=0), torch.zeros(4))
    with pytest.raises(ValueError, match="HeadUnit has no direction to steer along"):
        _next_log_probs(toy_runner, [1, 2], torch.zeros(1), head)


def test_a_kl_exactly_at_the_tolerance_stops_the_search(toy_runner, monkeypatch):
    calls = []
    real = kl_steering._next_log_probs

    def no_effect(runner, ids, offset, u):
        calls.append(offset.tolist())
        # One row, copied: a batch of n rows can differ from one row by float noise.
        return real(runner, ids, torch.zeros(1), u).expand(len(offset), -1)

    monkeypatch.setattr(kl_steering, "_next_log_probs", no_effect)
    # A KL of 0 is 100% from its target, so a tolerance of 1.0 is met at once.
    monkeypatch.setattr(kl_steering, "TOLERANCE", 1.0)
    encoded = [toy_runner.tokenizer.encode("abc")]
    assert calibrate_offsets(toy_runner, unit("positive"), 2.0, encoded, (0.5,)) == ([2.0], [0.0])
    assert calls == [[0.0], [2.0]]


def test_texts_need_a_tokenizer(toy_model):
    with pytest.raises(ValueError) as exc:
        kl_steered_texts(NeuronHookRunner(toy_model), unit("positive"), 1.0)
    assert str(exc.value) == "steered texts need a tokenizer"


def test_offset_zero_gives_the_baseline(toy_runner):
    ids = toy_runner.tokenizer.encode("abc")
    assert kl(toy_runner, unit("positive"), ids, 0.0) == pytest.approx(0.0, abs=1e-7)
    assert kl(toy_runner, unit("positive"), ids, 3.0) > 0.0


@pytest.mark.parametrize("pole", ["positive", "negative"])
def test_each_found_offset_gives_its_target_kl(toy_runner, pole):
    u = unit(pole)
    encoded = [toy_runner.tokenizer.encode(p) for p in PROMPTS]
    offsets, kls = calibrate_offsets(toy_runner, u, 1.0, encoded, TARGET_KLS)
    for target, m, k in zip(TARGET_KLS, offsets, kls, strict=True):
        assert abs(k / abs(target) - 1) <= TOLERANCE
        signed = m if target > 0 else -m
        measured = sum(kl(toy_runner, u, ids, signed) for ids in encoded) / len(encoded)
        assert measured == pytest.approx(k, rel=1e-4)
    # The larger target needs the larger offset, in each sign.
    assert offsets[0] > offsets[1] and offsets[3] > offsets[2]


def test_a_unit_with_no_effect_stops_at_the_cap(toy_runner, monkeypatch):
    calls = []
    real = kl_steering._next_log_probs

    def no_effect(runner, ids, offset, u):
        calls.append(offset.tolist())
        # One row, copied: a batch of n rows can differ from one row by float noise.
        return real(runner, ids, torch.zeros(1), u).expand(len(offset), -1)

    monkeypatch.setattr(kl_steering, "_next_log_probs", no_effect)
    monkeypatch.setattr(kl_steering, "MAX_DOUBLINGS", 3)
    encoded = [toy_runner.tokenizer.encode("abc")]
    offsets, kls = calibrate_offsets(toy_runner, unit("positive"), 1.0, encoded, (-0.5, 0.25))
    assert offsets == [8.0, 8.0] and kls == [0.0, 0.0]
    # One baseline, then 1, 2, 4 and 8: the search stops at the cap.
    assert calls == [[0.0], [-1.0, 1.0], [-2.0, 2.0], [-4.0, 4.0], [-8.0, 8.0]]


def test_texts_are_the_baseline_and_each_sets_greedy_continuations(toy_runner):
    u = unit("positive")
    texts = kl_steered_texts(toy_runner, u, 1.0, prompts=PROMPTS, max_new_tokens=4)
    assert texts.prompts == list(PROMPTS) and texts.max_new_tokens == 4
    assert [s.target_kl for s in texts.sets] == list(TARGET_KLS)
    encoded = [toy_runner.tokenizer.encode(p) for p in PROMPTS]
    iv = offset_interventions(toy_runner, u, torch.zeros(len(PROMPTS)))
    assert texts.baseline == _continue(toy_runner, encoded, iv, 4)
    for s in texts.sets:
        signed = s.offset if s.target_kl > 0 else -s.offset
        iv = offset_interventions(toy_runner, u, torch.full((len(PROMPTS),), signed))
        assert s.texts == _continue(toy_runner, encoded, iv, 4)
        assert abs(s.kl / abs(s.target_kl) - 1) <= TOLERANCE
    assert kl_steered_texts(toy_runner, u, 1.0, prompts=PROMPTS, max_new_tokens=4) == texts


def test_every_set_has_one_text_per_prompt():
    good = KLSteeredSet(target_kl=0.25, offset=1.0, kl=0.25, texts=["a", "b"])
    KLSteeredTexts(prompts=["x", "y"], max_new_tokens=2, baseline=["a", "b"], sets=[good])
    with pytest.raises(ValueError, match="1 texts for 2 prompts"):
        KLSteeredTexts(prompts=["x", "y"], max_new_tokens=2, baseline=["a"], sets=[good])
    bad = good.model_copy(update={"texts": ["a", "b", "c"]})
    with pytest.raises(ValueError, match="3 texts for 2 prompts"):
        KLSteeredTexts(prompts=["x", "y"], max_new_tokens=2, baseline=["a", "b"], sets=[bad])


def test_older_samples_have_no_calibrated_texts():
    data = {"clamp_unit": 1.0, "multiples": [1.0], "max_new_tokens": 2, "samples": []}
    assert SteeringSamples.model_validate(data).kl_calibrated is None


def test_a_model_with_generate_steers_every_new_token(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    u = NeuronUnit(NeuronIdentifier(model_name="tiny", layer=1, neuron_idx=3, pole="positive"))
    texts = kl_steered_texts(runner, u, 1.0, prompts=PROMPTS, max_new_tokens=6)
    assert all(len(s.texts) == len(PROMPTS) for s in texts.sets)
    for s in texts.sets:
        assert s.offset > 0 and s.kl > 0
    assert any(t != b for s in texts.sets for t, b in zip(s.texts, texts.baseline, strict=True))


def test_the_search_keeps_the_nearest_offset_when_it_runs_out_of_steps(toy_runner, monkeypatch):
    calls = []
    real = kl_steering._next_log_probs

    def counted(runner, ids, offset, u):
        calls.append(offset.tolist())
        return real(runner, ids, offset, u)

    monkeypatch.setattr(kl_steering, "_next_log_probs", counted)
    monkeypatch.setattr(kl_steering, "TOLERANCE", 0.0)
    monkeypatch.setattr(kl_steering, "MAX_DOUBLINGS", 10)
    monkeypatch.setattr(kl_steering, "BISECTIONS", 2)
    u, ids = unit("positive"), toy_runner.tokenizer.encode("abc")
    offsets, kls = calibrate_offsets(toy_runner, u, 1.0, [ids], (0.5,))
    # One baseline, then the 13 steps that the loop allows.
    assert len(calls) == 1 + 10 + 2 + 1
    tried = [c[0] for c in calls[1:]]
    errors = [abs(kl(toy_runner, u, ids, m) / 0.5 - 1) for m in tried]
    assert offsets == [tried[errors.index(min(errors))]]
    assert kls[0] == pytest.approx(kl(toy_runner, u, ids, offsets[0]), rel=1e-4)


def test_the_texts_use_offset_zero_then_each_targets_signed_offset(toy_runner, monkeypatch):
    seen = []
    real = kl_steering.offset_interventions

    def spy(runner, u, offset):
        assert runner is toy_runner
        seen.append(offset.tolist())
        return real(runner, u, offset)

    monkeypatch.setattr(kl_steering, "offset_interventions", spy)
    texts = kl_steered_texts(toy_runner, unit("positive"), 1.0, prompts=PROMPTS, max_new_tokens=2)
    m = [s.offset for s in texts.sets]
    assert seen[-1] == pytest.approx([0.0, 0.0, -m[0], -m[0], -m[1], -m[1], m[2], m[2], m[3], m[3]])
