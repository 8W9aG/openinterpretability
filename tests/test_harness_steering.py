from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.identifiers import FeatureIdentifier, HeadIdentifier
from openinterpretability.core.schemas import NeuronIdentifier
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching import steering, steering_fluency
from openinterpretability.harness.patching.steering import steering_interventions, steering_samples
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
        steps=torch.empty(2, 4, device="meta", dtype=torch.float32),
        write=lambda x, moved: moved,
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

    def spy_iv(r, unit, ablate, clamp, direction=None):
        # The first call builds the samples' own rows; later calls are the control's KLs.
        seen.setdefault("runner", r)
        seen.setdefault("ablate", ablate.tolist())
        return real_iv(r, unit, ablate, clamp, direction)

    class SpyTokenizer(FakeTokenizer):
        def __init__(self):
            self.kwargs = []

        def encode(self, text, **kwargs):
            self.kwargs.append(kwargs)
            return super().encode(text)

    tok = SpyTokenizer()
    runner2 = NeuronHookRunner(toy_model, tok)
    monkeypatch.setattr(steering, "steering_interventions", spy_iv)
    steering_samples(
        runner2,
        UNIT,
        1.0,
        output_effect="writes digits",
        prompts=("ab",),
        multiples=(1.0, 2.0),
        max_new_tokens=1,
    )
    assert seen == {"runner": runner2, "ablate": [False, True, False, False]}
    assert tok.kwargs == [{"add_special_tokens": True}, {"add_special_tokens": True}]


def test_the_control_neuron_is_seeded_and_never_the_target():
    for idx in range(5):
        picks = {steering.control_neuron(5, idx, seed) for seed in range(40)}
        assert picks == set(range(5)) - {idx}
    assert steering.control_neuron(12, 4, 3) == steering.control_neuron(12, 4, 3)
    with pytest.raises(ValueError) as exc:
        steering.control_neuron(1, 0, 0)
    assert str(exc.value) == "a layer of 1 neuron has no other neuron to control with"


@pytest.mark.parametrize("pole", ["positive", "negative"])
def test_a_neuron_control_clamps_another_neuron_to_the_same_signed_value(pole, monkeypatch):
    from tests.conftest import D_MLP

    unit = NeuronUnit(NeuronIdentifier(model_name="toy", layer=1, neuron_idx=4, pole=pole))
    runner = SimpleNamespace(mlp_width=lambda layer: D_MLP if layer == 1 else 0)
    clamp = torch.tensor([float("nan"), 2.0])
    real_iv, runners = steering.steering_interventions, []

    def spy_iv(r, *args):
        runners.append(r)
        return real_iv(r, *args)

    monkeypatch.setattr(steering, "steering_interventions", spy_iv)
    iv, j = steering.control_interventions(runner, unit, clamp, seed=5)
    assert runners == [runner]
    assert j == steering.control_neuron(D_MLP, 4, 5)
    act = torch.ones(2, 3, D_MLP)
    out = iv["interventions"][1](act)
    expected = act.clone()
    expected[1, :, j] = 2.0 if pole == "positive" else -2.0
    assert torch.equal(out, expected)


def test_a_latent_control_adds_a_random_direction_with_the_decoder_norm():
    decoder = torch.tensor([[3.0, 0.0, 4.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    fake_dict = SimpleNamespace(steps=decoder, write=lambda x, moved: moved)

    class FakeFeatureUnit(FeatureUnit):
        def dictionary(self, runner):
            return fake_dict

    ident = FeatureIdentifier(model_name="toy", layer=2, dictionary="d", feature_idx=0)
    unit = FakeFeatureUnit(ident, SimpleNamespace(input_site="mlp_out"))
    clamp = torch.tensor([float("nan"), 2.0, 1.0])
    iv, neuron = steering.control_interventions(None, unit, clamp, seed=0)
    assert neuron is None
    site, hook = iv["dictionary_interventions"][2]
    assert site == "mlp_out"
    out = torch.zeros(3, 2, 4, dtype=torch.float16)
    steered = hook(None, out)
    assert steered.dtype == torch.float16
    assert torch.equal(steered[0], out[0])
    added = steered[2, 0].float()
    assert added.norm().item() == pytest.approx(5.0, rel=1e-2)
    assert torch.allclose(steered[1].float(), 2 * added.expand(2, 4), atol=1e-2)
    assert torch.allclose(steered[2, 1].float(), added)
    direction = torch.randn(4, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(added, direction * (5.0 / direction.norm()), atol=1e-2)
    again, _ = steering.control_interventions(None, unit, clamp, seed=0)
    assert torch.equal(again["dictionary_interventions"][2][1](None, out), steered)


def test_a_head_has_no_control():
    head = HeadUnit(HeadIdentifier(model_name="toy", layer=0, head_idx=0), torch.zeros(4))
    with pytest.raises(ValueError) as exc:
        steering.control_interventions(None, head, torch.tensor([1.0]), 0)
    assert str(exc.value) == "HeadUnit has no clamped-high setting to steer with"


def test_next_token_kls_average_the_kl_of_the_next_token_over_prompts(toy_model):
    # float64: the function runs a batch of rows and the check runs one row at a time. In
    # float32, kernels for different batch sizes round differently, and the KL is small,
    # so the gap reached 1.1e-5 relative on CI (#10458).
    runner = NeuronHookRunner(toy_model.double(), FakeTokenizer())
    encoded = [runner.tokenizer.encode("abc"), runner.tokenizer.encode("de")]
    assert steering.next_token_kls(runner, encoded, [1.0, 2.0], lambda clamp: {}) == pytest.approx(
        [0.0, 0.0], abs=1e-6
    )
    seen = []

    def clamp_unit(clamp):
        seen.append(clamp.tolist())
        return steering_interventions(runner, UNIT, torch.zeros(len(clamp), dtype=bool), clamp)

    kls = steering.next_token_kls(runner, encoded, [3.0], clamp_unit)
    assert len(seen) == 1 and seen[0][1:] == [3.0] and seen[0][0] != seen[0][0]  # NaN baseline
    expected = 0.0
    for ids in encoded:
        base = runner.forward({"input_ids": torch.tensor([ids])})[0, -1].float().log_softmax(-1)
        clamp = torch.tensor([3.0])
        with runner.hooks(**steering_interventions(runner, UNIT, torch.tensor([False]), clamp)):
            steered = runner.forward({"input_ids": torch.tensor([ids])})[0, -1].float()
        steered = steered.log_softmax(-1)
        expected += (base.exp() * (base - steered)).sum().item() / len(encoded)
    # next_token_kls runs the prompts as one padded batch, and this loop runs them one at a
    # time. In float32 the two differ by about 1e-5 relative, by CPU kernel (#10556).
    assert kls[0] == pytest.approx(expected, rel=1e-4) and kls[0] > 0


def test_steering_samples_record_the_matched_control(toy_model):
    from tests.conftest import D_MLP

    runner = NeuronHookRunner(toy_model, FakeTokenizer())
    prompts = ("abc", "de")
    s = steering_samples(runner, UNIT, 3.0, prompts=prompts, multiples=(1.0, 4.0), max_new_tokens=3)
    ctl = s.control
    assert ctl.seed == steering.CONTROL_SEED == 0
    assert ctl.control_neuron == steering.control_neuron(D_MLP, UNIT.ident.neuron_idx, 0)
    encoded = [runner.tokenizer.encode(p, add_special_tokens=True) for p in prompts]

    def clamp_unit(clamp):
        return steering_interventions(runner, UNIT, torch.zeros(len(clamp), dtype=bool), clamp)

    def clamp_control(clamp):
        return steering.control_interventions(runner, UNIT, clamp, 0)[0]

    assert ctl.unit_kl == steering.next_token_kls(runner, encoded, [3.0, 12.0], clamp_unit)
    assert ctl.control_kl == steering.next_token_kls(runner, encoded, [3.0, 12.0], clamp_control)
    assert ctl.unit_kl != ctl.control_kl
    for i, sample in enumerate(s.samples):
        iv = clamp_control(torch.tensor([3.0, 12.0]))
        texts = steering._continue(runner, [encoded[i]] * 2, iv, 3)
        assert sample.control == texts
    other = steering_samples(runner, UNIT, 3.0, prompts=prompts, max_new_tokens=1, control_seed=1)
    assert other.control.seed == 1
    assert other.control.control_neuron == steering.control_neuron(D_MLP, UNIT.ident.neuron_idx, 1)


def test_steering_samples_give_a_latent_a_random_direction_control(toy_model):
    from tests.conftest import D_MODEL

    decoder = torch.randn(3, D_MODEL, generator=torch.Generator().manual_seed(1))
    fake_dict = SimpleNamespace(
        steps=decoder, feature=lambda x, f: x[..., f], write=lambda x, moved: moved
    )

    class ToyFeatureUnit(FeatureUnit):
        def dictionary(self, runner):
            assert isinstance(runner, NeuronHookRunner)  # the samples pass their runner on
            return fake_dict

    ident = FeatureIdentifier(model_name="toy", layer=1, dictionary="d", feature_idx=2)
    unit = ToyFeatureUnit(ident, SimpleNamespace(input_site="mlp_in"))
    runner = NeuronHookRunner(toy_model, FakeTokenizer())
    s = steering_samples(
        runner, unit, 4.0, prompts=("abc",), multiples=(1.0, 8.0), max_new_tokens=2
    )
    assert s.control.control_neuron is None
    assert len(s.samples[0].control) == 2
    assert all(kl > 0 for kl in s.control.unit_kl + s.control.control_kl)
    assert s.control.control_kl[1] > s.control.control_kl[0]


def test_continuation_fluency_is_the_mean_log_probability_of_each_continuation(toy_model):
    runner = NeuronHookRunner(toy_model.double(), FakeTokenizer())
    prompts = [[3, 4, 5], [6, 7], [3, 4, 5], [8]]
    continuations = [[9, 2], [10, 11, 12], [], [1, 2, 3, 4]]
    scores = steering_fluency.continuation_fluency(runner, prompts, continuations)
    assert scores[2] is None  # no tokens, no score
    for i in (0, 1, 3):
        ids = torch.tensor([prompts[i] + continuations[i]])
        log_probs = runner.forward({"input_ids": ids})[0].log_softmax(-1)
        start = len(prompts[i])
        expected = sum(
            log_probs[start - 1 + t, token].item() for t, token in enumerate(continuations[i])
        ) / len(continuations[i])
        # The model runs in float64; the score is cast to float32, as the KLs are.
        assert scores[i] == pytest.approx(expected, rel=1e-6)
        assert scores[i] < 0
    assert len({scores[0], scores[1], scores[3]}) == 3


def test_steering_samples_score_the_fluency_of_every_condition(toy_model):
    runner = NeuronHookRunner(toy_model.double(), FakeTokenizer())
    prompts, multiples = ("abc", "de"), (1.0, 4.0)
    s = steering_samples(runner, UNIT, 3.0, prompts=prompts, multiples=multiples, max_new_tokens=3)
    assert s.prompting_template is None and s.fluency.prompted is None
    assert all(sample.prompted is None for sample in s.samples)
    encoded = [runner.tokenizer.encode(p) for p in prompts]

    def mean_fluency(interventions_of, clamp):
        scores = []
        for ids in encoded:
            (generated,) = steering._generate(runner, [ids], interventions_of(clamp), 3)
            scores += steering_fluency.continuation_fluency(runner, [ids], [generated])
        return pytest.approx(sum(scores) / len(scores), rel=1e-6)

    def unit_iv(ablate):
        return lambda clamp: steering_interventions(runner, UNIT, torch.tensor([ablate]), clamp)

    nan = torch.tensor([float("nan")])
    assert s.fluency.baseline == mean_fluency(unit_iv(False), nan)
    assert s.fluency.ablated == mean_fluency(unit_iv(True), nan)
    for j, value in enumerate((3.0, 12.0)):
        clamp = torch.tensor([value])
        assert s.fluency.clamped[j] == mean_fluency(unit_iv(False), clamp)
        control = mean_fluency(
            lambda c: steering.control_interventions(runner, UNIT, c, 0)[0], clamp
        )
        assert s.fluency.control[j] == control
    assert s.fluency.clamped[1] != s.fluency.baseline


@pytest.mark.parametrize("effect", [None, "", "  "])
def test_no_prompting_baseline_without_an_output_effect(toy_runner, effect):
    s = steering_samples(
        toy_runner, UNIT, 1.0, output_effect=effect, prompts=("ab",), max_new_tokens=2
    )
    assert s.prompting_template is None
    assert s.samples[0].prompted is None and s.fluency.prompted is None


def test_the_prompting_baseline_continues_after_the_effect_and_scores_without_it(toy_model):
    class SpyTokenizer(FakeTokenizer):
        def __init__(self):
            self.texts = []

        def encode(self, text, **kwargs):
            self.texts.append(text)
            return super().encode(text)

    runner = NeuronHookRunner(toy_model.double(), SpyTokenizer())
    prompts = ("abc", "de")
    s = steering_samples(
        runner, UNIT, 3.0, output_effect=" Writes b. ", prompts=prompts, max_new_tokens=3
    )
    assert runner.tokenizer.texts == [
        "abc",
        "de",
        "Write text that does this: Writes b.\n\nabc",
        "Write text that does this: Writes b.\n\nde",
    ]
    assert s.prompting_template == steering_fluency.PROMPTING_TEMPLATE
    assert steering_fluency.PROMPTING_TEMPLATE == "Write text that does this: {effect}\n\n{prompt}"
    tok = runner.tokenizer
    scores = []
    for sample, prompt in zip(s.samples, prompts, strict=True):
        instructed = tok.encode(f"Write text that does this: Writes b.\n\n{prompt}")
        (generated,) = steering._generate(runner, [instructed], {}, 3)
        assert sample.prompted == tok.decode(generated)
        scores += steering_fluency.continuation_fluency(runner, [tok.encode(prompt)], [generated])
    assert s.fluency.prompted == pytest.approx(sum(scores) / len(scores), rel=1e-6)


def test_a_condition_with_no_tokens_has_no_fluency(toy_model):
    tokenizer = FakeTokenizer()
    runner = NeuronHookRunner(toy_model, tokenizer)
    (first,) = steering._generate(runner, [tokenizer.encode("abc")], {}, 1)
    tokenizer.eos_token_id = first[0]  # the baseline stops at once
    s = steering_samples(runner, UNIT, 1.0, prompts=("abc",), max_new_tokens=1)
    assert s.samples[0].baseline == "" and s.fluency.baseline is None
