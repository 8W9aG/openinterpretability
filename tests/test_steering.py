import pytest
import torch

from openinterpretability.core.analysis.examples import ActivatingExample
from openinterpretability.core.analysis.steering import (
    SteeringControl,
    SteeringSample,
    SteeringSamples,
)
from openinterpretability.core.schemas import HeadIdentifier, NeuronIdentifier
from openinterpretability.harness.hooks import NeuronHookRunner, isolate_pole
from openinterpretability.harness.patching import steering
from openinterpretability.harness.patching.steering import steering_interventions, steering_samples
from openinterpretability.harness.steering_units import head as head_steering
from openinterpretability.harness.units import HeadUnit, NeuronUnit
from tests.conftest import N_LAYERS, FakeTokenizer
from tests.site_pages import unit_pages

PROMPTS = ("abc", "hello there")


def unit(pole, layer=1, idx=4):
    return NeuronUnit(NeuronIdentifier(model_name="toy", layer=layer, neuron_idx=idx, pole=pole))


def test_samples_cover_every_prompt_and_multiple(toy_runner):
    samples = steering_samples(toy_runner, unit("positive"), 1.5, prompts=PROMPTS)
    assert samples.control.control_head is None and samples.control.control_neuron is not None
    assert [s.prompt for s in samples.samples] == list(PROMPTS)
    assert samples.multiples == [1.0, 2.0, 4.0] and samples.clamp_unit == 1.5
    assert all(len(s.clamped) == 3 and s.baseline for s in samples.samples)
    assert steering_samples(toy_runner, unit("positive"), 1.5, prompts=PROMPTS) == samples


def greedy(runner, ids, steps):
    seq = torch.tensor([ids])
    for _ in range(steps):
        seq = torch.cat([seq, runner.forward({"input_ids": seq})[:, -1:].argmax(-1)], dim=1)
    return runner.tokenizer.decode(seq[0, len(ids) :].tolist())


def test_the_baseline_row_is_the_unpatched_greedy_continuation(toy_runner):
    ids = toy_runner.tokenizer.encode("abc")
    samples = steering_samples(
        toy_runner, unit("negative", layer=N_LAYERS - 1), 2.0, prompts=("abc",), max_new_tokens=5
    )
    assert samples.samples[0].baseline == greedy(toy_runner, ids, 5)


def test_generate_decodes_left_padded_prompts_as_if_alone(tiny_gpt2):
    """A model with ``generate`` decodes every prompt in one left-padded batch.

    Each baseline must match that prompt's own unpadded greedy continuation.
    """
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    ident = NeuronIdentifier(model_name="tiny", layer=1, neuron_idx=3, pole="positive")
    samples = steering_samples(runner, NeuronUnit(ident), 1.0, prompts=PROMPTS, max_new_tokens=6)
    for s in samples.samples:
        assert s.baseline == greedy(runner, runner.tokenizer.encode(s.prompt), 6)
    assert any(c != s.baseline for s in samples.samples for c in s.clamped)


@pytest.mark.parametrize("pole", ["positive", "negative"])
def test_rows_are_baseline_ablated_then_clamped_at_every_position(toy_runner, pole):
    ablate = torch.tensor([False, True, False, False])
    clamp = torch.tensor([float("nan"), float("nan"), 1.0, 3.0])
    rows = toy_runner.encode(["hello there"] * 4)
    _, clean = toy_runner.run_with_cache(rows, [1])
    with toy_runner.hooks(**steering_interventions(toy_runner, unit(pole), ablate, clamp)):
        _, steered = toy_runner.run_with_cache(rows, [1])  # recorded after the steering hook
    clean, steered = clean[1], steered[1]
    torch.testing.assert_close(steered[0], clean[0])
    expected = clean[1].clone()
    expected[:, 4] -= isolate_pole(clean[1, :, 4], pole)
    torch.testing.assert_close(steered[1], expected)
    sign = 1.0 if pole == "positive" else -1.0
    for row, value in zip((2, 3), clamp[2:].tolist(), strict=True):
        assert torch.all(steered[row, :, 4] == sign * value)
        others = torch.arange(steered.shape[-1]) != 4
        torch.testing.assert_close(steered[row][:, others], clean[row][:, others])


def test_a_head_without_a_direction_has_no_clamped_setting(toy_runner):
    head = HeadUnit(HeadIdentifier(model_name="toy", layer=1, head_idx=0), (0.0,))
    none = steering_interventions(toy_runner, head, torch.tensor([False]), torch.tensor([1.0]))
    assert none is None
    with pytest.raises(ValueError, match="clamped-high"):
        steering_samples(toy_runner, head, 1.0, prompts=PROMPTS)


@pytest.fixture
def head_runner(tiny_gpt2):
    tiny_gpt2.set_attn_implementation("eager")
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def head_unit(head_runner, layer=1, idx=0):
    width = head_runner.head_dim(layer)
    return HeadUnit(HeadIdentifier(model_name="toy", layer=layer, head_idx=idx), (0.0,) * width)


def example(text, peak):
    n = len(text)
    return ActivatingExample(
        text=text,
        tokens=list(text),
        activations=[0.0] * n,
        max_activation=1.0,
        max_token_index=peak,
    )


def test_a_head_direction_points_at_the_peak_tokens_and_sigma_spreads_along_it(head_runner):
    head = head_unit(head_runner)
    examples = [example("abcd", 1), example("hello", 2)]
    theta, sigma = head_steering.head_direction(head_runner, head, examples)
    assert theta.norm().item() == pytest.approx(1.0, abs=1e-5) and sigma > 0
    z = [head_runner.head_outputs(e.text, 1)[0, :, 0, :].float() for e in examples]
    peak = torch.stack([z[0][1], z[1][2]]).mean(0)
    assert torch.allclose(theta, peak / peak.norm(), atol=1e-5)
    along = torch.cat(z) @ theta
    assert sigma == pytest.approx(along.std(unbiased=False).item(), rel=1e-4)


def test_a_head_direction_needs_examples_and_a_peak_off_the_mean(head_runner):
    head = head_unit(head_runner)
    with pytest.raises(ValueError, match="needs top examples"):
        head_steering.head_direction(head_runner, head, [])
    z = head_runner.head_outputs("abcd", 1)[0, :, 0, :]
    at_mean = HeadUnit(head.ident, tuple(z[1].tolist()))
    with pytest.raises(ValueError, match="equals its mean output"):
        head_steering.head_direction(head_runner, at_mean, [example("abcd", 1)])


def test_a_head_direction_needs_the_projections_to_vary(head_runner):
    head = head_unit(head_runner)
    # One token: the peak is the only token, so the projection has no spread.
    with pytest.raises(ValueError, match="does not vary"):
        head_steering.head_direction(head_runner, head, [example("a", 0)])


def test_a_head_is_pushed_along_its_direction_and_ablated_to_its_mean(head_runner):
    head = head_unit(head_runner)
    width = head_runner.head_dim(1)
    theta = torch.zeros(width)
    theta[0] = 1.0
    ablate = torch.tensor([False, True, False])
    clamp = torch.tensor([float("nan"), float("nan"), 2.0])
    hooks = steering_interventions(head_runner, head, ablate, clamp, theta)
    z = torch.randn(3, 2, head_runner.n_heads * width)
    out = hooks["head_interventions"][1](z)
    assert torch.equal(out[0], z[0])
    assert torch.equal(out[1, :, :width], torch.zeros(2, width))
    assert torch.equal(out[1, :, width:], z[1, :, width:])
    expected = z[2, :, :width] + 2.0 * theta
    assert torch.allclose(out[2, :, :width], expected)
    assert torch.equal(out[2, :, width:], z[2, :, width:])


def test_a_head_control_is_another_head_with_a_random_direction(head_runner):
    head = head_unit(head_runner)
    width = head_runner.head_dim(1)
    theta = torch.ones(width) / width**0.5
    clamp = torch.tensor([2.0, float("nan")])
    hooks, j = steering.control_interventions(head_runner, head, clamp, 0, theta)
    assert j != 0 and 0 <= j < head_runner.n_heads
    z = torch.zeros(2, 1, head_runner.n_heads * width)
    out = hooks["head_interventions"][1](z)
    span = slice(j * width, (j + 1) * width)
    assert out[0, 0, span].norm().item() == pytest.approx(2.0, rel=1e-5)
    assert not torch.allclose(out[0, 0, span], 2.0 * theta)
    assert torch.count_nonzero(out[0]) == width and not out[1].any()
    again, k = steering.control_interventions(head_runner, head, clamp, 0, theta)
    assert k == j and torch.equal(again["head_interventions"][1](z), out)


def test_samples_for_a_head_record_its_control_head(head_runner):
    head = head_unit(head_runner)
    theta, sigma = head_steering.head_direction(head_runner, head, [example("abcd", 1)])
    samples = steering_samples(head_runner, head, sigma, prompts=PROMPTS, direction=theta)
    assert samples.clamp_unit == sigma and samples.multiples == [1.0, 2.0, 4.0]
    assert samples.control.control_head is not None and samples.control.control_neuron is None
    assert all(len(s.clamped) == 3 and len(s.control) == 3 for s in samples.samples)
    assert len(samples.control.unit_kl) == 3 and any(kl > 0 for kl in samples.control.unit_kl)


def test_one_clamped_text_per_multiple():
    with pytest.raises(ValueError, match="2 clamped texts for 3 multiples"):
        SteeringSamples(
            clamp_unit=1.0,
            multiples=[1.0, 2.0, 4.0],
            max_new_tokens=4,
            samples=[SteeringSample(prompt="p", baseline="a", ablated="b", clamped=["c", "d"])],
        )


def test_samples_rendered_on_both_pages(tmp_path, record):
    from openinterpretability.builder.compiler import compile_site
    from openinterpretability.builder.wiki import write_experiment_page

    steering = SteeringSamples(
        clamp_unit=2.5,
        multiples=[1.0, 4.0],
        max_new_tokens=24,
        samples=[
            SteeringSample(
                prompt="The weather today is",
                baseline=" sunny.",
                ablated=" a|b\nc",
                clamped=[" sunny.", " quoted “speech”"],
            )
        ],
    )
    effect = "Pushes the text toward | quoted speech."
    sub = record.submission.model_copy(update={"steering": steering, "output_effect": effect})
    rec = record.model_copy(update={"submission": sub})
    md = write_experiment_page(rec, tmp_path / "wiki").read_text()
    assert "- **Output effect claimed:** Pushes the text toward \\| quoted speech.\n" in md
    old_md = write_experiment_page(record, tmp_path / "old").read_text()
    assert "Output effect claimed" not in old_md
    assert "### Steering" in md
    assert "| Prompt | Ablated | Baseline | Clamped ×1 | Clamped ×4 |" in md
    assert "| The weather today is |  a\\|b ⏎ c |  sunny. |  sunny. |  quoted “speech” |" in md
    assert "### Steering" not in old_md

    compile_site([rec], tmp_path / "site")
    (page,) = (tmp_path / "site" / "models").rglob("N117.html")
    html = unit_pages(page)
    assert "Steering" in html and "quoted “speech”" in html and "Clamped ×4" in html
    assert "Output effect claimed:</span> Pushes the text toward | quoted speech.</p>" in html
    assert 'title="Same as the baseline"> sunny.</p>' in html  # ×1 changed nothing
    assert "lg:grid-cols-4" in html


def control_samples(control=None, sample_control=None, multiples=(1.0, 4.0)):
    return SteeringSamples(
        clamp_unit=1.0,
        multiples=list(multiples),
        max_new_tokens=4,
        samples=[
            SteeringSample(
                prompt="p", baseline="a", ablated="b", clamped=["c", "d"], control=sample_control
            )
        ],
        control=control,
    )


def test_one_control_text_and_kl_per_multiple():
    ok = SteeringControl(seed=0, control_neuron=3, unit_kl=[0.1, 0.2], control_kl=[0.0, 0.3])
    assert control_samples(ok, ["e", "f"]).control == ok
    assert control_samples().control is None  # older records have no control
    with pytest.raises(ValueError, match="'p' has 1 control texts for 2 multiples"):
        control_samples(sample_control=["e"])
    with pytest.raises(ValueError, match="1 unit KLs for 2 multiples"):
        control_samples(ok.model_copy(update={"unit_kl": [0.1]}))
    with pytest.raises(ValueError, match="3 control KLs for 2 multiples"):
        control_samples(ok.model_copy(update={"control_kl": [0.1, 0.2, 0.3]}))


def test_a_kl_is_never_negative():
    SteeringControl(seed=0, unit_kl=[0.0], control_kl=[0.0])
    with pytest.raises(ValueError, match="a KL is never negative"):
        SteeringControl(seed=0, unit_kl=[0.1], control_kl=[-0.01])
    with pytest.raises(ValueError, match="a KL is never negative"):
        SteeringControl(seed=0, unit_kl=[-0.01], control_kl=[0.1])


def test_control_rendered_on_both_pages(tmp_path, record):
    from openinterpretability.builder.compiler import compile_site
    from openinterpretability.builder.wiki import write_experiment_page

    ctl = SteeringControl(seed=0, control_neuron=7, unit_kl=[0.125, 0.5], control_kl=[0.0625, 0.25])
    steering = control_samples(ctl, [" ctl one", " ctl four"])
    steering = steering.model_copy(update={"clamp_unit": 2.5})
    sub = record.submission.model_copy(update={"steering": steering})
    rec = record.model_copy(update={"submission": sub})
    md = write_experiment_page(rec, tmp_path / "wiki").read_text()
    assert "| ↳ control | | |  ctl one |  ctl four |" in md
    assert "A random neuron in the same layer (N7), seed 0" in md
    assert "×1 unit 0.125, control 0.062; ×4 unit 0.500, control 0.250." in md
    latent = ctl.model_copy(update={"control_neuron": None})
    sub = sub.model_copy(update={"steering": steering.model_copy(update={"control": latent})})
    md = write_experiment_page(
        rec.model_copy(update={"submission": sub}), tmp_path / "l"
    ).read_text()
    assert "A random direction with the norm of the latent's decoder row, seed 0" in md

    compile_site([rec], tmp_path / "site")
    (page,) = (tmp_path / "site" / "models").rglob("N117.html")
    html = unit_pages(page)
    assert "matched random neuron (N7) clamped to the same value (seed 0)" in html
    assert ">0.125<" in html and ">0.062<" in html and ">0.250<" in html
    assert "Control ×4" in html and " ctl four" in html


def fluency_samples(fluency):
    return SteeringSamples.model_validate(control_samples().model_dump() | {"fluency": fluency})


def test_one_fluency_per_multiple_and_none_is_positive():
    from openinterpretability.core.analysis.steering import SteeringFluency

    ok = {"baseline": -1.0, "ablated": None, "clamped": [-2.0, None], "control": [0.0, -3.0]}
    assert fluency_samples(ok).fluency == SteeringFluency(**ok)
    assert SteeringFluency(**ok).prompted is None
    assert control_samples().fluency is None and control_samples().prompting_template is None
    with pytest.raises(ValueError, match="1 clamped fluencies for 2 multiples"):
        fluency_samples(ok | {"clamped": [-2.0]})
    with pytest.raises(ValueError, match="3 control fluencies for 2 multiples"):
        fluency_samples(ok | {"control": [-1.0, -1.0, -1.0]})
    for field, value in [
        ("baseline", 0.5),
        ("ablated", 0.1),
        ("clamped", [-1.0, 0.1]),
        ("control", [0.1, -1.0]),
        ("prompted", 0.1),
    ]:
        with pytest.raises(ValueError, match="a mean log-probability is never positive"):
            SteeringFluency(**(ok | {field: value}))


def test_fluency_and_prompted_rendered_on_both_pages(tmp_path, record):
    from openinterpretability.builder.compiler import compile_site
    from openinterpretability.builder.wiki import write_experiment_page
    from openinterpretability.harness.patching.steering_fluency import PROMPTING_TEMPLATE

    fluency = {
        "baseline": -1.25,
        "ablated": None,
        "clamped": [-2.5, -6.75],
        "control": [-1.5, -3.0],
        "prompted": -1.75,
    }
    steering = control_samples().model_dump()
    steering["samples"][0]["prompted"] = " on topic"
    steering |= {"fluency": fluency, "prompting_template": PROMPTING_TEMPLATE}
    steering = SteeringSamples.model_validate(steering)
    sub = record.submission.model_copy(update={"steering": steering})
    rec = record.model_copy(update={"submission": sub})
    md = write_experiment_page(rec, tmp_path / "wiki").read_text()
    assert "| ↳ prompted | |  on topic | | |" in md
    assert (
        "averaged over the prompts, in nats (higher is more fluent): baseline -1.25, ablated —; "
        "×1 clamped -2.50, control -1.50; ×4 clamped -6.75, control -3.00; prompted -1.75."
    ) in md
    assert "`Write text that does this: {effect}⏎⏎{prompt}`" in md
    plain = control_samples().model_copy(update={"fluency": steering.fluency})
    plain = plain.model_copy(
        update={"fluency": plain.fluency.model_copy(update={"prompted": None})}
    )
    sub2 = record.submission.model_copy(update={"steering": plain})
    md2 = write_experiment_page(
        record.model_copy(update={"submission": sub2}), tmp_path / "plain"
    ).read_text()
    assert "control -3.00." in md2 and "prompted" not in md2.lower().split("### steering")[1]
    old_md = write_experiment_page(record, tmp_path / "old").read_text()
    assert "**Fluency.**" not in old_md

    compile_site([rec], tmp_path / "site")
    (page,) = (tmp_path / "site" / "models").rglob("N117.html")
    html = unit_pages(page)
    assert "baseline -1.25, ablated —, prompted -1.75</caption>" in html
    assert ">-2.50<" in html and ">-6.75<" in html and ">-3.00<" in html
    assert "Prompted</div>" in html and " on topic" in html
