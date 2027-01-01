"""The multi-dimensional feature check (issue #3231): its shapes, null and wiring."""

import math

import torch

from openinterpretability.core.analysis.manifold import (
    FamilyManifold,
    ManifoldCheck,
    ManifoldPole,
    format_for_proposer,
)
from openinterpretability.core.schemas import ActivatingExample
from openinterpretability.harness.scoring import manifold


def circle_rows(n: int, phase: float = 0.0) -> torch.Tensor:
    """``n`` members in order round a circle in the first two poles, with a quiet third."""
    rows = [
        [1 + math.cos(2 * math.pi * k / n + phase), 1 + math.sin(2 * math.pi * k / n + phase)]
        for k in range(n)
    ]
    noise = torch.randn(n, 1, generator=torch.Generator().manual_seed(0)) * 0.01
    return torch.cat([torch.tensor(rows), noise], dim=1)


def test_members_in_order_round_a_circle_score_near_one_with_a_small_p():
    found = manifold.family_manifold("weekdays", circle_rows(7, 0.4), threshold=0.5)
    assert found.shape == "circle" and found.score > 0.95
    assert found.p_value < 0.01 and found.components == [1, 2]
    assert found.pole_share > 0.9  # the audited pole is one axis of the circle
    assert found.roundness > 0.9


def test_a_reversed_circle_scores_as_high_as_a_forward_one():
    reversed_rows = circle_rows(12).flip(0)
    assert manifold.family_manifold("months", reversed_rows, 0.5).score > 0.95


def test_unordered_members_show_no_circle():
    rows = torch.randn(12, 6, generator=torch.Generator().manual_seed(3))
    assert manifold.family_manifold("months", rows, 0.5).p_value > 0.05


def test_numbers_along_a_line_score_near_one():
    values = torch.arange(12, dtype=torch.float32)[:, None]
    rows = torch.cat([values, torch.ones(12, 1), -values], dim=1)
    found = manifold.family_manifold("numbers", rows, 0.5)
    assert found.shape == "line" and found.score > 0.99 and found.components == [1]
    assert found.p_value < 0.01


def test_constant_rows_have_no_shape_and_no_components():
    found = manifold.family_manifold("weekdays", torch.ones(7, 3), 0.5)
    assert (found.score, found.p_value, found.components) == (0.0, 1.0, [])
    assert found.explained_variance == []


def test_active_members_count_the_audited_pole_only():
    rows = torch.tensor([[0.0, 9.0], [1.0, 9.0], [2.0, 0.0]] * 4)
    assert manifold.family_manifold("months", rows, 1.0).active_members == 8


def test_the_p_value_replays():
    rows = torch.randn(7, 4, generator=torch.Generator().manual_seed(5))
    first = manifold.family_manifold("weekdays", rows, 0.5)
    assert manifold.family_manifold("weekdays", rows, 0.5) == first


def test_participation_ratio_counts_equal_dimensions():
    assert manifold.participation_ratio(torch.tensor([1.0, 1.0, 1.0])) == 3.0
    assert manifold.participation_ratio(torch.tensor([1.0, 0.0])) == 1.0
    assert manifold.participation_ratio(torch.zeros(2)) == 0.0


def family(**update) -> FamilyManifold:
    base = dict(
        family="weekdays", shape="circle", members=7, active_members=5,
        explained_variance=[0.6, 0.3], components=[2, 3], score=0.9, p_value=0.01,
        pole_share=0.8, roundness=0.8,
    )  # fmt: skip
    return FamilyManifold(**{**base, **update})


def check(*families) -> ManifoldCheck:
    poles = [
        ManifoldPole(neuron_idx=3, pole="positive"),
        ManifoldPole(neuron_idx=8, pole="negative"),
    ]
    return ManifoldCheck(
        poles=poles, activating_examples=20, activating_explained_variance=[0.5, 0.5],
        participation_ratio=2.0, families=list(families),
    )  # fmt: skip


def test_the_proposer_sees_a_shape_and_the_allowed_form():
    note = format_for_proposer(check(family()))
    assert note == (
        "\nJoint strengths of this pole and its partners (N3+, N8-) on the activating set: "
        "2.0 effective dimensions of 2.\n"
        "On the weekdays (5 of 7 active), the poles trace a circle in PC2–PC3 "
        "(score 0.90, p = 0.010, 80% of this pole in it).\n"
        "The pole may be one coordinate of a multi-dimensional feature. You may say so, "
        "but the explanation must still predict this pole's strength on each text, for "
        "example which members it fires on most and least.\n"
    )


def test_the_proposer_sees_no_shape_without_significance_or_activity():
    for quiet in (
        family(p_value=0.2),
        family(active_members=1),
        family(roundness=0.1),
        family(roundness=None),
    ):
        note = format_for_proposer(check(quiet))
        assert "trace" not in note and "coordinate" not in note
    # Exact boundary: active_members == MIN_ACTIVE (2) and roundness == MIN_ROUNDNESS (0.2) show.
    edge = family(active_members=2, roundness=0.2)
    assert "trace a circle" in format_for_proposer(check(edge))


def test_the_check_runs_on_a_model_and_round_trips(toy_runner):
    text = "the cat sat on the mat"
    ex = ActivatingExample(
        text=text, tokens=list(text), activations=[0.1] * len(text), max_activation=1.0,
        max_token_index=3,
    )  # fmt: skip
    poles = [
        ManifoldPole(neuron_idx=0, pole="positive"),
        ManifoldPole(neuron_idx=1, pole="negative"),
    ]
    found = manifold.manifold_check(
        toy_runner, 0, poles, [ex, ex.model_copy(update={"text": "a b"})]
    )
    assert found.poles == poles and found.activating_examples == 2
    assert [f.family for f in found.families] == list(manifold.FAMILIES)
    assert ManifoldCheck.model_validate_json(found.model_dump_json()) == found


def test_the_proposer_prompt_carries_the_check():
    from openinterpretability.agents.proposer import ProposerAgent
    from openinterpretability.core.schemas import NeuronIdentifier

    ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=3, pole="positive")
    prompt = ProposerAgent.proposal_prompt(ident, [], manifold=check(family()))
    assert "one coordinate of a multi-dimensional feature" in prompt


def test_a_partner_silent_on_the_family_does_not_fill_a_component():
    rows = circle_rows(7)  # the third pole jitters by 0.01 around 0
    found = manifold.family_manifold("weekdays", rows, 0.5, scales=torch.tensor([2.0, 2.0, 2.0]))
    assert found.components == [1, 2] and found.score > 0.95 and found.explained_variance[2] < 0.01


def test_a_pole_with_no_scale_is_zero():
    rows = torch.tensor([[1.0, 4.0], [3.0, 8.0]])
    assert manifold.scaled(rows, torch.tensor([2.0, 0.0])).tolist() == [[0.5, 0.0], [1.5, 0.0]]


def test_a_line_has_no_roundness():
    values = torch.arange(12, dtype=torch.float32)[:, None]
    assert manifold.family_manifold("numbers", values, 0.5).roundness is None


def test_a_tokenizer_whose_offsets_do_not_match_the_tokens_gives_no_family(toy_model):
    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests.conftest import FakeTokenizer

    class ExtraOffset(FakeTokenizer):
        """Gives one more offset than the model sees tokens, as a BOS-only offset would."""

        def __call__(self, texts, **kwargs):
            out = super().__call__(texts, **kwargs)
            if isinstance(texts, str):
                out["offset_mapping"] = [(0, 0), *out["offset_mapping"]]
            return out

    runner = NeuronHookRunner(toy_model, ExtraOffset())
    poles = [ManifoldPole(neuron_idx=0, pole="positive")]
    assert manifold.word_vector(runner, 0, poles, "Monday") is None
    text = "the cat sat"
    ex = ActivatingExample(
        text=text, tokens=list(text), activations=[0.1] * len(text), max_activation=1.0,
        max_token_index=3,
    )  # fmt: skip
    found = manifold.manifold_check(runner, 0, poles, [ex])
    assert found.families == [] and found.activating_examples == 1


def test_axes_keeps_audited_pole_and_caps_partners():
    from openinterpretability.core.schemas import CorrelatedNeuron

    partners = [
        CorrelatedNeuron(
            neuron_idx=i,
            pole="negative" if i % 2 else "positive",
            coactivation_lift=2.0,
            coactivation_lift_lower=1.5,
            coactive_tokens=10,
            spearman=0.5,
            pearson=0.5,
        )
        for i in range(10, 10 + manifold.PARTNERS + 2)
    ]
    got = manifold.axes(3, "positive", partners)
    assert len(got) == 1 + manifold.PARTNERS
    assert got[0] == ManifoldPole(neuron_idx=3, pole="positive")
    assert got[1:] == [
        ManifoldPole(neuron_idx=c.neuron_idx, pole=c.pole) for c in partners[: manifold.PARTNERS]
    ]


def test_strengths_scaled_pca_ratios_and_participation_precision():
    import pytest

    acts = torch.tensor([[-3.0, 2.0]])
    got = manifold._strengths(acts, [ManifoldPole(neuron_idx=0, pole="negative")])
    assert got.tolist() == [[3.0]]

    assert manifold.scaled(torch.tensor([[1.0, 4.0]]), torch.tensor([0.5, 0.0])).tolist() == [
        [2.0, 0.0]
    ]

    coords, variances, _ = manifold.pca(torch.tensor([[0.0, 0.0], [4.0, 0.0]]))
    assert coords[:, 0].abs().tolist() == pytest.approx([2.0, 2.0])
    assert variances.tolist() == pytest.approx([8.0, 0.0])

    assert manifold.ratios(torch.tensor([0.1, 0.2])) == [0.3333, 0.6667]
    assert manifold.participation_ratio(torch.tensor([2.0, 1.0, 1.0])) == 2.6667


def test_circle_score_and_best_handle_direction_and_two_columns():
    import pytest

    # Slightly perturbed forward and backward circles so forward != backward and score < 1.
    angles = [0.0, math.pi / 2 + 0.3, math.pi, 3 * math.pi / 2]
    fwd = torch.tensor([[math.cos(a), math.sin(a)] for a in angles], dtype=torch.float64)
    expected = (
        abs(
            sum(
                complex(math.cos(a - 2 * math.pi * k / 4), math.sin(a - 2 * math.pi * k / 4))
                for k, a in enumerate(angles)
            )
        )
        / 4
    )
    order = torch.arange(4)[:, None]
    assert float(manifold.circle_score(fwd, order, 4)[0]) == pytest.approx(expected)
    assert float(manifold.circle_score(fwd.flip(0), order, 4)[0]) == pytest.approx(expected)

    scores, comps = manifold._best("circle", fwd, order)
    assert comps == [1, 2] and float(scores[0]) == pytest.approx(expected)


def test_word_vector_and_peak_vector_boundaries():
    from types import SimpleNamespace

    import pytest

    # Tokenizer requires return_offsets_mapping=True and emits tokens touching word edges.
    word = "Monday"

    def tok(text, **kwargs):
        assert kwargs.get("return_offsets_mapping") is True
        start = text.index(word)
        end = start + len(word)
        return {"offset_mapping": [(0, start), (start, end), (end, len(text))]}

    def acts(text, layers):
        assert word in text
        return {layers[0]: torch.tensor([[[100.0], [5.0], [200.0]]])}

    runner = SimpleNamespace(tokenizer=tok, layer_activations=acts)
    poles = [ManifoldPole(neuron_idx=0, pole="positive")]
    assert manifold.word_vector(runner, 0, poles, word).tolist() == pytest.approx([5.0])

    # peak_vector skip_first across 1, 2, and 3 tokens.
    by_len = {
        "a": torch.tensor([[[10.0, 1.0]]]),
        "ab": torch.tensor([[[10.0, 1.0], [2.0, 2.0]]]),
        "abc": torch.tensor([[[10.0, 1.0], [2.0, 2.0], [5.0, 3.0]]]),
    }
    p_runner = SimpleNamespace(layer_activations=lambda text, layers: {layers[0]: by_len[text]})
    two_poles = [
        ManifoldPole(neuron_idx=0, pole="positive"),
        ManifoldPole(neuron_idx=1, pole="positive"),
    ]

    def ex(t):
        return ActivatingExample(
            text=t,
            tokens=list(t),
            activations=[1.0] * len(t),
            max_activation=1.0,
            max_token_index=0,
        )

    assert manifold.peak_vector(p_runner, 0, two_poles, ex("abc"), False)[0].tolist() == [10.0, 1.0]
    assert manifold.peak_vector(p_runner, 0, two_poles, ex("abc"), True)[0].tolist() == [5.0, 3.0]
    assert manifold.peak_vector(p_runner, 0, two_poles, ex("ab"), True)[0].tolist() == [2.0, 2.0]
    assert manifold.peak_vector(p_runner, 0, two_poles, ex("a"), True)[0].tolist() == [10.0, 1.0]


def test_family_manifold_rounding_scales_and_degenerate_cases(monkeypatch):
    # Constant line rows also give no components.
    const_line = manifold.family_manifold("numbers", torch.ones(12, 3), 0.5)
    assert (const_line.score, const_line.p_value, const_line.components, const_line.pole_share) == (
        0.0,
        1.0,
        [],
        0.0,
    )

    # Small tilted ellipse: total variance < 1, fractional roundness, pole_share uses both PCs.
    rows = torch.tensor(
        [
            [
                0.2 * math.cos(2 * math.pi * k / 7) - 0.1 * math.sin(2 * math.pi * k / 7),
                0.2 * math.cos(2 * math.pi * k / 7) + 0.1 * math.sin(2 * math.pi * k / 7),
                0.09 * ((-1) ** k),
            ]
            for k in range(7)
        ],
        dtype=torch.float32,
    )
    rows[0, 0] += 0.05  # perturb so score, pole_share, and roundness have >4 decimal places
    monkeypatch.setattr(manifold, "SHUFFLES", 6)
    got = manifold.family_manifold("weekdays", rows, 0.0)
    _, variances, vt = manifold.pca(rows)
    want_share = round(float((vt[[0, 1], 0] ** 2).sum()), 4)
    want_round = round(float(variances[1]) / float(variances[0]), 4)
    assert got.components == [1, 2]
    assert got.p_value == round(1 / 7, 4)
    assert 0.0 < got.score < 1.0 and got.score == round(got.score, 4)
    assert got.roundness == want_round and want_round != round(
        float(variances[1]) / float(variances[0]), 5
    )
    assert got.pole_share == want_share and want_share != round(
        float((vt[[0, 1], 0] ** 2).sum()), 5
    )

    # 1D line in a circle family has roundness == 0.0 (not None).
    line_in_circle = torch.tensor([[float(k), 0.0, 0.0] for k in range(7)])
    assert manifold.family_manifold("weekdays", line_in_circle, 0.0).roundness == 0.0

    # Scaling changes components / explained variance.
    unscaled = manifold.family_manifold("weekdays", rows, 0.0)
    rescaled = manifold.family_manifold(
        "weekdays", rows, 0.0, scales=torch.tensor([1.0, 0.01, 1.0])
    )
    assert rescaled.roundness != unscaled.roundness


def test_manifold_check_empty_examples_default_skip_first_and_scales(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(manifold, "SHUFFLES", 6)
    poles = [
        ManifoldPole(neuron_idx=0, pole="positive"),
        ManifoldPole(neuron_idx=1, pole="positive"),
        ManifoldPole(neuron_idx=2, pole="positive"),
    ]

    def tok(text, **kwargs):
        return {"offset_mapping": [(0, len(text))]}

    def acts(text, layers):
        if text == "ex1":
            return {layers[0]: torch.tensor([[[10.0, 1.0, 0.1], [0.5, 0.5, 0.1]]])}
        if text == "ex2":
            return {layers[0]: torch.tensor([[[1.0, 10.0, 0.1], [0.5, 0.5, 0.1]]])}
        if "Monday" in text:
            return {layers[0]: torch.tensor([[[4.0, 0.5, 0.05]]])}
        if "Tuesday" in text:
            return {layers[0]: torch.tensor([[[0.5, 4.0, 0.05]]])}
        if "Wednesday" in text:
            return {layers[0]: torch.tensor([[[0.2, 0.2, 0.2]]])}
        return {layers[0]: torch.tensor([[[0.2, 0.2, 0.05]]])}

    runner = SimpleNamespace(tokenizer=tok, layer_activations=acts)
    empty = manifold.manifold_check(runner, 0, poles, [])
    assert empty.activating_examples == 0 and empty.activating_explained_variance == []
    assert empty.families[0].active_members == 7  # threshold == 0.0 -> all active

    e1 = ActivatingExample(
        text="ex1",
        tokens=["a", "b"],
        activations=[10.0, 0.5],
        max_activation=10.0,
        max_token_index=0,
    )
    e2 = ActivatingExample(
        text="ex2", tokens=["a", "b"], activations=[1.0, 0.5], max_activation=1.0, max_token_index=0
    )
    full = manifold.manifold_check(runner, 0, poles, [e1, e2])
    assert full.activating_explained_variance != []  # default skip_first=False keeps token 0
    assert full.families[0].active_members == 1  # only Monday >= ACTIVATION_THRESHOLD * 10.0
    unscaled = manifold.family_manifold(
        "weekdays",
        torch.stack(
            [manifold.word_vector(runner, 0, poles, w) for w in manifold.FAMILIES["weekdays"][1]]
        ),
        1.0,
    )
    assert full.families[0].explained_variance != unscaled.explained_variance
