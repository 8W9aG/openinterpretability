"""Superpositions over the MLP's input: the site ``mlp_in_normalized`` (#7022)."""

import json
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner
from torch import nn

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.profiles import (
    SuperpositionMember,
    SuperpositionProfile,
    superposition_id,
)
from openinterpretability.harness.features import patch_features
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.kl_steering import offset_interventions
from openinterpretability.harness.patchscope import write_direction
from openinterpretability.harness.sites import normalize_without_affine
from openinterpretability.harness.steering import control_interventions, steering_interventions
from openinterpretability.harness.superpositions import (
    NULLS,
    _gain_and_bias,
    _without_hooks,
    build_dictionary,
    superposition_identifier,
)
from openinterpretability.harness.units import unit_of
from openinterpretability.harness.wiring import weight_wiring
from tests.test_wiring import FakeTokenizer, gpt2_runner, qwen_runner  # noqa: F401  (fixtures)

LAYER, TEXT, SITE = 1, "abcabcab", "mlp_in_normalized"


def _profile(site=SITE, members=((3, 2.0), (7, -1.0), (20, 0.5))):
    return SuperpositionProfile(
        members=[SuperpositionMember(neuron_idx=n, weight=w) for n, w in members],
        method="rank-one-lora", source="test", site=site,
    )  # fmt: skip


def _unit(profile=None):
    profile = profile or _profile()
    ident = superposition_identifier("tiny", LAYER, profile)
    return unit_of(ident, superposition_profile=profile)


def _gemma2_runner():
    """A tiny Gemma 2: an RMSNorm gain of 1 + weight, and a norm after the MLP."""
    from transformers import Gemma2Config, Gemma2ForCausalLM

    torch.manual_seed(0)
    config = Gemma2Config(
        vocab_size=16, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
    )  # fmt: skip
    return NeuronHookRunner(Gemma2ForCausalLM(config).eval(), FakeTokenizer())


@pytest.fixture(params=["qwen2", "gpt2", "gemma2"])
def runner(request):
    """A tiny model of each norm kind, with gains (and biases) that are not 1 (and 0)."""
    if request.param == "gemma2":
        model = _gemma2_runner()
    else:
        fixture = {"qwen2": "qwen_runner", "gpt2": "gpt2_runner"}[request.param]
        model = request.getfixturevalue(fixture)
    torch.manual_seed(1)
    norm = model.mlp_norm(LAYER)
    with torch.no_grad():
        for p in norm.parameters():
            p.add_(0.5 * torch.rand_like(p))
    return model


def _edited(runner, edit, text=TEXT):
    """The logits when ``edit`` changes the MLP's normalised input, by a hook on the norm."""
    norm = runner.mlp_norm(LAYER)
    shift = 1.0 if type(norm).__name__.startswith("Gemma") else 0.0
    gain, bias = norm.weight.detach() + shift, getattr(norm, "bias", None)

    def hook(_module, args, _out):
        x = edit(normalize_without_affine(norm, args[0]))
        return x * gain + (0 if bias is None else bias.detach())

    handle = norm.register_forward_hook(hook)
    try:
        return runner.run_with_interventions(text)
    finally:
        handle.remove()


def _direction(width=32):
    w = torch.zeros(width)
    w[3], w[7], w[20] = 2.0, -1.0, 0.5
    return w / w.norm()


def test_the_site_is_in_the_id_only_when_it_is_not_the_default():
    members = _profile().members
    assert superposition_id(members) == superposition_id(members, "mlp_hidden") == "eba1f538e062"
    assert superposition_id(members, SITE) != superposition_id(members)
    old = _profile("mlp_hidden").model_dump()
    del old["site"]  # a record from before the field
    assert SuperpositionProfile.model_validate(old).input_site == "mlp_hidden"
    assert not SuperpositionProfile.model_validate(old).reads_input
    assert _profile().input_site == SITE and _profile().reads_input


def test_strength_is_the_positive_projection_of_the_normalised_input(runner):
    seen = []
    _edited(runner, lambda x: seen.append(x) or x)
    want = (seen[0] @ _direction()).clamp(min=0)
    got = _unit().strengths(runner, TEXT)
    assert want.max() > 0
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


def test_ablation_equals_an_edit_of_the_mlps_real_input(runner):
    w = _direction()
    want = _edited(runner, lambda x: x - (x @ w).clamp(min=0)[..., None] * w)
    got = runner.run_with_interventions(TEXT, **_unit().ablation(runner))
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(got, runner.run_with_interventions(TEXT), atol=1e-4)


def test_a_clamp_sets_the_strength_at_the_input(runner):
    w = _direction()
    hooks = steering_interventions(runner, _unit(), torch.tensor([False]), torch.tensor([5.0]))
    want = _edited(runner, lambda x: x + (5.0 - (x @ w).clamp(min=0))[..., None] * w)
    got = runner.run_with_interventions(TEXT, **hooks)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


def test_an_offset_and_the_random_control_move_the_input(qwen_runner):  # noqa: F811
    unit, w = _unit(), _direction()
    got = qwen_runner.run_with_interventions(
        TEXT, **offset_interventions(qwen_runner, unit, torch.tensor([-2.0]))
    )
    torch.testing.assert_close(
        got, _edited(qwen_runner, lambda x: x - 2.0 * w), atol=1e-4, rtol=1e-4
    )

    random = torch.randn(32, generator=torch.Generator().manual_seed(4))
    random = random / random.norm()  # as long as the unit's own direction
    hooks, index = control_interventions(qwen_runner, unit, torch.tensor([3.0]), seed=4)
    assert index is None
    want = _edited(qwen_runner, lambda x: x + 3.0 * random)
    got = qwen_runner.run_with_interventions(TEXT, **hooks)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


def test_a_patch_gives_the_input_the_sources_strength(qwen_runner):  # noqa: F811
    unit, w, source = _unit(), _direction(), "bcabcabc"
    strength = unit.strengths(qwen_runner, source)[0]
    want = _edited(qwen_runner, lambda x: x + (strength - (x @ w).clamp(min=0))[..., None] * w)
    kept = []
    patch_features(
        qwen_runner, unit.dictionary(qwen_runner), SITE, source, TEXT, LAYER, [0, 1],
        effect=lambda patched, _clean: kept.append(patched) or 0.0,
    )  # fmt: skip
    torch.testing.assert_close(kept[0], want, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(kept[1], want, atol=1e-4)  # a null direction, in its own row


def test_hooks_are_lifted_inside_and_put_back_in_order():
    module, calls = nn.Sequential(nn.Linear(2, 2)), []
    module[0].register_forward_pre_hook(lambda *_: calls.append("pre"))
    first = module.register_forward_hook(lambda *_: calls.append("first"))
    module.register_forward_hook(lambda *_: calls.append("second"))
    with pytest.raises(RuntimeError, match="stop"), _without_hooks(module, module[0]):
        module(torch.zeros(1, 2))
        raise RuntimeError("stop")
    assert calls == []
    module(torch.zeros(1, 2))
    assert calls == ["pre", "first", "second"]
    first.remove()  # a handle still removes its hook
    module(torch.zeros(1, 2))
    assert calls[3:] == ["pre", "second"]


def test_the_gain_and_bias_of_a_norm_without_them():
    cpu = torch.device("cpu")
    gain, bias = _gain_and_bias(nn.LayerNorm(3, elementwise_affine=False), 3, cpu)
    assert gain.tolist() == [1.0] * 3 and bias.tolist() == [0.0] * 3
    norm = nn.LayerNorm(3, bias=False)
    with torch.no_grad():
        norm.weight.mul_(2.0)
    gain, bias = _gain_and_bias(norm, 3, cpu)
    assert gain.tolist() == [2.0] * 3 and bias.tolist() == [0.0] * 3


def test_the_dictionary_has_nulls_over_the_input_and_no_decoder(qwen_runner):  # noqa: F811
    d = _unit().dictionary(qwen_runner)
    assert d.w_enc.shape == (32, 1 + NULLS)  # the model's width, not the MLP's 48
    assert d.w_dec.shape == (1 + NULLS, 32) and not d.w_dec.any() and not d.b_dec.any()
    assert torch.equal(d.steps, d.w_enc.T)
    profile = _profile(members=((3, 1.0), (31, 1.0)))
    build_dictionary(qwen_runner, superposition_identifier("tiny", LAYER, profile), profile)
    profile = _profile(members=((3, 1.0), (32, 1.0)))
    with pytest.raises(ValueError, match="the MLP's input has 32 coordinates"):
        build_dictionary(qwen_runner, superposition_identifier("tiny", LAYER, profile), profile)


def test_the_unit_has_no_output_direction_and_no_wiring(qwen_runner):  # noqa: F811
    assert write_direction(qwen_runner, _unit()) is None
    assert write_direction(qwen_runner, _unit(_profile("mlp_hidden"))) is not None
    with pytest.raises(ArchitectureNotSupportedError, match="no fixed write"):
        weight_wiring(qwen_runner, _unit())


def test_the_cli_audits_a_unit_file_at_the_input(qwen_runner, tmp_path, monkeypatch):  # noqa: F811
    from openinterpretability.cli import cli
    from openinterpretability.core.schemas import ScanEvidence

    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: qwen_runner)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "corpus.txt").write_text("abcabcabc\ncabbacabc\naaabbbccc\nabcdabcd\nbcabcabca")
    profile = _profile(members=((3, -2.0), (7, 1.0), (20, 0.5)))  # active on 1 token in 9
    definition = {"model": "tiny", "layer": LAYER, **profile.model_dump(mode="json")}
    (tmp_path / "s.json").write_text(json.dumps(definition))
    args = ["audit", "--superposition", "s.json", "--corpus", "corpus.txt",
            "--evidence-out", "ev.json"]  # fmt: skip
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    evidence = ScanEvidence.model_validate_json((tmp_path / "ev.json").read_text())
    assert evidence.superposition_profile == profile
    assert evidence.identifier.superposition_id == superposition_id(profile.members, SITE)
    assert evidence.vocabulary_lens is None
    prompt = (tmp_path / "ev.prompt.md").read_text()
    assert "one direction over 3 of the coordinates of the MLP's normalised input" in prompt
    assert "D3 (-1.00), D7 (+0.50), D20 (+0.25)" in prompt and "not one coordinate." in prompt
    assert "active where the weighted sum of those coordinates is positive" in prompt


def _site_model(profile):
    """A model tree with one superposition of ``profile``."""
    from openinterpretability.builder.registry.superpositions import add_members
    from openinterpretability.builder.registry.tree import LayerNode, ModelNode, UnitNode

    record = SimpleNamespace(
        verdict=SimpleNamespace(timestamp="2026-12-27"),
        submission=SimpleNamespace(superposition_profile=profile),
    )
    unit = UnitNode("m/x", 3, 0, "s.html", kind="superposition",
                    experiments=[SimpleNamespace(id="e", record=record)])  # fmt: skip
    layer = LayerNode("m/x", 3, "l.html", units=[unit])
    add_members([ModelNode("m/x", "m--x", 4, "m.html", layers=[layer])])
    return layer, unit


def test_the_site_links_no_neuron_from_an_input_coordinate():
    from openinterpretability.builder.environment import _environment

    layer, unit = _site_model(_profile())
    assert unit.member_count == 3 and layer.members == []
    assert [m.href for m in unit.members] == ["", "", ""]
    template = _environment().get_template("units/_members.html")
    page = template.render(neuron=unit, root="")
    assert "coordinates of the MLP's normalised input" in page and "D3" in page
    assert ">Coordinate<" in page and "href" not in page
    layer, unit = _site_model(_profile("mlp_hidden"))
    page = template.render(neuron=unit, root="")
    assert [n.idx for n in layer.members] == [3, 7, 20]
    assert "direction over the neurons of" in page and ">N3</a>" in page


def test_the_export_gives_no_member_neurons_for_an_input_direction():
    from openinterpretability.builder.export.parquet_rows import _unit_columns

    ident = superposition_identifier("m/x", 3, _profile())
    assert _unit_columns(ident, _profile())["superposition_members"] is None
    hidden = _unit_columns(ident, _profile("mlp_hidden"))
    assert hidden["superposition_members"] == [3, 7, 20]


def test_a_planner_definition_keeps_the_site_in_its_id():
    from openinterpretability.planning.planner_superpositions import definition_identifier

    definition = {"model": "m/x", "layer": 3, **_profile().model_dump(mode="json")}
    found = definition_identifier(definition)
    assert found == superposition_identifier("m/x", 3, _profile())


def test_the_dictionary_and_the_gain_are_on_the_models_device():
    meta = torch.device("meta")
    runner = SimpleNamespace(
        device=meta, neuron_output_direction=lambda layer, index: torch.zeros(32)
    )
    d = build_dictionary(runner, superposition_identifier("tiny", LAYER, _profile()), _profile())
    assert {t.device for t in (d.w_enc, d.b_enc, d.w_dec, d.b_dec)} == {meta}
    for norm in (nn.LayerNorm(3), nn.LayerNorm(3, bias=False)):
        assert {t.device for t in _gain_and_bias(norm, 3, meta)} == {meta}


def test_the_sister_search_leaves_out_an_input_direction(monkeypatch):
    from openinterpretability.builder.registry import tree
    from openinterpretability.crossmodel import superposition_sisters

    def node(profile):
        ident = superposition_identifier("m/x", 3, profile)
        submission = SimpleNamespace(
            identifier=ident, superposition_profile=profile, provenance=None
        )
        record = SimpleNamespace(submission=submission)
        standing = SimpleNamespace(lead=SimpleNamespace(record=record), verified=True)
        return record, SimpleNamespace(is_superposition=True, standings={"s": standing})

    at_input, hidden = node(_profile()), node(_profile("mlp_hidden"))
    layer = SimpleNamespace(units=[at_input[1], hidden[1]])
    model = SimpleNamespace(name="m/x", layers=[layer])
    monkeypatch.setattr(tree, "build_tree", lambda records, errata: [model])
    found = superposition_sisters.studied([at_input[0], hidden[0]], [], "m/x")
    assert list(found) == [hidden[0].submission.identifier.slug]
