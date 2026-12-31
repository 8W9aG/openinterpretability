"""`open-interpretability explain` (explain.py), on the toy model and tiny GPT-2.

The issues are #3250 (neuron poles) and #3617 (attention heads and paths).
"""

import json

import pytest
import torch
from click.testing import CliRunner

from openinterpretability import explain as ex
from openinterpretability.core.identifiers import NeuronIdentifier

TEXTS = ["a b c d e f g h", "h g f e d c b a", "a c e g b d f h"] * 20
PROMPT = "a b c d"


@pytest.fixture
def means(toy_runner, tmp_path, monkeypatch):
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    return ex.unit_means(toy_runner, "toy", TEXTS, 200)


def test_means_are_cached_and_leave_out_each_windows_first_token(toy_runner, means, tmp_path):
    assert sorted(means.neurons) == list(range(toy_runner.n_layers)) and means.heads == {}
    assert len(list((tmp_path / "means").glob("*.pt"))) == 1
    ids = [i for t in TEXTS for i in toy_runner.tokenizer.encode(t)][:200]
    windows = torch.tensor([ids[i : i + 4] for i in range(0, len(ids) - 3, 4)])
    _, cache = toy_runner.run_with_cache(windows, [0])
    assert torch.allclose(means.neurons[0], cache[0][:, 1:].reshape(-1, cache[0].shape[-1]).mean(0))


def test_each_contribution_goes_to_the_pole_its_sign_names(toy_runner, means):
    token = int(ex.logits_with(toy_runner, PROMPT, {}, -1).argmax())
    scores, _ = ex.attribute(toy_runner, PROMPT, means, token, -1)
    _, cache = toy_runner.run_with_cache(PROMPT, [0])
    act = cache[0][0, 1:]  # the first token is left out
    for (layer, neuron, pole), _ in scores.items():
        if layer == 0:
            values = act[:, neuron]
            assert (values > 0).any() if pole == "positive" else (values < 0).any()


def test_ablating_a_last_layer_pole_moves_the_logit_by_minus_its_attribution(toy_runner, means):
    # The toy model has no attention, and its last layer reaches the logits linearly, so
    # first-order attribution is exact there.
    result = ex.explain(toy_runner, "toy", PROMPT, means, {}, top=1000, confirm=1000)
    last = [p for p in result.poles if p.layer == toy_runner.n_layers - 1 and p.ablation_change]
    assert last
    for p in last:
        assert p.ablation_change == pytest.approx(-p.attribution, abs=1e-4)


def test_shares_and_labels(toy_runner, means):
    first = ex.explain(toy_runner, "toy", PROMPT, means, {}, top=3)
    assert first.verified_share == 0.0 and first.joint == {"poles": 0}
    assert all(p.status == "unstudied" and p.explanation is None for p in first.poles)
    top = first.poles[0]
    slug = NeuronIdentifier(
        model_name="toy", layer=top.layer, neuron_idx=top.neuron, pole=top.pole
    ).slug
    labels = {slug: ("VERIFIED", "fires on b", 2.0)}
    result = ex.explain(toy_runner, "toy", PROMPT, means, labels, top=3)
    shown = result.poles[0]
    assert shown.status == "VERIFIED" and shown.explanation == "fires on b"
    assert result.verified_share == pytest.approx(abs(shown.attribution) / result.total)
    assert result.joint["poles"] == 1 and "logit_change" in result.joint
    rejected = ex.explain(toy_runner, "toy", PROMPT, means, {slug: ("REJECTED", "x", 2.0)}, top=3)
    assert rejected.poles[0].explanation is None  # only a VERIFIED explanation is shown


def test_cli(toy_runner, tmp_path, monkeypatch):
    from openinterpretability.cli import cli

    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(
        "openinterpretability.cli.runs.cli_explain._load_runner", lambda *a, **k: toy_runner
    )
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS))
    base = ["explain", PROMPT, "--model", "toy", "--corpus", str(corpus), "--mean-tokens", "200"]
    args = [*base, "--wiki-dir", str(tmp_path / "wiki"), "--top", "3"]
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    assert "hold 0.0% of the total" in out.output and "nothing here is explained" in out.output
    as_json = CliRunner().invoke(cli, [*args, "--json"])
    assert json.loads(as_json.output)["verified_share"] == 0.0


@pytest.fixture
def gpt2(tiny_gpt2):
    """Tiny GPT-2 in float64, so a small step's logit change is above rounding noise."""
    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests.conftest import FakeTokenizer

    return NeuronHookRunner(tiny_gpt2.double(), FakeTokenizer())


@pytest.fixture
def gpt2_means(gpt2, tmp_path, monkeypatch):
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    return ex.unit_means(gpt2, "tiny", TEXTS, 200)


def _shift(gpt2, unit, means, alpha):
    """Hooks that move one unit a share ``alpha`` of the way to its mean, past the first token."""
    layer, index, pole = unit
    if pole == ex.HEAD:
        cols = slice(index * gpt2.head_dim(layer), (index + 1) * gpt2.head_dim(layer))

        def head(z):
            z = z.clone()
            z[..., 1:, cols] -= alpha * (z[..., 1:, cols] - means.heads[layer][cols])
            return z

        return {}, {layer: head}

    def neuron(act):
        act = act.clone()
        a = act[..., 1:, index]
        active = a > 0 if pole == "positive" else a < 0
        act[..., 1:, index] = torch.where(active, a - alpha * (a - means.neurons[layer][index]), a)
        return act

    return {layer: neuron}, {}


def test_heads_have_means_and_an_attribution_that_matches_a_small_step(gpt2, gpt2_means):
    assert sorted(gpt2_means.heads) == [0, 1]
    assert gpt2_means.heads[0].shape == (gpt2.n_heads * gpt2.head_dim(0),)
    token = int(ex.logits_with(gpt2, PROMPT, {}, -1).argmax())
    scores, logit = ex.attribute(gpt2, PROMPT, gpt2_means, token, -1)
    heads = [u for u in scores if u[2] == ex.HEAD]
    assert sorted(heads) == [(0, 0, ex.HEAD), (0, 1, ex.HEAD), (1, 0, ex.HEAD), (1, 1, ex.HEAD)]
    alpha = 1e-4
    for unit in heads:
        neurons, hooked = _shift(gpt2, unit, gpt2_means, alpha)
        with torch.no_grad(), gpt2.hooks(neurons, None, hooked):
            moved = gpt2.forward(gpt2.encode(PROMPT))[0, -1, token]  # float64, unrounded
        assert float(moved - logit) / -alpha == pytest.approx(scores[unit][0], rel=0.01, abs=1e-7)


def test_an_edge_is_the_change_in_its_targets_contribution(gpt2, gpt2_means):
    token = int(ex.logits_with(gpt2, PROMPT, {}, -1).argmax())
    graph = ex.Graph(gpt2, PROMPT, gpt2_means, token, -1)
    scores = graph.scores(graph.grads)

    def strongest(units):
        return max(units, key=lambda u: abs(scores[u][0]))

    target = strongest(u for u in scores if u[0] == 1 and u[2] != ex.HEAD)
    source = strongest(u for u in scores if u[0] == 0 and u[2] == ex.HEAD)
    (edge,) = [e for e in ex.paths(graph, [target, source], 1) if e["target"] != e["source"]]
    alpha = 1e-4
    neurons, heads = _shift(gpt2, source, gpt2_means, alpha)
    with gpt2.hooks(neurons, None, heads):
        moved = ex.Graph(gpt2, PROMPT, gpt2_means, token, -1)
    moved.grads = graph.grads  # the target's contribution, with ∂logit/∂target held fixed
    change = float((moved.contribution(target) - graph.contribution(target)).detach())
    assert change / -alpha == pytest.approx(edge["weight"], rel=0.01, abs=1e-7)


def test_explain_lists_heads_with_their_labels_and_traces_paths(gpt2, gpt2_means):
    from openinterpretability.core.identifiers import HeadIdentifier

    first = ex.explain(gpt2, "tiny", PROMPT, gpt2_means, {}, top=50, edges=5)
    head = next(u for u in first.poles if u.pole == ex.HEAD)
    assert head.label == f"L{head.layer}/H{head.neuron}"
    assert first.edges and all({"source", "target", "weight"} <= set(e) for e in first.edges)
    slug = HeadIdentifier(model_name="tiny", layer=head.layer, head_idx=head.neuron).slug
    labels = {slug: ("VERIFIED", "copies b", 1.0)}
    labelled = ex.explain(gpt2, "tiny", PROMPT, gpt2_means, labels, top=50)
    shown = next(u for u in labelled.poles if u.key == head.key)
    assert shown.status == "VERIFIED" and shown.explanation == "copies b"
    assert labelled.joint["poles"] == 1 and "logit_change" in labelled.joint


def test_a_superposition_attribution_matches_a_small_step_along_its_direction(gpt2, gpt2_means):
    from openinterpretability.explain.explain_groups import GroupDef, superposition_score

    group = GroupDef(
        "superposition", "L1/Sx", "m/L1/Sx", ((1, 3, 0.8), (1, 40, -0.5), (1, 77, 0.3))
    )
    token = int(ex.logits_with(gpt2, PROMPT, {}, -1).argmax())
    graph = ex.Graph(gpt2, PROMPT, gpt2_means, token, -1)
    expected = superposition_score(graph, group)
    index = torch.tensor([3, 40, 77])
    w = torch.tensor([0.8, -0.5, 0.3], dtype=torch.float64)
    u, alpha = w / w.norm(), 1e-4

    def step(act):
        act = act.clone()
        part = act[..., 1:, :][..., index]
        along = ((part - gpt2_means.neurons[1][index].double()) @ u) * (part @ w > 0)
        act[..., 1:, index] = part - alpha * along[..., None] * u
        return act

    with torch.no_grad(), gpt2.hooks({1: step}):
        moved = gpt2.forward(gpt2.encode(PROMPT))[0, -1, token]
    change = float((moved - graph.logit).detach())
    assert change / -alpha == pytest.approx(expected, rel=0.01, abs=1e-7)


def test_circuits_sum_their_members_and_a_verified_one_explains_them(gpt2, gpt2_means, tmp_path):
    from openinterpretability.explain import explain_groups

    folder = tmp_path / "circuits"
    folder.mkdir()
    hrefs = [
        "models/tiny/L0/N5.html",
        "models/tiny/L1/H1.html",
        "models/tiny/L1/transcoders/F1785.html",
    ]
    lines = [
        {
            "date": "2026-11-16",
            "event": "new",
            "id": "C0",
            "members": ["models/tiny/L1/transcoders/F99.html"],
        },
        {"date": "2026-11-16", "event": "new", "id": "C1", "members": hrefs},
    ]
    (folder / "tiny.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (circuit,) = explain_groups.circuits("tiny", folder)
    assert (circuit.kind, circuit.name, circuit.slug) == ("circuit", "C1", "C1")
    assert circuit.neurons == ((0, 5, 1.0),) and circuit.heads == ((1, 1),)
    plain = ex.explain(gpt2, "tiny", PROMPT, gpt2_means, {}, top=1000, groups=[circuit])
    (found,) = plain.groups
    token = int(ex.logits_with(gpt2, PROMPT, {}, -1).argmax())
    scores, _ = ex.attribute(gpt2, PROMPT, gpt2_means, token, -1)
    assert found.attribution == pytest.approx(sum(scores.get(u, (0.0,))[0] for u in circuit.units))
    assert found.status == "unstudied" and found.ablation_change is not None
    assert plain.verified_share == 0.0
    labels = {"C1": ("VERIFIED", "copies the name")}
    verified = ex.explain(
        gpt2, "tiny", PROMPT, gpt2_means, {}, groups=[circuit], group_labels=labels
    )
    assert verified.groups[0].explanation == "copies the name"
    covered = sum(abs(scores[u][0]) for u in circuit.units if u in scores)
    assert verified.verified_share == pytest.approx(covered / verified.total)


def test_circuit_labels_read_each_circuits_newest_record(tmp_path):
    import shutil
    from pathlib import Path

    from openinterpretability.explain.explain_groups import circuit_labels

    source = next(Path("wiki/circuits").glob("*/C*/*.json"))
    target = tmp_path / "circuits" / source.parent.parent.name / source.parent.name
    target.mkdir(parents=True)
    shutil.copy(source, target / source.name)
    record = json.loads(source.read_text())
    model = record["hypothesis"]["model_name"]
    labels = circuit_labels(tmp_path, model)
    assert labels == {
        source.parent.name: (record["verdict"]["status"], record["hypothesis"]["explanation"])
    }


def test_means_are_computed_but_not_kept_with_the_cache_off(toy_runner, tmp_path, monkeypatch):
    monkeypatch.setenv(ex.MEANS_ENV, "off")
    monkeypatch.setattr(ex, "WINDOW", 4)
    first = ex.unit_means(toy_runner, "toy", TEXTS, 200)
    again = ex.unit_means(toy_runner, "toy", TEXTS, 200)
    assert sorted(first.neurons) == list(range(toy_runner.n_layers))
    assert all(torch.equal(first.neurons[la], again.neurons[la]) for la in first.neurons)
    assert not list(tmp_path.rglob("*.pt"))


def test_registry_labels_keep_only_the_models_units(tmp_path, record):
    from datetime import UTC, datetime

    from openinterpretability.builder.archive.wiki import write_experiment_page
    from openinterpretability.core.analysis.draws import UnauditableDraw, write_draw
    from tests.test_core_draws import PROVENANCE

    wiki = tmp_path / "wiki"
    write_experiment_page(record, wiki)  # a record of another model
    for model in ("toy", "other/model"):
        ident = NeuronIdentifier(model_name=model, layer=0, neuron_idx=2, pole="positive")
        write_draw(UnauditableDraw(identifier=ident, outcome="dead", provenance=PROVENANCE,
                                   timestamp=datetime(2026, 11, 1, tzinfo=UTC)), wiki)  # fmt: skip
    toy = NeuronIdentifier(model_name="toy", layer=0, neuron_idx=2, pole="positive").slug
    assert ex.registry_labels(wiki, "toy") == {toy: ("stopped", None, None)}
    own = ex.registry_labels(wiki, record.submission.identifier.model_name)
    assert own[record.submission.identifier.slug][0] == record.verdict.status


def test_a_verified_superposition_is_labelled_and_checked_by_removing_it(gpt2, gpt2_means):
    from openinterpretability.explain.explain_groups import GroupDef, remove_direction

    group = GroupDef("superposition", "L1/Sx", "tiny/L1/Sx", ((1, 3, 0.8), (1, 40, -0.5)))
    labels = {"tiny/L1/Sx": ("VERIFIED", "reads b", None)}
    result = ex.explain(gpt2, "tiny", PROMPT, gpt2_means, labels, top=5, groups=[group])
    (found,) = result.groups
    assert (found.kind, found.status, found.explanation) == ("superposition", "VERIFIED", "reads b")
    base = ex.logits_with(gpt2, PROMPT, {}, -1)
    removed = ex.logits_with(gpt2, PROMPT, remove_direction(group, gpt2_means), -1)
    token = result.token_id
    assert found.ablation_change == pytest.approx(float(removed[token] - base[token]))


def test_default_attribution_dtype_picks_float64_only_for_unstreamed_float32_cpu(
    toy_runner, monkeypatch
):
    from types import SimpleNamespace

    assert ex.default_attribution_dtype(toy_runner) == "float64"

    def fake_runner(device: str, dtype: torch.dtype):
        param = torch.nn.Parameter(torch.zeros(1, dtype=dtype))
        model = SimpleNamespace(parameters=lambda: iter([param]))
        return SimpleNamespace(device=torch.device(device), model=model)

    assert ex.default_attribution_dtype(fake_runner("cuda", torch.float32)) == "float32"
    assert ex.default_attribution_dtype(fake_runner("mps", torch.float32)) == "float32"
    assert ex.default_attribution_dtype(fake_runner("cpu", torch.bfloat16)) == "bfloat16"
    assert ex.default_attribution_dtype(fake_runner("cpu", torch.float64)) == "float64"

    monkeypatch.setattr("openinterpretability.harness.memory.is_streamed", lambda _m: True)
    assert ex.default_attribution_dtype(toy_runner) == "float32"


def test_default_attribution_dtype_caps_float64_at_max_bytes(monkeypatch):
    from types import SimpleNamespace

    from openinterpretability.explain import explain_dtype as ed

    assert ed.FLOAT64_MAX_BYTES == 4 * 2**30
    p1 = torch.nn.Parameter(torch.zeros((2, 3), dtype=torch.float32))
    p2 = torch.nn.Parameter(torch.zeros((4,), dtype=torch.float16))
    multi = SimpleNamespace(parameters=lambda: iter([p1, p2]))
    assert ed._param_bytes(multi) == 2 * 3 * 4 + 4 * 2

    param = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    runner = SimpleNamespace(
        device=torch.device("cpu"), model=SimpleNamespace(parameters=lambda: iter([param]))
    )
    monkeypatch.setattr(ed, "_param_bytes", lambda _m: ed.FLOAT64_MAX_BYTES)
    assert ed.default_attribution_dtype(runner) == "float64"
    monkeypatch.setattr(ed, "_param_bytes", lambda _m: ed.FLOAT64_MAX_BYTES + 1)
    assert ed.default_attribution_dtype(runner) == "float32"


def test_parse_dtype_and_graph_target():
    from openinterpretability.explain import explain_dtype as ed

    assert ed.parse_dtype("float64") == torch.float64
    assert ed.parse_dtype("float32") == torch.float32
    with pytest.raises(ValueError, match="unsupported attribution dtype: 'not_a_dtype'"):
        ed.parse_dtype("not_a_dtype")
    with pytest.raises(ValueError, match="unsupported attribution dtype: 'int64'"):
        ed.parse_dtype("int64")

    assert ed._graph_target(torch.device("mps"), torch.float64) == (
        torch.device("cpu"),
        torch.float64,
    )
    assert ed._graph_target(torch.device("mps"), torch.float32) == (
        torch.device("mps"),
        torch.float32,
    )
    assert ed._graph_target(torch.device("cuda"), torch.float64) == (
        torch.device("cuda"),
        torch.float64,
    )


def test_in_attribution_dtype_casts_restores_and_rejects_streamed(toy_runner, monkeypatch):
    from types import SimpleNamespace

    from openinterpretability.explain import explain_dtype as ed

    with ed.in_attribution_dtype(toy_runner, torch.float64):
        assert next(toy_runner.model.parameters()).dtype == torch.float64
    assert next(toy_runner.model.parameters()).dtype == torch.float32

    with (
        pytest.raises(RuntimeError, match="boom"),
        ed.in_attribution_dtype(toy_runner, torch.float64),
    ):
        assert next(toy_runner.model.parameters()).dtype == torch.float64
        raise RuntimeError("boom")
    assert next(toy_runner.model.parameters()).dtype == torch.float32

    calls = []

    class FakeModel:
        def parameters(self):
            return iter([torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))])

        def to(self, **kwargs):
            calls.append(kwargs)
            return self

    fake = SimpleNamespace(device=torch.device("mps"), model=FakeModel())
    with ed.in_attribution_dtype(fake, torch.float32):
        pass
    assert calls == []

    with ed.in_attribution_dtype(fake, torch.float64):
        pass
    assert calls == [
        {"device": torch.device("cpu"), "dtype": torch.float64},
        {"device": torch.device("mps"), "dtype": torch.float32},
    ]

    monkeypatch.setattr("openinterpretability.harness.memory.is_streamed", lambda _m: True)
    with (
        pytest.raises(ValueError, match="cannot cast a streamed model"),
        ed.in_attribution_dtype(toy_runner, torch.float64),
    ):
        pass


def test_explain_runs_graph_in_float64_on_cpu_and_keeps_float64_tensors(
    tiny_gpt2, tmp_path, monkeypatch
):
    from openinterpretability.explain.explain_groups import GroupDef
    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests.conftest import FakeTokenizer

    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    runner = NeuronHookRunner(tiny_gpt2.float(), FakeTokenizer())
    means = ex.unit_means(runner, "tiny-f32", TEXTS, 200)
    group = GroupDef("superposition", "L1/Sx", "tiny-f32/L1/Sx", ((1, 3, 0.8), (1, 40, -0.5)))

    seen_dtypes = []
    orig_graph = ex.Graph

    def spy_graph(r, *args, **kwargs):
        g = orig_graph(r, *args, **kwargs)
        seen_dtypes.append(
            (
                next(r.model.parameters()).dtype,
                g.grads[("H", 0)].dtype,
                g.offset("H", 0)[0].dtype,
            )
        )
        return g

    monkeypatch.setattr(ex, "Graph", spy_graph)
    result = ex.explain(runner, "tiny-f32", PROMPT, means, {}, top=5, edges=2, groups=[group])
    assert result.attribution_dtype == "float64"
    assert seen_dtypes == [(torch.float64, torch.float64, torch.float64)]
    assert next(runner.model.parameters()).dtype == torch.float32

    seen_dtypes.clear()
    explicit = ex.explain(
        runner, "tiny-f32", PROMPT, means, {}, top=5, edges=2, attribution_dtype="float32"
    )
    assert explicit.attribution_dtype == "float32"
    assert seen_dtypes == [(torch.float32, torch.float32, torch.float32)]


def test_graph_promotes_bfloat16_activations_and_grads_to_float32(tiny_gpt2, tmp_path, monkeypatch):
    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests.conftest import FakeTokenizer

    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    runner = NeuronHookRunner(tiny_gpt2.to(torch.bfloat16), FakeTokenizer())
    means = ex.unit_means(runner, "tiny-bf16", TEXTS, 200)
    token = int(ex.logits_with(runner, PROMPT, {}, -1).argmax())
    graph = ex.Graph(runner, PROMPT, means, token, -1)
    assert graph.grads[("H", 0)].dtype == torch.float32
    act, offset = graph.offset("H", 0)
    assert act.dtype == torch.float32 and offset.dtype == torch.float32
    scores = graph.scores(graph.grads)
    assert (0, 0, ex.HEAD) in scores


def test_explain_defaults_and_head_contribution_slice(gpt2, gpt2_means, monkeypatch):
    seen_targets = []
    orig_paths = ex.paths

    def spy_paths(graph, units, targets):
        seen_targets.append(targets)
        return orig_paths(graph, units, targets)

    monkeypatch.setattr(ex, "paths", spy_paths)
    result = ex.explain(gpt2, "tiny", PROMPT, gpt2_means, {})
    assert len(result.poles) == 20 and seen_targets == [8]

    token = result.token_id
    graph = ex.Graph(gpt2, PROMPT, gpt2_means, token, -1)
    scores = graph.scores(graph.grads)
    d = gpt2.head_dim(1)
    _, offset = graph.offset("H", 1)
    for h in (0, 1):
        cols = slice(h * d, (h + 1) * d)
        w_o = gpt2.head_output_weights(1, h).detach().to(offset)
        expected_peak = float((offset[:, cols] @ w_o.T).norm(dim=-1).amax())
        assert scores[(1, h, ex.HEAD)][1] == pytest.approx(expected_peak)
        expected_contrib = (
            graph.heads[1][0, 1:, cols].detach() * graph.grads[("H", 1)][:, cols]
        ).sum()
        assert float(graph.contribution((1, h, ex.HEAD)).detach()) == pytest.approx(
            float(expected_contrib)
        )


def test_superposition_score_is_zero_when_projection_is_exactly_zero():
    from types import SimpleNamespace

    from openinterpretability.explain.explain_groups import GroupDef, superposition_score

    group = GroupDef("superposition", "L0/Sx", "m/L0/Sx", ((0, 0, 1.0), (0, 1, -1.0)))
    act = torch.tensor([[1.0, 1.0]], dtype=torch.float64)  # dot with [1, -1] is 0
    offset = torch.tensor([[2.0, -2.0]], dtype=torch.float64)
    grads = {("N", 0): torch.tensor([[3.0, -3.0]], dtype=torch.float64)}
    graph = SimpleNamespace(offset=lambda _k, _l: (act, offset), grads=grads)
    assert superposition_score(graph, group) == 0.0


def test_unit_means_batches_windows_when_stream_rows_exceeds_one(gpt2, tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "WINDOW", 4)
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "one"))
    single = ex.unit_means(gpt2, "tiny-batch", TEXTS, 28)  # 7 windows (not divisible by 3)

    seen_args = []
    seen_batches = []
    orig_encode = gpt2.encode

    def spy_stream_rows(runner, tokens_per_row, default, *, logits):
        seen_args.append((runner, tokens_per_row, default, logits))
        return 3

    def spy_encode(inputs):
        if isinstance(inputs, torch.Tensor):
            seen_batches.append(inputs.shape[0])
        return orig_encode(inputs)

    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "batched"))
    monkeypatch.setattr("openinterpretability.harness.memory.stream_rows", spy_stream_rows)
    monkeypatch.setattr(gpt2, "encode", spy_encode)
    batched = ex.unit_means(gpt2, "tiny-batch", TEXTS, 28)

    assert seen_args == [(gpt2, 4, 1, True)]
    assert seen_batches == [3, 3, 1]
    assert set(batched.neurons) == set(single.neurons)
    for la in single.neurons:
        assert torch.allclose(batched.neurons[la], single.neurons[la], atol=1e-5, rtol=1e-5)
    assert set(batched.heads) == set(single.heads)
    for la in single.heads:
        assert torch.allclose(batched.heads[la], single.heads[la], atol=1e-5, rtol=1e-5)


def test_graph_scores_with_units_matches_full_scores_and_skips_unrequested():
    from types import SimpleNamespace

    # 3 layers, 4 tokens (token 0 is skipped by Graph.offset), 4 neurons, 3 heads of width 2.
    torch.manual_seed(0)
    neurons = {la: torch.randn(1, 4, 4, dtype=torch.float64) for la in (0, 1, 2)}
    # Boundary values in layer 0: exact 0.0, 0 < act < 1, -1 < act < 0, and an inactive pole.
    neurons[0][0, 1:, 0] = torch.tensor([0.0, 0.5, -0.25], dtype=torch.float64)
    neurons[0][0, 1:, 1] = torch.tensor([0.0, -0.4, -0.8], dtype=torch.float64)  # never positive
    neurons[0][0, 1:, 2] = torch.tensor([0.3, 0.7, 0.0], dtype=torch.float64)  # never negative
    heads = {la: torch.randn(1, 4, 6, dtype=torch.float64) for la in (0, 1, 2)}
    means = ex.Means(
        neurons={la: torch.full((4,), 0.1, dtype=torch.float64) for la in (0, 1, 2)},
        heads={la: torch.full((6,), -0.05, dtype=torch.float64) for la in (0, 1, 2)},
    )
    grads = {("N", la): torch.randn(3, 4, dtype=torch.float64) for la in (0, 1, 2)} | {
        ("H", la): torch.randn(3, 6, dtype=torch.float64) for la in (0, 1, 2)
    }

    w_o = {(la, h): torch.randn(4, 2, dtype=torch.float64) for la in (0, 1, 2) for h in range(3)}
    seen_head_weights: list[tuple[int, int]] = []

    def head_output_weights(layer: int, head: int) -> torch.Tensor:
        seen_head_weights.append((layer, head))
        return w_o[(layer, head)]

    graph = ex.Graph.__new__(ex.Graph)
    graph.neurons = neurons
    graph.heads = heads
    graph.means = means
    graph.runner = SimpleNamespace(
        n_heads=3,
        head_dim=lambda _la: 2,
        head_output_weights=head_output_weights,
    )

    full = graph.scores(grads)
    seen_head_weights.clear()

    seen_offsets: list[tuple[str, int]] = []
    seen_tensors: list[bool] = []
    graph.offset = lambda kind, layer: seen_offsets.append((kind, layer))
    graph.tensors = lambda: seen_tensors.append(True) or []
    # Also ensure unrequested layer 1 tensors are never accessed.
    del graph.neurons[1], graph.heads[1], graph.heads[2]

    requested = [
        (0, 0, "positive"),
        (0, 0, "negative"),
        (0, 1, "positive"),  # inactive positive pole: must be omitted
        (0, 1, "negative"),
        (0, 2, "negative"),  # inactive negative pole: must be omitted
        (2, 3, "positive"),
        (0, 1, ex.HEAD),
        (0, 1, ex.HEAD),  # duplicate head: must only compute once
        (0, 0, "positive"),  # duplicate neuron: must produce same entry
        (99, 0, "positive"),  # missing site: must be skipped
        (99, 0, ex.HEAD),  # missing head site: must be skipped
    ]
    filtered = graph.scores(grads, requested)
    expected = {u: full[u] for u in requested if u in full}
    assert filtered == expected
    assert (0, 1, "positive") not in filtered and (0, 2, "negative") not in filtered
    assert seen_tensors == [] and seen_offsets == []
    assert seen_head_weights == [(0, 1)]

    seen_head_weights.clear()
    assert graph.scores(grads, []) == {}
    assert seen_offsets == [] and seen_head_weights == []


def test_paths_passes_units_to_scores_and_matches_full_scores(gpt2, gpt2_means):
    token = int(ex.logits_with(gpt2, PROMPT, {}, -1).argmax())
    graph = ex.Graph(gpt2, PROMPT, gpt2_means, token, -1)
    all_scores = graph.scores(graph.grads)
    ranked = sorted(all_scores, key=lambda u: abs(all_scores[u][0]), reverse=True)
    # Include both neuron poles and attention heads across layers.
    heads = [u for u in ranked if u[2] == ex.HEAD][:3]
    neurons = [u for u in ranked if u[2] != ex.HEAD][:5]
    units = neurons + heads

    orig_scores = graph.scores
    seen_units: list[object] = []

    def spy_scores(grads, units=None):
        seen_units.append(units)
        return orig_scores(grads, units)

    graph.scores = spy_scores
    fast_edges = ex.paths(graph, units, targets=4)
    assert seen_units == [units] * 4

    graph.scores = lambda grads, _units=None: orig_scores(grads)
    full_edges = ex.paths(graph, units, targets=4)
    assert fast_edges and len(fast_edges) == len(full_edges)
    for fast, full in zip(fast_edges, full_edges, strict=True):
        assert (fast["source"], fast["target"]) == (full["source"], full["target"])
        assert fast["weight"] == pytest.approx(full["weight"], rel=1e-12, abs=1e-15)
