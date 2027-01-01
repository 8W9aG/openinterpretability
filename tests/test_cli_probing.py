"""`open-interpretability probe-compare`: its errors and a held-out source (cli_probing.py)."""

import json

import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.core.analysis.probing import (
    RANDOM_DIRECTIONS,
    SMALL_STEP_SHARE,
    ProbeComparison,
)
from openinterpretability.core.schemas import AuditRecord, ExperimentProvenance, NeuronIdentifier
from openinterpretability.harness.hooks import NeuronHookRunner
from tests.conftest import N_LAYERS
from tests.test_probing import OffsetTokenizer

TEXTS = ["abcabcxyz" * 4, "zyxcba" * 5, "aaabbbccc" * 3, "xxyyzz" * 6] * 3
NAMED = (
    "mass_mean",
    "logistic",
    "pole",
    "gradient",
    "gradient_readout",
    "gradient_reversed",
    "gradient_half",
)  # the directions that aren't random, in the order the report gives them


def _labels(path, letter="a"):
    rows = [{"text": t, "spans": [[i, i + 1] for i, c in enumerate(t) if c == letter]}
            for t in TEXTS]  # fmt: skip
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture
def setup(tmp_path, monkeypatch, toy_model, submission):
    runner = NeuronHookRunner(toy_model, OffsetTokenizer())
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *_a, **_k: runner)
    ident = NeuronIdentifier(model_name="toy", layer=N_LAYERS - 1, neuron_idx=3, pole="positive")
    sub = submission.model_copy(update={"identifier": ident})
    record = tmp_path / "record.json"
    record.write_text(AuditRecord(submission=sub).model_dump_json())
    return tmp_path, record, sub


def _run(record, train, out, *extra):
    args = ["probe-compare", "--record", str(record), "--train", str(train)]
    args += ["--concept", "the letter a", "--window-tokens", "8", "--out", str(out), *extra]
    return CliRunner().invoke(cli, args)


def test_a_held_out_source_is_the_test_set(setup):
    tmp_path, record, _ = setup
    train, test = _labels(tmp_path / "train.jsonl"), _labels(tmp_path / "test.jsonl")
    out = tmp_path / "report.json"
    result = _run(record, train, out, "--test", str(test))
    assert result.exit_code == 0, result.output
    report = ProbeComparison.model_validate_json(out.read_text())
    assert report.split == "source" and report.labels == f"{train} → {test}"
    assert (report.train_source, report.test_source) == ("train.jsonl", "test.jsonl")


def test_a_record_with_no_scale_is_refused(setup):
    tmp_path, record, sub = setup
    record.write_text(
        AuditRecord(submission=sub.model_copy(update={"max_activation": None})).model_dump_json()
    )
    result = _run(record, _labels(tmp_path / "train.jsonl"), tmp_path / "report.json")
    assert result.exit_code != 0
    assert "probe-compare needs a neuron pole with a recorded scale." in result.output


def test_labels_of_one_class_are_an_error(setup):
    tmp_path, record, _ = setup
    train = _labels(tmp_path / "train.jsonl", letter="!")  # no span anywhere
    out = tmp_path / "report.json"
    result = _run(record, train, out)
    assert result.exit_code != 0 and not out.exists()
    assert "tokens hold only one class" in result.output


def test_intervene_projects_steers_and_reads_the_last_block(setup):
    tmp_path, record, _ = setup
    out = tmp_path / "report.json"
    result = _run(record, _labels(tmp_path / "train.jsonl"), out, "--intervene")
    assert result.exit_code == 0, result.output
    causal = ProbeComparison.model_validate_json(out.read_text()).causal
    assert causal is not None and causal.readout_layer == N_LAYERS - 1
    names = [(d.direction, d.seed) for d in causal.directions]
    assert names == [
        *[(k, None) for k in NAMED],
        *[("random", s) for s in range(RANDOM_DIRECTIONS)],
        *[("random_cov", s) for s in range(RANDOM_DIRECTIONS)],
    ]
    assert causal.small_size == pytest.approx(SMALL_STEP_SHARE * causal.size)
    by_name = {d.direction: d for d in causal.directions if d.seed is None}
    for d in causal.directions:
        assert d.predicted is not None and d.cosine_to_gradient is not None
        assert (d.small is None) == (d.seed is not None)  # only the named ones take a small step
    grad = by_name["gradient"]
    assert grad.cosine_to_gradient == pytest.approx(1.0)
    assert by_name["gradient_readout"].cosine_to_gradient_readout == pytest.approx(1.0)
    assert by_name["gradient_reversed"].cosine_to_gradient == pytest.approx(-1.0)
    # The gradient raises the positives' next token, to first order and at the small size.
    assert grad.predicted.raise_next.positive > 0 and grad.small.raise_next.positive > 0
    assert grad.small.lower_next.positive < 0 < grad.small.raise_next.positive
    assert grad.predicted.lower_next.positive < 0 < grad.predicted.raise_next.positive
    # The pole's layer is the last, so the readout is linear in the edit: first order is exact.
    for d in by_name.values():
        assert d.small.raise_shift == pytest.approx(
            SMALL_STEP_SHARE * d.predicted.raise_shift, rel=1e-4
        )
        assert d.small.lower_shift == pytest.approx(
            SMALL_STEP_SHARE * d.predicted.lower_shift, rel=1e-4
        )
        assert d.raise_shift == pytest.approx(d.predicted.raise_shift, abs=1e-4)
    assert "    cos to gradient +1.00; first order: raise" in result.output
    mm = causal.directions[0]
    assert mm.termination_next is not None and mm.raise_next is not None
    assert mm.lower_next is not None
    # The pole's layer is the last, so the readout is the mass-mean direction itself:
    # projecting it out leaves every score about 0, and the gap about 0.
    assert mm.cosine_to_mass_mean == pytest.approx(1.0)
    assert mm.termination_gap == pytest.approx(0.0, abs=1e-5)
    assert mm.raise_shift > 0 and mm.lower_shift > 0 and mm.raise_kl > 0
    assert "termination" in result.output and "  random 0: termination gap" in result.output
    assert "  random_cov 0: termination gap" in result.output


def test_random_directions_sets_how_many_controls_are_steered(setup):
    tmp_path, record, _ = setup
    out = tmp_path / "report.json"
    train = _labels(tmp_path / "train.jsonl")
    result = _run(record, train, out, "--intervene", "--random-directions", "1")
    assert result.exit_code == 0, result.output
    causal = ProbeComparison.model_validate_json(out.read_text()).causal
    assert [(d.direction, d.seed) for d in causal.directions][len(NAMED) :] == [
        ("random", 0),
        ("random_cov", 0),
    ]
    assert _run(record, train, out, "--intervene", "--random-directions", "0").exit_code == 0
    causal = ProbeComparison.model_validate_json(out.read_text()).causal
    assert [d.direction for d in causal.directions] == list(NAMED)


@pytest.mark.parametrize("pole", ["positive", "negative"])
def test_compare_signs_the_pole_basis_and_write(setup, monkeypatch, pole):
    """The pole's basis vector and write carry its sign, and its score is of that pole."""
    import torch

    from openinterpretability.harness.scoring import probing

    tmp_path, record, sub = setup
    ident = sub.identifier.model_copy(update={"pole": pole})
    record.write_text(
        AuditRecord(submission=sub.model_copy(update={"identifier": ident})).model_dump_json()
    )
    seen = {}
    site, score = probing.site_probes, probing.neuron_score

    def spy_site(name, *args):
        seen[name] = args[4]  # the pole's direction at the site
        return site(name, *args)

    def spy_score(*args):
        seen["pole"] = args[3]
        return score(*args)

    def spy_needed(points, dense):
        seen["needed"] = dense.site
        return needed(points, dense)

    needed = probing.neurons_needed
    monkeypatch.setattr(probing, "neurons_needed", spy_needed)
    monkeypatch.setattr(probing, "site_probes", spy_site)
    monkeypatch.setattr(probing, "neuron_score", spy_score)
    result = _run(record, _labels(tmp_path / "train.jsonl"), tmp_path / "r.json")
    assert result.exit_code == 0, result.output
    sign = 1.0 if pole == "positive" else -1.0
    basis = seen["mlp_hidden"]
    assert float(basis[ident.neuron_idx]) == sign and float(basis.abs().sum()) == 1.0
    from openinterpretability.cli import _load_runner  # the toy runner, by the setup fixture

    write = _load_runner().neuron_output_direction(ident.layer, ident.neuron_idx).float()
    assert torch.allclose(seen["residual"], sign * write)
    assert seen["pole"] == pole
    assert seen["needed"] == "mlp_hidden"  # neurons needed is against the hidden-layer probe


def test_no_intervene_records_no_causal_tests(setup):
    tmp_path, record, _ = setup
    out = tmp_path / "report.json"
    assert _run(record, _labels(tmp_path / "train.jsonl"), out).exit_code == 0
    assert ProbeComparison.model_validate_json(out.read_text()).causal is None


def test_random_init_probes_a_fresh_copy_on_the_same_tokens(setup, monkeypatch):
    """--random-init swaps in fresh weights from the seed and records the seed in the report."""
    import torch

    from tests._toy_model import ToyModel

    tmp_path, record, sub = setup
    prov = ExperimentProvenance(
        model_revision="rev9", dtype="float32", corpus="c", n_snippets=0, tokens_scanned=0,
        harness_version="0", selection="random",
    )  # fmt: skip
    sub = sub.model_copy(update={"provenance": prov})
    record.write_text(AuditRecord(submission=sub).model_dump_json())
    train = _labels(tmp_path / "train.jsonl")
    trained_out, fresh_out = tmp_path / "trained.json", tmp_path / "fresh.json"
    plain = _run(record, train, trained_out)
    assert plain.exit_code == 0 and "random init" not in plain.output
    asked = []

    def fresh(model_name, tokenizer, seed, device, revision, embedding_from=None):
        asked.append((model_name, seed, device, revision, embedding_from))
        torch.manual_seed(seed + 100)
        return NeuronHookRunner(ToyModel().eval(), tokenizer)

    monkeypatch.setattr(
        "openinterpretability.harness.runtime.random_init.random_init_runner", fresh
    )
    result = _run(record, train, fresh_out, "--random-init", "7")
    assert result.exit_code == 0, result.output
    assert asked == [("toy", 7, torch.device("cpu"), "rev9", None)]
    assert " (random init 7): neuron BA" in result.output
    trained = ProbeComparison.model_validate_json(trained_out.read_text())
    report = ProbeComparison.model_validate_json(fresh_out.read_text())
    assert trained.random_init_seed is None and report.random_init_seed == 7
    assert (report.train_positive, report.test_positive) == (
        trained.train_positive,
        trained.test_positive,
    )
    assert report.neuron != trained.neuron
    assert not report.random_init_keep_embedding

    kept_out = tmp_path / "kept.json"
    kept = _run(record, train, kept_out, "--random-init", "7", "--keep-embedding")
    assert kept.exit_code == 0, kept.output
    assert asked[-1][:4] == ("toy", 7, torch.device("cpu"), "rev9")
    assert isinstance(asked[-1][4], ToyModel)  # the trained model gives the embedding
    assert " (random init 7, trained embedding): neuron BA" in kept.output
    report = ProbeComparison.model_validate_json(kept_out.read_text())
    assert report.random_init_seed == 7 and report.random_init_keep_embedding


def test_keep_embedding_needs_random_init(setup):
    tmp_path, record, _ = setup
    train = _labels(tmp_path / "train.jsonl")
    result = _run(record, train, tmp_path / "r.json", "--keep-embedding")
    assert result.exit_code == 2 and "--keep-embedding needs --random-init" in result.output
