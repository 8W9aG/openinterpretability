"""The fitted directions of VERIFIED poles in another model (scripts/fitted_directions*.py)."""

import copy
import json
import random

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.crossmodel.sisters import SisterMatch, SisterRow
from openinterpretability.harness.hooks import NeuronHookRunner
from scripts import fitted_directions as fd
from scripts import fitted_directions_math as fm
from scripts import fitted_directions_stats as stats
from tests.conftest import FakeTokenizer
from tests.test_wiring import qwen_runner  # noqa: F401  (fixture)


def _r(a, b):
    return float(torch.corrcoef(torch.stack([a.double(), b.double()]))[0, 1])


@pytest.fixture
def layer():
    """One layer's raw data and its sums for each fold. Column 4 is constant."""
    torch.manual_seed(0)
    mix, raw, folds = torch.randn(12, 12), {}, {}
    for fold in fm.FOLDS:
        a = torch.randn(600, 12) @ mix + 1
        a[:, 4] = 2.0
        x = torch.relu(torch.stack([a[:, 0] - a[:, 1], -a[:, 7], a[:, 2] * 0], dim=1))
        x[:, 0] += torch.randn(600)
        raw[fold], folds[fold] = (a.double(), x.double()), fm.Moments()
        for at in range(0, 600, 200):
            folds[fold].add(a[at : at + 200], x[at : at + 200])
        folds[fold].offload()
        folds[fold] = folds[fold].to("cpu")
    return raw, folds


def test_ridge_scores_equal_a_direct_fit_and_prediction(layer):
    raw, folds = layer
    val, test = fm.ridge_fits(folds)
    a, x = raw["train"]
    sd = a.std(0, unbiased=False)
    keep = sd > 1e-6
    z = (a - a.mean(0))[:, keep] / sd[keep]
    for row, penalty in enumerate(fm.PENALTIES):
        gram = z.T @ z / len(z) + penalty * torch.eye(int(keep.sum())).double()
        w = torch.linalg.solve(gram, z.T @ (x - x.mean(0)) / len(z))
        for scores, fold in ((val, "val"), (test, "test")):
            b, y = raw[fold]
            guess = (b - a.mean(0))[:, keep] / sd[keep] @ w
            for i in (0, 1):
                assert float(scores[row, i]) == pytest.approx(_r(guess[:, i], y[:, i]), abs=1e-4)
    assert test[:, 2].tolist() == [0.0] * len(fm.PENALTIES)  # a pole that never fires


def test_the_neuron_is_picked_without_the_test_fold(layer):
    raw, folds = layer
    best, column, held, reference = fm.neuron_scores(folds)
    assert int(column[1]) == 12 + 7  # the negative pole of neuron 7 is the source pole
    assert float(held[1]) == pytest.approx(1.0, abs=1e-5)
    a, x = (torch.cat([raw["train"][i], raw["val"][i]]) for i in (0, 1))
    poles = torch.cat([a.clamp(min=0), (-a).clamp(min=0)], dim=1)
    assert float(best[0]) == pytest.approx(_r(poles[:, int(column[0])], x[:, 0]), abs=1e-5)
    b, y = raw["test"]
    there = torch.cat([b.clamp(min=0), (-b).clamp(min=0)], dim=1)[:, int(column[0])]
    assert float(held[0]) == pytest.approx(_r(there, y[:, 0]), abs=1e-5)
    assert 0 < float(reference[0]) <= 1
    assert float(reference[2]) == 0


def test_validation_picks_the_layer(layer):
    _, folds = layer
    torch.manual_seed(1)
    noise = {}
    for fold in fm.FOLDS:
        noise[fold] = fm.Moments()
        noise[fold].add(torch.randn(600, 12).double(), layer[0][fold][1])
    best = fm.Best()
    best.update(0, noise, True)
    best.update(1, folds, True)
    best.update(2, noise, False)
    assert best.fit[0][2] == best.fit[1][2] == best.neuron[1][2] == 1
    val, test = fm.ridge_fits(folds)
    row = int(val[:, 0].argmax())
    assert best.fit[0] == (float(val[row, 0]), float(test[row, 0]), 1, fm.PENALTIES[row])


def test_a_token_that_train_lacks_gets_the_mean():
    ids = {"train": torch.tensor([0, 1]), "test": torch.tensor([0, 1, 5])}
    x = {"train": torch.tensor([[0.0], [4.0]]), "test": torch.tensor([[0.0], [4.0], [2.0]])}
    assert fm.token_r(ids, x) == [pytest.approx(1.0)]


def test_the_folds_share_no_document():
    folds = fd.split_documents(23)
    assert sorted(d for docs in folds.values() for d in docs) == list(range(23))
    assert folds == fd.split_documents(23) != fd.split_documents(23, seed=1)


def _row(slug, other, back=None):
    match = SisterMatch(layer=0, neuron_idx=1, pole="positive", pearson=0.6,
                        back_slug=back or slug, back_pearson=0.6)  # fmt: skip
    return SisterRow(slug=slug, other=other, model_revision=None, other_revision=None, corpus="c",
                     corpus_sha256="0", tokens=1, coverage=1.0, matches=[match],
                     rotated=0.1)  # fmt: skip


@pytest.fixture
def texts():
    rng = random.Random(0)
    return ["".join(rng.choice("abcdefghijklmno") for _ in range(30)) for _ in range(20)]


def test_a_pole_is_found_in_a_copy_of_its_model(
    qwen_runner,  # noqa: F811
    texts,
):
    runners = {"a/q": qwen_runner}
    runners["b/t"] = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    runners["c/u"] = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    slugs = ["L1/N5-positive", "L2/N11-negative"]
    todo = {
        (source, "b/t"): [_row(f"{source.replace('/', '--')}/{s}", "b/t") for s in slugs]
        for source in ("a/q", "c/u")
    }
    out, lines = [], []
    per_layer = 3 * 4 * 48**2  # one layer for each pass
    # The control is the model itself here, so its fit must equal the first one.
    fd.measure(todo, lambda name, _: runners[name], texts, out.append, gram_bytes=per_layer,
               randomise=lambda runner: runner, echo=lines.append)  # fmt: skip
    assert [r["slug"] for rows in out for r in rows] == [r.slug for rs in todo.values() for r in rs]
    assert out[0] == [{**r, "slug": r["slug"].replace("c--u", "a--q")} for r in out[1]]
    for row, unit in zip(out[0], slugs, strict=True):
        assert row["neuron_unit"] == unit
        assert row["neuron"] == pytest.approx(1.0, abs=1e-3)
        assert row["fit"] > 0.8
        assert (row["random"], row["random_layer"]) == (row["fit"], row["fit_layer"])
        assert row["positions"] == 20 * 29
        assert 0 < row["active_test"] <= 4 * 29
    assert lines.count("  layers 0-0 of 3") == 2  # the model and its random copy


def test_the_random_copy_keeps_the_shape_and_not_the_weights(qwen_runner):  # noqa: F811
    one, two = fd.random_runner(qwen_runner), fd.random_runner(qwen_runner)
    weight = lambda r: r.layers[0].mlp.down_proj.weight  # noqa: E731
    assert weight(one).shape == weight(qwen_runner).shape
    assert torch.equal(weight(one), weight(two))
    assert not torch.equal(weight(one), weight(qwen_runner))


def test_a_rerun_takes_only_the_pairs_that_are_left(tmp_path):
    rows, out = tmp_path / "rows.jsonl", tmp_path / "out.jsonl"
    names = ["a--q/L0/N1-positive", "a--q/L0/N2-positive"]
    made = [_row(names[0], "b/t"), _row(names[1], "b/t"), _row(names[0], "c/u")]
    rows.write_text("".join(r.model_dump_json() + "\n" for r in made))
    todo = fd.pairs_left(rows, out, {names[0]})
    assert {pair: [r.slug for r in rs] for pair, rs in todo.items()} == {
        ("a/q", "b/t"): [names[0]],
        ("a/q", "c/u"): [names[0]],
    }
    out.write_text(json.dumps({"slug": names[0], "other": "b/t"}) + "\n")
    assert list(fd.pairs_left(rows, out, {names[0]})) == [("a/q", "c/u")]


def test_the_command_appends_sorted_rows_for_the_chosen_model(tmp_path, monkeypatch):
    from openinterpretability import cli
    from openinterpretability.scans import evidence

    rows, out = tmp_path / "rows.jsonl", tmp_path / "out.jsonl"
    slug = "a--q/L0/N1-positive"
    rows.write_text("".join(_row(slug, o).model_dump_json() + "\n" for o in ("b/t", "c/u")))
    out.write_text(json.dumps({"slug": "z--z/L0/N1-positive", "other": "b/t"}) + "\n")
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("")
    seen = {}

    def measure(todo, load, texts, write, echo):
        seen.update(todo=list(todo), runner=load("b/t", "rev"), texts=texts)
        echo("a line")
        write([{"slug": slug, "other": "b/t"}])

    monkeypatch.setattr(fd, "measure", measure)
    monkeypatch.setattr(fd, "verified_slugs", lambda path: {slug})
    monkeypatch.setattr(cli, "_load_runner", lambda *a: a)
    monkeypatch.setattr(evidence, "read_corpus", lambda path: (list("abcdefg"), "", "", None))
    args = ["--device", "cpu", "--rows", str(rows), "--corpus", str(corpus), "--out", str(out)]
    result = CliRunner().invoke(fd.main, [*args, "--only", "b/t", "--docs", "5"])
    assert result.exit_code == 0, result.output
    assert seen == {"todo": [("a/q", "b/t")], "runner": ("b/t", "cpu", "float32", "rev"),
                    "texts": list("abcde")}  # fmt: skip
    assert [json.loads(line)["slug"] for line in out.read_text().splitlines()] == [
        slug,
        "z--z/L0/N1-positive",
    ]


def test_the_verified_poles_come_from_the_registry(tmp_path, monkeypatch):
    from openinterpretability.builder import compiler
    from openinterpretability.core import errata
    from openinterpretability.crossmodel import sisters_helpers

    rows = tmp_path / "rows.jsonl"
    rows.write_text(_row("a--q/L0/N1-positive", "b/t").model_dump_json() + "\n")
    monkeypatch.setattr(compiler, "load_records", lambda path: ["record", path.name])
    monkeypatch.setattr(errata, "load_errata", lambda path: ["erratum"])
    seen = []

    def by_model(*args):
        seen.append(args)
        return {"a/q": {"a--q/L0/N1-positive": None}}

    monkeypatch.setattr(sisters_helpers, "_verified_poles_by_model", by_model)
    assert fd.verified_slugs(rows) == {"a--q/L0/N1-positive"}
    assert seen == [(["record", "experiments"], ["erratum"], {"a/q"})]


def _out(slug, other, fit, control=0.1, neuron=0.2):
    return {"slug": slug, "other": other, "fit": fit, "neuron": neuron, "rotated": 0.1,
            "random": control, "token": 0.3}  # fmt: skip


def test_the_summary_splits_by_family_pair_and_sister(tmp_path, capsys):
    gpt2, pythia = "openai-community--gpt2/L0/N1-positive", "EleutherAI--pythia-70m/L3/N2-negative"
    medium = "stanford-crfm/arwen-gpt2-medium-x21"
    rows = [
        _out(gpt2, medium, 0.9),
        _out(gpt2, "EleutherAI/pythia-70m", 0.7, neuron=0.6),
        _out(pythia, "openai-community/gpt2", 0.8, control=0.75),
    ]
    paths = {name: tmp_path / name for name in ("rows", "sisters", "out")}
    paths["rows"].write_text("".join(json.dumps(r) + "\n" for r in rows))
    back = "openai-community--gpt2/L9/N9-positive"
    made = [_row(gpt2, medium), _row(gpt2, "EleutherAI/pythia-70m", back=back)]
    paths["sisters"].write_text("".join(r.model_dump_json() + "\n" for r in made))
    args = [part for name, path in paths.items() for part in (f"--{name}", str(path))]
    assert stats.main([*args, "--check"]) == 1
    assert stats.main(args) == 0
    assert stats.main([*args, "--check"]) == 0
    assert "is stale" in capsys.readouterr().out
    out = json.loads(paths["out"].read_text())
    assert list(out["within family"]) == ["sister"]
    across = out["across families"]["none"]
    assert (across["rows"], across["poles"], across["matched"]) == (2, 2, 0.5)
    assert across["median_fit"] == 0.75
    assert (across["neuron_at_least_cut"], across["random_at_least_cut"]) == (0.5, 0.5)
    assert across["matched_interval"] == [0.0, 1.0]
    assert across["beyond_token"] == 0.5
    assert across["poles_matched_anywhere"] == 0.5
    never = {g: kinds["none"] for g, kinds in out.items() if g.startswith("across families, never")}
    assert never["across families, never"] == across  # no sister across families here
    assert never["across families, never, layer 0"]["median_fit"] == 0.7
    assert never["across families, never, later layers"]["median_fit"] == 0.8
    assert out["openai-community--gpt2 -> EleutherAI--pythia-70m"]["none"]["matched"] == 1.0
