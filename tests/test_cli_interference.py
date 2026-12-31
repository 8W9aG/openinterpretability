"""``open-interpretability interference`` from the command line, on a tiny GPT-2 (#5230)."""

from __future__ import annotations

import json

import pytest
import torch
from click.testing import CliRunner

from openinterpretability import explain as ex
from openinterpretability.cli import cli
from openinterpretability.cli.runs import cli_interference
from openinterpretability.harness import memory
from openinterpretability.interference import keep
from openinterpretability.patches.schema import Op, Patch
from openinterpretability.patches.tensors import put_tensor
from tests.test_interference import BASE, _runner

MODEL = BASE.split("@")[0]


@pytest.fixture(autouse=True)
def stores(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENINTERPRETABILITY_EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    monkeypatch.setattr(keep, "WINDOW", 16)  # the tiny GPT-2 holds 64 positions


@pytest.fixture
def corpus(tmp_path):
    path = tmp_path / "corpus.jsonl"
    texts = ["the cat sat on the mat and looked out", "hello there, general kenobi"] * 4
    path.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts))
    return path


def _loads(monkeypatch, **runners):
    """Serve each model name its own tiny runner, in place of a download."""
    loaded = []

    def load(name, device, dtype, revision=None):
        loaded.append(name)
        return runners[name]

    monkeypatch.setattr(cli_interference, "_load_runner", load)
    return loaded


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_another_model_is_read_against_the_base_and_a_random_change(tmp_path, monkeypatch, corpus):
    loaded = _loads(monkeypatch, **{MODEL: _runner(0), "other/model": _runner(1)})
    out = tmp_path / "report" / "rows.jsonl"
    args = [
        "interference",
        "--model",
        MODEL,
        "--changed",
        "other/model",
        "--out",
        str(out),
        "--corpus",
        str(corpus),
        "--tokens",
        "32",
        "--wiki-dir",
        str(tmp_path / "wiki"),
    ]
    result = CliRunner().invoke(cli, args, catch_exceptions=False)
    assert loaded == [MODEL, "other/model"]
    rows = _rows(out)
    summary = rows[0]
    assert summary["table"] == "summary" and json.loads(result.stdout) == summary
    assert summary["token_kl"]["changed"] > 0  # another model's weights move the tokens
    assert summary["token_kl"]["floor:random"] > 0
    feet = [r for r in rows if r["table"] == "footprint"]
    assert feet and not any(r["edited"] for r in feet)  # another model edits no neuron directly


def test_a_patch_is_read_against_a_random_patch_and_its_summary_is_the_evidence(
    tmp_path, monkeypatch, corpus
):
    loaded = _loads(monkeypatch, **{MODEL: _runner(0)})
    torch.manual_seed(2)
    params = {"axis": "col", "index": [3], "values": put_tensor(torch.randn(32, 1))}
    op = Op(op_id="w", type="sparse_add", targets=["blocks.1.mlp.W_out"], params=params)
    draft = tmp_path / "draft.json"
    draft.write_text(Patch(base=BASE, ops=[op]).model_dump_json())
    out, evidence = tmp_path / "rows.jsonl", tmp_path / "keep.json"
    args = ["interference", "--model", MODEL, "--patch", str(draft), "--evidence-out",
            str(evidence), "--out", str(out), "--corpus", str(corpus), "--tokens", "32",
            "--wiki-dir", str(tmp_path / "wiki")]  # fmt: skip
    result = CliRunner().invoke(cli, args, catch_exceptions=False)
    assert loaded == [MODEL]  # the changed side is the base with the patch applied
    rows = _rows(out)
    assert json.loads(evidence.read_text()) == rows[0] == json.loads(result.stdout)
    edited = [r for r in rows if r["table"] == "footprint" and r["edited"]]
    assert [(r["layer"], r["neuron"]) for r in edited] == [(1, 3)]


def _args(tmp_path, corpus, *extra):
    out, wiki = str(tmp_path / "rows.jsonl"), str(tmp_path / "wiki")
    return ["interference", "--model", MODEL, *extra, "--out", out, "--corpus", str(corpus),
            "--tokens", "32", "--wiki-dir", wiki]  # fmt: skip


@pytest.mark.parametrize(
    ("streams", "option", "loads"),
    [(MODEL, "--model", [MODEL]), ("other/model", "--changed", [MODEL, "other/model"])],
)
def test_changed_refuses_a_streamed_model_and_says_why(
    tmp_path, monkeypatch, corpus, streams, option, loads
):
    runners = {MODEL: _runner(0), "other/model": _runner(1)}
    loaded = _loads(monkeypatch, **runners)
    monkeypatch.setattr(memory, "is_streamed", lambda model: model is runners[streams].model)
    result = CliRunner().invoke(cli, _args(tmp_path, corpus, "--changed", "other/model"))
    assert result.exit_code == 2  # a usage error, not NotImplementedError from a meta tensor
    message = (
        f"Error: the {option} model streams from disk, and --changed can't use a streamed "
        "model: its random-change floor perturbs every weight in memory. Give it more "
        "memory, use --memory normal, or compare with --patch (#13294)."
    )
    assert " ".join(result.output.split()).endswith(message)
    assert loaded == loads  # a streamed base stops before the second model loads
    assert not (tmp_path / "rows.jsonl").exists()


def test_patch_is_not_refused_for_a_streamed_base(tmp_path, monkeypatch, corpus):
    _loads(monkeypatch, **{MODEL: _runner(0)})
    monkeypatch.setattr(memory, "is_streamed", lambda model: True)
    torch.manual_seed(2)
    params = {"axis": "col", "index": [3], "values": put_tensor(torch.randn(32, 1))}
    op = Op(op_id="w", type="sparse_add", targets=["blocks.1.mlp.W_out"], params=params)
    draft = tmp_path / "draft.json"
    draft.write_text(Patch(base=BASE, ops=[op]).model_dump_json())
    evidence = ["--evidence-out", str(tmp_path / "keep.json")]
    result = CliRunner().invoke(cli, _args(tmp_path, corpus, "--patch", str(draft), *evidence))
    assert result.exit_code == 0, result.output


def test_sides_name_each_side_and_load_the_changed_model_like_the_base(tmp_path, monkeypatch):
    base, other = _runner(0), _runner(1)
    calls = []

    def load(name, device, dtype, revision=None):
        calls.append((name, device, dtype))
        return other

    monkeypatch.setattr(cli_interference, "_load_runner", load)
    sides, direct = cli_interference._sides(base, "other/model", None, "cpu", "float32", tmp_path)
    assert calls == [("other/model", "cpu", "float32")]
    assert {k: (v.runner, v.name) for k, v in sides.items()} == {
        "base": (base, "base"),
        "floor:self": (base, "base again"),
        "changed": (other, "other/model"),
        "floor:random": (base, "random change"),
    }
    assert direct == set()


def test_sides_of_a_patch_name_the_patch_and_its_random_floor(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from openinterpretability.patches import history

    monkeypatch.setattr(history, "replay", lambda patch_id, lookup: [])
    target = SimpleNamespace(patch=SimpleNamespace(id="0123456789abcdef"), lookup=None)
    base = _runner(0)
    sides, _ = cli_interference._sides(base, None, target, "cpu", "float32", tmp_path)
    assert {k: v.name for k, v in sides.items()} == {
        "base": "base",
        "floor:self": "base again",
        "changed": "patch 0123456789ab",
        "floor:random": "random patch",
    }


@pytest.mark.parametrize(
    ("extra", "measured"), [((), ["a", "b", "c"]), (("--route-sample", "2"), ["b", "c"])]
)
def test_route_sample_measures_a_seeded_sample_of_the_explanations(
    tmp_path, monkeypatch, corpus, extra, measured
):
    from types import SimpleNamespace

    from openinterpretability.interference import routes, run

    _loads(monkeypatch, **{MODEL: _runner(0), "other/model": _runner(1)})
    found = [SimpleNamespace(prompt=p, id="x") for p in "cab"]
    monkeypatch.setattr(routes, "explanation_records", lambda wiki, model: found)
    given = []
    monkeypatch.setattr(run, "run", lambda sides, inputs: given.append(inputs) or
                        [{"table": "summary"}])  # fmt: skip
    args = _args(tmp_path, corpus, "--changed", "other/model", *extra)
    CliRunner().invoke(cli, args, catch_exceptions=False)
    assert [r.prompt for r in given[0].explanations] == measured


def test_route_sample_refuses_a_sample_of_no_routes(tmp_path, corpus):
    args = _args(tmp_path, corpus, "--changed", "other/model", "--route-sample", "0")
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 2 and "--route-sample" in result.output
