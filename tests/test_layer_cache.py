"""The per-layer scan cache: replaying it gives the model's scan exactly."""

import os
from dataclasses import astuple
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.scanning.layer_cache import LayerCache, default_root
from openinterpretability.harness.scanning.scan import cut_pieces, scan_neuron
from tests.conftest import FakeTokenizer, ToyModel
from tests.test_agents import TEXTS

LONG = [t * 4 for t in TEXTS]


@pytest.fixture
def named(toy_runner):
    toy_runner.model_name = "toy/model"
    return toy_runner


@pytest.fixture
def cache(tmp_path):
    return LayerCache(tmp_path / "scans")


def no_model(runner, monkeypatch):
    """Fail if the runner reads text.

    The first-token floor's pass over the vocabulary (one token per input) still runs. A
    replayed layer holds no first positions.
    """
    run = runner.run_with_cache

    def fail(inputs, *args, **kwargs):
        ids = inputs["input_ids"] if isinstance(inputs, dict) else None
        if ids is None or ids.shape[-1] != 1:
            raise AssertionError("ran the model")
        return run(inputs, *args, **kwargs)

    monkeypatch.setattr(runner, "run_with_cache", fail)


@pytest.mark.parametrize("windows", [{}, {"window_tokens": 8, "stride": 3}])
@pytest.mark.parametrize("pole", ["positive", "negative"])
def test_replaying_a_cached_layer_matches_the_model(named, cache, monkeypatch, windows, pole):
    fresh = scan_neuron(named, LONG, 1, 2, pole, batch_tokens=100, **windows)
    stored = scan_neuron(named, LONG, 1, 2, pole, batch_tokens=100, cache=cache, **windows)
    assert not cache.replayed and cache.last.exists()

    with monkeypatch.context() as patch:
        no_model(named, patch)
        replayed = scan_neuron(named, LONG, 1, 2, pole, batch_tokens=100, cache=cache, **windows)
        assert cache.replayed
        # Any other neuron of the layer replays the same entry.
        other = scan_neuron(named, LONG, 1, 7, pole, batch_tokens=100, cache=cache, **windows)
    assert astuple(fresh) == astuple(stored) == astuple(replayed)
    assert astuple(other) == astuple(
        scan_neuron(named, LONG, 1, 7, pole, batch_tokens=100, **windows)
    )
    assert len(cache.entries()) == 1


def test_bfloat16_activations_round_trip(cache, monkeypatch):
    torch.manual_seed(0)
    runner = NeuronHookRunner(ToyModel().to(torch.bfloat16).eval(), FakeTokenizer())
    runner.model_name = "toy/bf16"
    fresh = scan_neuron(runner, TEXTS, 1, 2, "positive")
    scan_neuron(runner, TEXTS, 1, 2, "positive", cache=cache)
    entry = cache.entries()[0]
    assert entry.meta["storage"] == "int16"
    replayed = torch.cat([c.acts for c in entry.chunks()])
    assert replayed.dtype == torch.bfloat16
    assert torch.equal(entry.column(2), replayed[:, 2].float())
    no_model(runner, monkeypatch)
    assert astuple(scan_neuron(runner, TEXTS, 1, 2, "positive", cache=cache)) == astuple(fresh)


def test_the_key_covers_what_sets_the_numbers(named, cache):
    pieces = list(cut_pieces(named.tokenizer, TEXTS, None, None))
    key = LayerCache.fields(named, 1, pieces, 2048)
    assert key["model"] == "toy/model" and key["dtype"] == "float32" and key["device"] == "cpu"
    windowed = list(cut_pieces(named.tokenizer, TEXTS, 4, 2))
    others = [
        LayerCache.fields(named, 2, pieces, 2048),
        LayerCache.fields(named, 1, pieces[:-1], 2048),
        LayerCache.fields(named, 1, windowed, 2048),
        LayerCache.fields(named, 1, pieces, 1024),
    ]
    assert len({cache.path(f) for f in [key, *others]}) == 5

    scan_neuron(named, TEXTS, 1, 2, "positive", cache=cache)
    scan_neuron(named, TEXTS, 2, 2, "positive", cache=cache)
    scan_neuron(named, TEXTS[:-1], 1, 2, "positive", cache=cache)
    assert not cache.replayed and len(cache.entries()) == 3
    assert cache.cached_layers("toy/model") == {1, 2} and not cache.cached_layers("other")


def test_an_unnamed_model_is_not_cached(toy_runner, cache):
    scan_neuron(toy_runner, TEXTS, 1, 2, "positive", cache=cache)
    assert cache.last is None and not cache.entries()


def test_an_unfinished_scan_leaves_nothing(named, cache):
    from openinterpretability.harness.scanning.scan import layer_chunks

    pieces = list(cut_pieces(named.tokenizer, TEXTS, None, None))
    chunks = cache.through(named, 1, pieces, 16, layer_chunks(named, pieces, 1, 16))
    next(chunks)
    chunks.close()
    assert not cache.entries() and not any(cache.root.rglob("acts.bin"))


def test_a_scan_that_raises_leaves_no_temporary_folder(named, cache):
    from openinterpretability.harness.scanning.scan import layer_chunks

    pieces = list(cut_pieces(named.tokenizer, TEXTS, None, None))

    def failing():
        yield from list(layer_chunks(named, pieces, 1, 16))[:1]
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        list(cache.through(named, 1, pieces, 16, failing()))
    assert not list(cache.root.rglob(".*")) and not cache.entries()


def _temporary(cache, pid, name=None):
    folder = cache.root / "toy--model" / "L1" / (name or f".{'a' * 20}.{pid}.{'b' * 8}")
    folder.mkdir(parents=True)
    (folder / "acts.bin").write_bytes(b"x" * 10)
    return folder


DEAD_PID = 2**22 + 12345  # above Linux's pid_max default, so no process has it


def test_sweep_removes_only_dead_scans_folders(cache):
    dead, live = _temporary(cache, DEAD_PID), _temporary(cache, os.getpid())
    other = _temporary(cache, DEAD_PID, name=".notes")  # not a scan's folder
    assert cache.sweep() == [dead]
    assert not dead.exists() and live.exists() and other.exists()
    assert cache.sweep() == []


def test_sweep_keeps_a_folder_whose_process_runs_as_another_user(cache, monkeypatch):
    folder = _temporary(cache, DEAD_PID)

    def denied(pid, signal):
        raise PermissionError

    monkeypatch.setattr(os, "kill", denied)
    assert cache.sweep() == [] and folder.exists()


def test_opening_the_default_cache_sweeps(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENINTERPRETABILITY_SCAN_CACHE", str(tmp_path / "scans"))
    folder = _temporary(LayerCache(tmp_path / "scans"), DEAD_PID)
    assert LayerCache.default().root == tmp_path / "scans"
    assert not folder.exists()


def test_least_recently_used_scans_are_evicted(named, cache):
    scan_neuron(named, TEXTS, 0, 2, "positive", cache=cache)
    size = cache.entries()[0].size
    cache.max_bytes = 2 * size
    scan_neuron(named, TEXTS, 1, 2, "positive", cache=cache)
    scan_neuron(named, TEXTS, 0, 2, "positive", cache=cache)  # replayed: now most recent
    scan_neuron(named, TEXTS, 2, 2, "positive", cache=cache)
    assert cache.cached_layers("toy/model") == {0, 2}


def test_the_default_root_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENINTERPRETABILITY_SCAN_CACHE", "off")
    assert default_root() is None and LayerCache.default() is None
    monkeypatch.delenv("OPENINTERPRETABILITY_SCAN_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert default_root() == tmp_path / "openinterpretability" / "scans"


@pytest.fixture
def cli_runner(tmp_path, monkeypatch, named):
    named.model.config = SimpleNamespace()
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *_a, **_k: named)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "corpus.txt").write_text("\n".join(TEXTS))
    return named


def run(*args):
    result = CliRunner().invoke(cli, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result


def test_audit_caches_the_layer_and_activations_replays_it(cli_runner, monkeypatch):
    audit = run("audit", "--model", "toy/model", "--layer", 1, "--neuron", 2,
                "--corpus", "corpus.txt", "--evidence-out", "ev.json")  # fmt: skip
    assert "Cached layer 1's scan" in audit.stderr

    with monkeypatch.context() as patch:
        no_model(cli_runner, patch)
        out = run("activations", "--model", "toy/model", "--layer", 1, "--neuron", 5,
                  "--corpus", "corpus.txt", "--top", 5, "--context", 3)  # fmt: skip
    assert "Replayed layer 1's scan" in out.stderr
    header, *rows = out.stdout.splitlines()
    assert header.split("\t") == ["doc", "window_start", "index", "token_id", "token",
                                  "strength", "context"]  # fmt: skip
    strengths = [float(r.split("\t")[5]) for r in rows]
    assert len(rows) == 5 and strengths == sorted(strengths, reverse=True)
    doc, _, index = (int(x) for x in rows[0].split("\t")[:3])
    direct = cli_runner.neuron_activations(TEXTS[doc], 1, 5, "positive")[0, index]
    assert strengths[0] == pytest.approx(float(direct), abs=1e-5)

    every = run("activations", "--model", "toy/model", "--layer", 1, "--neuron", 5,
                "--corpus", "corpus.txt", "--top", 0, "--format", "jsonl")  # fmt: skip
    assert len(every.stdout.splitlines()) == sum(len(t) for t in TEXTS)

    tok = FakeTokenizer()
    token = tok.decode([tok._id("a")])
    only = run("activations", "--model", "toy/model", "--layer", 1, "--neuron", 5,
               "--corpus", "corpus.txt", "--top", 0, "--token", token)  # fmt: skip
    rows = only.stdout.splitlines()[1:]
    assert rows and all(r.split("\t")[4] == token for r in rows)
    assert len(rows) == sum(tok._id(c) == tok._id("a") for t in TEXTS for c in t)

    listing = run("scan-cache").stdout
    assert "toy/model L1" in listing and "1 scans" in listing
    assert "Deleted 1 cached scans" in run("scan-cache", "--clear").stdout


def test_no_scan_cache_skips_it(cli_runner):
    run("audit", "--model", "toy/model", "--layer", 1, "--neuron", 2, "--corpus", "corpus.txt",
        "--no-scan-cache", "--evidence-out", "ev.json")  # fmt: skip
    assert "0 scans" in run("scan-cache").stdout
