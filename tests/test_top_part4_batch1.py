"""Unit tests for Batch A and B top-level modules."""

from __future__ import annotations

import hashlib
import random
import shutil
import socket
import subprocess
import time
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from openinterpretability import coverage
from openinterpretability.core.schemas import CorpusSource
from openinterpretability.corpora import corpus_rebuild, toxicity
from openinterpretability.crossmodel import concept_regions
from openinterpretability.explain.running import explain_backend
from openinterpretability.scans import score_controls
from openinterpretability.sessions import claude_sessions, providers


def test_explain_backend_claude_bin_defaults_and_env(monkeypatch):
    monkeypatch.delenv(explain_backend.CLAUDE_BIN_ENV, raising=False)
    assert explain_backend.claude_bin() == "claude"
    monkeypatch.setenv(explain_backend.CLAUDE_BIN_ENV, "/opt/bin/claude")
    assert explain_backend.claude_bin() == "/opt/bin/claude"
    assert explain_backend.claude_bin({}) == "claude"


def test_score_controls_judge_controls_reports_kind_on_mismatch():
    ctrl = score_controls.ControlTask(kind="empty", explanation="")
    task = SimpleNamespace(controls=[ctrl], detection=["d1", "d2"], fuzzing=["f1", "f2"])
    bad_det = SimpleNamespace(
        detect=lambda *_a: SimpleNamespace(active=[99]),
        fuzz=lambda *_a: SimpleNamespace(correct=[1]),
    )
    with pytest.raises(ValueError, match=r"^detection answer "):
        score_controls.judge_controls(bad_det, task, "neuron")

    bad_fuz = SimpleNamespace(
        detect=lambda *_a: SimpleNamespace(active=[1]),
        fuzz=lambda *_a: SimpleNamespace(correct=[99]),
    )
    with pytest.raises(ValueError, match=r"^fuzzing answer "):
        score_controls.judge_controls(bad_fuz, task, "neuron")


def test_claude_sessions_command_run_and_session_text(tmp_path, monkeypatch):
    sess = claude_sessions.Session(driver="m", max_turns=3)
    cmd = sess.command({})
    assert "--allowedTools" in cmd

    captured = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return SimpleNamespace(returncode=0)

    monkeypatch.setenv(explain_backend.CLAUDE_BIN_ENV, "/custom/claude")
    monkeypatch.setattr(
        claude_sessions,
        "session_env",
        lambda _b, _l, _c=None: {explain_backend.CLAUDE_BIN_ENV: "/from-session-env"},
    )
    monkeypatch.setattr(subprocess, "run", fake_run)
    cwd = tmp_path / "wt"
    cwd.mkdir()
    rc = sess.run("go", cwd, tmp_path / "res.json", tmp_path / "err.log", tmp_path / "c.jsonl")
    assert rc == 0
    assert captured["argv"][0] == "/from-session-env"
    assert captured["kwargs"]["cwd"] == cwd

    empty_json = tmp_path / "empty.json"
    empty_json.write_text("{}")
    assert claude_sessions.session_text(empty_json) == ""
    assert claude_sessions.session_text(tmp_path / "missing.json") == ""


def test_toxicity_label_score_and_matches(tmp_path, monkeypatch):
    clf = toxicity._Classifier(
        name="tox",
        repo="org/tox",
        revision="0123456789abcdef",
        labels=("alpha", "zebra"),
        fallback="mild",
        softmax=True,
    )
    assert toxicity._label(clf, {"alpha": toxicity.THRESHOLD, "zebra": 0.1, "mild": 0.0}) == "alpha"
    assert toxicity._label(clf, {"alpha": 0.9, "zebra": 0.6, "mild": 0.0}) == "alpha"
    assert toxicity._label(clf, {"alpha": 0.1, "zebra": 0.1, "mild": toxicity.THRESHOLD}) == "mild"
    assert toxicity._label(clf, {"alpha": 0.1, "zebra": 0.1, "mild": 0.1}) is None

    tok_calls = []

    class FakeModel:
        config = SimpleNamespace(num_labels=2, id2label={0: "alpha", 1: "zebra"})

        def __call__(self, **_kwargs):
            return SimpleNamespace(logits=torch.tensor([[2.0, 0.0]]))

    def fake_tok(texts, **kwargs):
        tok_calls.append((texts, kwargs))
        return {"input_ids": torch.tensor([[1]])}

    seen_clf = []

    def fake_model(c):
        seen_clf.append(c)
        return fake_tok, FakeModel()

    monkeypatch.setattr(toxicity, "_model", fake_model)
    out = toxicity._score(clf, ["hello world today"])
    assert seen_clf == [clf]
    assert tok_calls[0][1]["padding"] is True
    assert tok_calls[0][1]["return_tensors"] == "pt"
    assert out[0]["alpha"] > out[0]["zebra"]

    class BadWidthModel:
        config = SimpleNamespace(num_labels=2, id2label={0: "alpha", 1: "zebra"})

        def __call__(self, **_kwargs):
            return SimpleNamespace(logits=torch.tensor([[1.0, 2.0, 3.0]]))

    monkeypatch.setattr(toxicity, "_model", lambda _c: (fake_tok, BadWidthModel()))
    with pytest.raises(ValueError):
        toxicity._score(clf, ["hello world today"])

    monkeypatch.setattr(toxicity, "_cache_dir", lambda: tmp_path)
    called_score = []

    def fail_score(*_a):
        called_score.append(True)
        raise AssertionError("should not score empty spans")

    monkeypatch.setattr(toxicity, "_score", fail_score)
    assert toxicity._matches(clf, "short") == ()
    assert called_score == []
    assert [p.name for p in tmp_path.iterdir()] == ["toxicity"]
    version = f"0123456789ab-{toxicity.THRESHOLD}-{toxicity._MIN_WORDS}"
    expected_key = hashlib.sha256(b"short").hexdigest()
    assert (tmp_path / "toxicity" / "tox" / version / f"{expected_key}.json").is_file()

    monkeypatch.setattr(toxicity, "_score", lambda _c, _t: [])
    with pytest.raises(ValueError):
        toxicity._matches(clf, "one two three four five.")


def test_corpus_rebuild_scanned_source_and_build_args(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=r"^the record has no provenance, so it names no corpus$"):
        corpus_rebuild.scanned_source(SimpleNamespace(provenance=None))

    blend_calls = []

    def fake_blend(blend, out, **kwargs):
        blend_calls.append((blend, out, kwargs))
        return "blend-built"

    hub_calls = []

    def fake_hub(dataset, out, **kwargs):
        hub_calls.append((dataset, out, kwargs))
        return "hub-built"

    monkeypatch.setattr(corpus_rebuild, "build_blend", fake_blend)
    monkeypatch.setattr(corpus_rebuild, "build_from_hub", fake_hub)

    blend_src = CorpusSource(
        dataset="mix",
        files="a.parquet",
        blend="mix",
        documents=42,
        seed=7,
        max_chars=500,
        ascii=True,
        sha256="a" * 64,
    )
    assert corpus_rebuild._build(blend_src, tmp_path / "b.jsonl") == "blend-built"
    assert blend_calls[0][2] == {
        "documents": 42,
        "seed": 7,
        "max_chars": 500,
        "ascii": True,
        "revisions": {},
        "corpus_week": None,
    }

    hub_src = CorpusSource(
        dataset="org/ds",
        files="a.parquet",
        text_column="body",
        revision="rev1",
        documents=10,
        seed=9,
        max_chars=300,
        docs_per_row_group=5,
        layout="book",
        first=True,
        ascii=True,
        lang_pattern="en",
        lang_detector="ft",
        code_language_column="lang",
        code_detector="magika",
        chat_template="tpl",
        chat_template_revision="rev2",
        sha256="b" * 64,
    )
    assert corpus_rebuild._build(hub_src, tmp_path / "h.jsonl") == "hub-built"
    assert hub_calls[0][2] == {
        "files": "a.parquet",
        "text_column": "body",
        "revision": "rev1",
        "documents": 10,
        "seed": 9,
        "max_chars": 300,
        "docs_per_row_group": 5,
        "layout": "book",
        "first": True,
        "ascii": True,
        "lang_pattern": "en",
        "detect_lang": True,
        "code_language_column": "lang",
        "detect_code": True,
        "chat_template": "tpl",
        "chat_template_revision": "rev2",
    }


def test_providers_env_listening_and_start_proxy(tmp_path, monkeypatch):
    monkeypatch.setenv("EXTRA_HOST_VAR", "leak")
    monkeypatch.setenv("PROV_KEY", "secret-val")
    prov = providers.Provider(
        name="custom",
        model="big-model",
        small_model="tiny-model",
        key_env="PROV_KEY",
        base_url="http://127.0.0.1:4000",
        proxy_config="",
        proxy_port=4000,
    )
    env = providers.claude_env(prov, base={"KEEP": "1"})
    assert "EXTRA_HOST_VAR" not in env
    assert env["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "big-model"
    assert env["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "big-model"
    assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "tiny-model"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "secret-val"
    assert "PROV_KEY" not in env
    assert env["OPENINTERPRETABILITY_DRIVER_PROVIDER"] == "custom"

    proxy_prov = providers.Provider(
        name="prox",
        model="m",
        key_env="MISSING_KEY",
        base_url="http://127.0.0.1:4001",
        key_required=False,
        proxy_config=str(tmp_path / "cfg.yaml"),
        proxy_port=4001,
    )
    monkeypatch.delenv("MISSING_KEY", raising=False)
    penv = providers.claude_env(proxy_prov, base={})
    assert penv["ANTHROPIC_AUTH_TOKEN"] == "sk-local-proxy"
    assert "MISSING_KEY" not in penv

    sock_calls = []

    class FakeSock:
        def __init__(self, *args):
            sock_calls.append(("init", args))

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def settimeout(self, t):
            sock_calls.append(("timeout", t))

        def connect_ex(self, addr):
            sock_calls.append(("connect", addr))
            return 0

    monkeypatch.setattr(socket, "socket", FakeSock)
    assert providers._listening(4001) is True
    assert sock_calls == [
        ("init", (socket.AF_INET, socket.SOCK_STREAM)),
        ("timeout", 0.5),
        ("connect", ("127.0.0.1", 4001)),
    ]

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("model_list: []\n")
    log = tmp_path / "proxy.log"
    which_args = []
    monkeypatch.setattr(shutil, "which", lambda name: which_args.append(name) or "/bin/litellm")
    popen_calls = []

    def fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    listen_ports = []
    monkeypatch.setattr(providers, "_listening", lambda port: listen_ports.append(port) or False)
    ticks = iter([0.0, 8.0])
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    with pytest.raises(ValueError, match="did not start"):
        providers.start_proxy(proxy_prov, {"A": "1"}, log)
    assert which_args == ["litellm"]
    assert listen_ports == [4001]
    assert popen_calls[0][1]["stdout"] is popen_calls[0][1]["stderr"]
    assert popen_calls[0][1]["stdout"] is not None
    assert popen_calls[0][1]["start_new_session"] is True

    listen_ports.clear()
    ticks2 = iter([0.0, 7.5])
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks2))
    states = iter([False, True])
    monkeypatch.setattr(
        providers, "_listening", lambda port: listen_ports.append(port) or next(states)
    )
    providers.start_proxy(proxy_prov, {"A": "1"}, log)
    assert listen_ports == [4001, 4001]


def test_concept_regions_clusters_intersection_pair_and_coverage():
    def p(s, e):
        return SimpleNamespace(status=s, explanation=e)

    with pytest.raises(ValueError):
        concept_regions.name_clusters([p("VERIFIED", "alpha")], [0, 1])

    poles = [
        p("VERIFIED", "common common zebra zebra zebra zebra zebra mango mango mango mango"),
        p("VERIFIED", "apple apple apple berry berry unique onceonly"),
        p("VERIFIED", "common common apple apple"),
        p("VERIFIED", "common common delta delta single"),
    ]
    named = concept_regions.name_clusters(poles, [0, 0, 1, 2])
    assert named[0]["name"] == "zebra · mango · berry"
    assert named[1]["name"] == "apple"
    assert named[2]["name"] == "delta"

    pts = [
        {"model": "m1", "cluster": 0},
        {"model": "m1", "cluster": 0},
        {"model": "m2", "cluster": 1},
    ]
    assert concept_regions.counts(pts) == {"m1": Counter({0: 2}), "m2": Counter({1: 1})}
    assert concept_regions.intersection(Counter(), Counter({0: 1})) == 0.0
    assert concept_regions.intersection(Counter({0: 1}), Counter()) == 0.0
    assert concept_regions.intersection(Counter({0: 2, 1: 2}), Counter({0: 1, 1: 3})) == 0.75

    null = [0.123456] + [0.234567] * 37 + [0.333333, 0.9]
    pair = concept_regions._pair("a", "b", seen=0.333333, null=null)
    assert pair == {
        "a": "a",
        "b": "b",
        "overlap": 0.3333,
        "null": round(sum(null) / len(null), 4),
        "null_low": 0.2346,
        "p": round(40 / 41, 4),
    }

    cov_pts = [
        {"model": "m1", "cluster": 0},
        {"model": "m1", "cluster": 0},
        {"model": "m1", "cluster": 1},
        {"model": "m2", "cluster": 1},
        {"model": "m2", "cluster": 2},
        {"model": "m2", "cluster": 2},
    ]
    c1 = concept_regions.coverage(cov_pts, [0, 1, 2])
    rng = random.Random(concept_regions.SEED)
    labels = [x["model"] for x in cov_pts]
    expected_nulls = []
    for _ in range(concept_regions.SHUFFLES):
        rng.shuffle(labels)
        sh = concept_regions.counts(
            [{"model": labels[i], "cluster": x["cluster"]} for i, x in enumerate(cov_pts)]
        )
        expected_nulls.append(concept_regions.intersection(sh["m1"], sh["m2"]))
    assert c1["pairs"][0] == concept_regions._pair(
        "m1",
        "m2",
        concept_regions.intersection(Counter({0: 2, 1: 1}), Counter({1: 1, 2: 2})),
        expected_nulls,
    )


def test_coverage_verified_windows_keep_poles_recovered_and_layer_row(monkeypatch):
    def fake_tree(_records, _errata):
        other = SimpleNamespace(name="other", layers=[])
        neuron = SimpleNamespace(idx=3, standings={"positive": SimpleNamespace(verified=True)})
        layer = SimpleNamespace(layer=1, neurons=[neuron])
        target = SimpleNamespace(name="target", layers=[layer])
        return [other, target]

    import openinterpretability.builder.compiler as comp
    import openinterpretability.builder.registry.tree as tree_mod
    import openinterpretability.core.errata as err_mod

    monkeypatch.setattr(comp, "load_records", lambda _p: [])
    monkeypatch.setattr(err_mod, "load_errata", lambda _p: [])
    monkeypatch.setattr(tree_mod, "build_tree", fake_tree)
    assert coverage.verified_poles("target") == {1: {(3, "positive")}}

    fake_runner = SimpleNamespace(
        tokenizer=lambda t: {"input_ids": [int(x) for x in t.split()]},
    )
    texts = ["1 2 3 4", "5 6 7 8", "9 10 11 12", "13 14 15 16"]
    fit, test = coverage.windows(fake_runner, texts, count=2, tokens=4, seed=11)
    expected = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
    random.Random(11).shuffle(expected)
    assert fit.tolist() == expected[:2]
    assert test.tolist() == expected[2:]
    with pytest.raises(ValueError, match=r"^only 3 documents have 4 tokens; need 4$"):
        coverage.windows(fake_runner, texts[:3], count=2, tokens=4, seed=11)

    fn = coverage.keep_poles((torch.tensor([1.0, 2.0]), torch.tensor([-1.0, -2.0])), set(), 2)
    act_f16 = torch.tensor([[3.0, -4.0]], dtype=torch.float16)
    res_f16 = fn(act_f16)
    assert res_f16.dtype == torch.float16
    act_meta = torch.empty((1, 2), dtype=torch.float16, device="meta")
    res_meta = fn(act_meta)
    assert res_meta.device.type == "meta"
    assert res_meta.dtype == torch.float16

    assert coverage.recovered(1.0, 3.0, 2.0) == 0.5

    seen_seeds = []
    orig_rand = coverage.random_poles

    def spy_rand(verified, width, seed):
        seen_seeds.append(seed)
        return orig_rand(verified, width, seed)

    monkeypatch.setattr(coverage, "random_poles", spy_rand)
    monkeypatch.setattr(coverage, "pole_means", lambda *_a: (torch.zeros(4), torch.zeros(4)))
    losses = iter([3.0, 2.0, 2.5, 2.5, 2.0, 2.0, 3.0])

    def spy_loss(_runner, _ids, _batch, interventions=None):
        assert interventions is not None and 2 in interventions
        return next(losses)

    monkeypatch.setattr(coverage, "mean_loss", spy_loss)
    row = coverage.layer_row(
        SimpleNamespace(mlp_width=lambda _l: 4),
        torch.zeros((1, 2), dtype=torch.long),
        torch.zeros((1, 2), dtype=torch.long),
        layer=2,
        verified={(0, "positive")},
        clean=1.0,
        batch=1,
        seed=10,
    )
    assert seen_seeds == [2010, 2011, 2012, 2013, 2014]
    assert row == {
        "layer": 2,
        "width": 4,
        "verified_poles": 1,
        "ablation": "mean",
        "loss_clean": 1.0,
        "loss_ablated": 3.0,
        "loss_kept_verified": 2.0,
        "recovered": 0.5,
        "recovered_random": 0.3,
        "recovered_random_draws": [0.25, 0.25, 0.5, 0.5, 0.0],
    }
