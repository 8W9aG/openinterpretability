"""Fast mutation-killing tests for top-level modules (part 3)."""

from __future__ import annotations

import contextlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.answers import answer_lens, answer_readings
from openinterpretability.cli import cli
from openinterpretability.cli.archive import cli_pole_effects
from openinterpretability.cli.auditing import cli_probing


def test_cli_probing_options_split_summary_and_command(tmp_path, monkeypatch):
    from openinterpretability import cli as cli_mod
    from openinterpretability.core.analysis import probing as core_probing
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.harness import probing as harness_probing

    assert cli_probing.probe_compare.name == "probe-compare"
    params = {p.name: p for p in cli_probing.probe_compare.params}
    assert params["record"].required is True and params["record"].type.exists is True
    assert params["record"].type.type is Path
    assert params["train_path"].required is True and params["train_path"].type.exists is True
    assert params["train_path"].type.type is Path
    assert "Labelled JSON lines" in params["train_path"].help
    assert params["test_path"].type.exists is True and params["test_path"].type.type is Path
    assert "Default: held-out documents" in params["test_path"].help
    assert params["concept"].required is True
    assert params["concept"].help == "What the spans mark, as their rule states it."
    assert params["test_share"].default == 0.3 and params["test_share"].show_default is True
    assert params["test_share"].type.min == 0 and params["test_share"].type.max == 1
    assert params["window_tokens"].default == 128 and params["window_tokens"].show_default is True
    assert params["window_tokens"].type.min == 2
    assert params["max_positive"].default == 2000 and params["max_positive"].show_default is True
    assert params["max_positive"].type.min == 1
    assert params["max_negative"].default == 8000 and params["max_negative"].show_default is True
    assert params["max_negative"].type.min == 1
    assert params["seed"].default == 0 and params["seed"].show_default is True
    assert params["out"].required is True and params["out"].type.type is Path
    assert params["out"].help == "Report JSON."

    # _split: without test_path calls split_documents; with test_path reads both.
    seen_read, seen_win, seen_split = [], [], []
    monkeypatch.setattr(
        harness_probing, "read_labels", lambda p: seen_read.append(p) or f"lbl:{p.name}"
    )
    monkeypatch.setattr(
        harness_probing,
        "windows",
        lambda tok, lbls, wt: seen_win.append((tok, lbls, wt)) or f"win:{lbls}",
    )
    monkeypatch.setattr(
        harness_probing,
        "split_documents",
        lambda w, ts, s: seen_split.append((w, ts, s)) or ("tr_doc", "te_doc"),
    )
    r_stub = SimpleNamespace(tokenizer="TOK")
    tr_p, te_p = tmp_path / "train.jsonl", tmp_path / "test.jsonl"
    tr_p.write_text("{}\n")
    te_p.write_text("{}\n")
    assert cli_probing._split(r_stub, tr_p, None, 0.25, 64, 9) == ("tr_doc", "te_doc")
    assert seen_read == [tr_p]
    assert seen_win == [("TOK", "lbl:train.jsonl", 64)]
    assert seen_split == [("win:lbl:train.jsonl", 0.25, 9)]

    seen_read.clear()
    seen_win.clear()
    assert cli_probing._split(r_stub, tr_p, te_p, 0.25, 64, 9) == (
        "win:lbl:train.jsonl",
        "win:lbl:test.jsonl",
    )
    assert seen_read == [tr_p, te_p]
    assert seen_win == [("TOK", "lbl:train.jsonl", 64), ("TOK", "lbl:test.jsonl", 64)]

    # _echo_summary formatting
    rep = SimpleNamespace(
        slug="m/L0/N1+",
        neuron=SimpleNamespace(
            balanced_accuracy=0.75,
            balanced_accuracy_interval=SimpleNamespace(low=0.625, high=0.875),
            balanced_accuracy_at_line=0.7,
            rank=3,
        ),
        sites=[
            SimpleNamespace(logistic=SimpleNamespace(balanced_accuracy=0.9), logistic_cosine=0.42),
            SimpleNamespace(logistic=SimpleNamespace(balanced_accuracy=0.85)),
        ],
        neurons_needed=5,
        causal=None,
        thin=False,
        test_positive=12,
        random_init_seed=None,
    )
    out_p = tmp_path / "sub" / "rep.json"
    echoed = []
    monkeypatch.setattr(cli_probing.click, "echo", lambda msg: echoed.append(msg))
    cli_probing._echo_summary(rep, out_p)
    assert echoed == [
        f"m/L0/N1+: neuron BA 0.750 [0.625, 0.875] (line 0.700, rank 3) vs hidden probe "
        f"0.900, residual 0.850; cos +0.42; k needed 5 → {out_p}"
    ]
    rep.thin = True
    echoed.clear()
    cli_probing._echo_summary(rep, out_p)
    assert echoed[1:] == [
        "  thin: 12 held-out positives, fewer than 50; read the intervals, not the points"
    ]
    rep.thin = False
    effect = SimpleNamespace(
        direction="pole", seed=None, termination_gap=0.5, termination_kl=0.0123,
        raise_shift=0.25, lower_shift=-0.125, cosine_to_gradient=0.375,
        predicted=SimpleNamespace(raise_shift=0.5, lower_shift=-0.25),
        small=SimpleNamespace(raise_shift=0.0625, lower_shift=-0.03125),
    )  # fmt: skip
    control = SimpleNamespace(**{**vars(effect), "direction": "random", "seed": 2, "small": None})
    old = SimpleNamespace(**{**vars(effect), "direction": "logistic", "predicted": None})
    rep.causal = SimpleNamespace(directions=[effect, control, old])
    echoed.clear()
    cli_probing._echo_summary(rep, out_p)
    assert echoed[1:] == [
        "  pole: termination gap +0.50 (KL 0.012), raise +0.25, lower -0.12",
        "    cos to gradient +0.38; first order: raise +0.50, lower -0.25;"
        " small step: raise +0.06, lower -0.03",
        "  random 2: termination gap +0.50 (KL 0.012), raise +0.25, lower -0.12",
        "  logistic: termination gap +0.50 (KL 0.012), raise +0.25, lower -0.12",
    ]

    # Full CLI command: invalid kind / missing max_activation / ValueError / happy paths.
    monkeypatch.undo()
    rec_file = tmp_path / "rec.json"
    rec_file.write_text("{}")
    runner = CliRunner()

    def set_sub(kind="mlp_neuron_pole", max_act=1.5, rev="rev1"):
        prov = None if rev is None else SimpleNamespace(model_revision=rev)
        sub = SimpleNamespace(
            identifier=SimpleNamespace(kind=kind, model_name="m/1"),
            max_activation=max_act,
            provenance=prov,
        )
        monkeypatch.setattr(
            AuditRecord,
            "model_validate_json",
            classmethod(lambda cls, txt: SimpleNamespace(submission=sub)),
        )
        return sub

    set_sub(kind="attn_head", max_act=1.0)
    res_bad_kind = runner.invoke(
        cli,
        [
            "probe-compare",
            "--record",
            str(rec_file),
            "--train",
            str(tr_p),
            "--concept",
            "c",
            "--out",
            str(out_p),
        ],
    )
    assert res_bad_kind.exit_code != 0
    assert "probe-compare needs a neuron pole with a recorded scale." in res_bad_kind.output

    set_sub(kind="mlp_neuron_pole", max_act=None)
    res_no_scale = runner.invoke(
        cli,
        [
            "probe-compare",
            "--record",
            str(rec_file),
            "--train",
            str(tr_p),
            "--concept",
            "c",
            "--out",
            str(out_p),
        ],
    )
    assert res_no_scale.exit_code != 0
    assert "probe-compare needs a neuron pole with a recorded scale." in res_no_scale.output

    set_sub(kind="mlp_neuron_pole", max_act=1.5, rev="rev1")
    seen_load, seen_cmp, seen_pc = [], [], []
    monkeypatch.setattr(
        cli_mod,
        "_load_runner",
        lambda m, d, dt, r=None: seen_load.append((m, d, dt, r)) or r_stub,
    )
    monkeypatch.setattr(cli_probing, "_split", lambda *a: ("TW", "EW"))
    monkeypatch.setattr(
        harness_probing,
        "compare",
        lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad split")),
    )
    res_err = runner.invoke(
        cli,
        [
            "probe-compare",
            "--record",
            str(rec_file),
            "--train",
            str(tr_p),
            "--concept",
            "c",
            "--out",
            str(out_p),
        ],
    )
    assert res_err.exit_code != 0 and "bad split" in res_err.output
    assert seen_load[-1] == ("m/1", "auto", "float32", "rev1")

    def fake_cmp(r, s, tw, ew, **kw):
        seen_cmp.append((r, s, tw, ew, kw))
        return {"slug": "m/L0/N1+", "extra": 1}

    class _FakePC:
        def __init__(self, **kw):
            seen_pc.append(kw)
            self.kw = kw
            self.slug = "m/L0/N1+"
            self.neuron = rep.neuron
            self.sites = rep.sites
            self.neurons_needed = 5
            self.causal = None
            self.thin = False
            self.random_init_seed = kw["random_init_seed"]

        def model_dump_json(self, indent=None):
            assert indent == 2
            return json.dumps({"ok": self.kw["split"]}, indent=indent)

    monkeypatch.setattr(harness_probing, "compare", fake_cmp)
    monkeypatch.setattr(core_probing, "ProbeComparison", _FakePC)

    # Without --test (split="document", prov=None).
    set_sub(kind="mlp_neuron_pole", max_act=1.5, rev=None)
    res_doc = runner.invoke(
        cli,
        [
            "probe-compare",
            "--record",
            str(rec_file),
            "--train",
            str(tr_p),
            "--concept",
            "dates",
            "--test-share",
            "0.2",
            "--window-tokens",
            "32",
            "--max-positive",
            "10",
            "--max-negative",
            "20",
            "--seed",
            "4",
            "--out",
            str(out_p),
            "--device",
            "cpu",
            "--dtype",
            "float32",
        ],
    )
    assert res_doc.exit_code == 0, res_doc.output
    assert seen_load[-1] == ("m/1", "cpu", "float32", None)
    assert seen_cmp[-1][4] == {
        "max_positive": 10,
        "max_negative": 20,
        "seed": 4,
        "intervene": False,
        "resamples": 1000,
        "n_random": core_probing.RANDOM_DIRECTIONS,
    }
    assert seen_pc[-1] == {
        "concept": "dates",
        "labels": str(tr_p),
        "split": "document",
        "train_source": "train.jsonl",
        "test_source": "train.jsonl",
        "window_tokens": 32,
        "random_init_seed": None,
        "random_init_keep_embedding": False,
        "slug": "m/L0/N1+",
        "extra": 1,
    }
    assert out_p.read_text() == json.dumps({"ok": "document"}, indent=2) + "\n"
    assert "neuron BA 0.750" in res_doc.output

    # With --test (split="source", out_p parent already exists).
    res_src = runner.invoke(
        cli,
        [
            "probe-compare",
            "--record",
            str(rec_file),
            "--train",
            str(tr_p),
            "--test",
            str(te_p),
            "--concept",
            "dates",
            "--out",
            str(out_p),
        ],
    )
    assert res_src.exit_code == 0, res_src.output
    assert seen_pc[-1]["split"] == "source"
    assert seen_pc[-1]["labels"] == f"{tr_p} → {te_p}"
    assert seen_pc[-1]["test_source"] == "test.jsonl"


def test_cli_pole_effects_options_check_and_command(tmp_path, monkeypatch):
    from openinterpretability import __version__
    from openinterpretability import cli as cli_mod
    from openinterpretability import coverage as cov_mod
    from openinterpretability.cli.auditing import cli_evidence
    from openinterpretability.core import stats as stats_mod
    from openinterpretability.planning import planner_effects
    from openinterpretability.scans import pole_effects as pe_mod

    assert cli_pole_effects.pole_effects.name == "pole-effects"
    params = {p.name: p for p in cli_pole_effects.pole_effects.params}
    assert params["model_name"].required is True
    assert params["model_name"].help == "Hugging Face model ID."
    assert params["corpus"].default == "corpus.jsonl" and params["corpus"].show_default is True
    assert params["corpus"].type.exists is True and params["corpus"].type.type is Path
    assert params["corpus"].help == "Text for the windows."
    assert params["windows"].default == 64 and params["windows"].show_default is True
    assert params["windows"].type.min == 1
    assert (
        params["windows"].help
        == "Windows to fit the pole means on, and as many again to measure on."
    )
    assert params["window_tokens"].default == 128 and params["window_tokens"].show_default is True
    assert params["window_tokens"].type.min == 8
    assert params["batch"].default == 4 and params["batch"].show_default is True
    assert params["batch"].type.min == 1
    assert params["seed"].default == 0 and params["seed"].show_default is True
    assert params["top"].default == 2000 and params["top"].show_default is True
    assert params["top"].type.min == 1
    assert params["top"].help == "Poles kept in the table, largest estimated effect first."
    assert params["check"].default == 60 and params["check"].show_default is True
    assert params["check"].type.min == 0
    assert (
        params["check"].help == "Poles to measure exactly, half from the top 1% and half uniform."
    )
    assert params["out"].type.dir_okay is False and params["out"].type.type is Path
    assert params["out"].help == "Default: data/pole-effects/<model>.json, which the planner reads."

    # _check with n=0 returns {}.
    effects = {
        (0, "positive"): torch.tensor([0.1, 0.5, 0.9, 1.2]),
        (0, "negative"): torch.tensor([0.2, 0.4, 0.8, 1.1]),
        (1, "positive"): torch.tensor([0.3, 0.6, 0.7, 1.0]),
        (1, "negative"): torch.tensor([0.05, 0.15, 0.25, 0.35]),
    }
    assert cli_pole_effects._check("r", "f", "t", effects, 0, 0, 2) == {}

    # _check with n=5 (exercises n // 2 = 2 from head, n - n // 2 = 3 uniform, exact_effect,
    # spearman).
    seen_top, seen_ml, seen_ex, seen_sp = [], [], [], []
    head_rows = [
        {"layer": 0, "neuron": 3, "pole": "positive"},
        {"layer": 0, "neuron": 3, "pole": "negative"},
        {"layer": 1, "neuron": 3, "pole": "positive"},
        {"layer": 0, "neuron": 2, "pole": "positive"},
        {"layer": 0, "neuron": 2, "pole": "negative"},
    ]
    monkeypatch.setattr(pe_mod, "top_poles", lambda e, k: seen_top.append(k) or head_rows)
    monkeypatch.setattr(cov_mod, "mean_loss", lambda r, t, b: seen_ml.append((r, t, b)) or 3.14)
    monkeypatch.setattr(
        pe_mod,
        "exact_effect",
        lambda r, f, t, la, i, p, c, b: (
            seen_ex.append((r, f, t, la, i, p, c, b))
            or (float(effects[(la, p)][i]) * 2.0 if (la, p) in effects and i < 4 else 1.0)
        ),
    )
    monkeypatch.setattr(
        stats_mod,
        "spearman",
        lambda est, ex: seen_sp.append((est.tolist(), ex.tolist())) or 0.91,
    )
    # Also test total // 100 > n with 2010 elements (2010 // 100 == 20, vs 2010 // 101 == 19).
    big_effects = {
        (0, "positive"): torch.arange(1005, dtype=torch.float32),
        (0, "negative"): torch.arange(1005, dtype=torch.float32),
    }
    monkeypatch.setattr(
        pe_mod,
        "top_poles",
        lambda e, k: (
            seen_top.append((e, k))
            or [{"layer": 0, "neuron": idx, "pole": "positive"} for idx in range(5)]
        ),
    )
    cli_pole_effects._check("r", "f", "t", big_effects, 5, 1, 2)
    assert seen_top[-1][0] is big_effects and seen_top[-1][1] == 20 and type(seen_top[-1][1]) is int
    monkeypatch.setattr(pe_mod, "top_poles", lambda e, k: seen_top.append((e, k)) or head_rows)

    seen_top.clear()
    seen_ml.clear()
    seen_ex.clear()
    seen_sp.clear()
    chk = cli_pole_effects._check("r", "f", "t", effects, 5, 7, 3)
    assert seen_top == [(effects, 5)]
    assert seen_ml == [("r", "t", 3)]
    assert len(chk["rows"]) == 5
    assert chk["poles"] == 5 and chk["spearman"] == 0.91 and chk["clean_loss"] == 3.14
    # Deterministic check with seed=7.
    import random as _rand

    rng = _rand.Random(7)
    exp_sample = [(r["layer"], r["neuron"], r["pole"]) for r in rng.sample(head_rows, 2)]
    exp_sample += [
        (rng.choice([0, 1]), rng.randrange(4), rng.choice(("positive", "negative")))
        for _ in range(3)
    ]
    assert [(r["layer"], r["neuron"], r["pole"]) for r in chk["rows"]] == exp_sample
    assert seen_ex == [("r", "f", "t", la, i, p, 3.14, 3) for la, i, p in exp_sample]
    assert all(
        r["estimate"] == float(effects[(r["layer"], r["pole"])][r["neuron"]]) for r in chk["rows"]
    )
    assert all(r["exact"] == r["estimate"] * 2.0 for r in chk["rows"])
    assert seen_sp == [([r["estimate"] for r in chk["rows"]], [r["exact"] for r in chk["rows"]])]

    # CLI execution: default out (table_path) with rho, and explicit out with check=0 (rho=None).
    corpus_file = tmp_path / "corp.jsonl"
    corpus_file.write_text("hi\n")
    monkeypatch.chdir(tmp_path)
    fake_runner = SimpleNamespace(n_layers=2)
    seen_cmd = {"load": [], "corp": [], "win": [], "est": [], "top": [], "chk": []}
    monkeypatch.setattr(
        cli_mod, "_load_runner", lambda m, d, dt: seen_cmd["load"].append((m, d, dt)) or fake_runner
    )
    monkeypatch.setattr(
        cli_evidence,
        "read_corpus",
        lambda p: seen_cmd["corp"].append(p) or (["t0"], "corp", "sha9", 1),
    )
    monkeypatch.setattr(
        cov_mod,
        "windows",
        lambda r, tx, w, wt, s: seen_cmd["win"].append((r, tx, w, wt, s)) or ("FIT", "TEST"),
    )
    monkeypatch.setattr(
        pe_mod,
        "estimate",
        lambda r, f, t, ls, b: seen_cmd["est"].append((r, f, t, list(ls), b)) or effects,
    )
    monkeypatch.setattr(
        pe_mod, "top_poles", lambda e, k: seen_cmd["top"].append(k) or [{"layer": 0, "neuron": 1}]
    )
    monkeypatch.setattr(
        cli_pole_effects,
        "_check",
        lambda r, f, t, e, n, s, b: (
            seen_cmd["chk"].append((r, f, t, n, s, b)) or ({"spearman": 0.85} if n else {})
        ),
    )
    runner = CliRunner()
    res1 = runner.invoke(
        cli,
        [
            "pole-effects",
            "--model",
            "org/m",
            "--corpus",
            str(corpus_file),
            "--windows",
            "4",
            "--window-tokens",
            "16",
            "--batch",
            "2",
            "--seed",
            "3",
            "--top",
            "10",
            "--check",
            "4",
            "--device",
            "cpu",
            "--dtype",
            "float32",
        ],
    )
    assert res1.exit_code == 0, res1.output
    default_out = planner_effects.table_path(Path("."), "org/m")
    assert res1.output == f"Wrote 1 poles to {default_out}; Spearman 0.85 on 4 checked poles\n"
    data = json.loads(default_out.read_text())
    assert data == {
        "model": "org/m",
        "corpus": "corp",
        "corpus_sha256": "sha9",
        "windows": 4,
        "window_tokens": 16,
        "seed": 3,
        "dtype": "float32",
        "openinterpretability": __version__,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "method": "attribution patching of single-pole mean ablation",
        "poles_total": 16,
        "check": {"spearman": 0.85},
        "poles": [{"layer": 0, "neuron": 1}],
    }
    assert default_out.read_text().endswith("\n") and "\n " in default_out.read_text()
    assert seen_cmd["load"] == [("org/m", "cpu", "float32")]
    assert seen_cmd["corp"] == [corpus_file]
    assert seen_cmd["win"] == [(fake_runner, ["t0"], 4, 16, 3)]
    assert seen_cmd["est"] == [(fake_runner, "FIT", "TEST", [0, 1], 2)]
    assert seen_cmd["top"] == [10]
    assert seen_cmd["chk"] == [(fake_runner, "FIT", "TEST", 4, 3, 2)]

    # Explicit --out and --check 0 (no spearman suffix).
    exp_out = tmp_path / "custom" / "pe.json"
    res2 = runner.invoke(
        cli,
        [
            "pole-effects",
            "--model",
            "org/m",
            "--corpus",
            str(corpus_file),
            "--check",
            "0",
            "--out",
            str(exp_out),
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert res2.output == f"Wrote 1 poles to {exp_out}\n"
    # Second write to same directory exercises exist_ok=True.
    res3 = runner.invoke(
        cli,
        [
            "pole-effects",
            "--model",
            "org/m",
            "--corpus",
            str(corpus_file),
            "--check",
            "0",
            "--out",
            str(exp_out),
        ],
    )
    assert res3.exit_code == 0


def test_answer_lens_all_functions(monkeypatch):
    from openinterpretability import explain as explain_mod
    from openinterpretability.crossmodel import embedding_space as es

    assert answer_lens.TOP == 1
    assert answer_lens.COMPONENTS == 16
    assert answer_lens.ROUTE_POINTS == 600

    # states: hooks default ({}, {}) and explicit hooks, returns stacked float cpu [L+1, T, D].
    seen_hooks, seen_model = [], []

    class _Model:
        def __call__(self, **kw):
            seen_model.append(kw)
            h0 = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]], dtype=torch.float16)
            h1 = torch.tensor([[[0.0, 3.0, 0.0], [4.0, 0.0, 0.0]]], dtype=torch.float16)
            return SimpleNamespace(hidden_states=(h0, h1))

        def get_output_embeddings(self):
            return unembed

    unembed = torch.nn.Linear(3, 4, bias=False)
    with torch.no_grad():
        unembed.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 1.0, 0.0],
                ]
            )
        )
    norm_calls = []

    def fake_norm(x):
        norm_calls.append(x.clone())
        return x * 2.0

    @contextlib.contextmanager
    def fake_hooks(n, m, h):
        seen_hooks.append((n, m, h))
        yield

    runner = SimpleNamespace(
        hooks=fake_hooks,
        encode=lambda p: {"input_ids": p},
        model=_Model(),
        final_norm=lambda: fake_norm,
        tokenizer=SimpleNamespace(decode=lambda ids: f"tok{ids[0]}"),
    )
    st = answer_lens.states(runner, "hi")
    assert st.shape == (2, 2, 3) and st.dtype == torch.float32
    assert seen_hooks == [({}, None, {})]
    assert seen_model == [{"input_ids": "hi", "output_hidden_states": True}]

    st2 = answer_lens.states(runner, "hi", ({0: "n"}, {0: "h"}))
    assert seen_hooks[-1] == ({0: "n"}, None, {0: "h"})
    assert torch.equal(st, st2)

    # lens: applies norm to layer 0 only (not last layer!), reads last token position (-1).
    probs = answer_lens.lens(runner, st)
    assert len(norm_calls) == 1
    assert torch.allclose(norm_calls[0], st[0, -1])
    exp0 = torch.softmax(unembed(st[0, -1] * 2.0), -1)
    exp1 = torch.softmax(unembed(st[1, -1]), -1)
    assert torch.allclose(probs[0], exp0) and torch.allclose(probs[1], exp1)

    # lens with norm=None still works without calling norm.
    runner_nn = SimpleNamespace(model=_Model(), final_norm=lambda: None)
    probs_nn = answer_lens.lens(runner_nn, st)
    assert torch.allclose(probs_nn[0], torch.softmax(unembed(st[0, -1]), -1))

    # candidates: 3-layer tensors (so p[-1] != p[+1]), answer first, deduplicated in order.
    p_a = torch.tensor([[0.9, 0.1, 0.0], [0.0, 0.1, 0.9], [0.1, 0.8, 0.1]])
    p_b = torch.tensor([[0.1, 0.1, 0.8], [0.9, 0.0, 0.1], [0.2, 0.7, 0.1]])
    p_c = torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    assert answer_lens.candidates({"a": p_a, "b": p_b, "c": p_c}, 0) == [0, 1, 2]
    assert answer_lens.candidates({"a": p_a}, 1) == [1]

    # _scaled: 3D tensor (dim=-1 != dim=+1 and != None), tiny vector clamped at 1e-9 (not 1.0).
    tiny = torch.tensor([[[1e-12, 0.0, 0.0], [3.0, 4.0, 0.0]], [[0.0, 0.0, 10.0], [1.0, 2.0, 2.0]]])
    scaled = answer_lens._scaled(tiny)
    assert torch.allclose(scaled[0, 0], torch.tensor([1e-3, 0.0, 0.0]))
    rms01 = (tiny[0, 1].pow(2).mean()).sqrt()
    assert torch.allclose(scaled[0, 1], tiny[0, 1] / rms01)
    assert torch.allclose(scaled[1, 0], torch.tensor([0.0, 0.0, 3.0**0.5]))

    # basis: non-zero mean distinguishes (rows - mean) from (rows + mean), and v.shape[0] <
    # v.shape[1].
    h_asym = {
        "p": torch.tensor(
            [
                [[10.0, 0.0, 0.0, 0.0, 0.0], [12.0, 1.0, 0.0, 0.0, 0.0]],
                [[11.0, 0.0, 1.0, 0.0, 0.0], [11.5, 0.5, 0.5, 0.0, 0.0]],
            ]
        )
    }
    mean_a, dirs_a = answer_lens.basis(h_asym)
    rows_a = answer_lens._scaled(h_asym["p"]).reshape(-1, 5)
    _, _, exp_v = torch.linalg.svd(rows_a - rows_a.mean(0), full_matrices=False)
    assert dirs_a.shape == (4, 5)  # v.shape[0]=4 < v.shape[1]=5
    assert torch.allclose(dirs_a.abs(), exp_v[:4].abs(), atol=1e-5)

    h_big = {"p": torch.randn(4, 6, 20)}
    mean, dirs = answer_lens.basis(h_big)
    assert mean.shape == (20,) and dirs.shape == (16, 20)

    # _fits: matching vs mismatched depth or width vs None.
    sp = {"w": torch.zeros(2, 2, 3)}
    assert answer_lens._fits(None, (2, 4, 3)) is None
    assert answer_lens._fits(sp, (2, 4, 3)) is sp
    assert answer_lens._fits(sp, (3, 4, 3)) is None
    assert answer_lens._fits(sp, (2, 4, 4)) is None

    # route_space: delegates to embedding_space, rounds to 3 decimals, enforces strict zip.
    seen_rs = []
    monkeypatch.setattr(
        es,
        "route_directions",
        lambda r, m, rt, p: seen_rs.append(("rd", r, m, rt, p)) or [torch.tensor([1.0, 0.0, 0.0])],
    )
    monkeypatch.setattr(
        es,
        "corpus_states",
        lambda r, tx, n: seen_rs.append(("cs", r, tx, n)) or "CS",
    )
    fit_space = {
        "w": torch.tensor([[[0.1234, 0.0, 0.0], [0.5678, 0.0, 0.0]]]),
        "cloud": torch.tensor([[[0.1116, 0.2224]]]),
    }
    monkeypatch.setattr(
        es, "fit", lambda cs, dirs: seen_rs.append(("fit", cs, len(dirs))) or fit_space
    )
    sp_out, saved = answer_lens.route_space(
        runner, "M", [(0, 1, "positive")], ["L0/N1+"], "p0", ["tx"]
    )
    assert sp_out is fit_space
    assert saved == {"cloud": [[[0.112, 0.222]]], "arrows": {"L0/N1+": [[0.123, 0.568]]}}
    assert seen_rs == [
        ("rd", runner, "M", [(0, 1, "positive")], "p0"),
        ("cs", runner, ["tx"], 600),
        ("fit", "CS", 1),
    ]
    with pytest.raises(ValueError):
        answer_lens.route_space(
            runner, "M", [(0, 1, "positive")], ["L0/N1+", "extra"], "p0", ["tx"]
        )

    # measures: spy on states, lens, route_space, es.load, es.project; verify exact rounded outputs.
    seen_load, seen_states, seen_lens, seen_proj, seen_rspace, seen_ma = [], [], [], [], [], []
    real_states = answer_lens.states
    real_lens = answer_lens.lens

    def spy_states(r, p, hooks=None):
        assert r is runner
        seen_states.append((r, p, hooks))
        base = torch.tensor(
            [[[1.0, 0.2, 0.3], [0.4, 2.0, 0.5]], [[0.3, 3.0, 0.1], [4.0, 0.2, 0.6]]]
        )
        shift = 0.5 if p == "p1" else 0.0
        off_shift = 1.0 if hooks is not None else 0.0
        return base + shift + off_shift

    def spy_lens(r, h):
        seen_lens.append(h.sum().item())
        return real_lens(r, h)

    monkeypatch.setattr(answer_lens, "states", spy_states)
    monkeypatch.setattr(answer_lens, "lens", spy_lens)
    monkeypatch.setattr(es, "path_for", lambda m: f"path:{m}")
    monkeypatch.setattr(
        es, "load", lambda p: seen_load.append(p) or (sp if p == "path:m/1" else None)
    )
    monkeypatch.setattr(
        answer_lens,
        "route_space",
        lambda r, m, rt, lbls, p, tx: (
            seen_rspace.append((r, m, rt, lbls, p, tx)) or ("ROUTED", saved)
        ),
    )
    monkeypatch.setattr(
        es,
        "project",
        lambda s, h: (
            seen_proj.append(s)
            or torch.full((h.shape[0], h.shape[1], 2), 0.1234 if s is sp else 0.5678)
        ),
    )
    monkeypatch.setattr(
        explain_mod,
        "mean_ablation",
        lambda rt, m, r: seen_ma.append((rt, m, r)) or ({0: rt}, {}),
    )
    out = answer_lens.measures(
        runner,
        "MEANS",
        ["p0", "p1"],
        0,
        [(0, 1, "positive")],
        ["L0/N1+"],
        model="m/1",
        texts=["t"],
    )
    assert out["_route_space"] == saved
    assert set(out) == {"p0", "p1", "_route_space"}
    assert seen_rspace == [(runner, "MEANS", [(0, 1, "positive")], ["L0/N1+"], "p0", ["t"])]
    # lens called once per clean prompt (2) + once per route_off (2) + once per unit_off (1) = 5.
    assert len(seen_lens) == 5
    # Exact states calls: clean p0, clean p1, route_off p0, route_off p1, unit_off p0.
    assert [(p, h is not None) for _, p, h in seen_states] == [
        ("p0", False),
        ("p1", False),
        ("p0", True),
        ("p1", True),
        ("p0", True),
    ]
    assert sp in seen_proj and "ROUTED" in seen_proj
    assert out["p0"]["clean"]["space"] == [[[0.123, 0.123], [0.123, 0.123]]] * 2
    assert out["p0"]["clean"]["route_place"] == [[[0.568, 0.568], [0.568, 0.568]]] * 2
    # Exact 5-decimal lens rounding and 3-decimal spectrum values (centered by -mean, not +mean).
    h_p0 = spy_states(runner, "p0")
    h_p1 = spy_states(runner, "p1")
    pr0 = real_lens(runner, h_p0)
    pr1 = real_lens(runner, h_p1)
    toks = answer_lens.candidates({"p0": pr0, "p1": pr1}, 0)
    exp_lens = [{f"tok{t}": round(float(row[t]), 5) for t in toks} for row in pr0]
    assert out["p0"]["clean"]["lens"] == exp_lens
    m_all, d_all = answer_lens.basis({"p0": h_p0, "p1": h_p1})
    exp_spec = ((answer_lens._scaled(h_p0) - m_all) @ d_all.T).tolist()
    assert out["p0"]["clean"]["spectrum"] == [
        [[round(x, 3) for x in tok] for tok in layer] for layer in exp_spec
    ]
    assert out["p0"]["route_off"]["lens"] != out["p0"]["clean"]["lens"]
    assert "unit_off" in out["p0"] and "unit_off" not in out["p1"]
    assert set(out["p0"]["unit_off"]) == {"L0/N1+"}
    assert seen_ma == [
        ([(0, 1, "positive")], "MEANS", runner),
        ([(0, 1, "positive")], "MEANS", runner),
    ]

    # Strict zip on (route, labels) raises ValueError when lengths differ.
    with pytest.raises(ValueError):
        answer_lens.measures(runner, "MEANS", ["p0"], 0, [(0, 1, "positive")], ["L0/N1+", "extra"])

    # Without model or texts: es.load is NOT called; space & route_place are [].
    seen_load.clear()
    out_min = answer_lens.measures(runner, "MEANS", ["p0"], 0, [(0, 1, "positive")], ["L0/N1+"])
    assert seen_load == []
    assert out_min["_route_space"] is None
    assert out_min["p0"]["clean"]["space"] == []
    assert out_min["p0"]["clean"]["route_place"] == []
    assert real_states is not None


def test_answer_readings_strength_read_patched_and_read_all(monkeypatch):
    from openinterpretability.answers import answer_review

    # _strength: 3 heads (6 cols, so slice(2, 4) != slice(2, None) and != slice(2, 6)).
    neurons = {0: torch.tensor([[[5.0, -5.0], [1.23456, -2.34567], [-1.0, 3.0]]])}
    heads = {
        0: torch.tensor(
            [
                [
                    [9.0, 9.0, 0.0, 0.0, 7.0, 7.0],
                    [2.0, 0.0, 1.0, 3.0, 5.0, 5.0],
                    [0.0, 0.0, 0.0, 0.0, 5.0, 5.0],
                ]
            ]
        )
    }
    means = SimpleNamespace(heads={0: torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])})
    seen_cap, seen_hd, seen_wo, seen_fwd = [], [], [], []
    monkeypatch.setattr(
        answer_readings,
        "_captured",
        lambda r, enc, has_h: seen_cap.append((r, enc, has_h)) or (None, neurons, heads),
    )
    runner = SimpleNamespace(
        encode=lambda p: (
            f"enc:{p}" if p is not None else (_ for _ in ()).throw(AssertionError("None prompt"))
        ),
        head_dim=lambda la: seen_hd.append(la) or 2,
        head_output_weights=lambda la, idx: (
            seen_wo.append((la, idx)) or torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        ),
        tokenizer=SimpleNamespace(
            encode=lambda p: [10, 20] if p != "one" else [10],
            decode=lambda ids: f"t{ids[0]}",
        ),
        forward=lambda enc: (
            seen_fwd.append(enc)
            or torch.tensor([[[0.9, 0.1, 0.2], [0.1, 0.9, 0.2], [0.3, 0.2, 0.8]]])
        ),
    )
    route = [(0, 0, "positive"), (0, 1, "negative"), (0, 1, "head")]
    st = answer_readings._strength(runner, means, "hello", route)
    assert seen_cap == [(runner, "enc:hello", True)]
    assert seen_hd == [0] and seen_wo == [(0, 1)]
    assert st[(0, 0, "positive")] == [0.0, 1.2346, 0.0]
    assert st[(0, 1, "negative")] == [0.0, 2.3457, 0.0]
    assert st[(0, 1, "head")] == [0.0, 6.0, 1.0]

    # _patched: different token lengths -> None; same length -> calls patch_hooks and lp.
    claim_stub = SimpleNamespace(
        prompt="orig",
        route=["L0/N0+", "L0/H1"],
        model_name="m/1",
        counterfactuals=[SimpleNamespace(prompt="cf1")],
    )
    runner_len = SimpleNamespace(
        tokenizer=SimpleNamespace(
            encode=lambda s: [1, 2] if s == "orig" else ([1] if s == "short" else [3, 4])
        )
    )
    assert (
        answer_readings._patched(runner_len, claim_stub, route[:2], "short", lambda **kw: 0.0)
        is None
    )
    seen_ph = []
    monkeypatch.setattr(
        answer_review,
        "patch_hooks",
        lambda r, p, rt: seen_ph.append((r, p, rt)) or "PH",
    )
    assert (
        answer_readings._patched(
            runner_len, claim_stub, route[:2], "same", lambda hooks=None: hooks
        )
        == "PH"
    )
    assert seen_ph == [(runner_len, "orig", route[:2])]

    # read: assert every helper receives exact args; test > 1e-9 boundary, 1-token, and
    # counterfactual.
    seen_kh, seen_ma, seen_lp, seen_str, seen_gr, seen_pa, seen_pat = [], [], [], [], [], [], []
    monkeypatch.setattr(
        answer_readings,
        "keep_hooks",
        lambda r, m, u: seen_kh.append((r, m, u)) or ("keep", u),
    )
    monkeypatch.setattr(
        answer_readings,
        "mean_ablation",
        lambda rt, m, r: seen_ma.append((rt, m, r)) or ("ma", rt),
    )

    def fake_lp(r, p, tok, pos, hooks=None):
        seen_lp.append((r, p, tok, pos, hooks))
        assert r is runner and pos == -1 and tok == 5
        if hooks is None:
            return 0.0 if p == "edge_eq" else -1.0
        if hooks == ("keep", []):
            if p == "edge_eq":
                return -1e-9
            if p == "edge_small":
                return -1.0 - 0.5
            return -3.0 if p != "flat" else -1.0
        if hooks == "PH":
            return -0.5
        return -1.0 - 0.25 if p == "edge_small" else -2.0

    monkeypatch.setattr(answer_readings, "_log_prob", fake_lp)
    monkeypatch.setattr(
        answer_readings,
        "_strength",
        lambda r, m, p, rt: seen_str.append((r, m, p, rt)) or {u: [0.0, 1.0] for u in rt},
    )

    class _FakeGraph:
        def __init__(self, r, p, m, tok, pos):
            seen_gr.append((r, p, m, tok, pos))
            self.grads = "G"

        def scores(self, g, units=None):
            assert g == "G" and units == exp_rt
            return {(0, 0, "positive"): (0.12345, 0.0)}

    monkeypatch.setattr(answer_readings, "Graph", _FakeGraph)
    src_lbl = answer_readings.PoleAttribution(0, 0, "positive", 0.0, 0.0).label
    tgt_lbl = answer_readings.PoleAttribution(0, 1, "head", 0.0, 0.0).label
    monkeypatch.setattr(
        answer_readings,
        "paths",
        lambda g, rt, n: (
            seen_pa.append((isinstance(g, _FakeGraph), rt, n))
            or ([{"source": src_lbl, "target": tgt_lbl, "weight": 0.45678}] if n == 2 else [])
        ),
    )
    monkeypatch.setattr(
        answer_readings,
        "_patched",
        lambda r, c, rt, p, lp: seen_pat.append((r, c, rt, p)) or lp(hooks="PH"),
    )

    exp_rt = [(0, 0, "positive"), (0, 1, "head")]
    seen_fwd.clear()
    rd_orig = answer_readings.read(runner, means, claim_stub, 5, "orig")
    assert seen_kh == [(runner, means, [])]
    assert seen_ma == [(exp_rt, means, runner)]
    assert seen_gr == [(runner, "orig", means, 5, -1)]
    assert seen_pa == [(True, exp_rt, 2)]
    assert seen_str == [(runner, means, "orig", exp_rt)]
    assert seen_fwd == ["enc:orig"]
    assert rd_orig.tokens == ["t10", "t20"] and rd_orig.top == "t2"
    assert rd_orig.answer_log_prob == -1.0
    assert rd_orig.route_share == pytest.approx(0.5)
    assert rd_orig.attribution == {"L0/N0+": 0.1235, "L0/H1": 0.0}
    assert rd_orig.edges == [{"source": "L0/N0+", "target": "L0/H1", "weight": 0.4568}]
    assert rd_orig.patched_log_prob is None

    rd_cf = answer_readings.read(runner, means, claim_stub, 5, "cf1")
    assert rd_cf.patched_log_prob == -0.5
    assert seen_pat == [(runner, claim_stub, exp_rt, "cf1")]

    rd_one = answer_readings.read(runner, means, claim_stub, 5, "one")
    assert rd_one.edges == [] and rd_one.attribution == {"L0/N0+": 0.0, "L0/H1": 0.0}
    rd_flat = answer_readings.read(runner, means, claim_stub, 5, "flat")
    assert rd_flat.route_share is None
    # Boundary clean - ablated == 1e-9 -> None (kills >= 1e-9); clean - ablated == 0.5 -> 0.5 (kills
    # > 1.000000001).
    assert answer_readings.read(runner, means, claim_stub, 5, "edge_eq").route_share is None
    assert answer_readings.read(
        runner, means, claim_stub, 5, "edge_small"
    ).route_share == pytest.approx(0.5)

    # read_all: deduplicates prompts, checks runner/means/prompt args and non-empty LayerView
    # fields.
    seen_m, seen_rd = [], []
    lv_clean = {
        "lens": [{"a": 0.5}],
        "spectrum": [[[0.1]]],
        "space": [[[0.2]]],
        "route_place": [[[0.3]]],
    }
    lv_off = {
        "lens": [{"a": 0.1}],
        "spectrum": [[[0.4]]],
        "space": [[[0.5]]],
        "route_place": [[[0.6]]],
    }

    def fake_measures(r, m, prompts, tok, rt, labels, model, texts):
        seen_m.append((r, m, prompts, tok, rt, labels, model, texts))
        return {
            "_route_space": {"cloud": [], "arrows": {}},
            "orig": {"clean": lv_clean, "route_off": lv_off, "unit_off": {"L0/N0+": lv_off}},
            "cf1": {"clean": lv_clean, "route_off": lv_off},
            "p_rev": {"clean": lv_clean, "route_off": lv_off},
        }

    real_read = answer_readings.read

    def spy_read(r, m, c, tok, p):
        seen_rd.append((r, m, c, tok, p))
        return real_read(r, m, c, tok, p)

    monkeypatch.setattr(answer_lens, "measures", fake_measures)
    monkeypatch.setattr(answer_readings, "read", spy_read)
    probes = SimpleNamespace(
        prompts=[SimpleNamespace(prompt="cf1"), SimpleNamespace(prompt="p_rev")]
    )
    all_out, saved_space = answer_readings.read_all(
        runner, means, claim_stub, probes, 5, texts=["t"]
    )
    assert seen_m == [
        (runner, means, ["orig", "cf1", "p_rev"], 5, exp_rt, ["L0/N0+", "L0/H1"], "m/1", ["t"])
    ]
    assert seen_rd == [(runner, means, claim_stub, 5, p) for p in ("orig", "cf1", "p_rev")]
    assert saved_space == {"cloud": [], "arrows": {}}
    assert all_out["orig"].lens == [{"a": 0.5}]
    assert all_out["orig"].spectrum == [[[0.1]]]
    assert all_out["orig"].space == [[[0.2]]]
    assert all_out["orig"].route_place == [[[0.3]]]
    assert all_out["orig"].route_off.lens == [{"a": 0.1}]
    assert "L0/N0+" in all_out["orig"].unit_off
    assert all_out["cf1"].unit_off == {}
