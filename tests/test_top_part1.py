"""Unit tests for top-level modules part 1 (#6491)."""

from __future__ import annotations

import hashlib
import io
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import click
from click.testing import CliRunner

from openinterpretability.answers import agreement
from openinterpretability.checking import circuit_checks
from openinterpretability.cli import (
    cli,
    cli_check,
    cli_claude_session,
    cli_concepts,
    cli_memory,
    cli_pause,
)
from openinterpretability.corpora import codeid, langid
from openinterpretability.reproduction import model_revisions, reproduce_policy
from openinterpretability.scans import evidence_lenses, partner_context


def test_partner_context_formatting_and_wiki_lookup(tmp_path, monkeypatch):
    from openinterpretability.core import errata
    from openinterpretability.crossmodel import sisters

    # Multiple partners check "\n".join and exact trailing "\n".
    partners = {"s1": ("N1+", ["a"]), "s2": ("N2-", ["b"])}
    out = partner_context.format_partners(partners, {"s1": ("VERIFIED", "exp")})
    assert out.endswith("\n") and not out.endswith("XX\nXX")
    assert "- N1+: VERIFIED: exp\n- N2-: not studied; top tokens: 'b'" in out

    # partner_context forwards wiki_dir, partners, records, and errata into pole_findings.
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    seen = {}

    def fake_records(w, p):
        seen["records_args"] = (w, dict(p))
        return ["rec"]

    def fake_errata(w):
        seen["errata_arg"] = w
        return {"e": 1}

    def fake_findings(recs, errs):
        seen["findings_args"] = (recs, errs)
        return {"m/L0/N1-positive": ("VERIFIED", "ok")}

    monkeypatch.setattr(sisters, "_records_of", fake_records)
    monkeypatch.setattr(errata, "load_errata", fake_errata)
    monkeypatch.setattr(sisters, "pole_findings", fake_findings)
    ident = SimpleNamespace(kind="mlp_neuron_pole", model_name="m", layer=0)
    corr = [SimpleNamespace(neuron_idx=1, pole="positive", top_tokens=["t"])]
    res = partner_context.partner_context(ident, corr, wiki)
    assert "VERIFIED: ok" in res
    assert seen["records_args"][0] == wiki and "m/L0/N1-positive" in seen["records_args"][1]
    assert seen["errata_arg"] == wiki
    assert seen["findings_args"] == (["rec"], {"e": 1})


def test_langid_download_predict_and_detect_boundaries(tmp_path, monkeypatch):
    data = b"model-bytes"
    sha = hashlib.sha256(data).hexdigest()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "nested" / "cache"))
    monkeypatch.setattr(langid, "MODEL_SHA256", sha)

    urls = []
    suffixes = []

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(url):
        urls.append(url)
        return _Resp(data)

    real_with_suffix = Path.with_suffix

    def spy_suffix(self, suf):
        suffixes.append(suf)
        return real_with_suffix(self, suf)

    monkeypatch.setattr(langid.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(Path, "with_suffix", spy_suffix)
    got = langid.model_path()
    assert got.read_bytes() == data
    assert urls == [langid.MODEL_URL] and suffixes == [".part"]

    # predict forwards exact (clean_text, 1, 0.0, "strict") to fastText.
    calls = []

    class _StubModel:
        class _F:
            def predict(self, *args):
                calls.append(args)
                return [(0.9, "__label__en")]

        f = _F()

    monkeypatch.setattr(langid, "_model", lambda: _StubModel())
    assert langid.predict("hello\n  world") == ("en", 0.9)
    assert calls == [("hello world", 1, 0.0, "strict")]

    # detect keeps exact MIN_CONFIDENCE (>=, not >).
    monkeypatch.setattr(langid, "predict", lambda t: ("fr", langid.MIN_CONFIDENCE))
    assert langid.detect(["x"]) == ["fr"]


def test_codeid_surrogatepass_and_detect_boundaries(monkeypatch):
    seen_bytes = []

    class _StubMagika:
        def identify_bytes(self, raw):
            seen_bytes.append(raw)
            return SimpleNamespace(
                prediction=SimpleNamespace(dl=SimpleNamespace(label="python"), score=0.9)
            )

    monkeypatch.setattr(codeid, "_magika", lambda: _StubMagika())
    assert codeid.predict("a\ud800b") == ("Python", 0.9)
    assert seen_bytes == ["a\ud800b".encode(errors="surrogatepass")]

    # detect keeps exact MIN_CONFIDENCE and returns None below it.
    scores = iter([("Python", codeid.MIN_CONFIDENCE), ("Python", codeid.MIN_CONFIDENCE - 0.01)])
    monkeypatch.setattr(codeid, "predict", lambda _t: next(scores))
    assert codeid.detect(["ok", "low"]) == ["Python", None]


def test_circuit_checks_scope_continue_and_first_error(tmp_path):
    root = tmp_path / "wiki" / "circuits"
    root.mkdir(parents=True)
    # File 1: out of scope (continue, not break).
    p_skip = root / "0_skip.json"
    p_skip.write_text("{bad")
    # File 2: invalid JSON with a single validation error (kills errors()[0] -> errors()[1]).
    p_bad1 = root / "1_bad.json"
    p_bad1.write_text("{not json")
    p_bad2 = root / "2_bad.json"
    p_bad2.write_text("{}")

    problems = []
    report = SimpleNamespace(add=lambda p, m: problems.append((p, m)))
    circuit_checks.check_circuits(tmp_path / "wiki", report, scope={p_bad1, p_bad2})
    assert [p for p, _ in problems] == [p_bad1, p_bad2]
    assert "Invalid JSON" in problems[0][1]


def test_model_revisions_passes_model_and_truncates_12_chars(monkeypatch):
    seen = []
    monkeypatch.setattr(model_revisions, "main_commits", lambda m: seen.append(m) or frozenset())
    sha = "a" * 12 + "b" * 28
    msg = model_revisions.unapproved_revision("org/m", sha)
    assert seen == ["org/m"]
    assert msg == f"its model revision {'a' * 12} is not on org/m's main branch"


def test_reproduce_policy_preset_dictionary_cases():
    from openinterpretability.harness.dictionaries import DICTIONARIES

    name, spec = next(iter(DICTIONARIES.items()))

    def _rec(kind, dictionary, profile):
        ident = SimpleNamespace(kind=kind, dictionary=dictionary)
        return SimpleNamespace(
            submission=SimpleNamespace(identifier=ident, dictionary_profile=profile)
        )

    good_prof = SimpleNamespace(repo=spec.repo, revision=spec.revision)
    bad_prof = SimpleNamespace(repo="other/repo", revision=spec.revision)
    assert reproduce_policy.preset_dictionary(_rec("mlp_neuron_pole", None, bad_prof)) is True
    assert reproduce_policy.preset_dictionary(_rec("dictionary_feature", name, None)) is True
    assert reproduce_policy.preset_dictionary(_rec("dictionary_feature", name, good_prof)) is True
    assert reproduce_policy.preset_dictionary(_rec("dictionary_feature", name, bad_prof)) is False
    assert (
        reproduce_policy.preset_dictionary(_rec("dictionary_feature", "nope", good_prof)) is False
    )


def test_cli_memory_option_sets_requested_mode(monkeypatch):
    from openinterpretability.harness import memory

    seen = []
    monkeypatch.setattr(memory, "request", lambda v: seen.append(v))

    @click.command()
    @cli_memory.memory_option
    def cmd():
        click.echo("ok")

    res = CliRunner().invoke(cmd, ["--memory", "stream"])
    assert res.exit_code == 0 and seen == ["stream"]
    assert cli_memory._request_memory(None, None, "normal") == "normal"


def test_cli_claude_session_runs_session_on_stdin(tmp_path, monkeypatch):
    seen = {}

    class _StubSession:
        def __init__(self, driver, max_turns, provider, tools, stream, harness):
            seen["init"] = (driver, max_turns, provider, tools, stream, harness)

        def run(self, prompt, cwd, result, log, ledger, echo):
            seen["run"] = (prompt, cwd, result, log, ledger)
            echo("a step")
            return 7

    monkeypatch.setattr(cli_claude_session, "Session", _StubSession)
    res_p, log_p, led_p = tmp_path / "r.json", tmp_path / "l.log", tmp_path / "c.json"
    out = CliRunner().invoke(
        cli,
        [
            "claude-session",
            "--driver",
            "sonnet",
            "--max-turns",
            "5",
            "--provider",
            "p1",
            "--result",
            str(res_p),
            "--log",
            str(log_p),
            "--ledger",
            str(led_p),
        ],
        input="hello prompt",
    )
    assert out.exit_code == 7
    assert seen["init"] == ("sonnet", 5, "p1", "experiment", True, "claude")  # watch by default
    assert out.output == "a step\n"
    assert seen["run"] == ("hello prompt", Path.cwd(), res_p, log_p, led_p)


def test_cli_map_command_paths_and_errors(tmp_path, monkeypatch):
    from openinterpretability.crossmodel import concept_map as cm
    from openinterpretability.planning import planner

    runner = CliRunner()
    # Missing sentence_transformers extra.
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    missing = runner.invoke(cli, ["map", "--wiki-dir", str(tmp_path)])
    assert missing.exit_code != 0 and "open-interpretability[map]" in missing.output

    # Fake sentence_transformers module.
    st_calls = []

    class _FakeST:
        def __init__(self, name, device=None):
            st_calls.append(("init", name, device))

        def encode(self, texts, **kw):
            st_calls.append(("encode", texts, kw))
            return [[1.0]] * len(texts)

    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = _FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)
    monkeypatch.setattr(planner, "configured_models", lambda: ["m1"])

    # Too few studied poles: exact boundary NEIGHBOURS + 1 fails, NEIGHBOURS + 2 passes.
    monkeypatch.setattr(cm, "studied_poles", lambda models, wd: ["p"] * (cm.NEIGHBOURS + 1))
    too_few = runner.invoke(cli, ["map", "--wiki-dir", str(tmp_path)])
    assert too_few.exit_code != 0 and f"{cm.NEIGHBOURS + 1} studied poles" in too_few.output

    # Default path (out=None -> cm.SHARED), old map present, and explicit --out/--refit.
    seen = {}

    def fake_studied(models, wd):
        seen["studied"] = (models, wd)
        return ["p"] * (cm.NEIGHBOURS + 2)

    def fake_build(poles, embed, old, *, refit):
        embed(["t1"])
        seen["build"] = (len(poles), old, refit)
        return {
            "poles": 5,
            "clusters": [{"verified": True}, {"verified": False}],
            "version": 3,
        }

    written = []
    monkeypatch.setattr(cm, "studied_poles", fake_studied)
    monkeypatch.setattr(
        cm, "load", lambda p: {"points": [1, 2]} if p == tmp_path / "m.json" else None
    )
    monkeypatch.setattr(cm, "build", fake_build)
    monkeypatch.setattr(cm, "write", lambda f, p: written.append((f, p)))

    ok_default = runner.invoke(cli, ["map", "--wiki-dir", str(tmp_path)])
    assert ok_default.exit_code == 0
    assert "5 poles (5 new), 2 regions (1 named), version 3 → " in ok_default.output
    assert written[-1][1] == cm.SHARED
    assert seen["studied"] == ({"m1"}, tmp_path)
    assert seen["build"] == (cm.NEIGHBOURS + 2, None, False)
    assert st_calls[:2] == [
        ("init", cm.EMBEDDER, "cpu"),
        ("encode", ["t1"], {"normalize_embeddings": True}),
    ]

    out_path = tmp_path / "m.json"
    ok_custom = runner.invoke(
        cli, ["map", "--wiki-dir", str(tmp_path), "--out", str(out_path), "--refit"]
    )
    assert ok_custom.exit_code == 0
    assert f"5 poles (3 new), 2 regions (1 named), version 3 → {out_path}" in ok_custom.output
    assert seen["build"][2] is True and written[-1][1] == out_path


def test_cli_check_command_local_actions_and_errors(tmp_path, monkeypatch):
    from openinterpretability.checking import checks

    runner = CliRunner()
    assert cli_check.check.name == "check"

    # CalledProcessError on bad --base-ref.
    def fail_git(wd, base_ref=None):
        raise subprocess.CalledProcessError(1, "git", stderr="  bad ref  ")

    monkeypatch.setattr(checks, "check_registry", fail_git)
    err = runner.invoke(cli, ["check", "--wiki-dir", str(tmp_path), "--base-ref", "origin/x"])
    assert err.exit_code != 0 and "can't diff against origin/x (bad ref)." in err.output

    # Clean local run with extra_counts (0 omitted, non-zero included) and changed_only.
    class _Prob:
        path, message = "p.md", "bad"

        def __str__(self):
            return "p.md: bad"

    prob = _Prob()
    ok_report = SimpleNamespace(
        problems=[],
        records=2,
        pages=2,
        extra_counts={"circuit": 1, "head": 0},
        changed_only=True,
        ok=True,
    )
    seen_args = []
    monkeypatch.setattr(
        checks,
        "check_registry",
        lambda wd, base_ref=None: seen_args.append((wd, base_ref)) or ok_report,
    )
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    ok = runner.invoke(cli, ["check", "--wiki-dir", str(tmp_path), "--base-ref", "main"])
    assert ok.exit_code == 0 and seen_args == [(tmp_path, "main")]
    assert ok.output.strip() == (
        "Checked 2 experiment records and 2 experiment pages and 1 circuit records "
        "changed since main: all consistent."
    )

    # Local failure writes to stderr and exits 1.
    bad_report = SimpleNamespace(
        problems=[prob], records=1, pages=1, extra_counts={}, changed_only=False, ok=False
    )
    monkeypatch.setattr(checks, "check_registry", lambda wd, base_ref=None: bad_report)
    bad = runner.invoke(cli, ["check", "--wiki-dir", str(tmp_path)])
    assert bad.exit_code == 1 and "error: p.md: bad" in bad.output and "1 problem(s)." in bad.output

    # GitHub Actions formatting and GITHUB_STEP_SUMMARY output.
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    gha = runner.invoke(cli, ["check", "--wiki-dir", str(tmp_path)])
    assert gha.exit_code == 1 and "::error file=p.md::bad" in gha.output
    text = summary_file.read_text(encoding="utf-8")
    assert "### Experiment check\n\n" in text and "- `p.md`: bad\n" in text


def test_cli_pause_and_resume_commands(monkeypatch):
    from openinterpretability.core import pause

    runner = CliRunner()
    assert cli_pause.pause_command.name == "pause" and cli_pause.resume_command.name == "resume"

    # --status when not paused -> exit 0.
    monkeypatch.setattr(pause, "read", lambda: None)
    r0 = runner.invoke(cli, ["pause", "--status"])
    assert r0.exit_code == 0 and r0.output.strip() == "New experiments are not paused."

    # Starting a new pause uses defaults when omitted.
    started = []
    stub_new = SimpleNamespace(describe=lambda: "paused now")
    monkeypatch.setattr(pause, "start", lambda r, m: started.append((r, m)) or stub_new)
    r1 = runner.invoke(cli, ["pause"])
    assert r1.exit_code == 0 and r1.output.strip() == "paused now"
    assert started == [(pause.DEFAULT_REASON, pause.DEFAULT_MINUTES)]

    # Bare `pause` when paused only shows status and exits EXIT_PAUSED.
    standing = SimpleNamespace(by="alice", describe=lambda: "standing pause")
    monkeypatch.setattr(pause, "read", lambda: standing)
    r2 = runner.invoke(cli, ["pause"])
    assert r2.exit_code == pause.EXIT_PAUSED and r2.output.strip() == "standing pause"

    # Explicit --reason or --for replaces standing pause and reports who owned it.
    started.clear()
    r3 = runner.invoke(cli, ["pause", "--reason", "maint", "--for", "15"])
    assert r3.exit_code == 0 and started == [("maint", 15.0)]
    assert "Replaced the earlier pause (by alice)." in r3.output and "paused now" in r3.output

    # resume when paused vs not paused.
    monkeypatch.setattr(pause, "stop", lambda: True)
    assert runner.invoke(cli, ["resume"]).output.strip() == "Resumed new experiments."
    monkeypatch.setattr(pause, "stop", lambda: False)
    assert runner.invoke(cli, ["resume"]).output.strip() == "New experiments were not paused."


def test_agreement_plural_prompt_and_pairs():
    assert agreement.plural("cat") == "cats" and agreement.plural("child") == "children"
    assert agreement.prompt("simple", "cat", "dog", "near", "saw") == "The cat"
    assert agreement.prompt("across_pp", "cat", "dog", "near", "saw") == "The cat near the dog"
    assert agreement.prompt("across_rc", "cat", "dog", "near", "saw") == "The cat that the dog saw"
    assert agreement.prompt("within_rc", "cat", "dog", "near", "saw") == "The cat that the dog"

    # Deterministic stub RNG checks exact (a, b) roles, < 0.5 boundary, prep/verb, clean/corrupted.
    class _StubRng:
        def __init__(self, rval: float):
            self.rval = rval

        def sample(self, seq, k):
            assert seq == [*agreement.NOUNS, *agreement.IRREGULAR] and k == 2
            return ["cat", "dog"]

        def choice(self, seq):
            return seq[0]

        def random(self):
            return self.rval

    assert agreement.pairs("across_pp", 3, _StubRng(0.5)) == [
        {"clean": "The cat near the dogs", "corrupted": "The cats near the dogs", "sign": 1.0},
        {"clean": "The cats near the dogs", "corrupted": "The cat near the dogs", "sign": -1.0},
        {"clean": "The cat near the dogs", "corrupted": "The cats near the dogs", "sign": 1.0},
    ]
    assert agreement.pairs("across_rc", 1, _StubRng(0.4)) == [
        {
            "clean": "The cat that the dog liked",
            "corrupted": "The cats that the dog liked",
            "sign": 1.0,
        }
    ]
    assert agreement.pairs("within_rc", 1, _StubRng(0.5)) == [
        {"clean": "The cats that the dog", "corrupted": "The cats that the dogs", "sign": 1.0}
    ]


def test_evidence_lenses_and_manifold(monkeypatch, capsys):
    from openinterpretability.core import costs
    from openinterpretability.harness import (
        dictionaries,
        input_attribution,
        jlens,
        manifold,
        scan,
        superpositions,
    )

    stages = []
    real_stage = costs.stage
    monkeypatch.setattr(costs, "stage", lambda name: stages.append(name) or real_stage(name))

    cut_args = []

    def fake_cut(tok, texts, window, stride):
        cut_args.append((tok, len(texts), window, stride))
        return [
            SimpleNamespace(text="t0", start=0),
            SimpleNamespace(text="t0_cont", start=1),
            SimpleNamespace(text="t1", start=0),
        ]

    monkeypatch.setattr(scan, "cut_pieces", fake_cut)
    runner = SimpleNamespace(tokenizer="tok", device="cpu")
    corpus = SimpleNamespace(texts=[f"d{i}" for i in range(150)], stride=64)
    sc = SimpleNamespace(examples=["ex"], first_token_floor=True, correlated=["c1"])

    # Head: neither lens nor attribution runs.
    head_req = SimpleNamespace(unit="head", window_tokens=128)
    assert evidence_lenses.read_lenses(runner, head_req, SimpleNamespace(), None, corpus, sc) == (
        None,
        None,
    )
    assert stages == []

    # Neuron: vocabulary_lens on first 100 docs + input_attribution with skip_first.
    seen_vl, seen_attr = [], []
    monkeypatch.setattr(jlens, "vocabulary_lens", lambda *a: seen_vl.append(a) or "v_lens")
    monkeypatch.setattr(
        input_attribution, "input_attribution", lambda *a, **k: seen_attr.append((a, k)) or "attr"
    )
    n_ident = SimpleNamespace(kind="mlp_neuron_pole", layer=2, neuron_idx=5, pole="positive")
    n_req = SimpleNamespace(unit="neuron", window_tokens=128)
    assert evidence_lenses.read_lenses(runner, n_req, n_ident, None, corpus, sc) == (
        "v_lens",
        "attr",
    )
    assert cut_args[-1] == ("tok", 32, 128, 128)
    assert seen_vl == [(runner, ["t0", "t1"], 2, 5, "positive")]
    assert seen_attr == [((runner, ["ex"], 2, 5, "positive"), {"skip_first": True})]
    assert stages == ["lenses", "input_attribution"]
    assert capsys.readouterr().err == (
        "Reading the output direction through the logit and Jacobian lenses…\n"
        "Attributing the top examples' peaks to their context tokens…\n"
    )

    # Feature & superposition: direction_lens without input_attribution.
    seen_dl, seen_ls, seen_sup = [], [], []
    monkeypatch.setattr(jlens, "direction_lens", lambda *a: seen_dl.append(a) or "d_lens")
    monkeypatch.setattr(
        dictionaries,
        "load_spec",
        lambda sp, lyr, dev: seen_ls.append((sp, lyr, dev)) or SimpleNamespace(w_dec=["d0", "d1"]),
    )
    monkeypatch.setattr(
        superpositions,
        "superposition_write",
        lambda r, i, s: seen_sup.append((r, i, s)) or "sup_dir",
    )
    f_ident = SimpleNamespace(kind="dictionary_feature", layer=1, feature_idx=1)
    f_req = SimpleNamespace(unit="feature", window_tokens=64, superposition=None)
    assert evidence_lenses.read_lenses(runner, f_req, f_ident, "spec", corpus, sc) == (
        "d_lens",
        None,
    )
    assert seen_ls == [("spec", 1, "cpu")] and seen_dl[-1] == (runner, ["t0", "t1"], 1, "d1")

    sup = SimpleNamespace(reads_input=False)
    s_req = SimpleNamespace(unit="superposition", window_tokens=64, superposition=sup)
    assert evidence_lenses.read_lenses(runner, s_req, f_ident, None, corpus, sc) == ("d_lens", None)
    assert seen_sup == [(runner, f_ident, sup)] and seen_dl[-1] == (
        runner,
        ["t0", "t1"],
        1,
        "sup_dir",
    )

    # read_manifold: None for non-neuron or empty correlated; calls axes + manifold_check otherwise.
    assert evidence_lenses.read_manifold(runner, f_ident, sc) is None
    assert evidence_lenses.read_manifold(runner, n_ident, SimpleNamespace(correlated=[])) is None
    seen_ax, seen_mc = [], []
    monkeypatch.setattr(manifold, "axes", lambda *a: seen_ax.append(a) or ["p0"])
    monkeypatch.setattr(manifold, "manifold_check", lambda *a: seen_mc.append(a) or "mc_res")
    stages.clear()
    capsys.readouterr()
    assert evidence_lenses.read_manifold(runner, n_ident, sc) == "mc_res"
    assert stages == ["manifold"]
    assert seen_ax == [(5, "positive", ["c1"])]
    assert seen_mc == [(runner, 2, ["p0"], ["ex"], True)]
    assert capsys.readouterr().err == "Checking the pole and its partners for a circle or a line…\n"


def test_cli_concepts_list_build_warnings_and_errors(tmp_path, monkeypatch):
    from collections import Counter

    from openinterpretability.corpora import concepts as concepts_mod

    runner = CliRunner()
    preset = next(iter(concepts_mod.CONCEPT_PRESETS))
    assert cli_concepts.concepts.name == "concepts"

    # Without --label: lists counts and truncates revision to 8 chars.
    seen_load = []

    def fake_load(p, **kw):
        seen_load.append((p, kw))
        return SimpleNamespace(
            dataset="ds",
            revision="1234567890abcdef",
            files="f.json",
            docs=[1, 2],
            counts=lambda: Counter({"NOUN": 1000, "VERB": 5}),
        )

    monkeypatch.setattr(concepts_mod, "load_split", fake_load)
    res_list = runner.invoke(
        cli,
        [
            "concepts",
            "--dataset",
            preset,
            "--split",
            "test",
            "--subset",
            "sub",
            "--column",
            "xpos",
            "--max-chars",
            "500",
        ],
    )
    assert res_list.exit_code == 0
    assert seen_load == [
        (preset, {"split": "test", "subset": "sub", "column": "xpos", "max_chars": 500})
    ]
    assert "ds@12345678 f.json: 2 docs" in res_list.output
    assert "   1,000  NOUN" in res_list.output and "       5  VERB" in res_list.output

    # With --label but without --out: UsageError.
    no_out = runner.invoke(cli, ["concepts", "--dataset", preset, "--label", "NOUN"])
    assert no_out.exit_code != 0 and "--out is required with --label." in no_out.output

    # With --label and --out: ValueError -> ClickException; success with and without license.
    out_file = tmp_path / "c.jsonl"
    monkeypatch.setattr(
        concepts_mod,
        "build_concept",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("bad label")),
    )
    bad = runner.invoke(
        cli, ["concepts", "--dataset", preset, "--label", "X", "--out", str(out_file)]
    )
    assert bad.exit_code != 0 and "bad label" in bad.output

    seen_build = []

    class _Src:
        skipped_sentences, license = 3, "MIT"

        def __str__(self):
            return "10 docs"

    def fake_build(p, lbl, out, **kw):
        seen_build.append((p, lbl, out, kw))
        return _Src()

    monkeypatch.setattr(concepts_mod, "build_concept", fake_build)
    ok1 = runner.invoke(
        cli,
        [
            "concepts",
            "--dataset",
            preset,
            "--label",
            "NOUN",
            "--split",
            "val",
            "--subset",
            "en",
            "--column",
            "upos",
            "--docs",
            "25",
            "--seed",
            "4",
            "--max-chars",
            "900",
            "--out",
            str(out_file),
        ],
    )
    assert ok1.exit_code == 0
    assert seen_build == [
        (
            preset,
            "NOUN",
            out_file,
            {
                "split": "val",
                "subset": "en",
                "column": "upos",
                "documents": 25,
                "seed": 4,
                "max_chars": 900,
            },
        )
    ]
    assert f"Wrote {out_file}: 10 docs" in ok1.output
    assert "warning: 3 sentences' words not found" in ok1.output
    assert "Licence: MIT" in ok1.output

    monkeypatch.setattr(
        concepts_mod,
        "build_concept",
        lambda *a, **k: SimpleNamespace(
            skipped_sentences=0, license="", __str__=lambda self: "5 docs"
        ),
    )
    ok2 = runner.invoke(
        cli, ["concepts", "--dataset", preset, "--label", "NOUN", "--out", str(out_file)]
    )
    assert ok2.exit_code == 0
    assert "warning:" not in ok2.output
    assert "Licence: not stated on the dataset card" in ok2.output
