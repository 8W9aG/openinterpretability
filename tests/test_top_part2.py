"""Fast mutation-killing tests for top-level modules (part 2)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.benchmarks import neuronpedia_baseline
from openinterpretability.cli import cli
from openinterpretability.cli.archive import cli_coverage
from openinterpretability.loops import loop_local
from openinterpretability.scans.baseline import BaselineRow


def test_cli_coverage_options_and_execution(tmp_path, monkeypatch):
    from openinterpretability import __version__
    from openinterpretability import cli as cli_mod
    from openinterpretability import coverage as cov_mod
    from openinterpretability.cli.auditing import cli_evidence

    assert cli_coverage.coverage.name == "coverage"
    params = {p.name: p for p in cli_coverage.coverage.params}
    assert params["model_name"].required is True
    assert params["model_name"].help == "Hugging Face model ID."
    assert params["corpus"].default == "corpus.jsonl" and params["corpus"].show_default is True
    assert params["corpus"].type.exists is True and params["corpus"].type.type is Path
    assert params["corpus"].help == "Text for the windows."
    assert params["windows"].default == 64 and params["windows"].show_default is True
    assert params["windows"].type.min == 1
    assert (
        params["windows"].help
        == "Windows to fit the means on, and as many again to measure the loss on."
    )
    assert params["window_tokens"].default == 128 and params["window_tokens"].show_default is True
    assert params["window_tokens"].type.min == 8
    assert params["batch"].default == 4 and params["batch"].show_default is True
    assert params["batch"].type.min == 1
    assert params["seed"].default == 0 and params["seed"].show_default is True
    assert params["layers"].help == "Comma-separated layers (default: every layer)."
    assert (
        params["out"].type.dir_okay is False
        and params["out"].type.type is Path
        and params["out"].help
        == "Rows are appended here, one per layer. The default is"
        " docs/analyses/registry-coverage.jsonl for mean ablation,"
        " docs/analyses/registry-coverage-ablations.jsonl for resample ablation and"
        " docs/analyses/registry-coverage-simulated.jsonl with --simulation."
    )
    assert params["ablation"].default == "mean" and params["ablation"].show_default is True
    assert list(params["ablation"].type.choices) == ["mean", "resample"]

    corpus_file = tmp_path / "c.jsonl"
    corpus_file.write_text("hi\n")
    out_file = tmp_path / "nested" / "out.jsonl"
    wiki = tmp_path / "wiki"

    class _Tensor:
        def numel(self):
            return 32

    seen = {"verified": [], "runner": [], "corpus": [], "windows": [], "mean": [], "rows": []}
    fake_runner = SimpleNamespace(n_layers=2)
    monkeypatch.setattr(
        cov_mod,
        "verified_standings",
        lambda m, w: seen["verified"].append((m, w)) or [(0, 1, "+", None)],
    )
    monkeypatch.setattr(
        cli_mod,
        "_load_runner",
        lambda m, d, dt: seen["runner"].append((m, d, dt)) or fake_runner,
    )
    monkeypatch.setattr(
        cli_evidence,
        "read_corpus",
        lambda p: seen["corpus"].append(p) or (["t0"], "mycorp", "sha123", 1),
    )
    fit_t, test_t = _Tensor(), _Tensor()
    monkeypatch.setattr(
        cov_mod,
        "windows",
        lambda r, texts, w, wt, s: seen["windows"].append((r, texts, w, wt, s)) or (fit_t, test_t),
    )
    monkeypatch.setattr(
        cov_mod,
        "mean_loss",
        lambda r, t, b: seen["mean"].append((r, t, b)) or 2.5,
    )

    def fake_layer_row(r, fit, test, layer, poles, clean, batch, seed, ablation, simulated=None):
        seen["rows"].append((r, fit, test, layer, poles, clean, batch, seed, ablation))
        assert simulated is None
        if layer == 0:
            return {"layer": 0, "verified_poles": 1, "recovered": 0.75, "recovered_random": 0.125}
        return {"layer": layer, "verified_poles": 0, "recovered": None, "recovered_random": None}

    monkeypatch.setattr(cov_mod, "layer_row", fake_layer_row)

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "coverage",
            "--model",
            "m/x",
            "--corpus",
            str(corpus_file),
            "--windows",
            "3",
            "--window-tokens",
            "16",
            "--batch",
            "2",
            "--seed",
            "7",
            "--out",
            str(out_file),
            "--wiki-dir",
            str(wiki),
            "--device",
            "cpu",
            "--dtype",
            "float32",
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["verified"] == [("m/x", wiki)]
    assert seen["runner"] == [("m/x", "cpu", "float32")]
    assert seen["corpus"] == [corpus_file]
    assert seen["windows"] == [(fake_runner, ["t0"], 3, 16, 7)]
    assert seen["mean"] == [(fake_runner, test_t, 2)]
    assert seen["rows"] == [
        (fake_runner, fit_t, test_t, 0, {(1, "+")}, 2.5, 2, 7, "mean"),
        (fake_runner, fit_t, test_t, 1, set(), 2.5, 2, 7, "mean"),
    ]
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    lines = [json.loads(ln) for ln in out_file.read_text().splitlines()]
    assert lines == [
        {
            "model": "m/x",
            "corpus": "mycorp",
            "corpus_sha256": "sha123",
            "windows": 3,
            "window_tokens": 16,
            "seed": 7,
            "dtype": "float32",
            "openinterpretability": __version__,
            "date": today,
            "layer": 0,
            "verified_poles": 1,
            "recovered": 0.75,
            "recovered_random": 0.125,
        },
        {
            "model": "m/x",
            "corpus": "mycorp",
            "corpus_sha256": "sha123",
            "windows": 3,
            "window_tokens": 16,
            "seed": 7,
            "dtype": "float32",
            "openinterpretability": __version__,
            "date": today,
            "layer": 1,
            "verified_poles": 0,
            "recovered": None,
            "recovered_random": None,
        },
    ]
    assert res.stderr == (
        "Clean loss 2.5000 on 32 tokens\n"
        "[1/2] L0: 1 VERIFIED poles, recovered 0.750 (random 0.125)\n"
        "[2/2] L1: 0 VERIFIED poles, recovered — (random 0.000)\n"
    )

    # Explicit --layers appends to out_file rather than overwriting it.
    res2 = runner.invoke(
        cli,
        [
            "coverage",
            "--model",
            "m/x",
            "--corpus",
            str(corpus_file),
            "--layers",
            "2,0",
            "--out",
            str(out_file),
            "--wiki-dir",
            str(wiki),
        ],
    )
    assert res2.exit_code == 0, res2.output
    all_lines = [json.loads(ln) for ln in out_file.read_text().splitlines()]
    assert [ln["layer"] for ln in all_lines] == [0, 1, 2, 0]
    assert "[1/2] L2: 0 VERIFIED poles, recovered — (random 0.000)\n" in res2.stderr
    assert "[2/2] L0: 1 VERIFIED poles, recovered 0.750 (random 0.125)\n" in res2.stderr

    # With --ablation resample and no --out, rows go to the resample file, not the site's file.
    monkeypatch.chdir(tmp_path)
    seen["rows"].clear()
    args = ["coverage", "--model", "m/x", "--corpus", str(corpus_file), "--layers", "0",
            "--wiki-dir", str(wiki), "--ablation", "resample"]  # fmt: skip
    res3 = runner.invoke(cli, args)
    assert res3.exit_code == 0, res3.output
    assert [row[-1] for row in seen["rows"]] == ["resample"]
    written = tmp_path / "docs/analyses/registry-coverage-ablations.jsonl"
    assert [json.loads(ln)["layer"] for ln in written.read_text().splitlines()] == [0]
    assert not (tmp_path / "docs/analyses/registry-coverage.jsonl").exists()
    # Mean ablation with no --out goes to the site's file.
    assert runner.invoke(cli, args[:-2]).exit_code == 0
    assert (tmp_path / "docs/analyses/registry-coverage.jsonl").exists()


def test_loop_local_wiki_files_and_local_iteration(tmp_path, monkeypatch):
    from openinterpretability.loops import experiment_loop as el

    wiki = tmp_path / "wiki"
    (wiki / "exp").mkdir(parents=True)
    (wiki / "empty_dir").mkdir()
    pre = wiki / "exp" / "old.json"
    pre.write_text("{}")
    monkeypatch.setattr(el, "DEFAULT_WIKI_DIR", wiki)

    assert loop_local.wiki_files() == {pre}

    # Unknown slug raises LoopError with exact message.
    plan = SimpleNamespace(choice=SimpleNamespace(kind="neuron", model="m/1"))
    opts_none = SimpleNamespace(corpus=None, proposer="p1", reviewer="r1")
    monkeypatch.setattr(el, "draw", lambda o, pn, cl: plan)
    monkeypatch.setattr(el, "draw_slug", lambda ch: None if ch is plan.choice else "wrong")
    with pytest.raises(el.LoopError, match="^the unit of a neuron draw on m/1 is unknown$"):
        loop_local.local_iteration(opts_none, "plan_fn", ["c"])

    # Full happy path with default corpus (None -> corpus.jsonl) and new files added.
    seen_draw, seen_steps, seen_run, said, seen_verdict = [], [], [], [], []
    monkeypatch.setattr(el, "draw", lambda o, pn, cl: seen_draw.append((o, pn, cl)) or plan)
    monkeypatch.setattr(el, "draw_slug", lambda ch: "L0-N1" if ch is plan.choice else "wrong")
    monkeypatch.setattr(
        el,
        "steps",
        lambda p, c, prop, rev, *, weekly_corpus=False: (
            seen_steps.append((p, c, prop, rev, weekly_corpus)) or ["claim", "w1", "w2", "post"]
        ),
    )
    monkeypatch.setattr(el, "say", lambda msg: said.append(msg))
    monkeypatch.setattr(el, "claim_key", lambda s: f"key:{s}")

    added_md = wiki / "exp" / "b.md"
    added_json = wiki / "exp" / "a.json"
    other_json = wiki / "other" / "z.json"

    def fake_run(work):
        seen_run.append(work)
        other_json.parent.mkdir(parents=True, exist_ok=True)
        other_json.write_text("{}")
        added_md.write_text("note")
        added_json.write_text("{}")

    monkeypatch.setattr(el, "run_steps", fake_run)

    def fake_verdict(kind, key, new_fn):
        seen_verdict.append((kind, key, new_fn(wiki / "exp"), new_fn(wiki / "other")))
        return ("VERIFIED", None)

    monkeypatch.setattr(el, "verdict_of", fake_verdict)

    res = loop_local.local_iteration(opts_none, "plan_fn", ["c"])
    assert seen_draw == [(opts_none, "plan_fn", ["c"])]
    assert seen_steps == [(plan, "corpus.jsonl", "p1", "r1", True)]
    assert seen_run == [["w1", "w2"]]
    assert seen_verdict == [("neuron", "key:L0-N1", [added_json, added_md], [other_json])]
    assert said == [
        "drew neuron L0-N1 on m/1, locally",
        f"kept locally: {added_json}",
    ]
    assert res == el.Result("L0-N1", "VERIFIED", record=str(added_json))

    # Explicit corpus and no .json written -> record is None.
    seen_steps.clear()
    said.clear()
    monkeypatch.setattr(el, "run_steps", lambda work: (wiki / "exp" / "only.md").write_text("x"))
    opts_custom = SimpleNamespace(corpus="mine.jsonl", proposer="p2", reviewer="r2")
    res2 = loop_local.local_iteration(opts_custom, "plan_fn", [])
    assert seen_steps == [(plan, "mine.jsonl", "p2", "r2", False)]
    assert said == ["drew neuron L0-N1 on m/1, locally", "kept locally: None"]
    assert res2 == el.Result("L0-N1", "VERIFIED", record=None)


def test_neuronpedia_baseline_reading_helpers_and_report(monkeypatch):
    assert neuronpedia_baseline.CREDIT == "Neuronpedia"
    assert neuronpedia_baseline.reading("gpt-4o") == "Neuronpedia, gpt-4o"
    assert neuronpedia_baseline.reading(None) == "no Neuronpedia explanation"
    assert neuronpedia_baseline.reading("") == "no Neuronpedia explanation"

    assert neuronpedia_baseline._cell("a\n  b|c<d>") == "a b\\|c&lt;d>"

    common = {"selection": "s", "dev": False, "agent_explanation": "a", "judge_model": "j"}
    r1 = BaselineRow(
        **common,
        experiment_id="e2",
        model="m",
        slug="L1/F2",
        status="VERIFIED",
        reading="Neuronpedia, gpt-4o",
        agent={"detection": 0.8, "fuzzing": 0.0, "embedding": None},
        baseline={"detection": 0.5, "fuzzing": 0.0, "embedding": 0.4},
        baseline_explanation="line1\n  a|b<c>",
        baseline_judge_model="judge-a",
    )
    r2 = BaselineRow(
        **common,
        experiment_id="e1",
        model="m",
        slug="L1/F2",
        status="REFUTED",
        reading="Neuronpedia, claude-3",
        agent={"detection": 0.6, "fuzzing": 0.2, "embedding": 0.3},
        baseline={"detection": None, "fuzzing": 0.1, "embedding": 0.9},
        baseline_explanation="plain text",
        baseline_judge_model="judge-a",
    )
    r3 = BaselineRow(
        **common,
        experiment_id="e3",
        model="m",
        slug="L0/F1",
        status="INCONCLUSIVE",
        reading="no Neuronpedia explanation",
        agent={"detection": 0.7, "fuzzing": 0.3, "embedding": 0.2},
        baseline={"detection": None, "fuzzing": None, "embedding": None},
        baseline_explanation=None,
        baseline_judge_model=None,
    )

    assert neuronpedia_baseline._pair(r1, "detection") == "0.80 → 0.50"
    assert neuronpedia_baseline._pair(r1, "fuzzing") == "0.00 → 0.00"
    assert neuronpedia_baseline._pair(r1, "embedding") == "—"
    assert neuronpedia_baseline._pair(r2, "detection") == "—"

    captured = []
    monkeypatch.setattr(
        neuronpedia_baseline,
        "paired_report",
        lambda rows, **kw: captured.append((rows, kw)) or "REPORT",
    )

    out = neuronpedia_baseline.report([r1, r2, r3], {"L1/F2": "https://np/f2"})
    assert out == "REPORT"
    rows_arg, kw = captured[0]
    assert rows_arg == [r1, r2, r3]
    assert kw["title"] == "Neuronpedia explanations as a blind proposer baseline"
    assert kw["generated_by"] == "`open-interpretability neuronpedia-baseline`"
    assert (
        kw["method"]
        == "`openinterpretability/benchmarks/neuronpedia_baseline.py` and docs/PROTOCOL.md §4"
    )
    assert kw["intro"] == (
        "Explanations from [Neuronpedia](https://www.neuronpedia.org), credited to the "
        "model that wrote them (gpt-4o on 1 experiments, claude-3 on 1 experiments). "
        "The rule, fixed before scoring: each latent's first machine-written explanation, "
        "word for word. Human-written ones are left out. Neuronpedia has one for "
        "1 of the 2 audited latents it hosts. Each is scored on the "
        "same held-out windows as the agent's explanation. Detection and fuzzing pair only "
        "experiments whose agent explanation was judged by the same model as the "
        "baseline's (2 of 3). Embedding uses the record's own encoder. "
        "The sign test counts experiments, and a unit with several experiments counts "
        "more than once."
    )
    assert kw["after"] == [
        "Per experiment, agent → Neuronpedia on each metric (— where unpaired). The "
        "agent's explanation is on the unit's page.",
        "",
        "| Unit | Status | Neuronpedia's explanation | Detection | Fuzzing | Embedding |",
        "| --- | --- | --- | --- | --- | --- |",
        "| L0/F1 | INCONCLUSIVE | — | — | — | — |",
        "| [L1/F2](https://np/f2) | REFUTED | plain text | — | 0.20 → 0.10 | 0.30 → 0.90 |",
        "| [L1/F2](https://np/f2) | VERIFIED | line1 a\\|b&lt;c> | 0.80 → 0.50 | 0.00 → 0.00 | — |",
    ]

    # Empty explanations -> credits falls back to "none".
    captured.clear()
    neuronpedia_baseline.report([r3], {})
    assert "(none)." in captured[0][1]["intro"]


def test_explain_reuse_href(monkeypatch):
    from openinterpretability.builder import hrefs
    from openinterpretability.core import identifiers, project
    from openinterpretability.explain.running import explain_reuse

    seen_slug, seen_href = [], []
    monkeypatch.setattr(identifiers, "model_slug", lambda m: seen_slug.append(m) or f"slug:{m}")
    monkeypatch.setattr(
        hrefs,
        "explanation_href",
        lambda ms, pid, rid: seen_href.append((ms, pid, rid)) or f"/{ms}/{pid}/{rid}",
    )
    monkeypatch.setattr(project, "project_links", lambda: {"site_url": "https://ex.org"})
    rec = SimpleNamespace(model_name="org/mod", prompt_id="p1", id="e9")
    assert explain_reuse.href(rec) == "https://ex.org/slug:org/mod/p1/e9"
    assert seen_slug == ["org/mod"]
    assert seen_href == [("slug:org/mod", "p1", "e9")]

    # look_first: writes=False returns Reuse("run"); target=None passes TARGET.
    from openinterpretability.core.records import explanation_records as er
    from openinterpretability.explain import explain_plan

    assert explain_reuse.look_first(Path("w"), "m", "p", 0, None, "short", False) == (
        explain_reuse.Reuse("run")
    )
    seen_dec = []
    monkeypatch.setattr(
        explain_reuse,
        "decide",
        lambda w, m, p, pos, t, lv: (
            seen_dec.append((w, m, p, pos, t, lv)) or explain_reuse.Reuse("run")
        ),
    )
    explain_reuse.look_first(Path("w"), "m", "p", 0, None, "short", True)
    assert seen_dec[-1] == (Path("w"), "m", "p", 0, explain_plan.TARGET, "short")

    # decide: older records (no coverage_detail vs no inputs), prompt_coverage=None, done, level.
    monkeypatch.undo()
    monkeypatch.setattr(explain_reuse, "href", lambda r: f"https://u/{r.id}")
    lv0, lv1, lv2 = er.LEVELS[0], er.LEVELS[1], er.LEVELS[-1]
    r_no_cd = SimpleNamespace(
        id="old1",
        coverage_detail=None,
        inputs={"x": 1},
        prompt_coverage=0.9,
        level=lv0,
        written="2026-01-01",
    )
    r_no_in = SimpleNamespace(
        id="old2",
        coverage_detail={"k": 1},
        inputs=None,
        prompt_coverage=0.9,
        level=lv0,
        written="2026-01-01",
    )
    r_none_cov = SimpleNamespace(
        id="cur0",
        coverage_detail={"k": 1},
        inputs={"x": 1},
        prompt_coverage=None,
        level=lv0,
        written="2026-01-01",
    )
    r_done = SimpleNamespace(
        id="cur1",
        coverage_detail={"k": 1},
        inputs={"x": 1},
        prompt_coverage=0.8,
        level=lv1,
        written="2026-01-01",
    )

    monkeypatch.setattr(er, "prompt_records", lambda *a: [r_no_cd])
    res_cd = explain_reuse.decide(Path("w"), "m", "p", 0, 0.5, lv0)
    assert res_cd == explain_reuse.Reuse(
        "run",
        "old1",
        "Builds on https://u/old1, which was measured before the matched random baseline (#4777), "
        "so it is measured again.",
    )

    monkeypatch.setattr(er, "prompt_records", lambda *a: [r_no_in])
    res_in = explain_reuse.decide(Path("w"), "m", "p", 0, 0.5, lv0)
    assert res_in == explain_reuse.Reuse(
        "run",
        "old2",
        "Builds on https://u/old2, which was written before explanation records stored their "
        "inputs (#4793), so it is measured again.",
    )

    monkeypatch.setattr(er, "prompt_records", lambda *a: [r_done])
    res_done = explain_reuse.decide(Path("w"), "m", "p", 0, 0.5, lv0)
    assert res_done == explain_reuse.Reuse(
        "done",
        "cur1",
        f"Already explained: https://u/cur1 reached 80.0% coverage, at the {lv1} level, "
        "so nothing runs for the 50% target.",
    )

    res_lvl = explain_reuse.decide(Path("w"), "m", "p", 0, 0.5, lv2)
    assert res_lvl == explain_reuse.Reuse(
        "level",
        "cur1",
        f"Reuses https://u/cur1 reached 80.0% coverage, at the {lv1} level. No experiments run; "
        f"this only adds the {lv2} level.",
    )

    monkeypatch.setattr(er, "prompt_records", lambda *a: [r_none_cov])
    monkeypatch.setattr(er, "best", lambda recs: recs[0] if recs else None)
    res_nc = explain_reuse.decide(Path("w"), "m", "p", 0, 0.5, lv0)
    assert (
        res_nc.action == "run" and res_nc.previous == "cur0" and "0.0% coverage" in res_nc.message
    )


def test_cli_query_plain_control_chars_and_none():
    from openinterpretability.cli import cli_query

    assert cli_query.plain(None) == ""
    assert cli_query.plain("") == ""
    assert cli_query.plain("a\tb\nc\rd\x00\x1bX") == "a b c d\\x00\\x1bX"


def test_circuit_review_default_seed_max_members_and_utc(monkeypatch):
    from openinterpretability import circuit_review
    from openinterpretability.core.records.circuit_records import (
        CircuitHypothesis,
        CircuitPolicy,
        CircuitProbes,
        CircuitTask,
        PromptPair,
    )
    from openinterpretability.harness import circuit_measures as cm

    pair = PromptPair(clean="a b", corrupted="c d", good="e", bad="f")
    task = CircuitTask(name="t1", description="d", pairs=[pair])
    neg_task = CircuitTask(name="neg1", description="nd", pairs=[pair])
    policy = CircuitPolicy(null_sets=4)

    class _Tok:
        def encode(self, s):
            return [ord(ch) for ch in s.split()]

    runner = SimpleNamespace(tokenizer=_Tok())

    def make_hyp(n_members):
        return CircuitHypothesis(
            model_name="m",
            circuit_id="C1",
            task=task,
            members=[f"L0/H{i}" for i in range(n_members)],
            cluster_members=["L0/H0"],
            explanation="exp",
            roles={"L0/H0": "r"},
            submitting_agent_model="agent",
        )

    probes = CircuitProbes(holdouts=[pair], negative_tasks=[neg_task], reviewer_agent_model="rev")
    seen_null, seen_measures = [], []
    monkeypatch.setattr(cm, "task_means", lambda r, pt: ("means", len(pt.clean)))

    def fake_measures(r, pt, means, members):
        seen_measures.append((len(members), means))
        return {"faithfulness": 0.9, "necessity": 0.8}

    monkeypatch.setattr(cm, "measures", fake_measures)
    monkeypatch.setattr(
        cm,
        "null_necessity",
        lambda r, h, m, mems, nsets, seed: seen_null.append((len(mems), nsets, seed)) or [0.1],
    )
    monkeypatch.setattr(circuit_review, "decide", lambda meas, pol: ("VERIFIED", {"g": True}))

    # Exactly MAX_MEMBERS_MEASURED (50) measures each member, with default seed=0 and UTC timestamp.
    rec50 = circuit_review.review(runner, make_hyp(50), probes, policy)
    assert seen_null == [(50, 4, 0)]
    assert rec50.verdict.timestamp.tzinfo is UTC
    assert len(rec50.verdict.measures.member_necessities) == 50
    assert rec50.verdict.measures.negative_necessities == {"neg1": 0.8}

    # 51 members skips per-member necessities.
    rec51 = circuit_review.review(runner, make_hyp(51), probes, policy, seed=9)
    assert seen_null[-1] == (51, 4, 9)
    assert rec51.verdict.measures.member_necessities == {}


def test_takedown_checks_duplicates_append_only_and_signers(tmp_path, monkeypatch):
    from openinterpretability.checking import takedown_checks as tc

    wiki = tmp_path / "wiki"
    td_path = wiki / "takedowns.jsonl"
    td_path.parent.mkdir(parents=True)
    td_path.write_text("line1\nline2\n")
    signers_path = tmp_path / "signers"
    signers_path.write_text("key")

    problems = []
    report = SimpleNamespace(add=lambda p, msg: problems.append((p, msg)))

    monkeypatch.setattr(tc, "path_of", lambda w: td_path)
    monkeypatch.setattr(
        tc,
        "parse_takedowns",
        lambda txt: [SimpleNamespace(id=i) for i in ("b", "a", "b", "a", "c")],
    )
    seen_changed = []
    monkeypatch.setattr(
        tc, "changed_file", lambda p, b, ch: seen_changed.append((p, b, ch)) or True
    )
    seen_run, seen_sig, seen_allow = [], [], []

    def fake_run(cmd, **kw):
        seen_run.append((cmd, kw))
        return SimpleNamespace(returncode=0, stdout="line1\nchanged\n")

    monkeypatch.setattr(tc.subprocess, "run", fake_run)
    monkeypatch.setattr(
        tc,
        "allowed_signers_text",
        lambda a, b: seen_allow.append((a, b)) or "SIGNERS",
    )
    monkeypatch.setattr(
        tc,
        "check_signature",
        lambda p, r, s, c, w: seen_sig.append((p, r, s, c, w)),
    )

    tc.check_takedowns(wiki, report, "origin/main", [("M", td_path)], signers_path)
    assert seen_changed == [(td_path, "origin/main", [("M", td_path)])]
    assert problems == [
        (td_path, "takedown id 'a' is used more than once"),
        (td_path, "takedown id 'b' is used more than once"),
        (td_path, "the takedown file is append-only: add lines at the end, change none"),
    ]
    assert seen_run == [
        (
            ["git", "show", f"origin/main:{td_path.as_posix()}"],
            {"capture_output": True, "text": True},
        )
    ]
    assert seen_allow == [(signers_path, "origin/main")]
    assert seen_sig == [(td_path, report, "SIGNERS", True, "takedown file")]

    # base_ref with changed=False, or base_ref=None with changed=True -> git show not called.
    seen_run.clear()
    monkeypatch.setattr(tc, "changed_file", lambda p, b, ch: False)
    tc.check_takedowns(wiki, report, "origin/main", [], signers_path)
    assert seen_run == []
    monkeypatch.setattr(tc, "changed_file", lambda p, b, ch: True)
    tc.check_takedowns(wiki, report, None, [("M", td_path)], signers_path)
    assert seen_run == []

    # Non-zero git show returncode (new file on branch) does not flag append-only violation.
    problems.clear()
    monkeypatch.setattr(
        tc.subprocess, "run", lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="other")
    )
    tc.check_takedowns(wiki, report, "origin/main", [("A", td_path)], signers_path)
    assert not any("append-only" in msg for _, msg in problems)


def test_until_verified_decide_next_turn_and_rule(tmp_path, monkeypatch):
    import random

    from openinterpretability.planning import planner
    from openinterpretability.planning import until_verified as uv

    # decide: default forced=None, exact seeded formula, and < 0.25 boundary.
    for seed in range(20):
        expected = random.Random(seed * 1_000_003 + 4485).random() < 0.25
        assert uv.decide(seed) is expected

    class _FakeRng:
        def __init__(self, val):
            self.val = val

        def random(self):
            return self.val

    monkeypatch.setattr(uv.random, "Random", lambda s: _FakeRng(0.25))
    assert uv.decide(0) is False
    monkeypatch.setattr(uv.random, "Random", lambda s: _FakeRng(0.2499))
    assert uv.decide(0) is True
    assert uv.decide(0, forced=False) is False
    assert uv.decide(0, forced=True) is True

    # rule: explicit slug, None, and empty string.
    assert uv.rule("L0/N1", 3) == (
        "Until verified: after the post step, read the verdict. If it is VERIFIED or STOPPED, "
        "or this was turn 3, land the PR. Otherwise run "
        "`uv run open-interpretability next --continue L0/N1` and follow its steps on this "
        "same branch and PR, then read the verdict again."
    )
    assert "`uv run open-interpretability next --continue <SLUG>`" in uv.rule(None, 2)
    assert "turn 2," in uv.rule(None, 2)
    assert "`uv run open-interpretability next --continue <SLUG>`" in uv.rule("", 4)

    # next_turn: unknown slug, no superseding candidates, and highest-weight superseding pick.
    st = SimpleNamespace(name="st")
    seen_cands = []
    monkeypatch.setattr(planner, "load_states", lambda w: {"a": st, "b": SimpleNamespace()})
    assert uv.next_turn("missing", tmp_path) is None

    c_non = SimpleNamespace(kind="explore", weight=99.0)
    c_low = SimpleNamespace(kind="revise", weight=1.0)
    c_high = SimpleNamespace(kind="new_hypothesis", weight=5.0)
    monkeypatch.setattr(
        planner,
        "candidates_for",
        lambda state, all_s, claims, now: seen_cands.append((state, all_s, claims, now)) or [c_non],
    )
    assert uv.next_turn("a", tmp_path) is None

    seen_cands.clear()
    monkeypatch.setattr(
        planner,
        "candidates_for",
        lambda state, all_s, claims, now: (
            seen_cands.append((state, all_s, claims, now)) or [c_non, c_low, c_high]
        ),
    )
    plan = uv.next_turn("a", tmp_path)
    assert seen_cands[0][0] is st
    assert seen_cands[0][1] == {"a", "b"}
    assert seen_cands[0][2] == ()
    assert seen_cands[0][3].tzinfo is UTC
    assert plan == planner.Plan(seed=0, choice=c_high, explored=False, candidates=[c_low, c_high])


def test_mcp_server_query_registry_and_server_annotations(monkeypatch):
    from openinterpretability import mcp_server

    seen = []
    monkeypatch.setattr(
        mcp_server,
        "search",
        lambda src, **kw: seen.append((src, kw)) or [{"ok": 1}],
    )
    assert mcp_server.query_registry() == [{"ok": 1}]
    assert seen[-1] == (
        None,
        {
            "model": None,
            "layer": None,
            "kind": None,
            "status": None,
            "text": None,
            "token": None,
            "all_records": False,
            "limit": 20,
        },
    )
    assert mcp_server.query_registry(
        model="m",
        layer=3,
        kind="k",
        status="VERIFIED",
        text="t",
        token="tok",
        all_records=True,
        limit=5,
    ) == [{"ok": 1}]
    assert seen[-1] == (
        None,
        {
            "model": "m",
            "layer": 3,
            "kind": "k",
            "status": "VERIFIED",
            "text": "t",
            "token": "tok",
            "all_records": True,
            "limit": 5,
        },
    )

    app = mcp_server.server()
    assert app.name == "open-interpretability"
    assert app.instructions == "Search the Open Interpretability registry."
    tools = app._tool_manager.list_tools()
    assert len(tools) == 1
    tool = tools[0]
    assert tool.name == "query_registry"
    assert tool.fn is mcp_server.query_registry
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.open_world_hint is True


def test_explain_stopped_inverse_experiments():
    from openinterpretability.answers import inverse_claims
    from openinterpretability.explain import explain_stopped

    rows = [
        {"target": "L0H0", "unit": (0, 0, "head"), "reason": "default_on", "gain": 0.9},
        {"target": "L0N1+", "unit": (0, 1, "positive"), "reason": "dead", "gain": 0.8},
        *[
            {
                "target": f"L{i}N{i + 1}+",
                "unit": (i, i + 1, "positive"),
                "reason": "default_on",
                "gain": 0.5 - i * 0.01,
            }
            for i in range(inverse_claims.INVERSE_CAP + 2)
        ],
    ]
    res_default = explain_stopped.inverse_experiments(rows, "m/1")
    assert len(res_default) == inverse_claims.INVERSE_CAP
    assert res_default[0]["command"] == (
        "open-interpretability audit --model m/1 --layer 0 --neuron 1 --pole positive "
        "--inverse --selection attribution --evidence-out exchange/<id>/ev.json"
    )
    res_cap = explain_stopped.inverse_experiments(rows, "m/1", cap=1)
    assert len(res_cap) == 1 and res_cap[0]["target"] == "L0N1+"


def test_loop_pending_keep_defaults_and_subprocess_kwargs(tmp_path, monkeypatch):
    from openinterpretability.loops import loop_pending

    f = tmp_path / "wiki" / "r.json"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"{}")
    monkeypatch.chdir(tmp_path)

    seen = []

    def fake_run(cmd, **kw):
        seen.append((cmd, kw))
        return SimpleNamespace(stdout="wiki/r.json\n")

    monkeypatch.setattr(loop_pending.subprocess, "run", fake_run)
    pending = loop_pending.PendingRecords()
    assert pending.keep() == ["wiki/r.json"]
    assert pending.files == {"wiki/r.json": b"{}"}
    assert seen == [
        (
            [
                "git",
                "diff",
                "--name-only",
                "--diff-filter=A",
                "origin/main...HEAD",
                "--",
                f"{loop_pending.DEFAULT_WIKI_DIR}/",
            ],
            {"capture_output": True, "text": True, "check": True},
        )
    ]


def test_verdict_regression_recompute_and_drift(monkeypatch):
    from openinterpretability.core.schemas import PROTOCOL_VERSION
    from openinterpretability.reproduction import verdict_regression as vr

    # Missing verdict / metrics / policy returns None.
    assert vr.recompute(SimpleNamespace(verdict=None)) is None
    assert vr.recompute(SimpleNamespace(verdict=SimpleNamespace(metrics=None, policy="p"))) is None
    assert vr.recompute(SimpleNamespace(verdict=SimpleNamespace(metrics="m", policy=None))) is None
    assert vr.verdict_drift(SimpleNamespace(verdict=None)) is None
    assert vr.verdict_drift(SimpleNamespace(verdict=SimpleNamespace(policy=None))) is None
    assert (
        vr.verdict_drift(
            SimpleNamespace(
                verdict=SimpleNamespace(
                    policy=SimpleNamespace(protocol_version="0.0"), metrics=None
                )
            )
        )
        is None
    )
    assert (
        vr.verdict_drift(
            SimpleNamespace(
                verdict=SimpleNamespace(
                    policy=SimpleNamespace(protocol_version=PROTOCOL_VERSION), metrics=None
                )
            )
        )
        is None
    )

    seen_rm, seen_dec = [], []

    def fake_rm(results, policy, **kw):
        seen_rm.append((results, policy, kw))
        return SimpleNamespace(gates={"b": False, "c": True}, balanced_accuracy=0.6)

    def fake_dec(metrics, policy):
        seen_dec.append((metrics, policy))
        return "REJECTED"

    monkeypatch.setattr(vr, "review_metrics", fake_rm)
    monkeypatch.setattr(vr, "decide", fake_dec)

    def make_rec(cb, cba, claim, gates, bal=0.8, status="VERIFIED"):
        return SimpleNamespace(
            submission=SimpleNamespace(claim=claim),
            verdict=SimpleNamespace(
                status=status,
                adversarial_test_results=["r1"],
                policy=SimpleNamespace(protocol_version=PROTOCOL_VERSION),
                metrics=SimpleNamespace(
                    confound_baseline=cb,
                    confound_baseline_accuracy=cba,
                    independent_review=True,
                    active_share=0.2,
                    first_token_floor=True,
                    gates=gates,
                    balanced_accuracy=bal,
                ),
            ),
        )

    # Partial confound baseline -> baseline=None; non-inverse -> inverse=False.
    vr.recompute(make_rec("b", None, "direct", {}))
    assert seen_rm[-1][2] == {
        "independent": True,
        "baseline": None,
        "active_share": 0.2,
        "first_token_floor": True,
        "inverse": False,
    }
    vr.recompute(make_rec(None, 0.5, "inverse", {}))
    assert seen_rm[-1][2]["baseline"] is None and seen_rm[-1][2]["inverse"] is True

    # Both confound fields set -> baseline tuple; drift reports status, sorted gate union, bal acc.
    rec = make_rec("tok", 0.55, "inverse", {"a": True, "b": True})
    msg = vr.verdict_drift(rec)
    assert seen_rm[-1][2]["baseline"] == ("tok", 0.55)
    assert seen_dec[-1][1] is rec.verdict.policy
    assert msg == (
        "the current code gives this record a different verdict from its stored results ("
        "status VERIFIED -> REJECTED; gates a, b, c; balanced accuracy 0.8 -> 0.6"
        "). Fix the regression, or bump PROTOCOL_VERSION if the rule changed on purpose."
    )

    # Matching recomputation returns None.
    same = make_rec(None, None, "direct", {"b": False, "c": True}, bal=0.6, status="REJECTED")
    assert vr.verdict_drift(same) is None


def test_planner_heads_draws_and_boundary(tmp_path, monkeypatch):
    import random

    from openinterpretability.planning import planner
    from openinterpretability.planning import planner_heads as ph

    # Exact XOR salt and boundary < share.
    for seed in range(20):
        expected = random.Random(seed ^ 0x4EAD).random() < 0.3
        assert ph.is_head_draw(seed, 0.3) is expected

    class _Rng:
        def __init__(self, v):
            self.v = v

        def random(self):
            return self.v

    monkeypatch.setattr(ph.random, "Random", lambda s: _Rng(0.25))
    assert ph.is_head_draw(1, 0.25) is False
    monkeypatch.setattr(ph.random, "Random", lambda s: _Rng(0.249))
    assert ph.is_head_draw(1, 0.25) is True

    # head_draw: exact Candidate fields.
    monkeypatch.setattr(ph, "head_share", lambda p: 0.2)
    monkeypatch.setattr(ph, "is_head_draw", lambda s, sh: True)
    hc = ph.head_draw("m/1", 7, tmp_path / "pyproject.toml", 64)
    expected_cmd = (
        "open-interpretability audit --model m/1 --random --seed 7 --unit head --window-tokens 64"
    )
    assert hc == planner.Candidate(
        kind="explore",
        model="m/1",
        weight=0.0,
        rationale=(
            "uniformly random attention head (unbiased among heads); heads get 20% of explore "
            "draws ([tool.openinterpretability] head_share)"
        ),
        commands=[expected_cmd],
        skills=["attention-head-audit"],
        audit=planner._audit_options([expected_cmd]),
    )

    # neuron_draw: without chance and with chance.
    nc1 = ph.neuron_draw("m/1", 7, None, None, "equal")
    cmd1 = "open-interpretability audit --model m/1 --random --seed 7"
    assert nc1 == planner.Candidate(
        kind="explore",
        model="m/1",
        weight=0.0,
        rationale="uniformly random new neuron (unbiased; counts towards registry statistics)",
        commands=[cmd1],
        skills=planner.SKILLS["explore"],
        audit=planner._audit_options([cmd1]),
    )
    nc2 = ph.neuron_draw("m/1", 7, 128, 0.25, "weight")
    cmd2 = "open-interpretability audit --model m/1 --random --seed 7 --window-tokens 128"
    assert nc2 == planner.Candidate(
        kind="explore",
        model="m/1",
        weight=0.0,
        rationale=(
            "uniformly random new neuron (unbiased; counts towards registry statistics); "
            "m/1 drawn with probability 25% by weight"
        ),
        commands=[cmd2],
        skills=planner.SKILLS["explore"],
        audit=planner._audit_options([cmd2]),
    )


def test_planner_effects_weighted_pole_and_effect_draw(tmp_path, monkeypatch):
    from openinterpretability.planning import planner
    from openinterpretability.planning import planner_effects as pe

    rows = [
        {"layer": 0, "neuron": 1, "pole": "positive", "effect": 0.0},
        {"layer": 0, "neuron": 2, "pole": "positive", "effect": -0.5},
        {"layer": 0, "neuron": 3, "pole": "positive", "effect": 0.4},
        {"layer": 0, "neuron": 4, "pole": "negative", "effect": 0.8},
        {"layer": 1, "neuron": 5, "pole": "positive", "effect": 1.5},
    ]
    slug3 = pe.unit_slug("m/1", rows[2])
    slug4 = pe.unit_slug("m/1", rows[3])
    taken = {slug3, planner.claim_key(slug4)}

    seen_choices = []

    class _StubRng:
        def __init__(self, r):
            self.r = r

        def random(self):
            return self.r

        def choices(self, pop, weights, k):
            seen_choices.append((pop, weights, k))
            return [pop[0]]

    picked = pe.weighted_pole(_StubRng(0.0), "m/1", rows, taken)
    assert picked == rows[4]
    assert seen_choices == [([rows[4]], [1.5], 1)]

    # effect_draw: boundary at >= share, plus full Candidate with and without window.
    pyp = tmp_path / "pyproject.toml"
    pyp.write_text("[tool.openinterpretability]\neffect_share = 0.3\n")
    tbl = pe.table_path(tmp_path, "m/1")
    tbl.parent.mkdir(parents=True)
    tbl.write_text(json.dumps({"poles": [rows[4]]}))

    assert pe.effect_draw(_StubRng(0.3), "m/1", pyp, set(), 64) is None
    cand = pe.effect_draw(_StubRng(0.29), "m/1", pyp, set(), 64)
    cmd = (
        "open-interpretability audit --model m/1 --layer 1 --neuron 5 --pole positive "
        "--selection attribution --window-tokens 64"
    )
    assert cand == planner.Candidate(
        kind="explore",
        model="m/1",
        weight=0.0,
        rationale=(
            "new pole drawn by its estimated loss effect (1.50e+00); "
            "selection attribution, so it doesn't count towards registry statistics"
        ),
        commands=[cmd],
        slug=pe.unit_slug("m/1", rows[4]),
        skills=planner.SKILLS["explore"],
        layer=1,
        audit=planner._audit_options([cmd]),
    )
    cand_nw = pe.effect_draw(_StubRng(0.1), "m/1", pyp, set(), None)
    assert cand_nw.commands[0] == (
        "open-interpretability audit --model m/1 --layer 1 --neuron 5 --pole positive "
        "--selection attribution"
    )


def test_explain_land_branch_pr_body_and_land_record(tmp_path, monkeypatch):
    from openinterpretability.explain.running import explain_land as el
    from openinterpretability.loops import experiment_loop

    class _FakeDT:
        seen = []

        @classmethod
        def now(cls, tz=None):
            cls.seen.append(tz)
            return datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)

    monkeypatch.setattr(el, "datetime", _FakeDT)
    rec = SimpleNamespace(
        model_name="org/m",
        prompt_id="pid1",
        answer=" Paris",
        prompt="France capital",
        explained_share=0.75,
        prompt_coverage=0.8,
        random_coverage=None,
        run=SimpleNamespace(
            share_before=0.2,
            share_after=0.75,
            stopped="target reached",
            landed=["https://pr/1"],
            left_open=["https://pr/2"],
            pending=["wiki/p.json"],
            local=["wiki/l.json"],
        ),
        model_dump_json=lambda indent=None: json.dumps({"ok": True}, indent=indent),
    )
    assert el.branch_name(rec) == "explanation/org--m-pid1-20260102T030405Z"
    assert _FakeDT.seen == [UTC]

    body = el.pr_body(rec)
    assert body == "\n".join(
        [
            "An explanation of org/m's answer ' Paris' to:",
            "",
            "> France capital",
            "",
            "- **Explained share:** 75.0% of the answer's attribution "
            "is in VERIFIED units, or in units of VERIFIED superpositions and circuits.",
            "- **Prompt coverage:** 80.0%, against — for random units of the same count.",
            "- **The run:** from 20.0% to 75.0%. It stopped because target reached.",
            "  - landed: https://pr/1",
            "  - left open: https://pr/2",
            "  - pending, counted before it merges: wiki/p.json",
            "  - shared from a local run: wiki/l.json",
            "",
            "Written by `open-interpretability explain --record` (#4475).",
        ]
    )
    rec.random_coverage = 0.25
    assert "against 25.0% for random units of the same count." in el.pr_body(rec)

    # land_record: verify git/gh commands, written JSON, check, say, land (#4518).
    from openinterpretability.loops import git_fetch

    wt = tmp_path
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(git_fetch, "fetch_main_or_raise", lambda *a: calls.append(("fetch",)))
    monkeypatch.setattr(
        experiment_loop,
        "sh",
        lambda cmd: calls.append(("sh", cmd)) or ("main" if "--abbrev-ref" in cmd else ""),
    )
    monkeypatch.setattr(
        experiment_loop, "openinterpretability", lambda args: calls.append(("oi", args))
    )
    monkeypatch.setattr(experiment_loop, "pr_url", lambda: "https://pr/99")
    monkeypatch.setattr(experiment_loop, "say", lambda msg: calls.append(("say", msg)))
    monkeypatch.setattr(experiment_loop, "land", lambda u: calls.append(("land", u)) or True)
    monkeypatch.setattr(el, "record_path", lambda w, r: w / "exp" / "r.json")

    res = el.land_record(rec)
    assert res == ("https://pr/99", True)
    # Second call when parent directory already exists exercises exist_ok=True.
    assert el.land_record(rec) == ("https://pr/99", True)
    written = wt / el.DEFAULT_WIKI_DIR / "exp" / "r.json"
    assert written.read_text() == json.dumps({"ok": True}, indent=1) + "\n"
    branch = "explanation/org--m-pid1-20260102T030405Z"
    title = "Explanation: org/m · pid1"
    expected_path = str(el.DEFAULT_WIKI_DIR / "exp" / "r.json")
    expected_one = [
        ("sh", ["git", "status", "--porcelain", "--untracked-files=no"]),
        ("sh", ["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        ("fetch",),
        ("sh", ["git", "switch", "--quiet", "-c", branch, "origin/main"]),
        ("oi", ["check", "--base-ref", "origin/main"]),
        ("sh", ["git", "add", expected_path]),
        ("sh", ["git", "commit", "--quiet", "-m", title]),
        ("sh", ["git", "push", "--quiet", "-u", "origin", branch]),
        ("sh", ["gh", "pr", "create", "--title", title, "--body", el.pr_body(rec)]),
        ("say", "explanation PR: https://pr/99"),
        ("land", "https://pr/99"),
        ("sh", ["git", "switch", "--quiet", "main"]),
    ]
    assert calls == expected_one * 2


def test_revision_attempt_and_probe_line():
    from openinterpretability.loops import revision

    # _probe_line
    p1 = SimpleNamespace(kind="hard_negative", expected_active=True, activation=1.234, prompt="hi")
    p2 = SimpleNamespace(
        kind="positive_holdout", expected_active=False, activation=None, prompt="lo"
    )
    assert revision._probe_line(p1) == "- hard negative, predicted active, activation 1.23: 'hi'"
    assert (
        revision._probe_line(p2) == "- positive holdout, predicted inactive, activation n/a: 'lo'"
    )

    # _attempt: no metrics + no wrong probes vs failed gates + > MAX_WRONG wrong probes.
    def make_rec(expl, status, gates, probes, sup=None):
        metrics = None if gates is None else SimpleNamespace(gates=gates)
        return SimpleNamespace(
            submission=SimpleNamespace(
                natural_language_explanation=expl,
                supersedes=sup,
                identifier=SimpleNamespace(slug="m/L0/N1-positive"),
            ),
            verdict=SimpleNamespace(
                status=status, metrics=metrics, adversarial_test_results=probes
            ),
        )

    r_clean = make_rec("old hyp", "REJECTED", None, [])
    assert revision.previous_attempt(r_clean) == (
        "This hypothesis revises an earlier one about this unit. Fix what failed, and "
        "keep what the earlier review confirmed.\n"
        f"Earlier hypothesis:\n{revision.fence('old hyp')}\n"
        "Its verdict: REJECTED. Failed gates: none.\n"
    )
    assert "revises an earlier one" not in revision._attempt(r_clean)

    wrong_probes = [
        SimpleNamespace(
            kind="hard_negative",
            measured=True,
            passed=False,
            expected_active=False,
            activation=0.5,
            prompt=f"w{i}",
        )
        for i in range(13)
    ]
    ignored_probes = [
        SimpleNamespace(
            kind="other_kind",
            measured=True,
            passed=False,
            expected_active=False,
            activation=0.5,
            prompt="ign1",
        ),
        SimpleNamespace(
            kind="hard_negative",
            measured=False,
            passed=False,
            expected_active=False,
            activation=0.5,
            prompt="ign2",
        ),
        SimpleNamespace(
            kind="hard_negative",
            measured=True,
            passed=True,
            expected_active=False,
            activation=0.5,
            prompt="ign3",
        ),
    ]
    r_wrong = make_rec(
        "hyp2",
        "NEEDS_REVISION",
        {"g_ok": True, "g1": False, "g2": False},
        ignored_probes + wrong_probes,
    )
    txt = revision._attempt(r_wrong)
    assert "Its verdict: NEEDS_REVISION. Failed gates: g1, g2." in txt
    assert "Probes it got wrong (12 of 13):" in txt
    assert "'w11'" in txt and "'w12'" not in txt and "'ign1'" not in txt


def test_planner_claims_open_pr_claims_all_paths(monkeypatch):
    from openinterpretability.planning import planner_claims as pc

    # No gh on PATH -> []
    seen_which = []
    monkeypatch.setattr(pc.shutil, "which", lambda name: seen_which.append(name) or None)
    assert pc.open_pr_claims() == []
    assert seen_which == ["gh"]

    # SubprocessError and OSError, two times -> ConnectionError (#12446)
    monkeypatch.setattr(pc.shutil, "which", lambda name: "/usr/bin/gh")
    for exc in (pc.subprocess.SubprocessError("boom"), OSError("no")):
        monkeypatch.setattr(
            pc.subprocess, "run", lambda *a, _e=exc, **kw: (_ for _ in ()).throw(_e)
        )
        with pytest.raises(ConnectionError):
            pc.open_pr_claims()

    # Exact argv/kwargs, same-repo PR, default-missing isCrossRepository, and valid/invalid fork.
    seen_run = []
    payload = [
        {
            "title": "Audit L1",
            "headRefName": "exp/1",
            "isCrossRepository": False,
            "body": "not read: no batch/ branch",
        },
        {
            "title": "Batch",
            "headRefName": "batch/1",
            "isCrossRepository": False,
            "body": "- m-L4-N5: VERIFIED",
        },
        {
            "title": "Batch fork",
            "headRefName": "batch/2",
            "isCrossRepository": True,
            "body": "- m-L6-N7: VERIFIED",
        },
        {"title": "Fork default", "headRefName": "experiment/m-L2-N3-positive"},
        {"title": "Fork bad", "headRefName": "main", "isCrossRepository": True},
    ]

    def fake_run(cmd, **kw):
        seen_run.append((cmd, kw))
        return SimpleNamespace(stdout=json.dumps(payload))

    monkeypatch.setattr(pc.subprocess, "run", fake_run)
    claims = pc.open_pr_claims()
    assert seen_run == [
        (
            [
                "gh",
                "pr",
                "list",
                "--state",
                "open",
                "--limit",
                "1000",
                "--json",
                "title,headRefName,isCrossRepository,body",
            ],
            {"check": True, "capture_output": True, "text": True, "timeout": 30},
        )
    ]
    assert claims == [
        "Audit L1 exp/1",
        "Batch batch/1 - m-L4-N5: VERIFIED",
        pc.ForkClaim("m-L2-N3-positive"),
    ]
    assert isinstance(claims[2], pc.ForkClaim)
