"""Unit tests for shared weekly scan corpora and provenance week (#8209, Part of #8062)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.core.corpora import CorpusSource
from openinterpretability.corpora import blends, corpus_rebuild, weekly_corpus
from openinterpretability.corpora.corpus import load_source, source_path, write_corpus
from openinterpretability.loops import draw_steps, experiment_loop, loop_local, loop_sessions
from openinterpretability.planning.planner import Candidate, Plan
from openinterpretability.scans import evidence


def test_week_validation_seed_paths_and_cache(tmp_path, monkeypatch):
    """ISO week formatting, validation, deterministic seeds, dot-free filenames, and cache paths."""
    # iso_week formats zero-padded ISO week and defaults to UTC clock.
    assert weekly_corpus.iso_week(datetime(2026, 1, 1, tzinfo=UTC)) == "2026-W01"
    assert weekly_corpus.iso_week(datetime(2026, 12, 1, tzinfo=UTC)) == "2026-W49"
    tz_seen = []

    class FakeDT:
        @staticmethod
        def now(tz=None):
            tz_seen.append(tz)
            return datetime(2025, 1, 15, tzinfo=UTC)

    monkeypatch.setattr(weekly_corpus, "datetime", FakeDT)
    assert weekly_corpus.iso_week() == "2025-W03"
    assert tz_seen == [UTC]
    monkeypatch.undo()
    assert weekly_corpus.WEEK_RE.fullmatch(weekly_corpus.iso_week()) is not None

    # validate_week accepts valid weeks and rejects malformed or out-of-range weeks.
    for good in ("2026-W01", "2026-W10", "2026-W53"):
        assert weekly_corpus.validate_week(good) == good
    for bad in ("2026-W00", "2026-W54", "2026-49", "2026-W9", "26-W49", "2026-W49\n"):
        with pytest.raises(ValueError, match="week must be YYYY-Www"):
            weekly_corpus.validate_week(bad)

    # weekly_seed is deterministic and varies with both model and week.
    s1 = weekly_corpus.weekly_seed("EleutherAI/pythia-70m", "2026-W49")
    s2 = weekly_corpus.weekly_seed("EleutherAI/pythia-70m", "2026-W50")
    s3 = weekly_corpus.weekly_seed("Qwen/Qwen2.5-0.5B", "2026-W49")
    assert s1 == 3551955416
    assert len({s1, s2, s3}) == 3

    # weekly_path strips dots in model names so corpus.source_path never collides.
    p_default = weekly_corpus.weekly_path("Qwen/Qwen2.5-0.5B", "2025-W03")
    assert p_default == Path("exchange/weekly/Qwen--Qwen2-5-0-5B-2025-W03.jsonl")
    assert source_path(p_default).name == "Qwen--Qwen2-5-0-5B-2025-W03.source.json"
    p_custom = weekly_corpus.weekly_path("Qwen/Qwen2.5-1.5B", "2025-W03", base=tmp_path)
    assert p_custom == tmp_path / "Qwen--Qwen2-5-1-5B-2025-W03.jsonl"
    p_now = weekly_corpus.weekly_path("EleutherAI/pythia-70m")
    assert p_now.name == f"EleutherAI--pythia-70m-{weekly_corpus.iso_week()}.jsonl"

    # cache_path uses XDG weekly-corpora subdir by default, honors env override and "off".
    monkeypatch.delenv(weekly_corpus.ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    cp_def = weekly_corpus.cache_path("Qwen/Qwen2.5-0.5B", "2025-W03")
    assert cp_def == (
        tmp_path
        / "xdg"
        / "openinterpretability"
        / "weekly-corpora"
        / "Qwen--Qwen2-5-0-5B-2025-W03.jsonl"
    )
    monkeypatch.setenv(weekly_corpus.ENV, str(tmp_path / "wc"))
    cp = weekly_corpus.cache_path("Qwen/Qwen2.5-0.5B", "2025-W03")
    assert cp == tmp_path / "wc" / "Qwen--Qwen2-5-0-5B-2025-W03.jsonl"
    monkeypatch.setenv(weekly_corpus.ENV, "off")
    assert weekly_corpus.cache_path("Qwen/Qwen2.5-0.5B", "2025-W03") is None


def test_ensure_weekly_corpus_cold_build_local_reuse_and_cache_reuse(tmp_path, monkeypatch):
    """ensure_weekly_corpus builds once, populates cache, and reuses local or cached files."""
    import os

    cache_dir = tmp_path / "nested" / "cache"
    monkeypatch.setenv(weekly_corpus.ENV, str(cache_dir))
    model = "EleutherAI/pythia-70m"
    week = "2025-W03"
    expected_seed = weekly_corpus.weekly_seed(model, week)
    built_calls = []
    replaced = []
    orig_replace = os.replace

    def spy_replace(src, dst):
        replaced.append((Path(src).name, Path(dst).name))
        return orig_replace(src, dst)

    def fake_build_blend(
        dataset, out, *, documents, seed, max_chars, ascii, corpus_week=None
    ) -> CorpusSource:
        built_calls.append((dataset, out, documents, seed, max_chars, ascii, corpus_week))
        return write_corpus(
            ["doc one", "doc two"],
            out,
            ascii=ascii,
            dataset=dataset,
            files="f1,f2",
            seed=seed,
            max_chars=max_chars,
            blend="mixed-v1",
            components=[],
            corpus_week=corpus_week,
        )

    monkeypatch.setattr(weekly_corpus, "build_blend", fake_build_blend)
    monkeypatch.setattr(os, "replace", spy_replace)

    # Cold build into nested new dir writes target + sidecar and populates nested shared cache.
    out1 = tmp_path / "wt1" / "sub" / "weekly.jsonl"
    src1, reused1 = weekly_corpus.ensure_weekly_corpus(
        model, out1, week=week, dataset="mixed", documents=12, max_chars=500, ascii=True
    )
    assert reused1 is False
    assert src1.corpus_week == week and src1.seed == expected_seed
    assert len(built_calls) == 1
    assert built_calls[0][0] == "mixed"
    assert built_calls[0][2:] == (12, expected_seed, 500, True, week)
    assert all(src_name.startswith("tmp-") for src_name, _ in replaced)
    assert out1.exists() and source_path(out1).exists()
    cached = weekly_corpus.cache_path(model, week)
    assert cached is not None and cached.exists() and source_path(cached).exists()
    assert cached.read_bytes() == out1.read_bytes()

    # Second call on the same out reuses without rebuilding even when the shared cache is off.
    monkeypatch.setenv(weekly_corpus.ENV, "off")
    src2, reused2 = weekly_corpus.ensure_weekly_corpus(model, out1, week=week)
    assert reused2 is True and src2.sha256 == src1.sha256 and len(built_calls) == 1
    monkeypatch.setenv(weekly_corpus.ENV, str(cache_dir))

    # Different worktree hits shared cache and copies atomically into both new & existing dirs.
    out2 = tmp_path / "wt2" / "deep" / "weekly.jsonl"
    src3, reused3 = weekly_corpus.ensure_weekly_corpus(model, out2, week=week)
    assert reused3 is True and src3.sha256 == src1.sha256 and len(built_calls) == 1
    assert out2.read_bytes() == out1.read_bytes()
    assert load_source(out2, src3.sha256) == src3
    out2_same_dir = out2.parent / "weekly2.jsonl"
    _, reused3b = weekly_corpus.ensure_weekly_corpus(model, out2_same_dir, week=week)
    assert reused3b is True and out2_same_dir.read_bytes() == out1.read_bytes()

    # Wrong seed or wrong week at out is NOT reused by ensure_weekly_corpus (triggers rebuild).
    monkeypatch.setenv(weekly_corpus.ENV, "off")
    bad_seed = tmp_path / "bad" / "seed.jsonl"
    write_corpus(
        ["wrong"],
        bad_seed,
        dataset="mixed-v1",
        files="f",
        seed=expected_seed + 1,
        max_chars=500,
        corpus_week=week,
    )
    src_fixed_seed, reused_bad_seed = weekly_corpus.ensure_weekly_corpus(model, bad_seed, week=week)
    assert reused_bad_seed is False and src_fixed_seed.seed == expected_seed
    assert built_calls[-1][2:] == (500, expected_seed, 3000, False, week)

    bad_week = tmp_path / "bad" / "week.jsonl"
    write_corpus(
        ["wrong-week"],
        bad_week,
        dataset="mixed-v1",
        files="f",
        seed=expected_seed,
        max_chars=500,
        corpus_week="2025-W02",
    )
    src_fixed_wk, reused_bad_wk = weekly_corpus.ensure_weekly_corpus(model, bad_week, week=week)
    assert reused_bad_wk is False and src_fixed_wk.corpus_week == week

    # Corrupted bytes fail SHA check.
    out2.write_text("corrupted\n")
    assert weekly_corpus._valid_weekly(out2, expected_seed, week) is None

    # Cache hit when out IS the cache path does not self-copy; default week uses iso_week().
    monkeypatch.setenv(weekly_corpus.ENV, str(cache_dir))
    src_same, reused_same = weekly_corpus.ensure_weekly_corpus(model, cached, week=week)
    assert reused_same is True and src_same.sha256 == src1.sha256
    monkeypatch.setenv(weekly_corpus.ENV, "off")
    out3 = tmp_path / "wt3" / "weekly.jsonl"
    src_off, reused_off = weekly_corpus.ensure_weekly_corpus(model, out3)
    assert reused_off is False and src_off.corpus_week == weekly_corpus.iso_week()

    # Direct build into the cache path itself skips the redundant post-build copy.
    monkeypatch.setenv(weekly_corpus.ENV, str(tmp_path / "cache2"))
    direct = weekly_corpus.cache_path(model, "2025-W04")
    assert direct is not None
    src_direct, reused_direct = weekly_corpus.ensure_weekly_corpus(model, direct, week="2025-W04")
    assert reused_direct is False and src_direct.corpus_week == "2025-W04"
    assert direct.exists() and source_path(direct).exists()


def test_cli_corpus_weekly_validation_build_and_reuse(tmp_path, monkeypatch):
    """open-interpretability corpus --weekly validates options, builds once, and reuses."""
    monkeypatch.setenv(weekly_corpus.ENV, "off")
    monkeypatch.setattr(
        weekly_corpus,
        "build_blend",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected network build")),
    )
    runner = CliRunner()
    out = tmp_path / "w.jsonl"

    # --week requires --weekly.
    res = runner.invoke(cli, ["corpus", "--week", "2026-W49", "--out", str(out)])
    assert res.exit_code != 0 and "--week requires --weekly MODEL." in res.output

    # --weekly rejects non-blend datasets, explicit --seed, per-dataset options, and bad weeks.
    res_ds = runner.invoke(
        cli, ["corpus", "--weekly", "m/a", "--dataset", "pile-10k", "--out", str(out)]
    )
    assert res_ds.exit_code != 0 and "--weekly requires a blend dataset" in res_ds.output

    res_seed = runner.invoke(cli, ["corpus", "--weekly", "m/a", "--seed", "7", "--out", str(out)])
    assert res_seed.exit_code != 0 and "not with --seed" in res_seed.output

    res_opt = runner.invoke(
        cli, ["corpus", "--weekly", "m/a", "--files", "*.parquet", "--out", str(out)]
    )
    assert res_opt.exit_code != 0 and "not with --weekly" in res_opt.output

    res_wk = runner.invoke(cli, ["corpus", "--weekly", "m/a", "--week", "bad", "--out", str(out)])
    assert res_wk.exit_code != 0 and "week must be YYYY-Www" in res_wk.output

    # Non-preset dataset without --files names the dataset in UsageError.
    res_nf = runner.invoke(cli, ["corpus", "--dataset", "org/custom", "--out", str(out)])
    assert res_nf.exit_code != 0 and "--files is required for 'org/custom'" in res_nf.output

    # Fresh build prints report and component breakdown; reuse prints Reused message.
    part = CorpusSource(
        dataset="ds/a", files="*.parquet", documents=5, seed=1, max_chars=300, sha256="a" * 64
    )
    built_src = CorpusSource(
        dataset="mixed-v1",
        files="ds/a",
        documents=5,
        seed=1,
        max_chars=300,
        sha256="b" * 64,
        blend="mixed-v1",
        components=[part],
        corpus_week="2026-W49",
    )
    assert "week 2026-W49" in str(built_src)
    states = iter([(built_src, False), (built_src, True)])
    seen = []

    def fake_ensure(model, path, **kw):
        seen.append((model, path, kw))
        return next(states)

    monkeypatch.setattr(weekly_corpus, "ensure_weekly_corpus", fake_ensure)

    res1 = runner.invoke(
        cli, ["corpus", "--weekly", "m/a", "--week", "2026-W49", "--docs", "5", "--out", str(out)]
    )
    assert res1.exit_code == 0, res1.output
    assert "Wrote 5 documents" in res1.output and "5 from ds/a" in res1.output
    assert seen[0] == (
        "m/a",
        out,
        {
            "week": "2026-W49",
            "dataset": "mixed",
            "documents": 5,
            "max_chars": 3000,
            "ascii": False,
        },
    )

    res2 = runner.invoke(
        cli, ["corpus", "--weekly", "m/a", "--week", "2026-W49", "--out", str(out)]
    )
    assert res2.exit_code == 0, res2.output
    assert f"Reused weekly corpus {out}:" in res2.output and "week 2026-W49" in res2.output


def test_provenance_blend_and_rebuild_preserve_corpus_week(tmp_path, monkeypatch):
    """scan_provenance, build_blend, and corpus_rebuild carry corpus_week end to end."""
    # build_blend writes corpus_week into the sidecar.
    monkeypatch.setattr(
        blends,
        "_sample_preset",
        lambda preset, share, seed, max_chars, code_language, revisions, detect: (
            ["alpha"],
            {"lang": ["en"], "code_language": [None]},
            {
                "dataset": f"ds/{preset}",
                "files": "*.parquet",
                "seed": seed,
                "max_chars": max_chars,
                "docs_per_row_group": 20,
            },
        ),
    )
    out = tmp_path / "blend.jsonl"
    src = blends.build_blend("mixed", out, documents=4, seed=9, corpus_week="2026-W49")
    assert src.corpus_week == "2026-W49"
    assert load_source(out, src.sha256).corpus_week == "2026-W49"

    # corpus_rebuild._build forwards source.corpus_week to build_blend.
    rb_calls = []

    def fake_bb(*a, **kw):
        rb_calls.append((a, kw))
        return src

    monkeypatch.setattr(corpus_rebuild, "build_blend", fake_bb)
    corpus_rebuild._build(src, tmp_path / "rebuilt.jsonl")
    assert rb_calls[-1][1]["corpus_week"] == "2026-W49"

    # scan_provenance records corpus_week from corpus.source and None when absent.
    from openinterpretability.core.schemas import RunEnvironment

    env = RunEnvironment(
        device="cpu",
        dtype="float32",
        openinterp_version="0.6.4",
        torch_version="2.0",
        model_revision="rev1",
    )
    monkeypatch.setattr("openinterpretability.harness.environment.run_environment", lambda _r: env)
    monkeypatch.setattr(evidence, "_scan_environment", lambda _r: env)
    req = evidence.ScanRequest(model_name="m/a", dtype="float32")
    texts_weekly = evidence._Texts(
        texts=["a"], name="n", sha256="a" * 64, source=src, sample=None, stride=None
    )
    prov = evidence.scan_provenance(SimpleNamespace(), req, 1, texts_weekly, 10)
    assert prov.corpus_week == "2026-W49"

    texts_plain = evidence._Texts(
        texts=["a"], name="n", sha256="a" * 64, source=None, sample=None, stride=None
    )
    prov_plain = evidence.scan_provenance(SimpleNamespace(), req, 1, texts_plain, 10)
    assert prov_plain.corpus_week is None


def test_draw_steps_cli_next_and_loops_default_to_weekly_corpus(tmp_path, monkeypatch):
    """draw_steps, next --steps, next --continue, and loops default to weekly corpora."""
    c_explore = Candidate(
        kind="explore",
        model="Qwen/Qwen2.5-0.5B",
        slug=None,
        weight=1.0,
        rationale="why",
        commands=[],
        audit="--model Qwen/Qwen2.5-0.5B --random --seed 1 --pole positive",
    )
    c_rev = Candidate(
        kind="replicate",
        model="Qwen/Qwen2.5-0.5B",
        slug="Qwen/Qwen2.5-0.5B/L0/N0-positive",
        weight=1.0,
        rationale="why",
        commands=[],
        record="wiki/r.json",
    )
    plan_exp = Plan(1, c_explore, True, [c_explore])

    # draw_steps.steps(weekly_corpus=True) emits corpus --weekly <model> --week <wk> before scan.
    rendered = draw_steps.render(draw_steps.steps(plan_exp, weekly_corpus=True, week="2026-W49"))
    expected = "exchange/weekly/Qwen--Qwen2-5-0-5B-2026-W49.jsonl"
    assert "Build or reuse this week's scan corpus" in rendered
    cmd = (
        f"uv run open-interpretability corpus --weekly Qwen/Qwen2.5-0.5B "
        f"--week 2026-W49 --out {expected}"
    )
    assert rendered.index(cmd) < rendered.index(f"--corpus {expected} --evidence-out")

    # Default week uses current UTC ISO week; review kinds still rebuild the record's corpus.
    auto_out, auto_steps = draw_steps._corpus(c_explore, "ex/k", "c.jsonl", 1, False, True)
    assert weekly_corpus.iso_week() in auto_out
    assert auto_steps[0].title == "Build or reuse this week's scan corpus"
    rev_out, _ = draw_steps._corpus(c_rev, "ex/k", "c.jsonl", 2, False, True, "2026-W49")
    assert rev_out == "ex/k/scan-corpus.jsonl"

    # CLI `next --steps` defaults to weekly; `--corpus` uses fixed; `--fresh-corpus` uses seed.
    runner = CliRunner()
    base = ["next", "--wiki-dir", str(tmp_path), "--no-claims", "--steps"]
    out_default = runner.invoke(cli, base)
    assert out_default.exit_code == 0, out_default.output
    assert "open-interpretability corpus --weekly " in out_default.output
    out_fixed = runner.invoke(cli, [*base, "--corpus", "custom.jsonl"])
    assert out_fixed.exit_code == 0, out_fixed.output
    assert "open-interpretability corpus --weekly " not in out_fixed.output
    assert "--corpus custom.jsonl" in out_fixed.output

    # CLI `next --continue` passes weekly_corpus=True by default and False with --corpus.
    seen_nt = []
    monkeypatch.setattr(
        "openinterpretability.cli.archive.cli_registry._print_next_turn",
        lambda slug, wd, corp, prop, rev, weekly=False, others=None: seen_nt.append(
            (slug, corp, weekly)
        ),
    )
    runner.invoke(cli, ["next", "--wiki-dir", str(tmp_path), "--continue", "m/L0/N0-positive"])
    runner.invoke(
        cli,
        [
            "next",
            "--wiki-dir",
            str(tmp_path),
            "--continue",
            "m/L0/N0-positive",
            "--corpus",
            "x.jsonl",
        ],
    )
    assert seen_nt == [
        ("m/L0/N0-positive", "corpus.jsonl", True),
        ("m/L0/N0-positive", "x.jsonl", False),
    ]

    # experiment_loop, loop_local, and loop_sessions pass weekly_corpus=(options.corpus is None).
    loop_calls = []

    def spy_steps(*a, **kw):
        loop_calls.append((a, kw))
        raise RuntimeError("stop-after-steps")

    monkeypatch.setattr(experiment_loop, "steps", spy_steps)
    monkeypatch.setattr(experiment_loop, "reset", lambda: None)
    monkeypatch.setattr(experiment_loop, "draw", lambda opts, pn, cl, lock=None: plan_exp)
    monkeypatch.setattr(experiment_loop, "draw_slug", lambda ch: "Qwen/Qwen2.5-0.5B/L0/N0-positive")
    monkeypatch.setattr(experiment_loop, "next_turn", lambda slug, wd: plan_exp)

    opts_none = experiment_loop.Options("p", "r", corpus=None)
    with pytest.raises(RuntimeError, match="stop-after-steps"):
        experiment_loop.iteration(opts_none, lambda *a: plan_exp, lambda: ())
    assert loop_calls[-1][1] == {"weekly_corpus": True}

    with pytest.raises(RuntimeError, match="stop-after-steps"):
        experiment_loop.more_turns(opts_none, "explore", "s", "NEEDS_REVISION")
    assert loop_calls[-1][1] == {"weekly_corpus": True}

    with pytest.raises(RuntimeError, match="stop-after-steps"):
        loop_local.local_iteration(opts_none, lambda *a: plan_exp, lambda: ())
    assert loop_calls[-1][1] == {"weekly_corpus": True}

    opts_sess = experiment_loop.Options("p", "r", corpus=None, sessions=SimpleNamespace())
    with pytest.raises(RuntimeError, match="stop-after-steps"):
        loop_sessions.session_iteration(opts_sess, lambda *a: plan_exp, lambda: ())
    assert loop_calls[-1][1] == {"weekly_corpus": True}
