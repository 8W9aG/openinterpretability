"""Unit tests for cli_registry, benchmark, draw_steps, and crossref (Part 7 Batch 2)."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from openinterpretability.benchmarks import benchmark, benchmark_helpers
from openinterpretability.cli.archive import cli_registry
from openinterpretability.core.identifiers import FeatureIdentifier, HeadIdentifier
from openinterpretability.core.schemas import (
    AdversarialTestResult,
    ExperimentProvenance,
    ReviewPolicy,
)
from openinterpretability.crossmodel import crossref
from openinterpretability.loops import draw_steps
from openinterpretability.planning.planner import Candidate, Plan


def test_cli_registry_stats_pause_describe_steps_ledger_and_candidates(
    tmp_path, record, monkeypatch, capsys
):
    import openinterpretability.core.pause as pause_mod
    import openinterpretability.core.records.ledger as ledger_mod
    import openinterpretability.harness.layer_cache as lc_mod
    import openinterpretability.loops.draw_steps as ds_mod
    import openinterpretability.planning.until_verified as uv_mod

    # _newest & registry_stats protocol version ordering (0.9 before 0.2 kills key=None).
    assert cli_registry._newest(("< 0.2", 1)) == (1,)
    r_v1 = record.model_copy(
        update={
            "verdict": record.verdict.model_copy(
                update={"policy": ReviewPolicy(protocol_version="0.2")}
            )
        }
    )
    r_v2 = record.model_copy(
        update={
            "verdict": record.verdict.model_copy(
                update={"policy": ReviewPolicy(protocol_version="0.9")}
            )
        }
    )
    stats_out = cli_registry.registry_stats([r_v1, r_v2])
    assert "Protocol versions: 0.9 ×1, 0.2 ×1" in stats_out

    # _refuse_while_paused: prints reason to stderr and exits with EXIT_PAUSED.
    monkeypatch.setattr(pause_mod, "read", lambda: SimpleNamespace(describe=lambda: "PAUSED-NOW"))
    with pytest.raises(SystemExit) as exc_p:
        cli_registry._refuse_while_paused()
    assert exc_p.value.code == pause_mod.EXIT_PAUSED
    assert capsys.readouterr().err == "PAUSED-NOW\n"

    # _describe & _scan_cache_note & _list_candidates.
    c_no_slug = Candidate(
        kind="explore",
        model="m/a",
        slug=None,
        weight=1.0,
        rationale="why-a",
        commands=["open-interpretability audit --model m/a --neuron 1", "other --neuron 2"],
        skills=["s1", "s2"],
        layer=2,
        record="wiki/r.json",
        audit="--model m/a --random --seed 7 --pole positive",
    )
    c_other = Candidate(
        kind="revise",
        model="m/b",
        slug="m/b/L0/N0-positive",
        weight=3.0,
        rationale="why-b",
        commands=["other --neuron 2"],
    )
    plan_exp = Plan(
        seed=9,
        choice=c_no_slug,
        candidates=[c_no_slug, c_other],
        explored=True,
        explore_models={"m/a": 0.2, "m/b": 0.8},
        focus="m/a",
        coverage={"m/a": "1/10", "m/b": "5/10"},
    )
    monkeypatch.setattr(
        lc_mod.LayerCache,
        "default",
        classmethod(lambda _cls: SimpleNamespace(cached_layers=lambda _m: {2})),
    )
    cli_registry._describe(plan_exp, top=2)
    desc_out = capsys.readouterr().out
    assert "Next experiment: explore (m/a)\n" in desc_out
    assert "Why: why-a\n" in desc_out
    assert (
        "Scan cache: layer 2 is cached, so the audit replays its scan "
        "(when the corpus options match) instead of running the model.\n" in desc_out
    )
    assert "Skills: s1, s2\n" in desc_out
    assert "(seed 9; 2 follow-up candidates; explored)\n" in desc_out
    assert "   25.0%  explore            None  — why-a\n" in desc_out
    assert "Explore draws by model (neurons covered):\n" in desc_out
    lines_exp = [ln for ln in desc_out.splitlines() if "m/a" in ln or "m/b" in ln]
    # m/b (80%) must appear before m/a (20%) in explore_models; focus marker only on m/a.
    mb_idx = next(i for i, ln in enumerate(desc_out.splitlines()) if "80.0%  m/b" in ln)
    ma_idx = next(i for i, ln in enumerate(desc_out.splitlines()) if "20.0%  m/a" in ln)
    assert mb_idx < ma_idx
    assert desc_out.splitlines()[ma_idx].endswith("  ← smallest model below the verified target")
    assert "← smallest model" not in desc_out.splitlines()[mb_idx]
    assert "XXXX" not in desc_out and lines_exp

    # Exploited + non-audit command with --neuron and cached layer + zero weights.
    c_zero = Candidate(
        kind="revise",
        model="m/a",
        slug="m/a/L0/N0-positive",
        weight=0.0,
        rationale="why-z",
        commands=["other --neuron 1"],
        layer=2,
    )
    plan_zero = Plan(
        seed=1,
        choice=c_zero,
        candidates=[c_zero],
        explored=False,
        explore_models={"m/a": 1.0},
        focus=None,
        coverage={"m/a": "1/1"},
    )
    cli_registry._describe(plan_zero, top=1)
    z_out = capsys.readouterr().out
    assert "(seed 1; 1 follow-up candidates; exploited)\n" in z_out
    assert "Scan cache:" not in z_out
    assert "    0.0%  revise" in z_out

    # record_draw_entry: --random with/without --pole, non-random, turns, UTC.
    written_entries = []

    def spy_write_entry(entry, wiki_path):
        written_entries.append((entry, wiki_path))
        return wiki_path / "ledger.json"

    monkeypatch.setattr(ledger_mod, "write_entry", spy_write_entry)
    monkeypatch.setattr(ds_mod, "draw_slug", lambda ch: f"SLUG:{ch.model}")
    path_str = cli_registry.record_draw_entry(plan_exp, tmp_path, turns=3)
    assert path_str == str(tmp_path / "ledger.json")
    e0, w0 = written_entries[-1]
    assert w0 == tmp_path
    assert e0.timestamp.tzinfo is UTC and e0.timestamp.microsecond == 0
    assert e0.seed == 9 and e0.kind == "explore" and e0.model == "m/a"
    assert e0.slug == "SLUG:m/a" and e0.record == "wiki/r.json" and e0.audit == c_no_slug.audit
    assert e0.pole_forced is True and e0.until_verified is True and e0.max_turns == 3

    c_rand_nopole = replace(c_no_slug, audit="--model m/a --random --seed 7")
    cli_registry.record_draw_entry(replace(plan_exp, choice=c_rand_nopole), tmp_path)
    assert written_entries[-1][0].pole_forced is False
    assert written_entries[-1][0].until_verified is False

    c_no_audit = replace(c_zero, audit=None)
    cli_registry.record_draw_entry(replace(plan_zero, choice=c_no_audit), tmp_path)
    assert written_entries[-1][0].pole_forced is None

    # _print_steps: forwards all args to record_draw_entry, draw_steps, render, and uv.rule.
    ps_calls = []
    monkeypatch.setattr(
        cli_registry,
        "record_draw_entry",
        lambda p, w, t: ps_calls.append(("rec", p, w, t)) or "LEDGER.json",
    )
    monkeypatch.setattr(
        ds_mod,
        "steps",
        lambda *a, **kw: ps_calls.append(("steps", a, kw)) or ["S0", "S1"],
    )
    monkeypatch.setattr(ds_mod, "render", lambda s: f"RENDER:{s}")
    monkeypatch.setattr(uv_mod, "rule", lambda slug, turns: f"RULE:{slug}:{turns}")
    cli_registry._print_steps(
        plan_exp, tmp_path, "corp.jsonl", "prop", "rev", True, turns=4, weekly_corpus=False
    )
    out_ps = capsys.readouterr().out
    assert out_ps == (
        "\nDraw recorded in the ledger: LEDGER.json\n"
        "\nSteps:\n"
        "RENDER:['S0', 'S1']\n"
        "\nRULE:SLUG:m/a:4\n"
    )
    assert ps_calls == [
        ("rec", plan_exp, tmp_path, 4),
        (
            "steps",
            (plan_exp, "corp.jsonl", "prop", "rev", True, "LEDGER.json"),
            {"weekly_corpus": False},
        ),
    ]

    # _print_next_turn: None prints the draw's end; non-None prints rendered steps[1:].
    import types

    import openinterpretability.planning.planner_states as states_mod

    known = types.SimpleNamespace(exhausted="")
    states = {"m/L0/N0-positive": known, "m/a/L0/N0-positive": known}
    monkeypatch.setattr(states_mod, "load_states", lambda wd: states)
    nt_calls = []
    monkeypatch.setattr(uv_mod, "next_turn", lambda sl, wd: nt_calls.append((sl, wd)) or None)
    cli_registry._print_next_turn("m/L0/N0-positive", tmp_path, "c.jsonl", "p", "r")
    assert (
        capsys.readouterr().out
        == "m/L0/N0-positive has no superseding follow-up: the draw ends here.\n"
    )
    assert nt_calls[-1] == ("m/L0/N0-positive", tmp_path)

    monkeypatch.setattr(uv_mod, "next_turn", lambda sl, wd: plan_zero)
    cli_registry._print_next_turn(
        "m/a/L0/N0-positive", tmp_path, "c.jsonl", "p", "r", weekly_corpus=True
    )
    assert capsys.readouterr().out == (
        "Next turn: revise on m/a/L0/N0-positive. Why: why-z\n"
        "Steps (no claim: same PR):\n"
        "RENDER:['S1']\n"
    )
    assert ps_calls[-1] == ("steps", (plan_zero, "c.jsonl", "p", "r"), {"weekly_corpus": True})
    cli_registry._print_next_turn("m/a/L0/N0-positive", tmp_path, "c.jsonl", "p", "r")
    capsys.readouterr()
    assert ps_calls[-1][2] == {"weekly_corpus": False}  # a fixed corpus unless told

    # _ledger_rows: skipped verdict=None record before a valid record (kills continue -> break).
    exp_dir = tmp_path / "experiments" / "m"
    exp_dir.mkdir(parents=True)
    r_none = record.model_copy(update={"verdict": None})
    (exp_dir / "01_none.json").write_text(r_none.model_dump_json())
    (exp_dir / "02_ok.json").write_text(record.model_dump_json())
    recs, _ = cli_registry._ledger_rows(tmp_path)
    assert len(recs) == 1


def test_benchmark_splits_freeze_io_scoring_and_summary(tmp_path, record, monkeypatch):
    # split_of: exact digest threshold kills 0x1_0000_0000+1 and <= vs <.
    import hashlib

    h_val = int(hashlib.sha256(b"v1:s").hexdigest()[:8], 16)
    exact_frac = h_val / 0x1_0000_0000
    assert benchmark.split_of("s", "v1", test_fraction=exact_frac) == "dev"
    assert benchmark.split_of("s", "v1", test_fraction=exact_frac + 1e-12) == "test"

    # ordered: exact error message with ", ".join(ORDERS).
    with pytest.raises(ValueError, match=r"^unknown order 'bad'; use one of slug, shuffled$"):
        benchmark.ordered([], "bad", "v1")

    # _unit_probes, _explanation, _unit, freeze, _manifest, _per_model.
    def make_rec(
        neuron_idx,
        *,
        status="VERIFIED",
        selection="random",
        rev="rev1",
        scale=1.0,
        floor=0.25,
        n_pos=3,
        n_neg=3,
        model_name="m/a",
        exp="exp-v",
    ):
        ident = record.submission.identifier.model_copy(
            update={"model_name": model_name, "neuron_idx": neuron_idx}
        )
        prov = ExperimentProvenance(
            corpus="c",
            corpus_sha256="a" * 64,
            n_snippets=1,
            tokens_scanned=10,
            selection=selection,
            model_revision=rev,
            dtype="float32",
            harness_version="0.6.4",
        )
        probes = [
            AdversarialTestResult(
                prompt=f"pos {i}",
                expected_active=True,
                activation=2.0,
                passed=True,
                kind="positive_holdout",
                measured=True,
            )
            for i in range(n_pos)
        ] + [
            AdversarialTestResult(
                prompt=f"neg {i}",
                expected_active=False,
                activation=0.0,
                passed=True,
                kind="hard_negative",
                measured=True,
            )
            for i in range(n_neg)
        ]
        sub = record.submission.model_copy(
            update={
                "identifier": ident,
                "provenance": prov,
                "max_activation": scale,
                "first_token_floor": floor,
                "natural_language_explanation": exp,
            }
        )
        verdict = record.verdict.model_copy(
            update={
                "status": status,
                "adversarial_test_results": probes,
                "policy": ReviewPolicy(activation_threshold=1 / 3),
            }
        )
        return record.model_copy(update={"submission": sub, "verdict": verdict})

    r_ok1 = make_rec(1, status="VERIFIED", exp="e-ver")
    r_ok1_ref = make_rec(1, status="REFUTED", exp="e-ref")
    probes_out = benchmark._unit_probes(r_ok1.submission.identifier.slug, [r_ok1])
    assert {p["kind"] for p in probes_out} == {"hard_negative", "positive_holdout"}
    assert "record" in probes_out[0]

    exp_v = benchmark._explanation(r_ok1.submission.identifier.slug, [r_ok1, r_ok1_ref])
    assert exp_v["explanation"] == "e-ver" and exp_v["status"] == "VERIFIED" and "record" in exp_v
    exp_r = benchmark._explanation(r_ok1.submission.identifier.slug, [r_ok1_ref])
    assert exp_r["explanation"] == "e-ref" and exp_r["status"] == "REFUTED"

    u_full = benchmark._unit(r_ok1.submission.identifier.slug, [r_ok1], "dev")
    assert u_full.model == "m/a" and u_full.model_revision == "rev1"
    assert u_full.layer == r_ok1.submission.identifier.layer
    assert u_full.pole == r_ok1.submission.identifier.pole
    assert u_full.scale == 1.0 and u_full.first_token_floor == 0.25
    assert u_full.threshold == round(1 / 3, 6)

    r_no_prov = r_ok1.model_copy(
        update={
            "submission": r_ok1.submission.model_copy(
                update={"provenance": None, "max_activation": None}
            ),
        }
    )
    u_none = benchmark._unit(r_ok1.submission.identifier.slug, [r_no_prov], "test")
    assert u_none.model_revision is None and u_none.threshold is None

    # freeze(): 2 not_random, 2 too_few_probes, 2 valid units across splits/models.
    r_notrand1 = make_rec(10, selection="attribution")
    r_notrand2 = make_rec(11, selection="attribution")
    r_thin1 = make_rec(12, n_pos=5, n_neg=1)
    r_thin2 = make_rec(13, n_pos=1, n_neg=5)
    r_keep1 = make_rec(20, model_name="m/a")
    r_keep2 = make_rec(21, model_name="m/a")
    r_keep3 = make_rec(22, model_name="m/b")

    split_calls = []
    orig_split_of = benchmark.split_of

    def spy_split_of(slug, version, frac=benchmark.TEST_FRACTION):
        split_calls.append((slug, version, frac))
        return "dev" if slug.endswith("N20-positive") or slug.endswith("N21-positive") else "test"

    monkeypatch.setattr(benchmark, "split_of", spy_split_of)
    frozen = benchmark.freeze(
        [r_notrand1, r_notrand2, r_thin1, r_thin2, r_keep1, r_keep2, r_keep3],
        version="v7",
        test_fraction=0.4,
        min_per_class=2,
    )
    m = frozen.manifest
    assert m["name"] == benchmark.NAME and m["license"] == benchmark.LICENSE
    assert m["version"] == "v7"
    assert m["selection"] == {
        "unit_kind": "mlp_neuron_pole",
        "first_record_selection": "random",
        "min_probes_per_label": 2,
        "skipped_units": {"not_random_neuron_pole": 2, "too_few_probes": 2},
    }
    assert m["split"] == {"test_fraction": 0.4, "salt": "v7"}
    assert m["units"] == {"dev": 2, "test": 1}
    assert m["units_per_model"] == {"m/a": {"dev": 2, "test": 0}, "m/b": {"dev": 0, "test": 1}}
    assert m["newest_record"] is not None and m["test_probes"] is None
    assert split_calls[0][1] == "v7" and split_calls[0][0] is not None
    monkeypatch.setattr(benchmark, "split_of", orig_split_of)

    # Empty freeze -> newest_record is None (kills removing default=None in max()).
    assert benchmark.freeze([], version="v0").manifest["newest_record"] is None

    # write_jsonl / write_manifest / read_manifest: nested dir, sort_keys, indent=2.
    dumps_kw = []
    orig_dumps = json.dumps
    monkeypatch.setattr(
        benchmark.json, "dumps", lambda o, **kw: dumps_kw.append(kw) or orig_dumps(o, **kw)
    )
    jpath = tmp_path / "deep" / "dir" / "rows.jsonl"
    benchmark.write_jsonl(jpath, [{"b": "café", "a": 1}])
    assert jpath.read_text(encoding="utf-8") == '{"a": 1, "b": "café"}\n'
    assert dumps_kw[-1].get("ensure_ascii") is False and dumps_kw[-1].get("sort_keys") is True
    assert benchmark.read_jsonl(jpath) == [{"a": 1, "b": "café"}]

    benchmark.write_manifest(tmp_path, {"z": 1, "a": 2})
    assert (tmp_path / benchmark.MANIFEST).read_text(encoding="utf-8") == (
        json.dumps({"z": 1, "a": 2}, indent=2, sort_keys=True) + "\n"
    )
    assert benchmark.read_manifest(tmp_path) == {"z": 1, "a": 2}
    monkeypatch.undo()

    # _check_test_labels: inactive count starts at 0 (not 1).
    u_test = frozen.units[-1]
    with pytest.raises(ValueError, match="under 1 probes"):
        benchmark._check_test_labels(
            [{"unit": u_test.unit, "text": "a", "active": True}], {u_test.unit: u_test}, 1
        )

    # load_labels: exact ValueError messages for unsealed / missing --labels.
    bdir = tmp_path / "b"
    benchmark.write(frozen, bdir)
    with pytest.raises(ValueError, match=r"^this version has no sealed test labels yet$"):
        benchmark.load_labels(bdir, "test", None)
    benchmark.write_manifest(bdir, {**frozen.manifest, "test_labels_sha256": "abc"})
    with pytest.raises(
        ValueError, match=r"^the test split needs --labels, the private labels file$"
    ):
        benchmark.load_labels(bdir, "test", None)

    # unit_score: non-terminating fractions for all 4 metrics (1/3, 5/6, 7/12, 2/9) + empty case.
    probes_3 = [
        {"text": "alpha", "active": True},
        {"text": "beta", "active": True},
        {"text": "gamma", "active": True},
        {"text": "delta", "active": False},
        {"text": "epsilon", "active": False},
        {"text": "zeta", "active": False},
        {"text": "eta", "active": False},
        {"text": "theta", "active": False},
        {"text": "iota", "active": False},
    ]
    us = benchmark.unit_score(
        probes_3, [True, False, False, False, False, False, False, False, True], 1.0
    )
    assert us["sensitivity"] == round(1 / 3, 6)
    assert us["specificity"] == round(5 / 6, 6)
    assert us["balanced_accuracy"] == round(7 / 12, 6)
    assert us["listed_share"] == round(2 / 9, 6)
    assert us["active_probes"] == 3 and us["inactive_probes"] == 6

    us_empty = benchmark.unit_score([], [], 1.0)
    assert us_empty["listed_share"] is None
    assert us_empty["specificity"] is None and us_empty["sensitivity"] is None

    # summarize, _mean, _bootstrap: exact 6-decimal CIs, seed=0 vs 1, per_model.
    assert benchmark_helpers._mean([0.0, 0.0, 1.0]) == round(1 / 3, 6)
    bvals = [1 / 7, 2 / 7, 3 / 11, 5 / 13, 7 / 17, 11 / 19, 13 / 17]
    assert benchmark_helpers._bootstrap(bvals, seed=0) == [0.275179, 0.563167]
    assert benchmark_helpers._bootstrap(bvals, seed=1) == [0.273323, 0.549961]

    u_a, u_b = frozen.units[0], frozen.units[2]
    units_7 = [replace(u_a, unit=f"u{i}") for i in range(6)] + [u_b]
    rows_s = [
        {
            "unit": units_7[i].unit,
            "balanced_accuracy": bvals[i],
            "listed_share": benchmark.LISTED_ALL_SHARE if i == 0 else 0.1,
        }
        for i in range(7)
    ]
    s_default = benchmark.summarize(rows_s, units_7)
    s_seed1 = benchmark.summarize(rows_s, units_7, seed=1)
    assert s_default["split_units"] == 7
    assert s_default["listed_nearly_all"] == [units_7[0].unit]
    assert s_default["ci95"] == [0.275179, 0.563167]
    assert s_seed1["ci95"] == [0.273323, 0.549961]
    assert set(s_default["per_model"]) == {"m/a", "m/b"}
    assert s_default["per_model"]["m/a"]["units"] == 6
    assert s_default["per_model"]["m/b"] == {
        "units": 1,
        "mean_balanced_accuracy": round(bvals[6], 6),
    }


def test_draw_steps_all_branches_and_exact_text(monkeypatch):
    # draw_slug: audit=None, slug with --random, heads None, dims None, --pole forwarding.
    c_no_audit = Candidate(
        kind="explore", model="m/a", slug=None, weight=1.0, rationale="r", commands=[]
    )
    assert draw_steps.draw_slug(c_no_audit) is None
    c_has_slug = Candidate(
        kind="revise",
        model="m/a",
        slug="m/a/L0/N0-positive",
        weight=1.0,
        rationale="r",
        commands=[],
        audit="--random --seed 1",
    )
    assert draw_steps.draw_slug(c_has_slug) == "m/a/L0/N0-positive"

    head_models, dim_models = [], []
    monkeypatch.setattr(
        draw_steps,
        "model_heads",
        lambda m: head_models.append(m) or (None if m == "m/none" else (2, 2)),
    )
    monkeypatch.setattr(
        draw_steps,
        "model_dims",
        lambda m: dim_models.append(m) or (None if m == "m/none" else (2, 4)),
    )
    c_h_none = Candidate(
        kind="explore",
        model="m/none",
        slug=None,
        weight=1.0,
        rationale="r",
        commands=[],
        audit="--random --seed 1 --unit head",
    )
    assert draw_steps.draw_slug(c_h_none) is None and head_models[-1] == "m/none"

    c_n_none = Candidate(
        kind="explore",
        model="m/none",
        slug=None,
        weight=1.0,
        rationale="r",
        commands=[],
        audit="--random --seed 1",
    )
    assert draw_steps.draw_slug(c_n_none) is None and dim_models[-1] == "m/none"

    # --pole negative with extra tokens before & after kills index +/-1 and rindex.
    rn_calls = []
    orig_rn = draw_steps.random_neuron
    monkeypatch.setattr(
        draw_steps,
        "random_neuron",
        lambda m, s, d, pole=None: rn_calls.append((m, s, d, pole)) or orig_rn(m, s, d, pole),
    )
    c_pole = Candidate(
        kind="explore",
        model="m/a",
        slug=None,
        weight=1.0,
        rationale="r",
        commands=[],
        audit="--random --seed 3 --pole negative --pole positive",
    )
    slug_p = draw_steps.draw_slug(c_pole)
    assert slug_p.endswith("-negative") and rn_calls[-1][3] == "negative"

    # _api: None, external/*, and API model.
    assert draw_steps._api(None) is None
    assert draw_steps._api("external/claude") is None
    assert draw_steps._api("openai/gpt-5") == "openai/gpt-5"

    # claim_branch with now=None uses UTC.
    tz_seen = []

    class FakeDT:
        @classmethod
        def now(cls, tz=None):
            tz_seen.append(tz)
            return datetime(2026, 11, 24, 1, 2, 3, tzinfo=tz)

    monkeypatch.setattr(draw_steps, "datetime", FakeDT)
    assert draw_steps.claim_branch("revise", "k") == "experiment/k-revise-1124010203"
    assert tz_seen == [UTC]

    # _claim: known=False, ledger present & absent, exact commands and note.
    st_cl = draw_steps._claim(c_no_audit, "k", 42, known=False, ledger="wiki/ledger/e.json")
    assert st_cl.commands[1] == "git add wiki/ledger/e.json"
    assert st_cl.commands[3] == "git push -u origin HEAD"
    assert st_cl.note == (
        "The unit isn't known until the scan starts (the model's config isn't cached): start "
        "the scan (a later step), then claim with the slug its `Unit:` line names, '/' → '-', "
        "in place of `<KEY>`. Keep the time at the end of the branch name (#5206)."
    )

    # _corpus: REVIEW_KINDS and fresh SCAN_KINDS exact titles & notes.
    c_rev = Candidate(
        kind="independent_review",
        model="m/a",
        slug="m/a/L0/N0-positive",
        weight=1.0,
        rationale="r",
        commands=[],
        record="wiki/experiments/m/r.json",
    )
    _, corp_rev = draw_steps._corpus(c_rev, "ex/k", "c.jsonl", 5, False)
    assert corp_rev[0].title == "Rebuild the corpus the record scanned"
    assert corp_rev[0].note == draw_steps._NO_REBUILD

    _, corp_fresh = draw_steps._corpus(c_no_audit, "ex/k", "c.jsonl", 5, True)
    assert corp_fresh[0].title == "Build a fresh scan corpus (about a minute)"

    # _history: sister vs revise, with and without record.
    c_sis = Candidate(
        kind="sister",
        model="m/a",
        slug="m/a/L0/N0-positive",
        weight=1.0,
        rationale="r",
        commands=[],
        record=None,
    )
    h_sis = draw_steps._history(c_sis)
    assert (
        h_sis.title
        == "Read the VERIFIED pole's history (its explanation is the hypothesis under test)"
    )
    assert h_sis.commands == [
        "uv run open-interpretability show wiki/experiments/m/a/L0/N0-positive"
    ]
    h_rev = draw_steps._history(c_has_slug)
    assert (
        h_rev.title
        == "Read the history (revisions must address the failed gates and probes it lists)"
    )

    # _explain: two " -- " separators tests partition vs rpartition, proposer=None vs set.
    c_exp = Candidate(
        kind="explanation",
        model="m/a",
        slug=None,
        weight=1.0,
        rationale="r",
        commands=["open-interpretability explain --model m/a -- a -- b"],
    )
    ex_none = draw_steps._explain(c_exp, "c.jsonl", None)
    assert ex_none.title == "Explain the answer, narrate it and record it"
    assert (
        "--narrator-model external/<your model ID> --record --yes -- a -- b" in ex_none.commands[0]
    )
    assert ex_none.note == (
        "The narrator is a Claude Code subagent: when the command waits, give "
        "exchange/Narrator.prompt.md to the explanation-narrator agent."
    )
    ex_api = draw_steps._explain(c_exp, "c.jsonl", "openai/gpt-5")
    assert ex_api.note == ""

    # _circuit: with record (exact rsplit('/', 1)[0]) and all 3 steps' titles/commands/notes.
    c_cir = Candidate(
        kind="circuit",
        model="m/a",
        slug="m/a/C1",
        weight=1.0,
        rationale="r",
        record="wiki/circuits/m/C1/rec.json",
        commands=[
            "open-interpretability circuits propose",
            "open-interpretability circuits review",
        ],
    )
    cir_steps = draw_steps._run(c_cir, "k", "ex/k", "c.jsonl", None, None)
    assert cir_steps[0].commands == ["uv run open-interpretability show wiki/circuits/m/C1"]
    assert cir_steps[0].note == (
        "Write ex/k/task.json, a CircuitTask (core/records/circuit_records.py): the behaviour the "
        "members carry, read from their records, and clean and corrupted prompt pairs of "
        "equal token length. A stale circuit's history is above: its members changed since. "
        "Then run `uv run open-interpretability circuits check-task --model m/a "
        "--task ex/k/task.json`, and fix each pair that it names (#4488)."
    )
    assert cir_steps[1].title == "Propose the task hypothesis"
    assert cir_steps[2].title == "Review it on the reviewer's probes"
    assert cir_steps[2].note == (
        "A reviewer of another model writes ex/k/probes.json, a CircuitProbes: holdout "
        "pairs of the same task, and negative tasks the circuit should not carry."
    )

    # _run: reevaluate, REVIEW_KINDS (independent=True), superposition (_definition), standard scan.
    c_reev = Candidate(
        kind="reevaluate",
        model="m/a",
        slug="m/a/L0/N0-positive",
        weight=1.0,
        rationale="r",
        commands=[],
        record="wiki/r.json",
    )
    assert (
        draw_steps._run(c_reev, "k", "ex/k", "c.jsonl", None, None)[0].title
        == "Re-evaluate (no LLM calls)"
    )

    rev_api = draw_steps._run(c_rev, "k", "ex/k", "c.jsonl", None, "openai/gpt-5")
    assert rev_api[0].title == "Review" and rev_api[0].note == draw_steps._INDEPENDENT

    rev_ext = draw_steps._run(c_rev, "k", "ex/k", "c.jsonl", None, None)
    assert rev_ext[0].title == "Write the reviewer prompt"
    assert (
        "--audit-file wiki/experiments/m/r.json --emit-prompt ex/k/review.prompt.md"
        in rev_ext[0].commands[0]
    )
    assert rev_ext[1].title == "Draw held-out windows for the judges"
    assert "--audit-file wiki/experiments/m/r.json" in rev_ext[1].commands[0]
    assert "--corpus c.jsonl --emit-task ex/k/score.task.json" in rev_ext[1].commands[0]
    assert rev_ext[2].title == (
        "Ask `neuron-reviewer` to answer ex/k/review.prompt.md, one `explanation-judge` to "
        "answer ex/k/score.detection.prompt.md, and a second to answer "
        "ex/k/score.fuzzing.prompt.md (if written) in parallel, then record costs"
    )
    assert rev_ext[2].commands == [
        "uv run open-interpretability usage <reviewer agent ID> --answer ex/k/review.probes.json",
        "uv run open-interpretability usage <first judge agent ID> "
        "--answer ex/k/score.detection.json",
        "uv run open-interpretability usage <second judge agent ID> "
        "--answer ex/k/score.fuzzing.json",
    ]
    assert rev_ext[2].note == (
        "Start all three subagents in parallel in one turn: the judges need only the submission, "
        "not the probes. Give each only its own path so the reviewer stays isolated. "
        "Note the model IDs they report."
    )
    assert rev_ext[3].title == "Show the reviewer its probes as tokens (every review)"
    assert (
        "--audit-file wiki/experiments/m/r.json --check-probes ex/k/review.probes.json"
        in rev_ext[3].commands[0]
    )
    assert rev_ext[3].note == (
        "Send the same reviewer ex/k/review.check.prompt.md with SendMessage; "
        "it rewrites the probes. Don't skip it: reviewers label by words, and a wrong "
        "guess about a token split fails correct hypotheses (issue #3592). Run it once: "
        "each round costs about as much as the review itself (#12827). "
        "If the command prints 'Token check skipped', "
        "nothing needs a check: send the reviewer nothing and go on (#9225)."
    )
    assert rev_ext[4].title == "Score"
    assert rev_ext[4].commands == [
        "uv run open-interpretability score --task ex/k/score.task.json "
        "--judge-model external/<judge model ID>"
    ]
    assert rev_ext[5].title == "Review" and rev_ext[5].note == draw_steps._INDEPENDENT

    c_sup = Candidate(
        kind="superposition",
        model="m/a",
        slug="m/a/L0/S1",
        weight=1.0,
        rationale="r",
        audit="--model m/a --layer 0",
        commands=["open-interpretability superpositions show --id 1"],
    )
    rev_spy = []
    orig_review = draw_steps._review

    def spy_review(sub, out_arg, corp, rev, *, independent, others=draw_steps.NO_OTHERS):
        rev_spy.append((out_arg, independent))
        return orig_review(sub, out_arg, corp, rev, independent=independent)

    monkeypatch.setattr(draw_steps, "_review", spy_review)
    sup_steps = draw_steps._run(c_sup, "k", "ex/k", "corp.jsonl", None, None)
    assert sup_steps[0].title == "Write the superposition's definition"
    # Non-REVIEW_KINDS review step passes independent=False and forwards out="ex/k".
    assert rev_spy[-1][0] == "ex/k" and rev_spy[-1][1] is False
    assert sup_steps[-1].title == "Review" and sup_steps[-1].note == ""
    assert "--audit-file submissions/k.json" in sup_steps[-1].commands[0]
    assert "--corpus corp.jsonl" in sup_steps[-7].commands[0]
    monkeypatch.setattr(draw_steps, "_review", orig_review)

    # steps(): default corpus="corpus.jsonl", ledger + seed + known + key forwarded to _claim/_post.
    plan_s = Plan(seed=55, choice=c_has_slug, candidates=[c_has_slug], explored=False)
    all_steps = draw_steps.steps(plan_s, ledger="wiki/ledger/x.json")
    assert "git add wiki/ledger/x.json" in all_steps[0].commands
    assert "seed: 55" in all_steps[0].commands[-1]
    assert all_steps[0].note == ""
    assert "--corpus corpus.jsonl" in all_steps[2].commands[0]
    assert "Revise m-a-L0-N0-positive" in all_steps[-1].commands[3]


def test_crossref_poles_pinned_side_http_describe_and_format(tmp_path, record, monkeypatch):
    import importlib.metadata as meta_mod

    import openinterpretability.harness.crossref as h_cr
    import openinterpretability.harness.dictionaries as h_dict

    # _poles: skipped non-neuron record first (kills continue -> break), counts revisions properly.
    prov1 = ExperimentProvenance(
        corpus="c",
        corpus_sha256="a" * 64,
        n_snippets=1,
        tokens_scanned=10,
        selection="random",
        model_revision="rev1",
        dtype="float32",
        harness_version="0.6.4",
    )
    prov2 = prov1.model_copy(update={"model_revision": "rev2"})
    r_head = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={
                    "identifier": HeadIdentifier(
                        model_name=record.submission.identifier.model_name,
                        layer=record.submission.identifier.layer,
                        head_idx=0,
                    )
                }
            )
        }
    )
    r1 = record.model_copy(
        update={"submission": record.submission.model_copy(update={"provenance": prov1})}
    )
    r2 = r1.model_copy(deep=True)
    r3 = record.model_copy(
        update={"submission": record.submission.model_copy(update={"provenance": prov2})}
    )
    poles = crossref._poles([r_head, r1, r2, r3])
    slug = r1.submission.identifier.slug
    assert poles[slug][1]["rev1"] == 2 and poles[slug][1]["rev2"] == 1

    # _pinned: ignores None, picks most common string (not count, not second element).
    assert crossref._pinned(Counter({None: 10, "rev1": 2, "rev2": 1})) == "rev1"
    assert crossref._pinned(Counter({None: 3})) is None

    # _side: preserves channel and rounds cosine, chance, percentile to 4 decimals (not 5/None).
    fake_side = SimpleNamespace(
        matches=[SimpleNamespace(feature_idx=7, cosine=0.12346, channel="mlp_in")],
        chance=0.01236,
        percentile=99.12346,
    )
    side_out = crossref._side(fake_side)
    assert side_out.matches[0].channel == "mlp_in"
    assert side_out.matches[0].cosine == 0.1235
    assert side_out.chance == 0.0124
    assert side_out.percentile == 99.1235

    # crossref(): nested out dir, default k=5, revision forwarding, read_side present & None.
    loaded_args, align_k = [], []
    spec = SimpleNamespace(
        name="d1", kind="sae", repo="r", revision="drev", file=lambda lyr: f"L{lyr}.pt"
    )
    monkeypatch.setattr(crossref, "dictionaries_for", lambda _m, _lyr: ["d1"])
    monkeypatch.setattr(h_dict, "dictionary_spec", lambda _name: spec)
    read_val = [fake_side]
    monkeypatch.setattr(
        h_cr,
        "align_layer",
        lambda _r, _s, _lyr, poles_arg, k=5: (
            align_k.append(k) or {p: (fake_side, read_val[0]) for p in poles_arg}
        ),
    )
    out_file = tmp_path / "deep" / "dir" / "align.jsonl"
    wrote = crossref.crossref(
        [r1, r2, r3],
        lambda m, rev: loaded_args.append((m, rev)) or "RUN",
        out=out_file,
    )
    assert wrote == 1
    assert loaded_args == [(r1.submission.identifier.model_name, "rev1")]
    assert align_k == [5]
    saved = crossref.load_rows(out_file)[slug][0]
    assert saved.model_revision == "rev1" and saved.reads is not None

    read_val[0] = None
    out_file2 = tmp_path / "align2.jsonl"
    crossref.crossref([r1], lambda m, rev: "RUN", out=out_file2)
    assert crossref.load_rows(out_file2)[slug][0].reads is None

    # neuronpedia_url & neuronpedia_explanations forwarding.
    url_calls, exp_calls = [], []
    monkeypatch.setattr(
        crossref,
        "latent_url",
        lambda d, lyr, f, api=False: url_calls.append((d, lyr, f, api)) or "https://np",
    )
    assert crossref.neuronpedia_url(saved, 7, api=True) == "https://np"
    assert url_calls == [("d1", r1.submission.identifier.layer, 7, True)]

    monkeypatch.setattr(
        crossref,
        "latent_explanations",
        lambda d, lyr, f, timeout=20, **kw: exp_calls.append((d, lyr, f, timeout, kw)) or [],
    )
    assert crossref.neuronpedia_explanations(saved, 7) == []
    assert crossref.neuronpedia_explanations(saved, 7, timeout=15) == []
    assert exp_calls == [
        ("d1", r1.submission.identifier.layer, 7, 20, {}),
        ("d1", r1.submission.identifier.layer, 7, 15, {}),
    ]

    # user_agent: case-sensitive get_all("Project-URL") + repo URL containing ", ".
    class StrictMeta:
        def get_all(self, key):
            return ["Repository, https://example.com/a, b"] if key == "Project-URL" else None

    monkeypatch.setattr(meta_mod, "metadata", lambda _d: StrictMeta())
    assert "(+https://example.com/a, b)" in crossref.user_agent()

    # _get_json: case-sensitive User-Agent header, retries=-1 (0 calls), 500 retry, Retry-After.
    req_headers, timeouts, sleeps = [], [], []
    orig_req = urllib.request.Request  # noqa: S310

    def spy_req(url, headers=None):
        req_headers.append(dict(headers or {}))
        return orig_req(url, headers=headers or {})

    monkeypatch.setattr(urllib.request, "Request", spy_req)
    called_neg = []
    assert (
        crossref._get_json(
            "https://example.com",
            timeout=5.0,
            retries=-1,
            sleep=sleeps.append,
            opener=lambda r, timeout=None: called_neg.append(r),
        )
        is None
    )
    assert called_neg == [] and "User-Agent" in req_headers[-1]

    attempts = [0]

    def opener_500(req, timeout=None):
        timeouts.append(timeout)
        attempts[0] += 1
        if attempts[0] == 1:
            raise urllib.error.HTTPError(req.full_url, 500, "err", {"Retry-After": "1.5"}, None)
        return io.BytesIO(b'{"ok": 1}')

    got = crossref._get_json(
        "https://example.com", timeout=7.5, retries=1, sleep=sleeps.append, opener=opener_500
    )
    assert got == {"ok": 1} and timeouts == [7.5, 7.5] and sleeps == [1.5]

    # describe & registry_explanations & format_for_reviewer.
    t1 = datetime(2026, 1, 1, tzinfo=UTC)
    r_f = r1.model_copy(
        update={
            "submission": r1.submission.model_copy(
                update={
                    "identifier": FeatureIdentifier(
                        model_name=r1.submission.identifier.model_name,
                        layer=r1.submission.identifier.layer,
                        dictionary="d1",
                        feature_idx=7,
                    ),
                    "natural_language_explanation": "first-exp",
                }
            ),
            "verdict": r1.verdict.model_copy(update={"timestamp": t1, "status": "VERIFIED"}),
        }
    )
    r_f_tie = r_f.model_copy(
        update={
            "submission": r_f.submission.model_copy(
                update={"natural_language_explanation": "tie-exp"}
            )
        }
    )
    reg = crossref.registry_explanations([r1, r_f, r_f_tie])
    f_slug = crossref.feature_slug(saved, 7)
    assert reg[f_slug] == "first-exp"

    # describe: percentile == min_percentile kept, percentile < min skipped (continue not break),
    # |cosine| == chance skipped (continue not break), registry source, None text -> source None.
    row_low_pct = saved.model_copy(
        update={
            "writes": crossref.AlignmentSide(
                matches=[crossref.LatentMatch(feature_idx=1, cosine=0.5)],
                chance=0.1,
                percentile=50.0,
            ),
            "reads": crossref.AlignmentSide(
                matches=[
                    crossref.LatentMatch(feature_idx=2, cosine=0.2, channel="c1"),
                    crossref.LatentMatch(feature_idx=7, cosine=0.5, channel="c1"),
                    crossref.LatentMatch(feature_idx=8, cosine=0.6, channel="c1"),
                ],
                chance=0.2,
                percentile=95.0,
            ),
        }
    )
    f_slug_empty = crossref.feature_slug(saved, 8)
    described = crossref.describe(
        [row_low_pct],
        registry={f_slug: "reg-desc", f_slug_empty: ""},
        fetch=lambda _r, _f: None,
        min_percentile=95.0,
    )
    assert len(described) == 2
    assert described[0]["description"] == "reg-desc" and described[0]["source"] == "this registry"
    assert described[1]["description"] == "" and described[1]["source"] is None

    # format_for_reviewer: empty description skipped, reads channel, full header.
    fmt_items = [
        described[1],
        described[0],
        {
            "row": saved,
            "side": "writes",
            "match": crossref.LatentMatch(feature_idx=9, cosine=0.7),
            "description": "write-desc",
            "source": "gpt",
        },
    ]
    fmt = crossref.format_for_reviewer(fmt_items)
    assert fmt.startswith(
        "Sparse-dictionary latents whose weights align with this pole's, and what their "
        "authors' descriptions say they do. They are not measurements of this pole. Where "
        "a description disagrees with the hypothesis, write probes that tell them apart; "
        "where it agrees, the hypothesis may still be too broad or too narrow.\n"
    )
    assert "reads (via c1)" in fmt and "writes" in fmt
    assert "\n" in fmt and "XX" not in fmt and fmt.endswith("\n")
