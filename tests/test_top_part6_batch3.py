"""Unit tests for Part 6 Batch A modules."""

from __future__ import annotations

import builtins
import contextlib
import datetime as dt_mod
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import click
import pytest

from openinterpretability.answers import answer_review
from openinterpretability.checking import signing
from openinterpretability.cli import cli_costs
from openinterpretability.cli.runs import cli_patch
from openinterpretability.core.analysis.explanation import (
    ExplanationScores,
    JudgeScore,
    ScoredWindow,
)
from openinterpretability.core.analysis.patchscope import PatchscopeReading, PatchscopeReadout
from openinterpretability.explain import explain_plan
from openinterpretability.explain.running import explain_slots
from openinterpretability.scans import baseline


def test_answer_review_and_explain_plan_boundaries():
    assert answer_review.measurable(0.5, [0.5]) is False
    assert answer_review.measurable(0.0, []) is False
    assert answer_review.measurable(0.51, [0.5]) is True

    note = explain_plan._fallback_note({"all_cut": 0.0, "null_cuts": []}, 1.0)
    assert note == " (route-cut fallback: all-unit cut 0.000 < 1 nat)"


def test_explain_slots_alive_and_run_slots(tmp_path, monkeypatch):
    kill_calls = []

    def spy_kill(pid, sig):
        kill_calls.append((pid, sig))

    monkeypatch.setattr(os, "kill", spy_kill)
    assert explain_slots.alive(4242) is True
    assert kill_calls == [(4242, 0)]

    monkeypatch.chdir(tmp_path)
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    workers = []  # run_slots's default worker and memory reader, with no process (#9224)

    @contextlib.contextmanager
    def no_worker(log):
        workers.append(log.name)
        yield {}

    monkeypatch.setattr("openinterpretability.model_worker.shared_worker", no_worker)
    monkeypatch.setattr("openinterpretability.harness.memory.available_bytes", lambda: None)

    class FakeProc:
        def wait(self):
            return 0

    flushes = []
    orig_print = builtins.print

    def spy_print(*args, **kw):
        flushes.append((args, kw.get("flush")))
        return orig_print(*args, **kw)

    monkeypatch.setattr(builtins, "print", spy_print)
    assert (
        explain_slots.run_slots(1, ["prog", "--run"], popen=lambda *_a, **_kw: FakeProc(), now=now)
        == 0
    )
    # Calling again with the same timestamp exercises exist_ok=True.
    assert (
        explain_slots.run_slots(1, ["prog", "--run"], popen=lambda *_a, **_kw: FakeProc(), now=now)
        == 0
    )
    slot_prints = [f for a, f in flushes if a and str(a[0]).startswith("slot 1: ")]
    assert slot_prints == [True, True]

    # Exercise now=None path with a datetime proxy verifying datetime.now(UTC).
    tz_seen = []

    class FakeDatetime:
        @classmethod
        def now(cls, tz=None):
            tz_seen.append(tz)
            return datetime(2026, 6, 1, 13, 0, 0, tzinfo=tz)

    proxy_dt = SimpleNamespace(UTC=UTC, datetime=FakeDatetime)
    monkeypatch.setitem(sys.modules, "datetime", proxy_dt)
    assert explain_slots.run_slots(1, ["prog"], popen=lambda *_a, **_kw: FakeProc()) == 0
    assert tz_seen == [UTC]
    assert dt_mod.UTC is UTC
    assert workers == ["worker.log"] * 3


def test_signing_needs_reproduction_and_gate(tmp_path, monkeypatch, capsys):
    rec = tmp_path / "wiki" / "experiments" / "m" / "r.json"
    rec.parent.mkdir(parents=True)
    rec.write_text("{}")
    ts = datetime(2026, 5, 1, tzinfo=UTC)
    verify_calls = []

    def spy_verify(path, signers, at=None):
        verify_calls.append((path, signers, at))
        return True

    monkeypatch.setattr(signing, "verify_record", spy_verify)
    monkeypatch.chdir(tmp_path)
    rel = "wiki/experiments/m/r.json"
    assert signing.needs_reproduction([rel], "signers", {rec.resolve(): ts}) is False
    assert verify_calls == [(Path(rel), "signers", ts)]

    assert signing._gate(["gate", "--base-ref"]) == 2
    assert capsys.readouterr().err == "usage: signing.py gate --base-ref REF FILE...\n"

    signer_calls = []
    monkeypatch.setattr(
        signing,
        "allowed_signers_text",
        lambda path, ref=None: signer_calls.append((path, ref)) or "S",
    )
    monkeypatch.setattr(signing, "landing_times", lambda _ref: {})
    monkeypatch.setattr(signing, "needs_reproduction", lambda *_a: False)
    assert signing._gate(["gate", "--base-ref", "main"]) == 0
    assert signer_calls == [(signing.ALLOWED_SIGNERS, "main")]
    assert capsys.readouterr().out == "false\n"


def test_cli_patch_options_metadata():
    @click.command()
    @cli_patch.patch_options
    def dummy(patch_ref, evidence_out):
        return patch_ref, evidence_out

    params = {p.name: p for p in dummy.params}
    ev = params["evidence_out"]
    assert ev.opts == ["--evidence-out"]
    assert ev.default is None
    assert isinstance(ev.type, click.Path)
    assert ev.type.dir_okay is False
    assert ev.type.type is Path
    assert ev.help == "--patch: write the result here, for `patch seal --evidence`."

    pr = params["patch_ref"]
    assert pr.opts == ["--patch"]
    assert pr.default is None
    assert pr.help == (
        "Run on the base model with this patch applied (a stored id or a draft file). "
        "The result goes to --evidence-out, never to the registry."
    )


def test_cli_costs_reported_usd_session_and_registry(tmp_path, record, monkeypatch):
    # reported_usd: entry without llm_calls, two priced sessions + one unpriced session.
    dollars, unpriced = cli_costs.reported_usd(
        [{}],
        [{"total_cost_usd": 1.0}, {"total_cost_usd": 0.25}, {"duration_ms": 100}],
    )
    assert dollars == 1.25 and unpriced == 1

    # _session: two sessions accumulating usage, 3_003_001 ms distinguishes /60000 vs /60001.
    s1 = {
        "usage": {
            "input_tokens": 10,
            "cache_read_input_tokens": 2,
            "cache_creation_input_tokens": 3,
            "output_tokens": 4,
        },
        "duration_ms": 3_003_001,
        "num_turns": 2,
        "total_cost_usd": 0.5,
        "driver": {"provider": "p1", "model": "m1"},
    }
    s2 = {
        "usage": {"input_tokens": 20, "output_tokens": 6},
        "duration_ms": None,
        "num_turns": None,
        "total_cost_usd": 0.25,
        "driver": {"provider": "p2", "model": "m2"},
    }
    assert cli_costs._session([s1, s2]) == (
        "2 sessions, 50.1 min, 2 turns, 35 input (2 cache reads) + 10 output tokens, "
        "$0.75, driven by p1/m1, p2/m2"
    )
    # 8999 ms + two None sessions: 8999/60000=0.14998 (0.1) vs (8999+2)/60000=0.15002 (0.2).
    assert cli_costs._session(
        [{"duration_ms": 8999, "num_turns": 0}, {"duration_ms": None}, {"duration_ms": None}]
    ).startswith("3 sessions, 0.1 min, ")
    assert cli_costs._session([{"duration_ms": 0, "num_turns": 0}]) == (
        "1 session, 0.0 min, 0 turns, 0 input (0 cache reads) + 0 output tokens"
    )

    # registry_costs: record with verdict=None + exact column header.
    import openinterpretability.builder.compiler as comp_mod
    import openinterpretability.core.costs as costs_mod

    seen_rows = []
    rec_no_verdict = record.model_copy(update={"verdict": None})

    def spy_by_agent(items):
        seen_rows.extend(list(items))
        return [
            {
                "agent": "proposer",
                "model": "m/x",
                "priced": 1,
                "experiments": 1,
                "mean_usd": 0.123,
                "usd_per_verified": 0.123,
            }
        ]

    monkeypatch.setattr(comp_mod, "load_records", lambda _d: [rec_no_verdict])
    monkeypatch.setattr(costs_mod, "by_agent", spy_by_agent)
    out = cli_costs.registry_costs(tmp_path)
    assert seen_rows[0][0] is None
    lines = out.splitlines()
    assert lines[1] == (
        f"  {'role':<9} {'model':<40} {'priced':>11} {'mean':>8} {'per VERIFIED':>13}"
    )


def test_baseline_blind_reading_rescored_summarise_and_report():
    # blind_reading: returns None when no reading matches BASELINE_SCALE at lowest layer.
    ro = PatchscopeReadout(
        prompts={baseline.BASELINE_PROMPT: "p"},
        placeholder="x",
        max_new_tokens=8,
        control_seed=0,
        readings=[
            PatchscopeReading(
                prompt=baseline.BASELINE_PROMPT,
                layer=0,
                scale=baseline.BASELINE_SCALE + 1.0,
                text="t",
                control_text="c",
            )
        ],
    )
    assert baseline.blind_reading(ro) is None

    # rescored: exact ValueError messages and updated explanation / judge_model.
    w = ScoredWindow(
        text="hi",
        tokens=["hi"],
        highlighted=[0],
        activations=[1.0],
        label=True,
        quantile=0,
    )
    js = JudgeScore(
        balanced_accuracy=0.8,
        true_positive_rate=0.8,
        false_positive_rate=0.2,
        recall_by_quantile=[],
    )
    scores = ExplanationScores(
        slug="m/L0/N0-positive",
        explanation="old",
        judge_model="old-j",
        seed=0,
        threshold=0.5,
        window_tokens=4,
        quantiles=1,
        quantile_edges=[0.5],
        corpus="c",
        corpus_sha256="a" * 64,
        candidate_windows=1,
        active_windows=1,
        detection=js,
        fuzzing=js,
        detection_windows=[w],
        fuzzing_windows=[w],
    )
    with pytest.raises(ValueError, match=r"^one detection answer per window$"):
        baseline.rescored(scores, "new", detection=[True, False])
    with pytest.raises(ValueError, match=r"^one fuzzing answer per window$"):
        baseline.rescored(scores, "new", fuzzing=[True, False])
    re_sc = baseline.rescored(scores, "new exp", judge_model="new-j", detection=[True])
    assert re_sc.explanation == "new exp"
    assert re_sc.judge_model == "new-j"

    # summarise(): tie (d == 0) counts toward baseline_at_least_agent.
    def make_row(
        eid,
        reading,
        *,
        dev=False,
        selection="random",
        status="VERIFIED",
        judged=True,
        a_det=0.8,
        b_det=0.8,
    ):
        return baseline.BaselineRow(
            experiment_id=eid,
            slug=f"m/L0/N{eid}-positive",
            status=status,
            selection=selection,
            dev=dev,
            reading=reading,
            agent_explanation="a",
            baseline_explanation="b",
            judge_model="j",
            baseline_judge_model="j" if judged else None,
            agent={"detection": a_det, "fuzzing": None, "embedding": None},
            baseline={"detection": b_det, "fuzzing": None, "embedding": None},
        )

    s_tie = baseline.summarise(
        [make_row("1", "r1", a_det=0.8, b_det=0.8), make_row("2", "r2", a_det=0.8, b_det=0.4)],
        "detection",
    )
    assert s_tie["baseline_at_least_agent"] == 0.5

    # report(): 11 distinct readings (so most_common(10) != 11/None), judged vs unjudged,
    # dev/random/VERIFIED group filters, tie group (sign_test_p=None -> "—").
    rows = [
        make_row(
            "0",
            "r0",
            dev=False,
            selection="random",
            status="VERIFIED",
            judged=True,
            a_det=0.7,
            b_det=0.7,
        ),
        make_row(
            "1",
            "r0",
            dev=False,
            selection="random",
            status="REFUTED",
            judged=False,
            a_det=0.7,
            b_det=0.7,
        ),
        make_row(
            "2",
            "r1",
            dev=True,
            selection="random",
            status="VERIFIED",
            judged=True,
            a_det=0.7,
            b_det=0.7,
        ),
    ]
    for i in range(2, 11):
        rows.append(
            make_row(
                str(i + 1),
                f"r{i}",
                dev=False,
                selection="attribution",
                status="REFUTED",
                judged=False,
                a_det=0.7,
                b_det=0.7,
            )
        )
    md = baseline.report(rows)
    lines = md.splitlines()
    assert lines[0] == "# Patchscope readout as a blind proposer baseline"
    assert lines[1] == ""
    assert lines[2] == (
        "Generated by `open-interpretability patchscope-baseline`. Do not edit. "
        "Method: `openinterpretability/scans/baseline.py` and docs/PROTOCOL.md §4."
    )
    assert lines[3] == ""
    assert f"`{baseline.TEMPLATE.format('<reading>')}`" in lines[4]
    assert "(2 of 12)." in lines[4]
    assert lines[5] == ""
    assert lines[6] == (
        "| Group | Metric | n | Agent | Baseline | Baseline − agent | Baseline ≥ agent "
        "| Sign test p |"
    )
    assert lines[7] == "| --- | --- | --- | --- | --- | --- | --- | --- |"
    assert "| Held-out, randomly selected units | detection | 2 |" in md
    assert "| Held-out, VERIFIED | detection | 1 |" in md
    assert "| 100% | — |" in md
    assert lines[-2] == ""
    assert lines[-1].startswith("11 distinct readings over 12 experiments. The most common: ")
    # Exactly 10 items in common separated by ", " (r10 excluded because most_common(10)).
    common_part = lines[-1].split("The most common: ", 1)[1].removesuffix(".")
    assert common_part.startswith("'r0' ×2, 'r1' ×1, ")
    assert len(common_part.split(", ")) == 10
    assert "'r10'" not in common_part
