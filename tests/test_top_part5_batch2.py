"""Unit tests for Part 5 Wave 2 top-level modules."""

from __future__ import annotations

import contextlib
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import click
import pytest

from openinterpretability import show
from openinterpretability.cli.auditing import cli_submission
from openinterpretability.cli.runs import cli_loop
from openinterpretability.core.analysis.examples import ActivatingExample, OppositePole
from openinterpretability.core.analysis.explanation import ExplanationScores, JudgeScore
from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.paths import DEFAULT_SUBMISSIONS_DIR
from openinterpretability.core.schemas import (
    AdversarialTestResult,
    CorrelatedNeuron,
    ExperimentProvenance,
    Histogram,
    NeuronIdentifier,
    ReviewMetrics,
    ReviewPolicy,
    ScanEvidence,
)
from openinterpretability.planning import planner_claims


def test_cli_loop_run_loop_and_git(tmp_path, monkeypatch, capsys):
    import openinterpretability.loops.experiment_loop as exp_mod
    import openinterpretability.runner_cache as rc_mod

    run_calls = []

    def fake_run(cmd, **kwargs):
        run_calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=1, stdout="", stderr="bad err\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(click.ClickException, match=r"^git status failed: bad err$"):
        cli_loop._git("status")
    assert run_calls[0][0] == ["git", "status"]

    monkeypatch.undo()
    wt = tmp_path / "wt"
    wt.mkdir()
    seen_wt, seen_opt, seen_loop = [], [], []

    def fake_wt(path=None):
        seen_wt.append(path)
        return tmp_path, wt

    def fake_options(*args, **kwargs):
        seen_opt.append((args, kwargs))
        return SimpleNamespace(args=args, kwargs=kwargs)

    class FakeLoop:
        def __init__(self, *args):
            seen_loop.append(args)

        def run(self):
            return 7

    monkeypatch.setattr(cli_loop, "loop_worktree", fake_wt)
    monkeypatch.setattr(rc_mod, "keep", lambda: None)
    monkeypatch.setattr(exp_mod, "Options", fake_options)
    monkeypatch.setattr(exp_mod, "Loop", FakeLoop)
    monkeypatch.chdir(tmp_path)

    def plan_fn(*_a):
        return None

    assert cli_loop.run_loop("same", "same", plan_fn, worktree=wt, sessions="S") == 7
    assert seen_wt == [wt]
    assert capsys.readouterr().err == (
        "warning: same both proposes and reviews, so reviews are "
        "self-reviewed; pass another --reviewer for independent ones.\n"
    )
    assert seen_opt[0] == (
        ("same", "same", 0.7, None, False, 3),
        {"local": False, "sessions": "S", "batch": None, "asks": None, "priority_only": False},
    )
    assert seen_loop[0] == (
        seen_loop[0][0],
        tmp_path / "logs" / "loop",
        0,
        3,
        plan_fn,
        planner_claims.unit_claims,
        time.sleep,
    )

    seen_opt.clear()
    seen_loop.clear()
    monkeypatch.chdir(tmp_path)
    assert cli_loop.run_loop("p", "r", plan_fn, local=True) == 7
    assert seen_loop[0][5] is not planner_claims.unit_claims
    assert seen_loop[0][5]() == []
    assert seen_opt[0][1]["local"] is True


def test_show_unit_record_evidence_and_helpers(tmp_path, record, monkeypatch):
    r_unrev = record.model_copy(update={"verdict": None})
    r_early = record.model_copy(
        update={
            "verdict": record.verdict.model_copy(
                update={
                    "timestamp": datetime(1970, 1, 1, 0, 0, 0, 500000, tzinfo=UTC),
                    "notes": "n" * 401,
                }
            )
        }
    )
    r_late = record.model_copy(
        update={
            "verdict": record.verdict.model_copy(
                update={"timestamp": datetime(2026, 11, 20, 0, 0, tzinfo=UTC)}
            )
        }
    )
    udir = tmp_path / "unit"
    udir.mkdir()
    (udir / "z.json").write_text(r_late.model_dump_json())
    (udir / "a.json").write_text(r_early.model_dump_json())
    (udir / "m.json").write_text(r_unrev.model_dump_json())

    out_unit_short = show.show_unit(udir)
    assert ("n" * 399 + "…") in out_unit_short
    assert ("n" * 401) not in out_unit_short

    out_unit = show.show(udir, full=True)
    assert ("n" * 401) in out_unit
    assert out_unit.startswith(f"3 experiment(s) in {udir}, oldest first\n\n")
    pos_m = out_unit.index(" · m · not reviewed")
    pos_a = out_unit.index(" · a · VERIFIED")
    pos_z = out_unit.index(" · z · VERIFIED")
    assert pos_m < pos_a < pos_z
    assert "\n\n==" in out_unit

    seen_full = []
    orig_show_unit = show.show_unit
    monkeypatch.setattr(
        show, "show_unit", lambda p, full=False: seen_full.append(full) or orig_show_unit(p, full)
    )
    show.show(udir)
    show.show(udir, full=True)
    assert seen_full == [False, True]
    monkeypatch.undo()

    sub_full = record.submission.model_copy(
        update={
            "submitting_agent_model": "same/m",
            "supersedes": "exp-0",
            "max_activation": 2.0,
            "lookahead": record.submission.lookahead.model_copy(
                update={"is_lookahead": True, "target_upcoming_tokens": ["x"]}
            ),
            "provenance": ExperimentProvenance(
                corpus="c",
                corpus_sha256="a" * 64,
                n_snippets=10,
                tokens_scanned=100,
                selection="manual",
                seed=None,
                dtype="float32",
                harness_version="0.6.4",
            ),
        }
    )
    metrics = ReviewMetrics(
        specificity=0.9,
        sensitivity=0.8,
        balanced_accuracy=0.85,
        counterfactual_reproduction=1.0,
        lookahead_consistent=True,
        independent_review=True,
        gates={"specificity": False, "sensitivity": False},
    )
    ks = JudgeScore(
        balanced_accuracy=0.75,
        true_positive_rate=0.8,
        false_positive_rate=0.3,
        recall_by_quantile=[],
    )
    exp_scores = ExplanationScores(
        slug=sub_full.identifier.slug,
        explanation="e",
        judge_model="j",
        seed=0,
        threshold=0.5,
        window_tokens=32,
        quantiles=4,
        quantile_edges=[0.5, 1.0],
        corpus="c",
        candidate_windows=10,
        active_windows=5,
        detection=ks,
        fuzzing=ks,
    )
    probes = [
        AdversarialTestResult(
            kind="hard_negative",
            prompt="p1",
            passed=False,
            expected_active=True,
            activation=0.1,
            measured=True,
        ),
        AdversarialTestResult(
            kind="counterfactual",
            prompt="p2",
            passed=False,
            expected_active=True,
            activation=0.2,
            expected_delta=0.5,
            observed_delta=0.1,
            measured=True,
        ),
    ]
    rec_rich = record.model_copy(
        update={
            "submission": sub_full,
            "verdict": record.verdict.model_copy(
                update={
                    "reviewer_agent_model": "same/m",
                    "policy": ReviewPolicy(),
                    "metrics": metrics,
                    "explanation_scores": exp_scores,
                    "adversarial_test_results": probes,
                    "notes": "n" * 401,
                }
            ),
        }
    )
    rec_path = tmp_path / "r1.json"
    md_path = tmp_path / "r1.md"
    disc_prefix = "first ## Discussion second "
    disc_body = disc_prefix + "d" * (1201 - len(disc_prefix))
    md_path.write_text(
        "# Title\n## Discussion\n<!-- multi\nline -->first\n## Discussion\nsecond "
        + "d" * (1201 - len(disc_prefix))
    )
    seen_disc = []
    orig_disc = show._discussion
    monkeypatch.setattr(show, "_discussion", lambda p: seen_disc.append(p) or orig_disc(p))
    out_r_short = show.show_record(rec_rich, rec_path)
    assert seen_disc == [md_path] and seen_disc[0].name == "r1.md"
    assert (
        f"== {sub_full.identifier.slug} · r1 · VERIFIED 0.86 "
        f"(protocol {ReviewPolicy().protocol_version}) · self-reviewed" in out_r_short
    )
    assert "Proposer same/m · reviewer same/m · selection manual · supersedes exp-0" in out_r_short
    assert "mechanism lookahead · max activation 2.000" in out_r_short
    assert "Failed gates: specificity, sensitivity" in out_r_short
    assert (
        "specificity 0.90 · sensitivity 0.80 · balanced accuracy 0.85 · counterfactuals 1.00"
        in out_r_short
    )
    assert "Explanation scores: detection 0.75 · fuzzing 0.75" in out_r_short
    assert "✗ hard negative: 0.100, expected active: p1" in out_r_short
    assert "✗ counterfactual: Δ 0.100 vs expected 0.500: p2" in out_r_short
    assert ("n" * 399 + "…") in out_r_short
    assert (disc_body[:1199] + "…") in out_r_short
    assert disc_body not in out_r_short
    assert "multi" not in out_r_short
    assert "## Discussion second" in out_r_short

    out_r_full = show.show_record(rec_rich, rec_path, full=True)
    assert ("n" * 401) in out_r_full
    assert disc_body in out_r_full

    rec_plain = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={
                    "provenance": None,
                    "supersedes": None,
                    "max_activation": 0.0,
                    "lookahead": record.submission.lookahead.model_copy(
                        update={"is_lookahead": False, "target_upcoming_tokens": []}
                    ),
                }
            ),
            "verdict": record.verdict.model_copy(update={"policy": None}),
        }
    )
    out_plain = show.show_record(rec_plain)
    first_line = out_plain.splitlines()[0]
    assert (
        first_line == f"== {rec_plain.submission.identifier.slug} · VERIFIED 0.86 (protocol < 0.2)"
    )
    assert out_plain.splitlines()[1] == (
        f"Proposer {rec_plain.submission.submitting_agent_model} · "
        f"reviewer {rec_plain.verdict.reviewer_agent_model}"
    )
    assert "Tokens: '\"', \"'\" · mechanism retrospective\n" in out_plain
    assert "max activation" not in out_plain
    assert out_plain.endswith("Failed probes: 0 of 1")

    sub_out = show.show_submission(rec_plain.submission)
    assert "\nHypothesis:\n" in sub_out

    ex_long = ActivatingExample(
        text="".join(f"t{i}" for i in range(15)) + "\nend",
        tokens=[f"t{i}" for i in range(15)] + ["\n", "e1", "e2", "e3"],
        activations=[0.0] * 10 + [0.5] + [0.0] * 8,
        max_activation=0.5,
        max_token_index=10,
    )
    ev = ScanEvidence(
        identifier=record.submission.identifier,
        top_examples=[ex_long] * 6,
        activation_histogram=Histogram(bin_edges=[0.0, 0.2, 0.6], counts=[50, 50]),
        correlated_neurons=[
            CorrelatedNeuron(
                neuron_idx=i,
                pole="positive",
                coactive_tokens=10,
                spearman=0.5,
                pearson=0.5,
                coactivation_lift=2.0,
                coactivation_lift_lower=1.5,
            )
            for i in range(6)
        ],
        opposite_pole=OppositePole(pole="negative", top_examples=[ex_long]),
    )
    ev_path = tmp_path / "ev.json"
    ev_path.write_text(ev.model_dump_json())
    ev_short = show.show_evidence(ev)
    assert "≥ 0.25×max on at least 50.0% of tokens" in ev_short
    assert "Top examples (5 of 6)" in ev_short
    assert (
        "Co-activating poles: N0+ (lift ≥ 1.5), N1+ (lift ≥ 1.5), "
        "N2+ (lift ≥ 1.5), N3+ (lift ≥ 1.5), N4+ (lift ≥ 1.5)\n" in ev_short
    )
    assert "N5+" not in ev_short
    assert "…t2t3t4t5t6t7t8t9[t10]t11t12" in ev_short
    assert "t13" not in ev_short

    ev_full = show.show(ev_path, full=True)
    assert "Top examples (6 of 6)" in ev_full
    assert "    0.500  t0t1t2t3t4t5t6t7t8t9[t10]t11t12t13t14⏎e1e2e3" in ev_full
    assert (
        "Opposite pole (negative) peak 0.500: t0t1t2t3t4t5t6t7t8t9[t10]t11t12t13t14⏎e1e2e3"
        in ev_full
    )

    ev_zero = ev.model_copy(
        update={
            "top_examples": [ex_long.model_copy(update={"max_activation": 0.0})],
            "correlated_neurons": [],
            "opposite_pole": None,
        }
    )
    assert "×max" not in show.show_evidence(ev_zero)

    assert show._tokens(["a", "b"], n=2) == "'a', 'b'"
    assert show._tokens(["a", "b", "c"], n=2) == "'a', 'b' (+1)"
    assert show._clip("abcd", False, chars=4) == "abcd"
    assert show._clip("abcde", False, chars=4) == "abc…"


def test_cli_submission_readouts_build_sister_and_write(tmp_path, record, monkeypatch, capsys):
    import openinterpretability.builder.archive.wiki as wiki_mod
    import openinterpretability.cli.auditing.cli_evidence as cli_ev_mod
    import openinterpretability.core.costs as costs_mod
    import openinterpretability.corpora.wordnet as wn_mod
    import openinterpretability.crossmodel.sisters as sisters_mod
    import openinterpretability.harness.patchscope as ps_mod
    import openinterpretability.harness.specificity as spec_mod
    import openinterpretability.harness.steering as steer_mod
    import openinterpretability.harness.steering_units.head as head_mod
    import openinterpretability.harness.units as units_mod
    import openinterpretability.harness.wiring as wiring_mod
    import openinterpretability.scans.prior_art as pa_mod

    stages = []

    @contextlib.contextmanager
    def spy_stage(name):
        stages.append(name)
        yield

    monkeypatch.setattr(costs_mod, "stage", spy_stage)

    sub = record.submission.model_copy(update={"max_activation": 2.5})
    runner = SimpleNamespace(tokenizer=object())
    no_tok = SimpleNamespace(tokenizer=None)

    monkeypatch.setattr(units_mod, "submission_unit", lambda s: ("UNIT", s))
    monkeypatch.setattr(ps_mod, "write_direction", lambda r, u: None)
    assert cli_submission.read_patchscope(runner, sub) is None

    def fake_write_dir(r, u):
        assert r is runner or r is no_tok
        assert u == ("UNIT", sub)
        return "DIR"

    monkeypatch.setattr(ps_mod, "write_direction", fake_write_dir)
    assert cli_submission.read_patchscope(no_tok, sub) is None
    monkeypatch.setattr(ps_mod, "patchscope", lambda r, lyr, d: (r, lyr, d))
    assert cli_submission.read_patchscope(runner, sub) == (runner, sub.identifier.layer, "DIR")
    assert capsys.readouterr().err == "Reading the output direction back through a Patchscope…\n"
    assert stages[-1] == "patchscope"

    monkeypatch.setattr(pa_mod, "enabled", lambda: False)
    monkeypatch.setattr(pa_mod, "find_prior_art", lambda s, r: ("PA", s, r))
    assert cli_submission.read_prior_art(runner, sub) == ("PA", sub, runner)
    assert capsys.readouterr().err == ""
    monkeypatch.setattr(pa_mod, "enabled", lambda: True)
    assert cli_submission.read_prior_art(runner, sub) == ("PA", sub, runner)
    assert capsys.readouterr().err == "Looking up prior art on Neuronpedia…\n"

    monkeypatch.setattr(units_mod, "submission_unit", lambda _s: units_mod.HeadUnit(0, 0))
    assert cli_submission.read_steering(runner, sub.model_copy(update={"top_examples": []})) is None
    head = units_mod.HeadUnit(0, 0)
    monkeypatch.setattr(
        head_mod, "head_direction", lambda r, u, ex: ("THETA", 0.5) if r is runner else None
    )
    monkeypatch.setattr(
        steer_mod,
        "steering_samples",
        lambda r, u, m, *, output_effect, direction: (u, m, output_effect, direction),
    )
    assert cli_submission.read_steering(runner, sub) == (head, 0.5, None, "THETA")
    monkeypatch.setattr(units_mod, "submission_unit", lambda s: ("UNIT", s))
    assert (
        cli_submission.read_steering(runner, sub.model_copy(update={"max_activation": 0.0})) is None
    )
    assert cli_submission.read_steering(no_tok, sub) is None
    from openinterpretability.harness import kl_steering as kl_mod

    class Samples(tuple):
        def model_copy(self, update):
            return (*self, update)

    monkeypatch.setattr(
        steer_mod,
        "steering_samples",
        lambda r, u, m, *, output_effect: Samples((r, u, m, output_effect)),
    )
    monkeypatch.setattr(kl_mod, "kl_steered_texts", lambda r, u, m: ("KL", r, u, m))
    sub = sub.model_copy(update={"output_effect": "Writes French."})
    assert cli_submission.read_steering(runner, sub) == (
        runner,
        ("UNIT", sub),
        2.5,
        "Writes French.",
        {"kl_calibrated": ("KL", runner, ("UNIT", sub), 2.5)},
    )
    assert capsys.readouterr().err == (
        "Continuing neutral prompts with the head pushed and ablated…\n"
        "Continuing neutral prompts with the unit clamped and ablated…\n"
    )
    assert stages[-1] == "steering"

    draft_syn = SimpleNamespace(
        wordnet_synset="dog.n.01", output_effect="Writes dogs.", model_copy=lambda update: update
    )
    draft_none = SimpleNamespace(wordnet_synset=None)
    monkeypatch.setattr(wn_mod, "lexicon", lambda: None)
    assert cli_submission.read_specificity(runner, sub, draft_syn) is None
    fake_lex = SimpleNamespace(has=lambda s: s == "dog.n.01")
    monkeypatch.setattr(wn_mod, "lexicon", lambda: fake_lex)
    assert (
        cli_submission.read_specificity(
            runner, sub.model_copy(update={"max_activation": 0.0}), draft_syn
        )
        is None
    )
    assert cli_submission.read_specificity(no_tok, sub, draft_syn) is None
    monkeypatch.setattr(wn_mod, "peak_words", lambda exs: ["dog"])
    assert (
        cli_submission.read_specificity(runner, sub, SimpleNamespace(wordnet_synset="bad.n.01"))
        is None
    )
    assert capsys.readouterr().err == "Skipping the WordNet check: no noun synset 'bad.n.01'.\n"
    monkeypatch.setattr(spec_mod, "specificity", lambda *a: a)
    res_spec = cli_submission.read_specificity(runner, sub, draft_syn)
    assert res_spec == (runner, ("UNIT", sub), fake_lex, "dog.n.01", "proposer", 2.5, ["dog"])
    assert capsys.readouterr().err == "Measuring dog.n.01 words against its sibling categories…\n"
    assert stages[-1] == "specificity"

    monkeypatch.setattr(wn_mod, "categorise", lambda peaks, lex: SimpleNamespace(groups=[]))
    assert cli_submission.read_specificity(runner, sub, draft_none) is None
    monkeypatch.setattr(
        wn_mod,
        "categorise",
        lambda peaks, lex: SimpleNamespace(groups=[SimpleNamespace(synset="cat.n.01")]),
    )
    res_peak = cli_submission.read_specificity(runner, sub, draft_none)
    assert res_peak[3:5] == ("cat.n.01", "peak_words")
    assert capsys.readouterr().err == "Measuring cat.n.01 words against its sibling categories…\n"

    monkeypatch.setattr(wiring_mod, "weight_wiring", lambda r, u: ("W", r, u))
    assert cli_submission.read_wiring(runner, sub) == ("W", runner, ("UNIT", sub))
    assert capsys.readouterr().err == "Reading the unit's wiring from the weights…\n"
    assert stages[-1] == "wiring"

    def bad_wiring(_r, _u):
        raise ArchitectureNotSupportedError("no mlp")

    monkeypatch.setattr(wiring_mod, "weight_wiring", bad_wiring)
    assert cli_submission.read_wiring(runner, sub) is None
    assert capsys.readouterr().err == (
        "Reading the unit's wiring from the weights…\nSkipping wiring: no mlp\n"
    )

    monkeypatch.setattr(cli_submission, "read_patchscope", lambda r, s: ("ps", r, s))
    monkeypatch.setattr(cli_submission, "read_steering", lambda r, s: ("st", r, s))
    monkeypatch.setattr(cli_submission, "read_specificity", lambda r, s, d: ("sp", r, s, d))
    monkeypatch.setattr(cli_submission, "read_wiring", lambda r, s: ("wi", r, s))
    monkeypatch.setattr(cli_submission, "read_prior_art", lambda r, s: ("pa", r, s))
    monkeypatch.setattr(cli_submission, "read_self_check", lambda r, s, d: ("sc", r, s, d))
    assert cli_submission.readouts(runner, sub, draft_syn) == {
        "patchscope": ("ps", runner, sub),
        "steering": ("st", runner, sub),
        "wordnet_specificity": ("sp", runner, sub, draft_syn),
        "wiring": ("wi", runner, sub),
        "prior_art": ("pa", runner, sub),
        "self_check": ("sc", runner, sub, draft_syn),
    }

    assert cli_submission.sister_draft(None, sub.identifier, draft_syn) == (None, draft_syn)

    def fake_load_sister(p, i):
        assert p == Path("sis.json")
        assert i == sub.identifier
        return record

    monkeypatch.setattr(cli_ev_mod, "load_sister", fake_load_sister)
    sis, d_copy = cli_submission.sister_draft(Path("sis.json"), sub.identifier, draft_syn)
    assert sis is record
    assert d_copy == {
        "explanation": record.submission.natural_language_explanation,
        "output_effect": record.submission.output_effect,
    }

    opp = OppositePole(
        pole="negative",
        top_examples=[
            ActivatingExample(
                text="a", tokens=["a"], activations=[0.5], max_activation=0.5, max_token_index=0
            )
        ],
    )
    prov_before = ExperimentProvenance(
        corpus="c0",
        corpus_sha256="a" * 64,
        n_snippets=1,
        tokens_scanned=10,
        selection="manual",
        dtype="float32",
        harness_version="0.6.4",
    )
    prov_after = prov_before.model_copy(update={"corpus": "c-costed"})
    sub_with_prov = sub.model_copy(update={"provenance": prov_before})
    ev = SimpleNamespace(
        identifier=sub.identifier,
        top_examples=["ex"],
        activation_histogram="hist",
        provenance="prov",
        confounds="conf",
        correlated_neurons="corr",
        vocabulary_lens="vlens",
        input_attribution="iattr",
        head_profile="hprof",
        dictionary_profile="dprof",
        first_token_floor=True,
        superposition_profile="sprof",
        manifold="manif",
        opposite_pole=opp,
        near_misses=None,
        claim="inverse",
    )
    built_calls = []

    class FakeAgent:
        def build_submission(self, ident, draft, **kwargs):
            built_calls.append((ident, draft, kwargs))
            return sub_with_prov

    assert cli_submission.build_submission(FakeAgent(), draft_syn, runner, ev) is sub_with_prov
    assert stages[-1] == "counterfactuals"
    assert built_calls[0] == (
        sub.identifier,
        draft_syn,
        {
            "runner": runner,
            "examples": ["ex"],
            "histogram": "hist",
            "provenance": "prov",
            "confounds": "conf",
            "correlated": "corr",
            "vocabulary_lens": "vlens",
            "input_attribution": "iattr",
            "head_profile": "hprof",
            "dictionary_profile": "dprof",
            "first_token_floor": True,
            "superposition_profile": "sprof",
            "manifold": "manif",
        },
    )

    class BadAgent:
        def build_submission(self, *_a, **_kw):
            raise ValueError("one token")

    with pytest.raises(click.ClickException, match=r"^Counterfactual: one token$"):
        cli_submission.build_submission(BadAgent(), draft_syn, runner, ev)

    other_ident = NeuronIdentifier(model_name="other", layer=0, neuron_idx=1, pole="positive")
    wrong_sup = record.model_copy(
        update={"submission": record.submission.model_copy(update={"identifier": other_ident})}
    )
    with pytest.raises(click.UsageError) as exc:
        cli_submission.write_submission(FakeAgent(), draft_syn, runner, ev, wrong_sup, None)
    assert exc.value.message == (
        f"--supersedes names an experiment on {other_ident}, not on {sub.identifier}."
    )

    readout_calls = []

    def spy_readouts(r, s, d):
        readout_calls.append((r, s, d))
        return {}

    def spy_with_costs(p, c):
        assert p == prov_before
        assert c == "MEASURED"
        return prov_after

    def spy_exp_id(r):
        assert r is record
        return "exp-old"

    def spy_sister_ref(r):
        assert r is record
        return "sis-ref"

    monkeypatch.setattr(cli_submission, "readouts", spy_readouts)
    monkeypatch.setattr(cli_submission, "with_costs", spy_with_costs)
    monkeypatch.setattr(costs_mod, "measured", lambda: "MEASURED")
    monkeypatch.setattr(wiki_mod, "experiment_id", spy_exp_id)
    monkeypatch.setattr(sisters_mod, "sister_ref", spy_sister_ref)
    built_calls.clear()
    out_file = tmp_path / "deep" / "sub.json"
    cli_submission.write_submission(
        FakeAgent(),
        draft_syn,
        runner,
        ev,
        record,
        out_file,
        contributor="alice",
        sister_file=Path("sis.json"),
    )
    assert built_calls[0][1] == {
        "explanation": record.submission.natural_language_explanation,
        "output_effect": None,
    }
    assert built_calls[0][2]["runner"] is runner
    assert readout_calls == [
        (
            runner,
            sub_with_prov,
            {"explanation": record.submission.natural_language_explanation, "output_effect": None},
        )
    ]
    expected_sub = sub_with_prov.model_copy(
        update={
            "contributor": "alice",
            "opposite_pole": opp,
            "claim": "inverse",
            "provenance": prov_after,
            "supersedes": "exp-old",
            "sister_of": "sis-ref",
        }
    )
    assert out_file.read_text() == expected_sub.model_dump_json(indent=2)
    stdout = capsys.readouterr().out
    assert stdout == (
        f"Hypothesis: {sub.natural_language_explanation}\n"
        f"Supersedes: exp-old ({record.verdict.status})\n"
        "Sister study of: sis-ref\n"
        f"Wrote {out_file}\n"
    )

    cli_submission.write_submission(
        FakeAgent(),
        draft_syn,
        runner,
        ev,
        record,
        out_file,
        contributor="alice",
        sister_file=Path("sis.json"),
    )
    capsys.readouterr()

    monkeypatch.chdir(tmp_path)
    cli_submission.write_submission(FakeAgent(), draft_syn, runner, ev, None, None)
    default_out = DEFAULT_SUBMISSIONS_DIR / f"{sub.identifier.slug}.json"
    assert default_out.is_file()
    stdout2 = capsys.readouterr().out
    assert stdout2 == (f"Hypothesis: {sub.natural_language_explanation}\nWrote {default_out}\n")
