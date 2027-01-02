"""Reproducing a record catches edited numbers, results and verdicts."""

from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.agents.reviewer import evaluate_submission
from openinterpretability.cli import cli
from openinterpretability.core.schemas import AuditRecord
from openinterpretability.reproduction.reproduce import reproduce_record, rotating_sample
from tests.test_agents import SMALL, _probes, _submission


@pytest.fixture
def draft():
    from openinterpretability.agents.proposer import CounterfactualDraft, HypothesisDraft

    return HypothesisDraft(
        explanation="Fires on repeated letters.",
        activating_tokens=["a"],
        mechanism="retrospective",
        counterfactuals=[
            CounterfactualDraft(
                base_prompt=b, counterfactual_prompt=c, expected_delta=0.5, rationale="r"
            )
            for b, c in [("aaaa", "abcd"), ("zzzz", "zyxw"), ("bbbb", "bcde")]
        ],
    )


@pytest.fixture
def ident():
    from openinterpretability.core.schemas import NeuronIdentifier

    return NeuronIdentifier(model_name="toy", layer=1, neuron_idx=2, pole="positive")


@pytest.fixture
def record(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    probes = _probes(toy_runner, ident, sub, honest=True)
    verdict = evaluate_submission(sub, toy_runner, probes, "external/reviewer", SMALL)
    return AuditRecord(submission=sub, verdict=verdict)


def edit_result(record, index, **update):
    results = list(record.verdict.adversarial_test_results)
    results[index] = results[index].model_copy(update=update)
    verdict = record.verdict.model_copy(update={"adversarial_test_results": results})
    return record.model_copy(update={"verdict": verdict})


def test_honest_record_reproduces(record, toy_runner):
    report = reproduce_record(record, toy_runner)
    assert report.ok, report.mismatches
    assert report.compared > len(record.verdict.adversarial_test_results)
    assert record.verdict.environment.dtype == "float32"  # pinned at review time


def test_edited_probe_activation_is_caught(record, toy_runner):
    tampered = edit_result(
        record, 0, activation=record.verdict.adversarial_test_results[0].activation + 1.0
    )
    report = reproduce_record(tampered, toy_runner)
    assert not report.ok and "activation recorded" in report.mismatches[0]


def test_flipped_result_and_status_are_caught(record, toy_runner):
    first = record.verdict.adversarial_test_results[0]
    tampered = edit_result(record, 0, passed=not first.passed)
    tampered = tampered.model_copy(
        update={"verdict": tampered.verdict.model_copy(update={"status": "REJECTED"})}
    )
    messages = " ".join(reproduce_record(tampered, toy_runner).mismatches)
    assert "passed=" in messages and "status recorded REJECTED" in messages


def test_edited_scan_evidence_is_caught(record, toy_runner):
    sub = record.submission
    ex = sub.top_examples[0]
    louder = ex.model_copy(update={"activations": [a + 1.0 for a in ex.activations]})
    tampered = record.model_copy(
        update={
            "submission": sub.model_copy(
                update={"top_examples": [louder, *sub.top_examples[1:]], "max_activation": 99.0}
            )
        }
    )
    messages = " ".join(reproduce_record(tampered, toy_runner).mismatches)
    assert "top example 1: activations differ" in messages
    assert "is not the top example's peak" in messages


def test_corpus_sample_is_redrawn(record, toy_runner):
    from openinterpretability.core.schemas import ExperimentProvenance
    from openinterpretability.corpora.corpus import sample_tokens

    docs = [e.text for e in record.submission.top_examples] + ["padding text"] * 3
    _, sample = sample_tokens(toy_runner.tokenizer, docs, 10**6, 0)
    prov = ExperimentProvenance(
        dtype="float32", corpus="c", corpus_sha256="abc", n_snippets=len(docs),
        tokens_scanned=sample.tokens, selection="manual", harness_version="t",
        corpus_sample=sample,
    )  # fmt: skip
    sub = record.submission.model_copy(update={"provenance": prov})
    rec = record.model_copy(update={"submission": sub})

    def check(texts, sha="abc", r=rec):
        return reproduce_record(r, toy_runner, corpus=(texts, sha))

    assert check(docs).ok
    assert check(docs[:-1]).mismatches == [f"corpus sample recorded {sample}, re-drawn "
        f"{sample_tokens(toy_runner.tokenizer, docs[:-1], 10**6, 0)[1]}"]  # fmt: skip
    other = check(docs, sha="other")
    assert other.ok and "not the scan's" in other.warnings[-1]
    # A sample that can't have produced the top examples: one document, not theirs.
    _, lone = sample_tokens(toy_runner.tokenizer, ["padding text"], 10**6, 0)
    fake = prov.model_copy(update={"corpus_sample": lone})
    r = rec.model_copy(update={"submission": sub.model_copy(update={"provenance": fake})})
    assert "top example 1 is not in the corpus sample" in check(["padding text"], r=r).mismatches


def test_other_protocol_versions_are_refused(record, toy_runner):
    old_policy = record.verdict.policy.model_copy(update={"protocol_version": "0.4"})
    old = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"policy": old_policy})}
    )
    (message,) = reproduce_record(old, toy_runner).mismatches
    assert "protocol 0.4" in message and "re-evaluate" in message


def test_a_record_cannot_choose_its_own_review_thresholds(record, toy_runner, monkeypatch):
    """It is re-reviewed under its stored policy, so that policy must be the protocol's (#4750)."""
    import openinterpretability.reproduction.reproduce_policy as rp
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.reproduction.reproduce import check_protocol

    monkeypatch.setattr(rp, "REVIEW_POLICY", ReviewPolicy())  # as outside the tests
    default = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"policy": ReviewPolicy()})}
    )
    assert check_protocol(default) is None
    assert "default policy" in check_protocol(record)  # the toy record's smaller policy
    monkeypatch.setattr(rp, "REVIEW_POLICY", record.verdict.policy)
    assert check_protocol(record) is None
    easy = record.verdict.policy.model_copy(
        update={"min_specificity": 0.0, "min_sensitivity": 0.0, "require_confound_control": False}
    )
    lax = record.model_copy(update={"verdict": record.verdict.model_copy(update={"policy": easy})})
    assert "default policy" in check_protocol(lax)
    (message,) = reproduce_record(lax, toy_runner).mismatches
    assert "default policy" in message


def test_cli_exit_code(tmp_path, monkeypatch, record, toy_runner):
    toy_runner.model.config = SimpleNamespace()
    loads = []
    monkeypatch.setattr(
        "openinterpretability.cli._load_runner",
        lambda name, device, dtype, revision=None, attn=None: (
            loads.append((name, dtype)) or toy_runner
        ),
    )
    good = tmp_path / "good.json"
    good.write_text(record.model_dump_json())
    bad = tmp_path / "bad.json"
    bad.write_text(edit_result(record, 0, passed=False).model_dump_json())

    result = CliRunner().invoke(cli, ["reproduce", str(good)])
    assert result.exit_code == 0, result.output
    assert "REPRODUCED" in result.output and loads == [("toy", "float32")]

    result = CliRunner().invoke(cli, ["reproduce", str(good), str(bad)])
    assert result.exit_code == 1 and "FAILED" in result.output
    assert "1/2 record(s) reproduced" in result.output
    assert len(loads) == 2  # one load per invocation, shared across same-model records


def test_cli_time_budget_leaves_later_records_unreached(tmp_path, monkeypatch, record, toy_runner):
    import time

    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: toy_runner)
    clock = iter([0.0, 0.0, 120 * 60.0])  # start, before the first record, before the second
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(record.model_dump_json())
    bad.write_text(edit_result(record, 0, passed=False).model_dump_json())
    args = ["reproduce", str(good), str(bad), "--time-budget", "90"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output  # the edited record was never started
    assert f"REPRODUCED: {good}" in result.output and f"NOT REACHED: {bad}" in result.output
    assert "1/1 record(s) reproduced. 1 not reached in the 90-minute time budget." in result.output
    assert "(not reached)" in summary.read_text()


def test_cli_allow_list_refuses_other_models_without_loading(tmp_path, monkeypatch, record):
    monkeypatch.setattr(
        "openinterpretability.cli._load_runner",
        lambda *a, **k: pytest.fail("must not load the model"),
    )
    path = tmp_path / "r.json"
    path.write_text(record.model_dump_json())
    result = CliRunner().invoke(cli, ["reproduce", str(path), "--allow-model", "Qwen/Qwen2.5-0.5B"])
    assert result.exit_code == 1 and "model toy is not on the allow-list" in result.output


def test_cli_reports_to_github_actions(tmp_path, monkeypatch, record, toy_runner):
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: toy_runner)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    bad = tmp_path / "bad.json"
    bad.write_text(edit_result(record, 0, passed=False).model_dump_json())
    result = CliRunner().invoke(cli, ["reproduce", str(bad)])
    assert result.exit_code == 1
    assert f"::error file={bad}::" in result.output
    assert "### Reproduction" in summary.read_text() and "❌" in summary.read_text()


def test_changed_records_lists_added_records(tmp_path, monkeypatch):
    import subprocess

    from openinterpretability.checking.checks import changed_records

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    monkeypatch.chdir(tmp_path)
    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    old = tmp_path / "wiki" / "experiments" / "m" / "old.json"
    old.parent.mkdir(parents=True)
    old.write_text("{}")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    git("switch", "-q", "-c", "pr")
    (old.parent / "new.json").write_text("{}")
    (old.parent / "new.md").write_text("page")
    git("add", "-A")
    git("commit", "-q", "-m", "add")
    assert changed_records(Path("wiki"), "main") == [Path("wiki/experiments/m/new.json")]


def test_rotating_sample_covers_the_registry_and_is_repeatable():
    paths = [Path(f"wiki/experiments/m/{i}.json") for i in range(10)]
    day = date(2026, 11, 6)
    assert rotating_sample(paths, 3, day) == rotating_sample(list(reversed(paths)), 3, day)
    assert rotating_sample(paths, 3, day) != rotating_sample(paths, 3, day + timedelta(days=1))
    assert len(set(rotating_sample(paths, 3, day))) == 3
    covered = {p for n in range(4) for p in rotating_sample(paths, 3, day + timedelta(days=n))}
    assert covered == set(paths)
    assert sorted(rotating_sample(paths, 11, day)) == sorted(paths)


def _old_protocol(record):
    policy = record.verdict.policy.model_copy(update={"protocol_version": "0.1"})
    return record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"policy": policy})}
    )


def test_measurements_only_compares_an_old_records_activations(record, toy_runner):
    old = _old_protocol(record)
    assert not reproduce_record(old, toy_runner).ok
    report = reproduce_record(old, toy_runner, measurements_only=True)
    assert report.ok, report.mismatches
    assert any("measurements only" in w for w in report.warnings)

    example = old.submission.top_examples[0]
    edited = example.model_copy(update={"activations": [a + 1.0 for a in example.activations]})
    sub = old.submission.model_copy(update={"top_examples": [edited]})
    tampered = old.model_copy(update={"submission": sub})
    assert not reproduce_record(tampered, toy_runner, measurements_only=True).ok


def test_measurements_only_still_runs_the_review_of_a_current_record(record, toy_runner):
    report = reproduce_record(
        edit_result(record, 0, passed=False), toy_runner, measurements_only=True
    )
    assert not report.ok


def _wiki_record(tmp_path, record):
    path = tmp_path / "wiki" / "experiments" / "m" / "r.json"
    path.parent.mkdir(parents=True)
    path.write_text(record.model_dump_json())
    return path


def test_cli_sample_reproduces_signed_and_old_records(tmp_path, monkeypatch, record, toy_runner):
    from openinterpretability.checking.signing import sign_record
    from tests.test_signing import keypair, signer_line

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: toy_runner)
    path = _wiki_record(tmp_path, _old_protocol(record))
    key = keypair(tmp_path, "maintainer")
    sign_record(path, key)
    signers = tmp_path / "allowed_signers"
    signers.write_text(signer_line("will", key))
    common = ["--allowed-signers", str(signers), "--wiki-dir", "wiki"]

    skipped = CliRunner().invoke(cli, ["reproduce", str(path.relative_to(tmp_path)), *common])
    assert "SIGNED by will" in skipped.output

    args = ["reproduce", "--sample", "5", "--date", "2026-11-06", *common]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert "REPRODUCED: wiki/experiments/m/r.json" in result.output
    assert "measurements only" in result.output

    path.write_text(path.read_text() + "\n")  # edited after signing
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 1 and "not a valid signature" in result.output


def test_cli_include_signed_runs_the_review(tmp_path, monkeypatch, record, toy_runner):
    from openinterpretability.checking.signing import sign_record
    from tests.test_signing import keypair, signer_line

    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: toy_runner)
    path = _wiki_record(tmp_path, record)
    key = keypair(tmp_path, "maintainer")
    sign_record(path, key)
    signers = tmp_path / "allowed_signers"
    signers.write_text(signer_line("will", key))
    args = ["reproduce", str(path), "--include-signed", "--allowed-signers", str(signers)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0 and "REPRODUCED" in result.output, result.output


def test_cli_reproduces_a_record_signed_outside_its_keys_window(
    tmp_path, monkeypatch, record, toy_runner
):
    from openinterpretability.checking.signing import sign_record
    from tests.test_signing import keypair, signer_line

    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: toy_runner)
    path = _wiki_record(tmp_path, record)
    key = keypair(tmp_path, "maintainer")
    sign_record(path, key)
    signers = tmp_path / "allowed_signers"
    signers.write_text(signer_line("will", key, 'valid-before="20200101Z"'))  # revoked
    args = ["reproduce", str(path), "--allowed-signers", str(signers)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0 and "REPRODUCED" in result.output, result.output
    assert "not valid now" in result.output and "so it is reproduced" in result.output


def test_nightly_workflow_opens_issues_and_keeps_failures_visible():
    root = Path(__file__).parent.parent
    workflow = (root / ".github/workflows/reproduce-nightly.yml").read_text()
    assert "issues: write" in workflow and "if: failure()" in workflow
    assert "shell: bash" in workflow  # pipefail: tee can't hide a failed reproduction
    assert "open-interpretability reproduce" in workflow and "--sample" in workflow
    assert "--time-budget" in workflow  # a night that draws slow records still finishes
    assert "fetch-depth: 0" in workflow  # signing.landing_times needs main's history
    assert "scripts/nightly_issue.py failed" in workflow  # opens the issue or comments (#3184)


# -- 16-bit records (issue #2995) ----------------------------------------------


def _pinned(record, dtype):
    env = record.verdict.environment.model_copy(update={"dtype": dtype})
    return record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"environment": env})}
    )


def test_a_16_bit_record_is_reproduced_in_float32_with_a_wider_tolerance():
    from openinterpretability.reproduction.half_precision import reproduction_dtype
    from openinterpretability.reproduction.reproduce import HALF_TOLERANCE, Tolerance

    assert reproduction_dtype("bfloat16") == "float32" == reproduction_dtype("float16")
    assert reproduction_dtype("float32") == "float32"
    base = Tolerance()
    assert base.for_dtype("float32") is base
    wide = base.for_dtype("bfloat16")
    assert wide.atol == HALF_TOLERANCE.atol and wide.rtol == HALF_TOLERANCE.rtol
    assert Tolerance(atol=1.0).for_dtype("bfloat16").atol == 1.0  # a wider --atol stays


def test_a_head_gets_the_wider_head_tolerance_and_an_edit_still_fails():
    from openinterpretability.core.schemas import HeadIdentifier, NeuronIdentifier
    from openinterpretability.reproduction.reproduce import (
        HALF_TOLERANCE,
        HEAD_TOLERANCE,
        Tolerance,
    )

    base = Tolerance()
    head = HeadIdentifier(model_name="EleutherAI/pythia-70m", layer=4, head_idx=4)
    neuron = NeuronIdentifier(model_name="gpt2", layer=1, neuron_idx=2, pole="positive")
    assert base.for_unit(neuron) is base
    wide = base.for_unit(head)
    assert wide == HEAD_TOLERANCE
    scale = 2.502  # #3956: recorded 0.3348, re-measured 0.328721 on another CPU
    assert not base.close(0.3348, 0.328721, scale) and wide.close(0.3348, 0.328721, scale)
    assert wide.close(2.4, 2.4 * 1.02, scale)  # 2% at a peak: rounding
    assert not wide.close(2.4, 2.4 * 1.10, scale)  # 10% at a peak: an edit
    both = base.for_dtype("bfloat16").for_unit(head)  # each term keeps the larger value
    assert both.atol == max(HALF_TOLERANCE.atol, HEAD_TOLERANCE.atol)


def test_a_neuron_gets_its_layers_float32_floor_and_an_edit_still_fails():
    # #4187: Pythia-70m L5/N389, negative pole, scale 0.16997, scanned on an Intel CPU.
    # Its layer's floor is 1.5 × 152,323 × 2⁻²⁴ (#8595).
    from openinterpretability.core.schemas import HeadIdentifier, NeuronIdentifier
    from openinterpretability.harness.float32_floor import FLOAT32_STEP, FLOOR_FACTOR
    from openinterpretability.reproduction.reproduce import HEAD_TOLERANCE, Tolerance

    floors = [0.0, 0.0, 0.0, 0.0, 0.0, FLOOR_FACTOR * 152_323 * FLOAT32_STEP]
    base = Tolerance()
    pythia = NeuronIdentifier(
        model_name="EleutherAI/pythia-70m", layer=5, neuron_idx=389, pole="negative"
    )
    low = NeuronIdentifier(
        model_name="EleutherAI/pythia-70m", layer=1, neuron_idx=2, pole="negative"
    )
    wide = base.for_unit(pythia, floors)
    assert wide.floor == floors[5] and base.for_unit(low, floors) is base
    assert base.for_unit(pythia) is base  # no floors given: no floor
    assert Tolerance(atol=0.0).for_unit(pythia, floors).atol == 0.0  # the floor adds no atol
    scale = 0.16997
    assert not base.close(0.12703, 0.125384, scale) and wide.close(0.12703, 0.125384, scale)
    assert not wide.close(scale, scale * 1.10, scale)  # 10% at a peak: an edit
    head = HeadIdentifier(model_name="EleutherAI/pythia-70m", layer=4, head_idx=4)
    assert base.for_unit(head, floors) == HEAD_TOLERANCE  # heads keep their own study (#3956)
    # Each term keeps the larger value.
    assert base.for_dtype("bfloat16").for_unit(pythia, floors).floor == floors[5]


def test_a_bfloat16_record_reproduces_on_float32_weights_with_a_warning(record, toy_runner):
    report = reproduce_record(_pinned(record, "bfloat16"), toy_runner)
    assert report.ok, report.mismatches
    assert any("reproduced in float32; the record pins bfloat16" in w for w in report.warnings)
    float16_on_float32 = reproduce_record(_pinned(record, "float16"), toy_runner)
    assert float16_on_float32.ok


def _at_threshold(record, toy_runner):
    """(index, under, over): a passed hard negative, and values either side of its threshold."""
    results = record.verdict.adversarial_test_results
    i = next(n for n, r in enumerate(results) if r.kind == "hard_negative" and r.passed)
    threshold = record.verdict.policy.activation_threshold * record.submission.max_activation
    return i, round(threshold * 0.99, 6), round(threshold * 1.01, 6)


def _flip(record, toy_runner, *, forge: bool):
    from openinterpretability.reproduction.half_precision import rederived
    from openinterpretability.reproduction.reproduce import (
        DEFAULT_TOLERANCE,
        ReproductionReport,
        _compare_verdicts,
    )

    i, under, over = _at_threshold(record, toy_runner)
    # the record, consistent with itself: the probe just under its threshold, so it passed
    old = edit_result(record, i, activation=under).verdict
    if forge:  # a pass that doesn't follow from the recorded number
        old = edit_result(record, i, activation=over).verdict
    new_results = list(old.adversarial_test_results)
    new_results[i] = new_results[i].model_copy(update={"activation": over, "passed": False})
    new = rederived(old.model_copy(update={"adversarial_test_results": new_results}))
    report = ReproductionReport(path=None, record=record)
    tolerance = DEFAULT_TOLERANCE.for_dtype("bfloat16")
    _compare_verdicts(old, new, tolerance, record.submission.max_activation, report, half=True)
    return report


def test_a_16_bit_result_that_flips_at_its_threshold_is_a_warning(record, toy_runner):
    report = _flip(record, toy_runner, forge=False)
    assert report.ok, report.mismatches
    assert any("within 16-bit rounding" in w for w in report.warnings)


def test_a_16_bit_pass_that_its_own_number_contradicts_is_caught(record, toy_runner):
    report = _flip(record, toy_runner, forge=True)
    assert any("does not follow from its number" in m for m in report.mismatches)


def test_a_16_bit_record_whose_status_doesnt_follow_from_its_results_is_caught(record, toy_runner):
    from openinterpretability.reproduction.reproduce import (
        DEFAULT_TOLERANCE,
        ReproductionReport,
        _compare_verdicts,
    )

    i, under, over = _at_threshold(record, toy_runner)
    old = edit_result(record, i, activation=under).verdict
    old = old.model_copy(update={"status": "VERIFIED" if old.status != "VERIFIED" else "REJECTED"})
    new_results = list(old.adversarial_test_results)
    new_results[i] = new_results[i].model_copy(update={"activation": over, "passed": False})
    new = old.model_copy(update={"adversarial_test_results": new_results})
    report = ReproductionReport(path=None, record=record)
    tolerance = DEFAULT_TOLERANCE.for_dtype("bfloat16")
    _compare_verdicts(old, new, tolerance, record.submission.max_activation, report, half=True)
    assert any("status recorded" in m for m in report.mismatches)


def test_a_float32_result_that_flips_still_fails(record, toy_runner):
    from openinterpretability.reproduction.reproduce import (
        DEFAULT_TOLERANCE,
        ReproductionReport,
        _compare_verdicts,
    )

    i, under, over = _at_threshold(record, toy_runner)
    old = edit_result(record, i, activation=under).verdict
    new_results = list(old.adversarial_test_results)
    new_results[i] = new_results[i].model_copy(update={"activation": over, "passed": False})
    new = old.model_copy(update={"adversarial_test_results": new_results})
    report = ReproductionReport(path=None, record=record)
    _compare_verdicts(old, new, DEFAULT_TOLERANCE, record.submission.max_activation, report)
    assert any("reproduced passed=False" in m for m in report.mismatches)


def _edit_tokens(record, count: int, by: float):
    """``record`` with ``count`` non-peak tokens of its first example moved by ``by`` × scale."""
    sub = record.submission
    ex = sub.top_examples[0]
    peak = max(range(len(ex.activations)), key=lambda i: ex.activations[i] or 0.0)
    acts = list(ex.activations)
    for i in [i for i in range(len(acts)) if i != peak and acts[i] is not None][:count]:
        acts[i] = acts[i] + by * sub.max_activation
    edited = ex.model_copy(update={"activations": acts})
    return record.model_copy(
        update={
            "submission": sub.model_copy(update={"top_examples": [edited, *sub.top_examples[1:]]})
        }
    )


def test_a_16_bit_record_may_have_a_few_stray_tokens(record, toy_runner, monkeypatch):
    import openinterpretability.reproduction.reproduce

    monkeypatch.setattr(
        openinterpretability.reproduction.reproduce, "HALF_STRAY_TOKENS", 2
    )  # the toy has 5 tokens
    half = _pinned(record, "bfloat16")
    few = reproduce_record(_edit_tokens(half, 2, -0.2), toy_runner)
    assert few.ok, few.mismatches
    assert any("beyond the 16-bit tolerance" in w for w in few.warnings)
    many = reproduce_record(_edit_tokens(half, 3, -0.2), toy_runner)
    assert any("top example 1: activations differ" in m for m in many.mismatches)
    float32 = reproduce_record(_edit_tokens(record, 1, -0.2), toy_runner)
    assert not float32.ok


def test_a_10_percent_edit_of_a_16_bit_peak_is_caught(record, toy_runner):
    half = _pinned(record, "bfloat16")
    sub = half.submission
    louder = [
        ex.model_copy(update={"max_activation": ex.max_activation * 1.1}) for ex in sub.top_examples
    ]
    tampered = half.model_copy(
        update={"submission": sub.model_copy(update={"top_examples": louder})}
    )
    assert any(
        "max_activation differs" in m for m in reproduce_record(tampered, toy_runner).mismatches
    )


def _scanned_in(record, dtype):
    """``record`` with a scan that pins ``dtype``. Its review keeps its own pin (float32)."""
    from openinterpretability.core.schemas import ExperimentProvenance

    prov = ExperimentProvenance(
        dtype=dtype, corpus="c", corpus_sha256="abc", n_snippets=5, tokens_scanned=100,
        selection="manual", harness_version="t",
    )  # fmt: skip
    return record.model_copy(
        update={"submission": record.submission.model_copy(update={"provenance": prov})}
    )


def test_a_bfloat16_scan_is_reproduced_in_bfloat16_and_its_review_in_float32(record, toy_runner):
    # #3801: a bfloat16 scan with a float32 review. Its scan evidence drifted by up to 1.4% of
    # the scale on another device, and failed the float32 tolerance.
    from openinterpretability.reproduction.reproduce import scan_dtype

    mixed = _scanned_in(record, "bfloat16")
    assert scan_dtype(mixed) == "bfloat16" and mixed.verdict.environment.dtype == "float32"
    assert scan_dtype(record) == "float32"  # no scan pin: the review's
    drift = _edit_tokens(mixed, 1, 0.03)  # 3% of the scale: 16-bit rounding
    report = reproduce_record(drift, toy_runner)
    assert report.ok, report.mismatches
    assert any("the scan pins bfloat16" in w for w in report.warnings)
    float32_scan = _edit_tokens(_scanned_in(record, "float32"), 1, 0.03)
    assert not reproduce_record(float32_scan, toy_runner).ok
    # The review was measured in float32, so its numbers keep the float32 tolerance.
    i = next(n for n, r in enumerate(mixed.verdict.adversarial_test_results) if r.activation)
    probe = mixed.verdict.adversarial_test_results[i].activation
    nudged = edit_result(mixed, i, activation=probe + 0.03 * mixed.submission.max_activation)
    assert any("activation" in m for m in reproduce_record(nudged, toy_runner).mismatches)


def test_cli_loads_the_scan_dtype_for_the_scan_evidence(tmp_path, monkeypatch, record, toy_runner):
    toy_runner.model.config = SimpleNamespace()
    loads = []
    monkeypatch.setattr(
        "openinterpretability.cli._load_runner",
        lambda name, device, dtype, revision=None, attn=None: (
            loads.append((name, dtype)) or toy_runner
        ),
    )
    path = tmp_path / "mixed.json"
    path.write_text(_scanned_in(record, "bfloat16").model_dump_json())
    result = CliRunner().invoke(cli, ["reproduce", str(path)])
    assert result.exit_code == 0, result.output
    assert sorted(loads) == [("toy", "bfloat16"), ("toy", "float32")]


def test_reproduce_picks_each_records_scan_corpus_by_sha(record, tmp_path, monkeypatch):
    from openinterpretability.cli.archive.cli_reproduce import _Reproducer, scan_corpora
    from openinterpretability.cli.auditing.cli_evidence import read_corpus
    from openinterpretability.core.schemas import CorpusSample, ExperimentProvenance

    monkeypatch.chdir(tmp_path)
    given = tmp_path / "given.txt"
    given.write_text("one document\nanother document\n")
    corpora = scan_corpora([given])
    builtin_sha, given_sha = read_corpus(None)[2], read_corpus(given)[2]
    assert set(corpora) == {builtin_sha, given_sha}

    def scanned(sha):
        prov = ExperimentProvenance(
            dtype="float32", corpus="c", corpus_sha256=sha, n_snippets=2, tokens_scanned=4,
            selection="manual", harness_version="t",
            corpus_sample=CorpusSample(seed=0, max_tokens=10, documents=2, corpus_documents=2,
                                       tokens=4, sha256="0" * 64),
        )  # fmt: skip
        sub = record.submission.model_copy(update={"provenance": prov})
        return record.model_copy(update={"submission": sub})

    args = {"signers": "", "landed": {}, "tolerance": None, "allowed_models": (), "device": "cpu"}
    reproducer = _Reproducer(scan_corpora=corpora, corpus_given=True, **args)
    notes: list[str] = []
    assert reproducer.scan_corpus(scanned(builtin_sha), Path("r.json"), notes)[1] == builtin_sha
    assert reproducer.scan_corpus(scanned(given_sha), Path("r.json"), notes)[1] == given_sha
    assert notes == []
    assert reproducer.scan_corpus(scanned("f" * 64), Path("r.json"), notes) is None
    assert "can't be rebuilt" in notes[-1]
    quiet = _Reproducer(scan_corpora=corpora, **args)
    assert quiet.scan_corpus(scanned("f" * 64), Path("r.json"), notes := []) is None
    assert notes == []


def test_an_unsigned_record_of_a_signed_only_model_fails_ci(record):
    from openinterpretability.cli.archive.cli_reproduce import _Reproducer
    from openinterpretability.planning.planner import signed_models

    (model,) = signed_models()
    ident = record.submission.identifier.model_copy(update={"model_name": model})
    llama = record.model_copy(
        update={"submission": record.submission.model_copy(update={"identifier": ident})}
    )
    ci = _Reproducer(signers="", landed={}, tolerance=None, scan_corpora={},
                     allowed_models=("Qwen/Qwen2.5-0.5B",), device="cpu")  # fmt: skip
    assert "must be signed" in ci.refusal(llama)
    local = _Reproducer(signers="", landed={}, tolerance=None, scan_corpora={},
                        allowed_models=(), device="cpu")  # fmt: skip
    assert local.refusal(llama) is None or "signed" not in local.refusal(llama)


def _edit_deltas(record, by: float):
    """``record`` with each counterfactual's observed delta moved by ``by`` (a share of scale)."""
    sub = record.submission
    pairs = [
        p.model_copy(update={"observed_delta": p.observed_delta + by})
        if p.observed_delta is not None
        else p
        for p in sub.counterfactuals
    ]
    return record.model_copy(
        update={"submission": sub.model_copy(update={"counterfactuals": pairs})}
    )


def _measured(record, runner):
    """``record`` with each counterfactual's observed delta as ``runner`` measures it."""
    from openinterpretability.agents.proposer import observed_delta
    from openinterpretability.harness.units import submission_unit

    sub = record.submission
    unit = submission_unit(sub)
    pairs = [
        p.model_copy(update={"observed_delta": observed_delta(runner, unit, p, sub.max_activation)})
        for p in sub.counterfactuals
    ]
    return record.model_copy(
        update={"submission": sub.model_copy(update={"counterfactuals": pairs})}
    )


def test_a_bfloat16_scans_counterfactuals_get_the_16_bit_tolerance(record, toy_runner):
    # #5417: the proposer measured the counterfactuals in the bfloat16 scan's session, and
    # the review ran in float32. Their deltas moved by up to 0.013 of the scale on CPU.
    assert record.submission.counterfactuals
    record = _measured(record, toy_runner)
    assert reproduce_record(_scanned_in(record, "bfloat16"), toy_runner).ok
    mixed = _edit_deltas(_scanned_in(record, "bfloat16"), 0.03)
    report = reproduce_record(mixed, toy_runner)
    assert report.ok, report.mismatches
    float32 = reproduce_record(_edit_deltas(_scanned_in(record, "float32"), 0.03), toy_runner)
    assert any("counterfactual" in m for m in float32.mismatches)
    edited = reproduce_record(_edit_deltas(_scanned_in(record, "bfloat16"), 0.2), toy_runner)
    assert any("counterfactual" in m for m in edited.mismatches)


def _report(record):
    from openinterpretability.reproduction.reproduce import ReproductionReport

    return ReproductionReport(path=None, record=record)


def test_a_record_without_a_verdict_cannot_be_reproduced(record, toy_runner):
    bare = record.model_copy(update={"verdict": None})
    report = reproduce_record(bare, toy_runner)
    assert report.mismatches == ["record has no verdict"]


def test_a_first_token_floor_that_does_not_reproduce_is_caught(record, toy_runner):
    from functools import partial

    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.harness.scan import has_first_token_floor
    from openinterpretability.harness.units import submission_unit

    sub = record.submission
    read = partial(submission_unit(sub).strengths, toy_runner)
    actual = has_first_token_floor(toy_runner, read, sub.max_activation, ReviewPolicy())
    wrong = record.model_copy(
        update={"submission": sub.model_copy(update={"first_token_floor": not actual})}
    )
    report = reproduce_record(wrong, toy_runner)
    assert f"first_token_floor {not actual} does not reproduce" in report.mismatches


def test_counterfactuals_are_not_compared_without_a_scale(record, toy_runner):
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.reproduction.reproduce import (
        DEFAULT_TOLERANCE,
        _check_counterfactuals,
    )

    report = _report(record)
    unit = submission_unit(record.submission)
    _check_counterfactuals(record, unit, toy_runner, DEFAULT_TOLERANCE, 0.0, report)
    assert report.compared == 0 and report.ok


def test_top_example_tokens_that_differ_from_the_record_are_caught(record, toy_runner):
    sub = record.submission
    ex = sub.top_examples[0]
    renamed = ex.model_copy(update={"tokens": ["?", *ex.tokens[1:]]})
    tampered = record.model_copy(
        update={"submission": sub.model_copy(update={"top_examples": [renamed,
                                                                      *sub.top_examples[1:]]})}
    )  # fmt: skip
    report = reproduce_record(tampered, toy_runner)
    assert "top example 1: tokens differ from the record" in report.mismatches


def test_a_record_without_a_corpus_sample_skips_the_sample_check(record, toy_runner):
    assert record.submission.provenance is None or (
        record.submission.provenance.corpus_sample is None
    )
    report = reproduce_record(record, toy_runner, corpus=(["unrelated text"], "abc"))
    assert report.ok, report.mismatches
    assert not any("sample" in w for w in report.warnings)


def test_an_edited_explanation_score_window_is_a_warning(record, toy_runner):
    from openinterpretability.core.analysis.explanation import ExplanationScores
    from openinterpretability.harness.explanation_scores import (
        label_windows,
        remeasure,
        sample_heldout,
    )
    from tests.test_explanation_scores import CORPUS, IDENT, UNIT, _threshold

    threshold = _threshold(toy_runner)
    sample = sample_heldout(toy_runner, CORPUS, UNIT, threshold, seed=1, window_tokens=8,
                            quantiles=2, per_quantile=2)  # fmt: skip
    windows = label_windows(sample.detection, threshold, sample.quantile_edges, fuzzing=False)
    windows = [w.model_copy(update={"judged": w.label, "similarity": 0.1}) for w in windows]
    scores = remeasure(
        ExplanationScores(
            slug=IDENT.slug, explanation="x", threshold=threshold, window_tokens=8, quantiles=2,
            quantile_edges=sample.quantile_edges, seed=1, corpus="c", candidate_windows=1,
            active_windows=1, detection_windows=windows,
        ),
        toy_runner,
        UNIT,
    )  # fmt: skip
    first = scores.detection_windows[0]
    louder = first.model_copy(update={"activations": [a + 1.0 for a in first.activations]})
    edited = scores.model_copy(
        update={"detection_windows": [louder, *scores.detection_windows[1:]]}
    )
    tampered = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"explanation_scores": edited})}
    )
    report = reproduce_record(tampered, toy_runner)
    assert report.ok, report.mismatches
    assert any("detection window 1 re-measures differently" in w for w in report.warnings)


def test_another_model_revision_than_the_pinned_one_fails(record, toy_runner):
    from openinterpretability.harness.environment import run_environment
    from openinterpretability.reproduction.reproduce import _compare_environment

    env = record.verdict.environment.model_copy(update={"model_revision": "abc"})
    pinned = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"environment": env})}
    )
    now = run_environment(toy_runner).model_copy(update={"model_revision": "def"})
    report = _report(pinned)
    _compare_environment(pinned, now, report)
    assert report.mismatches == ["model revision def is not the pinned abc"]


def test_a_record_from_before_environment_pinning_is_a_warning(record, toy_runner):
    from openinterpretability.harness.environment import run_environment
    from openinterpretability.reproduction.reproduce import _compare_environment

    old = record.model_copy(update={"verdict": record.verdict.model_copy(
        update={"environment": None})})  # fmt: skip
    report = _report(old)
    _compare_environment(old, run_environment(toy_runner), report)
    assert report.ok
    assert report.warnings == ["record predates environment pinning; device and versions unknown"]


def test_other_versions_warn_and_an_unrecorded_device_name_does_not(record, toy_runner):
    from openinterpretability.harness.environment import run_environment
    from openinterpretability.reproduction.reproduce import _compare_environment

    now = run_environment(toy_runner).model_copy(update={"device_name": "Some CPU"})
    env = now.model_copy(update={"device_name": None, "torch_version": "0.0"})
    pinned = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"environment": env})}
    )
    report = _report(pinned)
    _compare_environment(pinned, now, report)
    assert report.ok
    assert report.warnings == [f"torch_version: recorded 0.0, now {now.torch_version}"]


def test_a_verdict_with_a_missing_test_result_fails(record):
    from openinterpretability.reproduction.reproduce import DEFAULT_TOLERANCE, _compare_verdicts

    old = record.verdict
    short = old.model_copy(update={"adversarial_test_results": old.adversarial_test_results[1:]})
    report = _report(record)
    _compare_verdicts(old, short, DEFAULT_TOLERANCE, record.submission.max_activation, report)
    assert report.mismatches == [
        "the record's test results don't match the probes and pairs it stores"
    ]


def test_a_test_that_does_not_match_its_stored_probe_fails(record):
    from openinterpretability.reproduction.reproduce import DEFAULT_TOLERANCE, _compare_verdicts

    old = record.verdict
    results = list(old.adversarial_test_results)
    results[0] = results[0].model_copy(update={"prompt": "another prompt"})
    new = old.model_copy(update={"adversarial_test_results": results})
    report = _report(record)
    _compare_verdicts(old, new, DEFAULT_TOLERANCE, record.submission.max_activation, report)
    assert any("does not match the stored probe" in m for m in report.mismatches)


def _half_flip(record, toy_runner, old_update=None, new_update=None):
    """A 16-bit flip at a threshold, with ``old_update`` and ``new_update`` on the verdicts."""
    from openinterpretability.reproduction.half_precision import rederived
    from openinterpretability.reproduction.reproduce import DEFAULT_TOLERANCE, _compare_verdicts

    i, under, over = _at_threshold(record, toy_runner)
    old = edit_result(record, i, activation=under).verdict
    new_results = list(old.adversarial_test_results)
    new_results[i] = new_results[i].model_copy(update={"activation": over, "passed": False})
    new = rederived(old.model_copy(update={"adversarial_test_results": new_results}))
    old, new = old.model_copy(update=old_update or {}), new.model_copy(update=new_update or {})
    report = _report(record)
    tolerance = DEFAULT_TOLERANCE.for_dtype("bfloat16")
    _compare_verdicts(old, new, tolerance, record.submission.max_activation, report, half=True)
    return report


def test_a_16_bit_flip_without_metrics_to_rederive_fails(record, toy_runner):
    report = _half_flip(record, toy_runner, old_update={"metrics": None})
    assert "a result flipped, and the record has no metrics to re-derive" in report.mismatches


def test_a_16_bit_flip_that_changes_the_decision_is_a_warning(record, toy_runner):
    other = "REJECTED" if record.verdict.status == "VERIFIED" else "VERIFIED"
    report = _half_flip(record, toy_runner, new_update={"status": other})
    assert report.ok, report.mismatches
    assert any(w.startswith(f"reproduced decision {other} with gates") for w in report.warnings)


def test_reproduce_record_passes_on_the_floors_the_dtype_and_the_scale(
    record, toy_runner, monkeypatch
):
    # What reproduce_record gives each check, with the checks themselves left out (#8595).
    from pathlib import Path

    import openinterpretability.reproduction.reproduce as rp

    seen = {}
    floors = [0.0, 0.25, 0.0]
    mine = (record.submission.identifier, toy_runner)
    monkeypatch.setattr(rp, "unit_floors", lambda *unit: floors if unit == mine else [])
    monkeypatch.setattr(rp, "_check_scale", lambda *a: None)
    monkeypatch.setattr(rp, "_check_counterfactuals", lambda *a: None)
    monkeypatch.setattr(rp, "_review_again", lambda *a: None)
    monkeypatch.setattr(rp, "_check_scan", lambda rec, u, r, tol, *a: seen.update(scan=tol))

    def verdicts(old, new, tolerance, scale, report, half=False):
        seen.update(review=tolerance, scale=scale, half=half)

    monkeypatch.setattr(rp, "_compare_verdicts", verdicts)
    sub = record.submission.model_copy(update={"max_activation": 0.0})
    pinned = _pinned(record.model_copy(update={"submission": sub}), "bfloat16")
    pinned = pinned.model_copy(
        update={"verdict": pinned.verdict.model_copy(update={"explanation_scores": None})}
    )
    report = rp.reproduce_record(pinned, toy_runner, path=Path("r.json"))
    assert report.path == Path("r.json") and report.record is pinned
    widened = rp.DEFAULT_TOLERANCE.for_unit(sub.identifier, floors)
    assert seen["scan"] == widened and widened.floor == 0.25  # layer 1's floor
    assert seen["review"] == widened.for_dtype("bfloat16") != widened
    assert seen["scale"] == 0.0 and seen["half"] is True


def _ane_record(record, version: str, *, scan_backend: str | None = "coreml-ane", dtype="float32"):
    """Copy ``record`` with a scan environment naming ``scan_backend`` and ``version``."""
    from openinterpretability.core.schemas import ExperimentProvenance

    env = record.verdict.environment.model_copy(
        update={"dtype": dtype, "scan_backend": scan_backend}
    )
    prov = ExperimentProvenance(
        corpus="c",
        n_snippets=1,
        tokens_scanned=10,
        selection="manual",
        harness_version=version,
        dtype=dtype,
        environment=env,
    )
    return record.model_copy(
        update={"submission": record.submission.model_copy(update={"provenance": prov})}
    )


def _nudge_top_example(record, share: float):
    """Copy ``record`` with its first top example's non-peak activation shifted by ``share``."""
    sub = record.submission
    ex = sub.top_examples[0]
    delta = share * sub.max_activation
    acts = list(ex.activations)
    idx = 0 if ex.max_token_index != 0 else min(1, len(acts) - 1)
    acts[idx] = round(acts[idx] + delta, 6)
    moved = ex.model_copy(update={"activations": acts})
    examples = [moved, *sub.top_examples[1:]]
    return record.model_copy(
        update={"submission": sub.model_copy(update={"top_examples": examples})}
    )


def test_pre_fix_ane_scan_uses_half_tolerance_for_top_examples_only(record, toy_runner):
    from openinterpretability.reproduction.reproduce import _unrescored_ane_scan

    record = _measured(record, toy_runner)
    assert _unrescored_ane_scan(record) is False
    no_env = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={
                    "provenance": _ane_record(record, "0.7.1").submission.provenance.model_copy(
                        update={"environment": None}
                    )
                }
            )
        }
    )
    assert _unrescored_ane_scan(no_env) is False
    assert _unrescored_ane_scan(_ane_record(record, "0.7.1", scan_backend=None)) is False
    assert _unrescored_ane_scan(_ane_record(record, "0.7.1", scan_backend="mps")) is False
    assert _unrescored_ane_scan(_ane_record(record, "0.7.1")) is True
    assert _unrescored_ane_scan(_ane_record(record, "0.7.2")) is False
    assert _unrescored_ane_scan(_ane_record(record, "0.7.3")) is False
    assert _unrescored_ane_scan(_ane_record(record, "bad.version")) is False

    # 2% activation shift passes for pre-0.7.2 coreml-ane with a warning, fails for 0.7.2.
    old_ane = _nudge_top_example(_ane_record(record, "0.7.1"), 0.02)
    rep_old = reproduce_record(old_ane, toy_runner)
    assert rep_old.ok, rep_old.mismatches
    assert any("coreml-ane" in w and "16-bit tolerance" in w for w in rep_old.warnings)

    # A large edit still fails, and counterfactuals stay on float32 tolerance.
    rep_big = reproduce_record(_nudge_top_example(_ane_record(record, "0.7.1"), 0.2), toy_runner)
    assert any("top example 1" in m for m in rep_big.mismatches)
    rep_cf = reproduce_record(_edit_deltas(_ane_record(record, "0.7.1"), 0.03), toy_runner)
    assert any("counterfactual" in m for m in rep_cf.mismatches)

    # Post-fix 0.7.2 coreml-ane stays strict with no warning.
    rep_new = reproduce_record(_nudge_top_example(_ane_record(record, "0.7.2"), 0.02), toy_runner)
    assert any("top example 1" in m for m in rep_new.mismatches)
    assert not any("coreml-ane" in w for w in rep_new.warnings)

    # A 16-bit scan already gets HALF_TOLERANCE, so it does not emit a duplicate ANE warning.
    half_ane = _nudge_top_example(_ane_record(record, "0.7.1", dtype="bfloat16"), 0.02)
    rep_half = reproduce_record(half_ane, toy_runner)
    assert rep_half.ok, rep_half.mismatches
    assert not any("coreml-ane" in w for w in rep_half.warnings)
