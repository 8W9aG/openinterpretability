"""`measure --disagreements`: rank where a draft's claim and the unit disagree (#9221)."""

from __future__ import annotations

import json
import re

import click
import pytest
from click.testing import CliRunner

from openinterpretability.agents import jev
from openinterpretability.agents.proposer import (
    CounterfactualDraft,
    HypothesisDraft,
    SelfCheckDraft,
)
from openinterpretability.agents.reviewer import AdversarialProbe, ProbeSet
from openinterpretability.cli import cli
from openinterpretability.core import costs
from openinterpretability.core.analysis.examples import NearMiss, NearMisses
from openinterpretability.core.exceptions import AgentError
from openinterpretability.core.fence import fence
from openinterpretability.core.schemas import (
    ActivatingExample,
    NeuronIdentifier,
    ReviewPolicy,
    ScanEvidence,
)
from openinterpretability.harness.units import NeuronUnit, peak_strength
from openinterpretability.scans import measure_disagreements as md

IDENT = NeuronIdentifier(model_name="toy/model", layer=1, neuron_idx=5, pole="positive")
HIGH, LOW = "aaaa", "mmm"  # the toy neuron peaks at 0.67 and 0.01 on these
POLICY = ReviewPolicy()


def _example(text: str, peak: float) -> ActivatingExample:
    return ActivatingExample(
        text=text, tokens=list(text), activations=[peak] * len(text), max_activation=peak,
        max_token_index=0,
    )  # fmt: skip


def _evidence(runner, near: NearMisses | None = None, **fields) -> ScanEvidence:
    """Evidence whose active line falls half way between the peaks of HIGH and LOW."""
    peaks = [peak_strength(runner, NeuronUnit(IDENT, False), t) for t in (HIGH, LOW)]
    scale = sum(peaks) / (2 * POLICY.activation_threshold)
    return ScanEvidence(
        identifier=IDENT, top_examples=[_example("ab", scale)], near_misses=near,
        **{"first_token_floor": False} | fields,
    )  # fmt: skip


def _delta(runner, evidence) -> float:
    unit = NeuronUnit(IDENT, False)
    gap = peak_strength(runner, unit, HIGH) - peak_strength(runner, unit, LOW)
    return gap / evidence.top_examples[0].max_activation


def _draft(checks=(), pairs=None) -> HypothesisDraft:
    pairs = pairs or [(LOW, LOW, 0.0)] * 3
    return HypothesisDraft(
        explanation="fires on x", activating_tokens=["x"], mechanism="retrospective",
        counterfactuals=[
            CounterfactualDraft(
                base_prompt=b, counterfactual_prompt=c, expected_delta=d, rationale="r"
            )
            for b, c, d in pairs
        ],
        self_checks=[SelfCheckDraft(text=t, predicted_active=True) for t in checks],
    )  # fmt: skip


def _jev(claims: dict[str, float], sent: list | None = None):
    """A transport that answers each numbered text from ``claims``, and 0.0 for the rest."""

    def send(payload, _key):
        if sent is not None:
            sent.append(payload)
        texts = re.findall(r"^\d+\. '(.*)'$", payload["state"], re.MULTILINE)
        assert len(texts) == len(payload["questions"])
        return {"answers": {f"t{i}": {"noul": claims.get(t, 0.0)} for i, t in enumerate(texts, 1)}}

    return send


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv(jev.API_KEY_ENV, "test-key")


def test_each_text_is_a_candidate_once_under_its_first_source(toy_runner):
    near = NearMisses(
        inactive=[NearMiss(example=_example("n1", 0.1), similarity=0.9)],
        weak=[NearMiss(example=_example("n2", 0.3), similarity=0.8)],
    )
    probe = AdversarialProbe(text="p1", expected_active=False, rationale="r")
    found = md.candidate_texts(
        _evidence(toy_runner, near), _draft(["n2", "s1"]), [probe], ["p1", "s1", "t1"]
    )
    assert list(found.items()) == [
        ("n1", "near miss"), ("n2", "near miss"), ("s1", "self-check"), ("p1", "mock probe"),
        ("t1", "text"),
    ]  # fmt: skip


def test_the_cutoffs_include_their_own_value():
    cut = jev.CLAIM_THRESHOLD
    rows = [{"active": a, "claim_p": p} for a in (True, False) for p in (cut, cut - 0.01)]
    assert md.rank_disagreements(rows) == ([rows[1]], [rows[2]])
    assert md.claimed_change(jev.CHANGE_THRESHOLD, 0.0) == 1
    assert md.claimed_change(0.0, jev.CHANGE_THRESHOLD) == -1
    assert md.claimed_change(jev.CHANGE_THRESHOLD - 0.01, 0.0) == 0
    tolerance = POLICY.delta_abs_tolerance
    assert [md.measured_change(d, POLICY) for d in (tolerance, -tolerance)] == [0, 0]
    assert [md.measured_change(d, POLICY) for d in (tolerance * 2, -tolerance * 2)] == [1, -1]


def test_the_report_ranks_both_lists_and_judges_each_pair(toy_runner):
    evidence = _evidence(toy_runner)
    delta = _delta(toy_runner, evidence)
    fires = [HIGH + "a" * i for i in range(md.LISTED + 2)]
    claims = {t: 0.3 - 0.02 * i for i, t in enumerate(fires)} | {LOW: 0.91239}
    pairs = [(HIGH, LOW, delta), (LOW, HIGH, -delta), (LOW, LOW, 0.0)]
    sent: list = []
    costs.reset()
    report = md.disagreements_report(
        toy_runner, evidence, _draft([*fires, LOW], pairs), POLICY,
        texts=["mmmm"], pairs=[(LOW, HIGH, delta)], transport=_jev(claims, sent),
    )  # fmt: skip
    assert report["unit"] == str(IDENT)
    assert report["activation_threshold"] == POLICY.activation_threshold
    assert report["measured_texts"] == len(fires) + 2
    assert report["too_narrow_total"] == len(fires)
    assert [r["text"] for r in report["too_narrow"]] == fires[::-1][: md.LISTED]
    (broad,) = report["too_broad"]
    assert report["too_broad_total"] == 1
    assert (broad["text"], broad["claim_p"], broad["source"]) == (LOW, 0.9124, "self-check")
    # Jev reads the claim the wrong way round, so only the pair with no change is kept.
    assert [(p["claimed_change"], p["measured_change"], p["keep"]) for p in report["pairs"]] == [
        (-1, 1, False), (1, -1, False), (0, 0, True), (1, -1, False),
    ]  # fmt: skip
    assert len(sent) == 2  # the texts, then the pairs' sides
    assert "Hypothesis about a neuron" in sent[0]["state"] and "fires on x" in sent[0]["state"]
    assert {c.agent for c in costs.measured().llm_calls} == {"proposer"}


def test_a_kept_pair_also_passes_the_delta_check(toy_runner):
    evidence = _evidence(toy_runner)
    delta = _delta(toy_runner, evidence)
    pairs = [(HIGH, LOW, delta), (HIGH, LOW, delta / 2), (LOW, HIGH, -delta)]
    report = md.disagreements_report(
        toy_runner, evidence, _draft(pairs=pairs), POLICY, transport=_jev({HIGH: 0.9})
    )
    assert [p["keep"] for p in report["pairs"]] == [True, False, True]
    assert (report["measured_texts"], report["too_narrow"], report["too_broad"]) == (0, [], [])


def test_unmeasured_texts_and_pairs_are_left_out(toy_runner):
    # The first token is skipped, so a one-token text has no reading.
    evidence = _evidence(toy_runner, first_token_floor=True)
    pairs = [("a", LOW, 0.0), (LOW, LOW, 0.0), (LOW, LOW, 0.0)]
    report = md.disagreements_report(
        toy_runner, evidence, _draft(["a", LOW], pairs), POLICY, transport=_jev({"a": 1.0})
    )
    assert report["measured_texts"] == 1
    assert len(report["pairs"]) == 2


@pytest.mark.parametrize(("short", "missing"), [(2, 1), (6, 2)])
def test_a_missing_answer_is_an_error_not_a_dropped_row(toy_runner, monkeypatch, short, missing):
    # The call for the 2 texts, or the one for the 3 pairs' 6 sides, comes back short.
    monkeypatch.setattr(
        jev, "predict_labels",
        lambda _claim, texts, **_: [0.5] * (len(texts) - missing * (len(texts) == short)),
    )  # fmt: skip
    with pytest.raises(ValueError, match="shorter"):
        md.disagreements_report(toy_runner, _evidence(toy_runner), _draft([HIGH, LOW]), POLICY)


def test_inverse_claims_are_refused(toy_runner):
    evidence = _evidence(toy_runner).model_copy(update={"claim": "inverse"})
    with pytest.raises(
        click.ClickException, match=r"^--disagreements reads detector claims only\.$"
    ):
        md.disagreements_report(toy_runner, evidence, _draft(), POLICY)


def test_the_text_report_fences_the_texts_and_says_what_is_hidden():
    row = {
        "fraction": 0.5,
        "peak_token": "a",
        "claim_p": 0.1,
        "source": "near miss",
        "text": "a\nb",
    }
    pair = {"base_prompt": "x", "counterfactual_prompt": "y", "observed_delta": 0.5,
            "expected_delta": 0.4, "claimed_change": 1, "measured_change": 1,
            "keep": True}  # fmt: skip
    text = md.format_disagreements({
        "unit": "u", "activation_threshold": 0.25, "measured_texts": 9,
        "too_narrow": [row, row], "too_narrow_total": 3, "too_broad": [row], "too_broad_total": 1,
        "pairs": [pair, pair | {"claimed_change": -1, "measured_change": 0, "keep": False}],
    })  # fmt: skip
    line = r"0.500 × max at 'a', claim 0.10, near miss: 'a\nb'"
    assert text == "\n".join([
        "u: 9 texts measured; active at or above 0.25 × max. Jev read the claim.",
        "Unit fires, claim says inactive (too narrow, costs specificity): 3, the surest 2 shown",
        fence(f"1. {line}\n2. {line}"),
        "Unit quiet, claim says active (too broad, costs sensitivity): 1",
        fence(f"1. {line}"),
        "keep   claim: base stronger; unit: base stronger (+0.500, expected +0.400)  'x' -> 'y'",
        "check  claim: counterfactual stronger; unit: no change (+0.500, expected +0.400)  "
        "'x' -> 'y'",
    ])  # fmt: skip


def test_the_command_reads_every_input_and_prints_both_forms(tmp_path, toy_runner, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "openinterpretability.cli._load_runner", lambda *a: calls.append(a) or toy_runner
    )
    evidence, draft, probes = (tmp_path / n for n in ("ev.json", "d.json", "m.probes.json"))
    evidence.write_text(_evidence(toy_runner).model_dump_json())
    draft.write_text(_draft([HIGH]).model_dump_json())
    probe_rows = [
        AdversarialProbe(text=f"{LOW}{'m' * i}", expected_active=False, rationale="r")
        for i in range(10)
    ]
    probes.write_text(ProbeSet(probes=probe_rows).model_dump_json())
    monkeypatch.setattr(jev, "_post_systemone", _jev({LOW: 0.9, "mm": 0.8}))

    def run(*extra):
        args = ["measure", str(evidence), "--disagreements", str(draft), *map(str, extra)]
        return CliRunner().invoke(cli, args)

    more = ("--probes", probes, "--text", "mm", "--pair", HIGH, LOW, "0.5", "--dtype", "float16")
    result = run(*more, "--json")
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["measured_texts"] == 12
    assert [r["text"] for r in report["too_narrow"]] == [HIGH]
    assert [(r["text"], r["source"]) for r in report["too_broad"]] == [
        (LOW, "mock probe"), ("mm", "text"),
    ]  # fmt: skip
    assert len(report["pairs"]) == 4
    assert calls == [("toy/model", "cpu", "float16", None, None)]

    plain = run()
    assert plain.exit_code == 0, plain.output
    assert plain.stdout.startswith(f"{IDENT}: 1 texts measured;")

    def fail(_payload, _key):
        raise AgentError("jev unreachable")

    monkeypatch.setattr(jev, "_post_systemone", fail)
    failed = run()
    assert failed.exit_code == 1 and "Error: jev unreachable" in failed.output

    loads = len(calls)

    def no_key():
        raise AgentError("no key")

    monkeypatch.setattr(jev, "api_key", no_key)
    missing = run()
    assert missing.exit_code == 1 and "Error: no key" in missing.output
    assert len(calls) == loads  # the model was not loaded
