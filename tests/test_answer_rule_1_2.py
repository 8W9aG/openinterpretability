"""Answer rule 1.2: route-cut fallback baseline when the units' effects cancel (#6034)."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from openinterpretability.checking.checks import CheckReport
from openinterpretability.core.records import answer_records as ar
from tests.test_answer_records import (  # noqa: F401
    _claim,
    _measures,
    _probes,
    _record,
    gpt2,
    means,
)


def _cancelling(**kw) -> ar.AnswerMeasures:
    base = {
        "all_cut": -0.149,
        "route_cut": 1.675,
        "null_cuts": [0.006, 0.004, -0.017, -0.007],
        "sufficiency": -2.063,
    }
    return _measures(**(base | kw))


@pytest.mark.parametrize(
    ("version", "all_cut", "min_all_cut", "expected"),
    [
        ("1.0", -1.0, 1.0, "all_unit"),
        ("1.1", -1.0, 1.0, "all_unit"),
        ("1.2", 1.0, 1.0, "all_unit"),  # boundary: all_cut == min_all_cut stays on all_unit
        ("1.2", 0.999, 1.0, "route_cut"),
        ("1.2", -0.149, 1.0, "route_cut"),
        ("1.2", 1.5, 2.0, "route_cut"),
        ("1.2", 2.0, 2.0, "all_unit"),
    ],
)
def test_baseline_rule_switches_at_min_all_cut_from_rule_1_2(
    version, all_cut, min_all_cut, expected
):
    policy = ar.AnswerPolicy(protocol_version=version, min_all_cut=min_all_cut)
    assert ar.baseline_rule(_measures(all_cut=all_cut), policy) == expected


def test_fallback_verifies_a_cancelling_prompt_and_replaces_all_unit_gates():
    policy = ar.AnswerPolicy()
    status, gates = ar.decide(_cancelling(), policy)
    assert status == "VERIFIED"
    assert list(gates) == [
        "route_cut", "beats_null", "patching", "patching_null", "separation", "controls", "probes"
    ]  # fmt: skip
    assert all(gates.values())


def test_fallback_route_cut_passes_at_exact_line_and_rejects_below():
    policy = ar.AnswerPolicy(min_route_cut=0.5)
    at_line, gates_at = ar.decide(_cancelling(route_cut=0.5), policy)
    assert at_line == "VERIFIED" and gates_at["route_cut"] is True
    below, gates_below = ar.decide(_cancelling(route_cut=0.49), policy)
    assert below == "REJECTED" and gates_below["route_cut"] is False


@pytest.mark.parametrize(
    ("change", "failed_gate"),
    [
        ({"route_cut": 0.4}, "route_cut"),
        ({"route_cut": 0.6, "null_cuts": [0.3, 0.3]}, "beats_null"),
        ({"patching": 0.2}, "patching"),
        ({"null_patching": [0.2, 0.2]}, "patching_null"),
    ],
)
def test_fallback_rejects_when_any_causal_gate_fails(change, failed_gate):
    status, gates = ar.decide(_cancelling(**change), ar.AnswerPolicy())
    assert status == "REJECTED" and gates[failed_gate] is False


@pytest.mark.parametrize(
    "change",
    [
        {"controls": {"w": True, "x": False}},
        {"probes": {f"q{i}": i < 5 for i in range(10)}},
    ],
)
def test_fallback_needs_revision_when_causal_gates_pass_and_prompts_fail(change):
    status, gates = ar.decide(_cancelling(**change), ar.AnswerPolicy())
    assert status == "NEEDS_REVISION"
    assert all(gates[g] for g in ar.FALLBACK_CAUSAL_GATES)


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_records_under_rules_1_0_and_1_1_keep_all_unit_baseline(version):
    policy = ar.AnswerPolicy(protocol_version=version)
    status, gates = ar.decide(_cancelling(), policy)
    assert status == "REJECTED"
    assert "necessity" in gates and "sufficiency" in gates and "route_cut" not in gates
    assert gates["necessity"] is False and gates["sufficiency"] is False


def test_margins_under_fallback_report_route_cut_and_match_gate_keys():
    policy = ar.AnswerPolicy()
    measures = _cancelling()
    rows = ar.margins(measures, policy)
    _, gates = ar.decide(measures, policy)
    assert list(rows) == list(gates)
    assert rows["route_cut"] == {
        "value": pytest.approx(1.675),
        "line": pytest.approx(0.5),
        "above": True,
        "margin": pytest.approx(1.175),
    }
    assert rows["beats_null"]["value"] is None and rows["beats_null"]["margin"] is None
    assert rows["controls"] == {"value": 1.0, "line": 1.0, "above": True, "margin": 0.0}
    assert rows["probes"] == {
        "value": 0.9,
        "line": 0.8,
        "above": True,
        "margin": pytest.approx(0.1),
    }
    failing = ar.margins(_cancelling(route_cut=0.2), policy)["route_cut"]
    assert failing["margin"] == pytest.approx(-0.3)
    assert ar.quantile([0.0, 0.2, 0.4], 0.75) == pytest.approx(0.3)


def test_summary_and_check_answers_track_and_validate_baseline(tmp_path):
    good = _record(_cancelling())
    assert good.verdict.baseline == "route_cut"
    assert ar.summary(good)["baseline"] == "route_cut"
    path = ar.record_path(tmp_path, good)
    path.parent.mkdir(parents=True)
    path.write_text(good.model_dump_json())
    ok_report = CheckReport()
    ar.check_answers(tmp_path, ok_report)
    assert ok_report.problems == []

    # Forging the baseline on a current-rule record fails check_answers.
    forged = good.model_copy(
        update={"verdict": good.verdict.model_copy(update={"baseline": "all_unit"})}
    )
    path.write_text(forged.model_dump_json())
    bad_report = CheckReport()
    ar.check_answers(tmp_path, bad_report)
    found = [p.message for p in bad_report.problems]
    assert found == ["the measures give baseline route_cut, not all_unit"]


def test_old_eiffel_record_loads_without_new_fields_and_uses_fallback_under_1_2():
    path = Path("wiki/answers/EleutherAI--pythia-70m/a75235cf8cb3/20261122T054422Z.json")
    raw = path.read_text(encoding="utf-8")
    assert '"baseline"' not in raw and '"min_all_cut"' not in raw
    record = ar.AnswerRecord.model_validate_json(raw)
    assert record.verdict.policy.protocol_version == "1.1"
    assert record.verdict.baseline == "all_unit"

    policy_1_2 = ar.AnswerPolicy(protocol_version="1.2")
    measures = record.verdict.measures
    assert ar.baseline_rule(measures, policy_1_2) == "route_cut"
    status, gates = ar.decide(measures, policy_1_2)
    assert gates["route_cut"] is True and gates["beats_null"] is True
    assert gates["patching"] is False and status == "REJECTED"  # "city bus" patching was 0.454

    fixed = measures.model_copy(
        update={"reviewer_patching": dict.fromkeys(measures.reviewer_patching, 0.55)}
    )
    assert ar.decide(fixed, policy_1_2)[0] == "VERIFIED"


def test_review_records_baseline_on_the_verdict(gpt2, means):  # noqa: F811
    from openinterpretability.answers.answer_review import review

    fallback_policy = ar.AnswerPolicy(null_sets=2, min_all_cut=1e6)
    fallback_record = review(gpt2, means, _claim(), _probes(), fallback_policy, seed=0)
    assert fallback_record.verdict.baseline == "route_cut"
    assert "route_cut" in fallback_record.verdict.gates

    all_unit_policy = ar.AnswerPolicy(null_sets=2, min_all_cut=-1e6)
    all_unit_record = review(gpt2, means, _claim(), _probes(), all_unit_policy, seed=0)
    assert all_unit_record.verdict.baseline == "all_unit"
    assert "necessity" in all_unit_record.verdict.gates


def test_answer_step_boundary_and_proposer_prompt_mention_fallback(tmp_path):
    from openinterpretability.answers.answer_prompts import proposer_prompt
    from openinterpretability.core.records.explanation_records import prompt_id
    from openinterpretability.explain.explain_plan import answer_step

    args = (tmp_path, "EleutherAI/pythia-70m", "abcd", -1, "e", {"minimal_units": [(0, 1, "head")]})
    at_boundary = {"all_cut": 1.0, "null_cuts": [0.1], "measurable": True}
    step = answer_step(*args, at_boundary)
    assert step["prompt_id"] == prompt_id("EleutherAI/pythia-70m", -1, "abcd")
    assert "route-cut fallback" not in step["reason"]

    verified = _record(_cancelling())
    path = ar.record_path(tmp_path, verified)
    path.parent.mkdir(parents=True)
    path.write_text(verified.model_dump_json())
    done = answer_step(*args, {"all_cut": -0.149, "null_cuts": [0.0], "measurable": False})
    assert done["reason"] == "a claim is VERIFIED" and done["commands"] == []

    earlier = _record(_cancelling(patching=0.0))
    prompt = proposer_prompt("c.json", "EleutherAI/pythia-70m", "abcd", -1, "e", None, [earlier], 2)
    assert "\n## The tests the claim must pass\n\n- Mean-ablating" in prompt
    assert "of the answer comes back." in prompt
    assert "- Fallback baseline: when ablating every unit cuts less than 1 nat" in prompt
    assert "`route_cut` (at least 0.5 nats)" in prompt
    assert "\n## Earlier claims on this prompt\n" in prompt
    assert "- Route: L0/H1 → L1/N3+. Sources: b." in prompt
    assert "- Baseline: route_cut (all-unit cut -0.149)." in prompt
    assert (
        "\n`corrupted` must have the same token count as the prompt. Check the file with\n"
        in prompt
    )


def test_answer_and_prompt_pages_render_fallback_baseline(tmp_path, record):
    from openinterpretability.builder.compiler import compile_site
    from openinterpretability.builder.pages.explanation_pages import load_views
    from tests.test_explanation_records import _record as explanation
    from tests.test_explanation_records import _write

    e = explanation(datetime(2026, 11, 17, tzinfo=UTC))
    _write(tmp_path / "wiki", e)
    claim = {"model_name": e.model_name, "prompt": e.prompt, "position": e.position}
    fallback_rec = _record(_cancelling(), datetime(2026, 11, 18, tzinfo=UTC), **claim)
    path = ar.record_path(tmp_path / "wiki", fallback_rec)
    path.parent.mkdir(parents=True)
    path.write_text(fallback_rec.model_dump_json())

    (prompt,) = load_views(tmp_path / "wiki", states={})
    compile_site([record], tmp_path / "site", explanations=[prompt])

    prompt_html = (tmp_path / "site" / prompt.href).read_text()
    assert "1.68 nats" in prompt_html
    answer_html = (tmp_path / "site" / prompt.answers[0].href).read_text()
    assert "route_cut baseline" in answer_html
    assert "Route cut (fallback)" in answer_html
    assert "+1.18 nats" in answer_html
    assert "Not gated under the route-cut fallback" in answer_html
    assert "Necessity" not in answer_html
