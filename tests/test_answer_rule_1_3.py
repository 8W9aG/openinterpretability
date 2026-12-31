"""Answer rule 1.3: a separating prompt that the model follows must favour the claim (#15476)."""

import json
from pathlib import Path

import pytest

from openinterpretability.answers import answer_review
from openinterpretability.answers.answer_prompts import proposer_prompt, reviewer_prompt
from openinterpretability.core.records import answer_records as ar
from tests.test_answer_records import (  # noqa: F401
    _claim,
    _measures,
    _probes,
    _reading,
    _record,
    gpt2,
    means,
)

RULE = ar.AnswerPolicy()


@pytest.mark.parametrize(
    ("reading", "value"),
    [
        (_reading(ours=3.0, theirs=-0.5), 3.0),  # the rival falls: the rise itself
        (_reading(ours=3.0, theirs=2.0), 1.0),  # both rise: the lead over the rival
        (_reading(ours=1.0, theirs=2.0), -1.0),  # the rival rises more
        (_reading(ours=-1.0, theirs=-3.0), -1.0),  # both fall: no rise, so no pass
        (_reading(ours=0.0, theirs=-3.0), 0.0),  # exactly on the line does not pass
    ],
)
def test_separation_needs_a_rise_and_a_lead_over_the_rival(reading, value):
    measures = _measures(separating={"aycd": reading})
    status, gates = ar.decide(measures, RULE)
    assert ar.separation(measures) == pytest.approx(value)
    assert gates["separation"] is (value > 0)
    assert status == ("VERIFIED" if value > 0 else "NEEDS_REVISION")


def test_no_followed_separating_prompt_leaves_the_rival_open():
    for separating in ({}, {"aycd": _reading(given=False)}):
        measures = _measures(separating=separating)
        status, gates = ar.decide(measures, RULE)
        assert status == "NEEDS_REVISION"
        assert [g for g, ok in gates.items() if not ok] == ["separation"]
        assert ar.margins(measures, RULE)["separation"] == {
            "value": None, "line": 0.0, "above": True, "margin": None,
        }  # fmt: skip


def test_one_followed_prompt_that_favours_the_claim_is_enough():
    readings = {"aycd": _reading(ours=1.0, theirs=2.0), "azcd": _reading(ours=2.0)}
    measures = _measures(separating=readings)
    assert ar.separation(measures) == pytest.approx(2.0)
    assert ar.decide(measures, RULE)[0] == "VERIFIED"


def test_a_failed_causal_gate_still_rejects():
    measures = _measures(patching=0.1, separating={"aycd": _reading(given=False)})
    assert ar.decide(measures, RULE)[0] == "REJECTED"


@pytest.mark.parametrize(
    ("change", "gate"),
    [
        ({"reviewer_patching": {"aycd": 0.2, "azcd": 0.6}}, "patching"),
        ({"reviewer_null_patching": {"aycd": [0.4, 0.4], "azcd": [0.0, 0.0]}}, "patching_null"),
    ],
)
def test_the_patching_gates_leave_out_only_an_unfollowed_separating_prompt(change, gate):
    for given in (True, False):
        measures = _measures(separating={"aycd": _reading(given=given)}, **change)
        assert ar.gated_prompts(measures, RULE) == (["aycd", "azcd"] if given else ["azcd"])
        gates, rows = ar.decide(measures, RULE)[1], ar.margins(measures, RULE)
        assert gates[gate] is (not given)
        assert (rows[gate]["margin"] >= 0) is (not given)
        assert list(rows) == list(gates)


@pytest.mark.parametrize("version", ["1.0", "1.1", "1.2"])
def test_older_rules_have_no_separation_gate_and_skip_no_prompt(version):
    policy = ar.AnswerPolicy(protocol_version=version)
    measures = _measures(separating={"aycd": _reading(given=False)})
    status, gates = ar.decide(measures, policy)
    assert status == "VERIFIED" and "separation" not in gates
    assert "separation" not in ar.margins(measures, policy)
    assert ar.gated_prompts(measures, policy) == ["aycd", "azcd"]


def test_the_review_sends_back_a_probe_set_with_no_separating_prompt(gpt2, means):  # noqa: F811
    bare = _probes().model_copy(update={"separating": []})
    with pytest.raises(ValueError, match="no corrupted prompt in `separating`"):
        answer_review.review(gpt2, means, _claim(), bare)
    old = ar.AnswerPolicy(protocol_version="1.2", null_sets=2)
    verdict = answer_review.review(gpt2, means, _claim(), bare, old, seed=0).verdict
    assert "separation" not in verdict.gates


def test_the_review_gates_the_reading_that_it_records(gpt2, means):  # noqa: F811
    policy = ar.AnswerPolicy(null_sets=2)
    verdict = answer_review.review(gpt2, means, _claim(), _probes(), policy, seed=0).verdict
    reading = verdict.measures.separating["aycd"]
    assert verdict.gates["separation"] is (reading.given and reading.lead > 0)


def test_the_prompts_state_the_rule():
    told = proposer_prompt("c.json", "m", "abcd", -1, "e", None, [], 1)
    assert "The reviewer names the strongest rival route" in told
    asked = reviewer_prompt("p.json", _claim())
    assert "No claim can be VERIFIED without one that the model\nfollows" in asked


def test_the_measured_probe_sets_get_the_verdicts_that_the_analysis_reports():
    """Table 3 of docs/analyses/separating-rivals.md, from the stored rows of rule 1.2."""
    text = Path("docs/analyses/separating-rivals.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines()]
    found, fields = {}, ar.SeparatingReading.model_fields
    for head in (r for r in rows if r["table"] == "verdict"):
        mine = [r for r in rows if r["probe_set"] == head["probe_set"]]
        patches = {r["prompt"]: r for r in mine if r["table"] == "patch"}
        (own,) = [r for r in patches.values() if r["writer"] == "proposer"]
        theirs = {c: r for c, r in patches.items() if r["writer"] == "reviewer"}
        readings = {
            r["prompt"]: ar.SeparatingReading(**{k: r[k] for k in fields})
            for r in mine if r["table"] == "separating"
        }  # fmt: skip
        # The rows keep each prompt's null level, not the sets. One set at that level is equal.
        measures = _measures(
            patching=own["share"], null_patching=[own["null_level"]],
            reviewer_patching={c: r["share"] for c, r in theirs.items()},
            reviewer_null_patching={c: [r["null_level"]] for c, r in theirs.items()},
            separating=readings, probes={"p": head["gates"]["probes"]},
        )  # fmt: skip
        before = ar.decide(measures, ar.AnswerPolicy(protocol_version="1.2"))
        assert before == (head["status"], head["gates"])
        status, gates = ar.decide(measures, RULE)
        found[head["probe_set"]] = (status, [g for g, ok in gates.items() if not ok])
    assert found == {
        "sky": ("REJECTED", ["patching_null"]),
        "days": ("REJECTED", ["patching", "probes"]),
        "ball": ("NEEDS_REVISION", ["separation"]),
        "ball-issue": ("NEEDS_REVISION", ["separation"]),
    }


@pytest.mark.parametrize("given", [True, False])
def test_the_page_shows_the_gate_the_rival_and_a_prompt_left_out(tmp_path, record, given):
    from datetime import UTC, datetime

    from openinterpretability.builder.compiler import compile_site
    from openinterpretability.builder.pages.explanation_pages import load_views
    from tests.test_explanation_records import _record as explanation
    from tests.test_explanation_records import _write

    e = explanation(datetime(2026, 11, 17, tzinfo=UTC))
    _write(tmp_path / "wiki", e)
    claim = {"model_name": e.model_name, "prompt": e.prompt, "position": e.position}
    measures = _measures(separating={"aycd": _reading(given=given)})
    answer = _record(measures, datetime(2026, 11, 18, tzinfo=UTC), **claim)
    path = ar.record_path(tmp_path / "wiki", answer)
    path.parent.mkdir(parents=True)
    path.write_text(answer.model_dump_json())
    (prompt,) = load_views(tmp_path / "wiki", states={})
    compile_site([record], tmp_path / "site", explanations=[prompt])
    html = (tmp_path / "site" / prompt.answers[0].href).read_text()
    assert "Beats the rival route" in html and "copies a" in html
    assert "f +3.00" in html and "g -0.50" in html
    assert ("+3.00 nats" in html) is given
    assert ("no separating prompt that the model follows" in html) is not given
    assert ("(not gated: the model does not give the claim" in html) is not given
    assert f"lowest of {3 if given else 2} corrupted prompts" in html
