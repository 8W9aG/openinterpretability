"""The helpers of scripts/route_keep.py (#5164, #7063)."""

import sys
from pathlib import Path
from types import SimpleNamespace as N

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import route_keep as rk  # noqa: E402

from openinterpretability.core.records.answer_records import (  # noqa: E402
    AnswerClaim,
    AnswerMeasures,
    AnswerPolicy,
    AnswerProbes,
    Counterfactual,
    SeparatingPrompt,
    SeparatingReading,
)


def _record(all_cut=10.0, patching=0.4, sufficiency=0.61, separating=None):
    m = N(clean=-0.12345, all_cut=all_cut, route_cut=3.5, sufficiency=sufficiency,
          patching=patching, null_cuts=[0.123456], null_patching=[None, 0.012345],
          corrupted_gap=2.0, reviewer_patching={"a": None, "b": 0.75},
          reviewer_null_patching={"b": [0.0, None]}, controls={"c1": True},
          probes={"p1": False, "p2": True}, top_tokens={"c1": " ball", "p1": " hat"},
          separating=separating or {})  # fmt: skip
    v = N(status="REJECTED", gates={"necessity": False, "sufficiency": True}, measures=m)
    return N(verdict=v)


def test_gate_row_rounds_the_measures_and_keeps_missing_values():
    row = rk.gate_row(_record(), "M", 7)
    assert (row["table"], row["model"], row["seed"], row["status"]) == ("gate", "M", 7, "REJECTED")
    assert row["condition"] == "plain"
    assert row["necessity"] == 0.35 and row["clean"] == -0.1235
    assert row["null_patching"] == [None, 0.0123]
    assert row["reviewer_patching"] == {"a": None, "b": 0.75}
    assert row["reviewer_null_patching"] == {"b": [0.0, None]}
    assert row["gates"] == {"necessity": False, "sufficiency": True}
    assert row["separation"] is None
    assert "route_id" not in row and "base_model" not in row


def test_gate_row_records_separation_condition_and_route_metadata():
    sep = {
        "c": SeparatingReading(
            top=" hat",
            given=True,
            patched_top=" hat",
            claim_answer={"clean": -5.0, "patched": -1.5},
            rival_answer={"clean": -4.0, "patched": -4.2},
        )
    }
    row = rk.gate_row(
        _record(separating=sep), "M-Instruct", 1, condition="chat", route_id="m/abc", base_model="M"
    )
    assert row["condition"] == "chat"
    assert row["route_id"] == "m/abc"
    assert row["base_model"] == "M"
    assert row["separation"] == 3.5


def test_gate_row_has_no_necessity_without_a_cut_and_no_patching_without_a_gap():
    sep = {
        "c": SeparatingReading(
            top=" other",
            given=False,
            patched_top=" other",
            claim_answer={"clean": -5.0, "patched": -4.0},
            rival_answer={"clean": -4.0, "patched": -4.0},
        )
    }
    row = rk.gate_row(_record(all_cut=0.0, patching=None, sufficiency=None, separating=sep), "M", 0)
    assert row["necessity"] is None and row["patching"] is None and row["sufficiency"] is None
    assert row["separation"] is None


def test_prompt_rows_list_every_control_and_probe_with_its_top_token():
    plain = rk.prompt_rows(_record(), "M")
    assert all(
        r["condition"] == "plain" and "route_id" not in r and "base_model" not in r for r in plain
    )
    rows = rk.prompt_rows(_record(), "M", condition="chat", route_id="m/abc", base_model="M")
    assert [(r["kind"], r["prompt"], r["as_claimed"], r["top"]) for r in rows] == [
        ("control", "c1", True, " ball"),
        ("probe", "p1", False, " hat"),
        ("probe", "p2", True, None),
    ]
    assert all(
        r["condition"] == "chat" and r["route_id"] == "m/abc" and r["base_model"] == "M"
        for r in rows
    )


def test_chat_prefix_and_wrapping_preserve_structure():
    tok = N(
        apply_chat_template=lambda msgs, **kw: (
            f"<sys><user>{msgs[0]['content']}<asst>"
            if kw["add_generation_prompt"] and not kw["tokenize"]
            else ""
        )
    )
    prefix = rk.chat_prefix(tok)
    assert prefix == "<sys><user>Complete the sentence.<asst>"
    claim = AnswerClaim(
        model_name="M",
        prompt="A red ball.",
        answer=" ball",
        sources=[" ball"],
        route=["L0/H1", "L1/N2+"],
        explanation="Copies.",
        corrupted="A red book.",
        counterfactuals=[Counterfactual(prompt=f"p{i}", expect="kept") for i in range(4)],
        submitting_agent_model="m",
    )
    wrapped_claim = rk.wrap_claim(claim, prefix)
    assert wrapped_claim.prompt == prefix + "A red ball."
    assert wrapped_claim.corrupted == prefix + "A red book."
    assert [c.prompt for c in wrapped_claim.counterfactuals] == [prefix + f"p{i}" for i in range(4)]

    probes = AnswerProbes(
        prompts=[Counterfactual(prompt=f"q{i}", expect="kept") for i in range(10)],
        corrupted=["A red hat.", "A red pen."],
        separating=[
            SeparatingPrompt(
                prompt="A red hat.",
                rival="copy",
                claim_answer=" hat",
                rival_answer=" kite",
                why="diff",
            )
        ],
        reviewer_agent_model="r",
    )
    wrapped_probes = rk.wrap_probes(probes, prefix)
    assert wrapped_probes.corrupted == [prefix + "A red hat.", prefix + "A red pen."]
    assert wrapped_probes.prompts[0].prompt == prefix + "q0"
    assert wrapped_probes.separating[0].prompt == prefix + "A red hat."
    empty_sep = rk.wrap_probes(probes.model_copy(update={"separating": []}), prefix)
    assert empty_sep.separating == []


def test_evaluate_route_raises_on_validation_problems(monkeypatch):
    import openinterpretability.answers.answer_review as ar
    import openinterpretability.answers.answer_separating as asep

    claim = AnswerClaim(
        model_name="M",
        prompt="A red ball.",
        answer=" ball",
        sources=[" ball"],
        route=["L0/H1"],
        explanation="Copies.",
        corrupted="A red book.",
        counterfactuals=[Counterfactual(prompt=f"p{i}", expect="kept") for i in range(4)],
        submitting_agent_model="m",
    )
    probes = AnswerProbes(
        prompts=[Counterfactual(prompt=f"q{i}", expect="kept") for i in range(10)],
        corrupted=["A red hat."],
        reviewer_agent_model="r",
    )
    monkeypatch.setattr(ar, "check_claim", lambda tok, c: ["bad claim"])
    monkeypatch.setattr(ar, "check_probes", lambda tok, c, p, pol: ["bad probe"])
    monkeypatch.setattr(asep, "check", lambda tok, c, p: [])
    with pytest.raises(ValueError, match="bad claim; bad probe"):
        rk.evaluate_route(N(tokenizer=None), None, claim, probes, AnswerPolicy(), seed=0)


def test_evaluate_route_runs_measure_separating_and_decide(monkeypatch):
    import openinterpretability.answers.answer_review as ar
    import openinterpretability.answers.answer_separating as asep

    claim = AnswerClaim(
        model_name="M",
        prompt="A red ball.",
        answer=" ball",
        sources=[" ball"],
        route=["L0/H1"],
        explanation="Copies.",
        corrupted="A red book.",
        counterfactuals=[Counterfactual(prompt=f"p{i}", expect="kept") for i in range(4)],
        submitting_agent_model="m",
    )
    probes = AnswerProbes(
        prompts=[Counterfactual(prompt=f"q{i}", expect="kept") for i in range(10)],
        corrupted=["A red hat.", "A red pen."],
        reviewer_agent_model="r",
    )
    measured = AnswerMeasures(
        clean=-0.1,
        all_cut=10.0,
        route_cut=8.0,
        null_cuts=[0.1] * 8,
        null_seed=5,
        sufficiency=0.8,
        corrupted_gap=6.0,
        patching=0.9,
        null_patching=[0.01] * 8,
        reviewer_patching={"A red hat.": 0.85, "A red pen.": 0.82},
        reviewer_null_patching={"A red hat.": [0.02] * 8, "A red pen.": [0.01] * 8},
        controls={f"p{i}": True for i in range(4)},
        probes={f"q{i}": True for i in range(10)},
        top_tokens={},
    )
    sep = {
        "A red hat.": SeparatingReading(
            top=" hat",
            given=True,
            patched_top=" hat",
            claim_answer={"clean": -5.0, "patched": -1.0},
            rival_answer={"clean": -4.0, "patched": -4.0},
        )
    }
    monkeypatch.setattr(ar, "check_claim", lambda tok, c: [])
    monkeypatch.setattr(ar, "check_probes", lambda tok, c, p, pol: [])
    monkeypatch.setattr(asep, "check", lambda tok, c, p: [])
    monkeypatch.setattr(ar, "measure", lambda runner, means, c, p, pol, seed: measured)
    monkeypatch.setattr(asep, "read", lambda runner, c, p: sep)
    rec = rk.evaluate_route(N(tokenizer=None), None, claim, probes, AnswerPolicy(), seed=5)
    assert rec.verdict.status == "VERIFIED"
    assert rec.verdict.measures.separating == sep
    assert rec.verdict.gates["separation"] is True


def test_eval_condition_runs_all_seeds_and_wraps_chat(monkeypatch):
    claim = AnswerClaim(
        model_name="M",
        prompt="A red ball.",
        answer=" ball",
        sources=[" ball"],
        route=["L0/H1"],
        explanation="Copies.",
        corrupted="A red book.",
        counterfactuals=[Counterfactual(prompt=f"p{i}", expect="kept") for i in range(4)],
        submitting_agent_model="m",
    )
    probes = AnswerProbes(
        prompts=[Counterfactual(prompt=f"q{i}", expect="kept") for i in range(10)],
        corrupted=["A red hat.", "A red pen."],
        reviewer_agent_model="r",
    )
    old = N(
        claim=claim,
        probes=probes,
        verdict=N(policy=AnswerPolicy(), measures=N(null_seed=9)),
    )
    seen = []

    def fake_eval(runner, means, c, p, pol, *, seed):
        seen.append((c.prompt, p.corrupted[0], seed))
        return _record()

    monkeypatch.setattr(rk, "evaluate_route", fake_eval)
    plain_rows = rk._eval_condition(None, None, old, "M", "m/1", "M", "plain", "<P>")
    chat_rows = rk._eval_condition(None, None, old, "M-Instruct", "m/1", "M", "chat", "<P>")
    assert [s[2] for s in seen[:5]] == [9, 1, 2, 3, 4]
    assert seen[0][0] == "A red ball." and seen[5][0] == "<P>A red ball."
    assert seen[5][1] == "<P>A red hat."
    assert sum(r["table"] == "gate" for r in plain_rows) == 5
    assert sum(r["table"] == "prompt" for r in plain_rows) == 3
    assert all(r["condition"] == "chat" for r in chat_rows)


def test_route_row_counts_heads_and_poles():
    rec = N(
        claim=N(
            model_name="Qwen/Qwen2.5-0.5B",
            prompt="Hi",
            answer=" there",
            route=["L0/H1", "L1/H2", "L2/N3+"],
        ),
        verdict=N(policy=N(protocol_version="1.3")),
    )
    row = rk.route_row(rec, Path("wiki/answers/r.json"), "qwen/abc")
    assert row == {
        "table": "route",
        "route_id": "qwen/abc",
        "record": "wiki/answers/r.json",
        "base_model": "Qwen/Qwen2.5-0.5B",
        "prompt": "Hi",
        "answer": " there",
        "route_size": 3,
        "heads": 2,
        "poles": 1,
        "protocol_version": "1.3",
    }
