"""The proposer that makes plain calls, and measures its texts in this process (#10093)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from openinterpretability.agents.proposer import (
    CounterfactualDraft,
    HypothesisDraft,
    ProposerAgent,
)
from openinterpretability.core.costs import ExternalUsage, usage_path
from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops import experiment_run as er
from openinterpretability.sessions import ask_direct as ad
from openinterpretability.sessions import lean_proposer as lp
from openinterpretability.sessions import providers

DEEPSEEK = providers.Provider("deepseek", "ds[1m]", "K", base_url="https://api.test")
PAIR = CounterfactualDraft(base_prompt="a b", counterfactual_prompt="a c", expected_delta=0.5,
                           rationale="r")  # fmt: skip
CLAIM = HypothesisDraft(explanation="fires on b", activating_tokens=["b"],
                        mechanism="retrospective", counterfactuals=[PAIR] * 3)  # fmt: skip


def NO_CHECK(claim):
    return None


def _texts(tag: str, n: int) -> str:
    return json.dumps({"readings": ["r"], "texts": [f"{tag}{i}" for i in range(n)]})


class Model:
    def __init__(self, *answers):
        self.answers, self.bodies = list(answers), []

    def __call__(self, provider, body):
        self.bodies.append(body)
        return {"content": [{"type": "text", "text": self.answers.pop(0)}],
                "usage": {"input_tokens": 2, "output_tokens": 1}}  # fmt: skip


def _prompt(tmp_path, name="ev.prompt.md"):
    path = tmp_path / name
    answer = tmp_path / "ev.hypothesis.json"
    path.write_text(ProposerAgent.render_prompt(HypothesisDraft, "THE SCAN", answer))
    return path, answer


def test_the_first_claim_takes_three_calls_with_measured_texts_between(tmp_path):
    path, answer = _prompt(tmp_path)
    model = Model(_texts("one ", 40), _texts("two ", 30), CLAIM.model_dump_json())
    measured = []

    def measure(text):
        measured.append(text)
        return (0.25, " x") if text.endswith("0") else (0.1, " y")

    drafts = []
    assert (
        lp.propose(DEEPSEEK, path, model, measure, lambda c: drafts.append(c) or ("", 0), NO_CHECK)
        == answer
    )
    assert drafts == [CLAIM]  # measured once, with no failure: no more calls
    assert answer.read_text() == CLAIM.model_dump_json(indent=2) + "\n"
    assert measured == [f"one {i}" for i in range(40)] + [f"two {i}" for i in range(30)]
    asked = [b["messages"][-1]["content"] for b in model.bodies]
    assert [len(b["messages"]) for b in model.bodies] == [1, 3, 5]  # one conversation
    assert "THE SCAN" in asked[0] and "reaches 0.25 of\nthe recorded maximum" in asked[0]
    assert "- 0.25 ACTIVE peak ' x' | one 0\n- 0.10 quiet peak ' y' | one 1\n" in asked[1]
    assert "| two 29\n\nNow write the final object" in asked[2]
    assert "Make 8 of the 20 long: 40 to 70 words" in asked[1]  # like hard negatives
    assert "If long\nplain prose crossed the line" in asked[2]
    assert all(a.endswith(f"\n\n{ad.ONLY_JSON}") for a in asked)
    roles = [m["role"] for m in model.bodies[2]["messages"]]
    assert roles == ["user", "assistant", "user", "assistant", "user"]
    assert {b["system"] for b in model.bodies} == {ProposerAgent.system_prompt.strip()}
    usage = ExternalUsage.model_validate_json(usage_path(answer).read_text())
    assert (usage.requests, usage.input_tokens, usage.output_tokens) == (3, 6, 3)
    assert (usage.model, usage.source, usage.forbidden_reads) == ("ds", "direct:deepseek", [])


def test_a_wrong_number_of_texts_is_asked_for_again_and_counted(tmp_path):
    path, answer = _prompt(tmp_path)
    model = Model(_texts("a", 29), _texts("a", 30), _texts("b", 36), CLAIM.model_dump_json())
    lp.propose(DEEPSEEK, path, model, lambda text: None, lambda claim: ("", 0), NO_CHECK)
    assert "give 30 to 45 texts, not 29" in model.bodies[1]["messages"][-1]["content"]
    assert "- unmeasured | a0\n" in model.bodies[2]["messages"][-1]["content"]
    assert ExternalUsage.model_validate_json(usage_path(answer).read_text()).requests == 4


def test_a_revision_is_one_call_that_measures_nothing(tmp_path):
    path, answer = _prompt(tmp_path, "ev.revise-1.prompt.md")
    model = Model(CLAIM.model_dump_json())
    lp.propose(DEEPSEEK, path, model, lambda text: pytest.fail("measured"))
    (body,) = model.bodies
    (message,) = body["messages"]
    assert message["content"].endswith(f"THE SCAN\n\n{ad.ONLY_JSON}")
    assert json.loads(answer.read_text())["explanation"] == "fires on b"


def test_the_prompt_that_a_mock_review_writes_is_answered_with_one_call(tmp_path):
    from openinterpretability.sessions import ask_mock_review as amr

    first, answer = _prompt(tmp_path)
    answer.write_text(CLAIM.model_dump_json())
    model = Model(CLAIM.model_copy(update={"explanation": "wider"}).model_dump_json())
    report = {"unit": "u", "max_activation": 4.0, "activation_threshold": 0.25, "claim": "detector",
              "first_token_floor": False, "min_specificity": 0.8, "min_sensitivity": 0.6,
              "min_hard_negatives": 6, "min_holdouts": 3, "specificity": 0.5, "sensitivity": 1.0,
              "balanced_accuracy": 0.75, "effective_hard_negatives": 6, "effective_holdouts": 3,
              "gates": {"specificity": False}, "failed_gates": ["specificity"], "passed": False,
              "probes": []}  # fmt: skip

    def ask(args):
        lp.propose(DEEPSEEK, tmp_path / args[-1], model, lambda text: pytest.fail("measured"))

    amr._revise("deepseek", tmp_path / "ev.json", answer, report, 1, ask)
    (body,) = model.bodies
    (message,) = body["messages"]
    assert message["role"] == "user"
    assert "THE SCAN" in message["content"] and "# Revise your draft" in message["content"]
    assert json.loads(answer.read_text())["explanation"] == "wider"


def test_no_valid_claim_writes_nothing(tmp_path):
    path, answer = _prompt(tmp_path, "ev.revise-1.prompt.md")
    with pytest.raises(ad.DirectError, match="deepseek gave 2 invalid answers"):
        lp.propose(DEEPSEEK, path, Model("{}", "[]"))
    assert not answer.exists() and not usage_path(answer).exists()


@pytest.mark.parametrize("text", ["[]", '{"texts": null}', '{"other": 1}'])
def test_an_answer_with_no_texts_is_refused(text):
    with pytest.raises(ValueError, match="^give 1 to 2 texts, not 0$"):
        lp.texts_of(text, (1, 2))


def test_blank_texts_do_not_count():
    assert lp.texts_of('{"texts": [" a ", "", "  ", 7]}', (1, 2)) == ["a", "7"]


def _evidence(monkeypatch, peaks):
    from openinterpretability import cli
    from openinterpretability.agents import proposer_refine
    from openinterpretability.core.schemas import ScanEvidence
    from openinterpretability.harness import units

    seen = []
    evidence = SimpleNamespace(top_examples=[SimpleNamespace(max_activation=p) for p in peaks],
                               identifier=SimpleNamespace(model_name="m/a"))  # fmt: skip
    monkeypatch.setattr(ScanEvidence, "model_validate_json", lambda text: evidence)
    monkeypatch.setattr(cli, "_load_runner", lambda *a: seen.append(a) or "runner")
    monkeypatch.setattr(units, "submission_unit", lambda e: ("unit", e is evidence))
    readings = {"a": (1.0, " t", 3), "none": None}

    def peak(runner, unit, text):
        seen.append((runner, unit))
        return readings[text]

    monkeypatch.setattr(proposer_refine, "peak_reading", peak)
    return seen


def test_a_text_is_measured_as_a_share_of_the_scans_maximum(tmp_path, monkeypatch):
    seen = _evidence(monkeypatch, [2.0, 4.0])
    (tmp_path / "ev.json").write_text("{}")
    measure = lp.measurer(tmp_path / "ev.json")
    assert measure("a") == (0.25, " t") and measure("none") is None
    assert seen == [("m/a", "cpu", "float32")] + [("runner", ("unit", True))] * 2


@pytest.mark.parametrize("peaks", [[], [0.0]])
def test_a_scan_with_no_positive_maximum_is_an_error(tmp_path, monkeypatch, peaks):
    _evidence(monkeypatch, peaks)
    (tmp_path / "ev.json").write_text("{}")
    with pytest.raises(ad.DirectError, match="^the evidence has no positive maximum$"):
        lp.measurer(tmp_path / "ev.json")


def test_the_scans_evidence_next_to_the_prompt_is_the_default(tmp_path, monkeypatch):
    path, _ = _prompt(tmp_path)
    seen = []
    monkeypatch.setattr(lp, "measurer", lambda file: seen.append(file) or (lambda text: None))
    monkeypatch.setattr(lp, "refiner", lambda file: seen.append(file) or (lambda c: ("", 0)))
    monkeypatch.setattr(lp, "_checker", lambda file: seen.append(file) or NO_CHECK)
    lp.propose(DEEPSEEK, path, Model(_texts("a", 30), _texts("b", 22), CLAIM.model_dump_json()))
    assert seen == [tmp_path / "ev.json"] * 3


ASK = "uv run open-interpretability ask --provider deepseek --agent neuron-proposer x/ev.prompt.md"


def test_the_runner_proposes_with_plain_calls_and_reviews_as_before(monkeypatch):
    said, seen = [], []
    monkeypatch.setattr(el, "say", said.append)
    monkeypatch.setattr(lp, "propose", lambda p, path: seen.append((p.name, str(path))) or "H")
    assert lp.direct_answer(ASK.split()) == "external/deepseek-flash"
    assert seen == [("deepseek", "x/ev.prompt.md")] and said == [
        "deepseek wrote H with plain calls"
    ]
    monkeypatch.setattr(ad, "direct_review", lambda args: ("review", args[-1]))
    asked = ASK.replace("neuron-proposer", "neuron-reviewer").split()
    assert lp.direct_answer(asked) == ("review", "x/ev.prompt.md")


def test_a_failed_proposal_falls_back_and_an_unsupported_provider_uses_a_session(monkeypatch):
    said = []
    monkeypatch.setattr(el, "say", said.append)

    def fail(provider, path):
        raise ad.DirectError("busy")

    monkeypatch.setattr(lp, "propose", fail)
    assert lp.direct_answer(ASK.split()) is None
    assert said == ["the direct call failed, so a session answers: busy"]
    assert lp.direct_answer(ASK.replace("deepseek", "anthropic").split()) is None
    assert len(said) == 1


def test_a_loop_proposes_with_plain_calls_unless_it_asks_for_a_session():
    def direct(**options):
        asks = er.Asks("deepseek", "zai", "j/m", **options)
        return er.runner(el.Options("a/p", "b/r", asks=asks)).direct

    assert direct() is lp.direct_answer
    assert direct(session=True) is ad.direct_review


WIDER = CLAIM.model_copy(update={"explanation": "fires on b and c"})


def _refined(tmp_path, failures):
    """Propose a first claim whose drafts are measured with ``failures`` failures in turn."""
    path, answer = _prompt(tmp_path)
    later = [WIDER.model_dump_json()] * len(failures)
    model = Model(_texts("a", 30), _texts("b", 22), CLAIM.model_dump_json(), *later)
    rounds = iter(failures)
    drafts = []

    def refine(claim):
        drafts.append(claim.explanation)
        return f"MEASURED {len(drafts)}", next(rounds)

    lp.propose(DEEPSEEK, path, model, lambda text: None, refine, NO_CHECK)
    return model, answer, drafts


def test_a_draft_that_fails_its_measurement_is_asked_for_again(tmp_path):
    model, answer, drafts = _refined(tmp_path, [2, 0])
    assert drafts == ["fires on b", "fires on b and c"]
    assert len(model.bodies) == 4 and len(model.bodies[3]["messages"]) == 7  # one conversation
    assert model.bodies[3]["messages"][-1]["content"] == f"MEASURED 1\n\n{ad.ONLY_JSON}"
    assert json.loads(answer.read_text())["explanation"] == "fires on b and c"
    assert ExternalUsage.model_validate_json(usage_path(answer).read_text()).requests == 4


def test_refinement_stops_after_its_rounds(tmp_path):
    from openinterpretability.agents.proposer_refine import REFINE_ROUNDS

    model, answer, drafts = _refined(tmp_path, [1] * REFINE_ROUNDS)
    assert len(drafts) == REFINE_ROUNDS and len(model.bodies) == 3 + REFINE_ROUNDS
    assert json.loads(answer.read_text())["explanation"] == "fires on b and c"


def test_a_draft_is_measured_on_the_scans_unit(tmp_path, monkeypatch):
    from openinterpretability import cli
    from openinterpretability.agents import proposer_refine
    from openinterpretability.core.schemas import ScanEvidence

    evidence = SimpleNamespace(identifier=SimpleNamespace(model_name="m/a"), top_examples=["e"],
                               head_profile="h", dictionary_profile="d", first_token_floor=None,
                               superposition_profile="s")  # fmt: skip
    monkeypatch.setattr(ScanEvidence, "model_validate_json", {"SCAN": evidence}.__getitem__)
    loaded = []
    monkeypatch.setattr(cli, "_load_runner", lambda *a: loaded.append(a) or "runner")
    calls = []
    monkeypatch.setattr(proposer_refine, "measure_round",
                        lambda *a, **k: calls.append((a, k)) or ("fb", 1))  # fmt: skip
    (tmp_path / "ev.json").write_text("SCAN")
    assert lp.refiner(tmp_path / "ev.json")(CLAIM) == ("fb", 1)
    assert loaded == [("m/a", "cpu", "float32")]
    assert calls == [(("runner", evidence.identifier, ["e"], CLAIM),
                      {"head_profile": "h", "dictionary_profile": "d", "first_token_floor": False,
                       "superposition_profile": "s"})]  # fmt: skip


def test_a_claim_that_jev_finds_wrong_is_revised_once_before_the_refine_rounds(tmp_path):
    path, answer = _prompt(tmp_path)
    claims = [CLAIM.model_dump_json(), WIDER.model_dump_json()]
    model = Model(_texts("a", 30), _texts("b", 22), *claims)
    checked, refined = [], []

    def check(claim):
        checked.append(claim.explanation)
        return "THE REPORT"

    def refine(claim):
        refined.append(claim.explanation)
        return "", 0

    lp.propose(DEEPSEEK, path, model, lambda text: None, refine, check)
    assert checked == ["fires on b"] and refined == ["fires on b and c"]
    asked = model.bodies[3]["messages"][-1]["content"]
    assert asked == f"{lp.DISAGREE.format(report='THE REPORT')}\n\n{ad.ONLY_JSON}"
    assert "measured on each (#12292):\nTHE REPORT\n\nWhere the unit fires" in asked
    assert json.loads(answer.read_text())["explanation"] == "fires on b and c"
    assert ExternalUsage.model_validate_json(usage_path(answer).read_text()).requests == 4


def _checker(tmp_path, monkeypatch, claim="detector", key=True, report=None, error=None):
    """A checker on a stub scan, and the calls that it makes."""
    import click

    from openinterpretability import cli
    from openinterpretability.agents import jev
    from openinterpretability.core.exceptions import AgentError
    from openinterpretability.core.schemas import ReviewPolicy, ScanEvidence
    from openinterpretability.scans import measure_disagreements as md

    def api_key():
        if not key:
            raise AgentError("no key")
        return "k"

    evidence = SimpleNamespace(claim=claim, identifier=SimpleNamespace(model_name="m/a"))
    monkeypatch.setattr(jev, "api_key", api_key)
    monkeypatch.setattr(ScanEvidence, "model_validate_json", {"SCAN": evidence}.__getitem__)
    seen, said = [], []
    monkeypatch.setattr(el, "say", said.append)
    monkeypatch.setattr(cli, "_load_runner", lambda *a: seen.append(a) or "runner")

    def disagreements(runner, found, draft, policy):
        seen.append((runner, found is evidence, draft, policy == ReviewPolicy()))
        if error:
            raise {"jev": AgentError, "click": click.ClickException}[error]("down")
        return report

    monkeypatch.setattr(md, "disagreements_report", disagreements)
    monkeypatch.setattr(md, "format_disagreements", lambda found: f"FORMATTED {found['n']}")
    (tmp_path / "ev.json").write_text("SCAN")
    return lp._checker(tmp_path / "ev.json"), seen, said


@pytest.mark.parametrize("narrow, broad", [(1, 0), (0, 1), (2, 3)])
def test_a_disagreement_of_either_kind_is_reported(tmp_path, monkeypatch, narrow, broad):
    report = {"too_narrow_total": narrow, "too_broad_total": broad, "n": 7}
    check, seen, said = _checker(tmp_path, monkeypatch, report=report)
    assert check(CLAIM) == "FORMATTED 7"
    assert seen == [("m/a", "cpu", "float32"), ("runner", True, CLAIM, True)] and said == []


def test_a_claim_with_no_disagreement_is_not_revised(tmp_path, monkeypatch):
    report = {"too_narrow_total": 0, "too_broad_total": 0, "n": 7}
    check, seen, _ = _checker(tmp_path, monkeypatch, report=report)
    assert check(CLAIM) is None and len(seen) == 2


@pytest.mark.parametrize("error", ["jev", "click"])
def test_a_failed_check_only_advises(tmp_path, monkeypatch, error):
    check, seen, said = _checker(tmp_path, monkeypatch, error=error)
    assert check(CLAIM) is None and len(seen) == 2
    assert said == ["the disagreements check was skipped: down"]


@pytest.mark.parametrize("options", [{"key": False}, {"claim": "inverse"}])
def test_no_key_or_an_inverse_claim_skips_the_check(tmp_path, monkeypatch, options):
    check, seen, said = _checker(tmp_path, monkeypatch, **options)
    assert check(CLAIM) is None and seen == [] and said == []


def test_an_answer_with_too_many_self_checks_keeps_the_first_ones(tmp_path):
    from openinterpretability.core.runtime.self_check import MAX_SELF_CHECKS

    path, answer = _prompt(tmp_path, "ev.revise-1.prompt.md")
    claim = json.loads(CLAIM.model_dump_json())
    claim["self_checks"] = [{"text": f"t{i}", "predicted_active": False} for i in range(31)]
    model = Model(json.dumps(claim))
    lp.propose(DEEPSEEK, path, model, lambda text: pytest.fail("measured"))
    kept = json.loads(answer.read_text())["self_checks"]
    assert [c["text"] for c in kept] == [f"t{i}" for i in range(MAX_SELF_CHECKS)]  # #12783
    assert len(model.bodies) == 1  # no answer was refused
