"""The mock review of a draft with no driving session (#9514)."""

from __future__ import annotations

import json
import os

import pytest

from openinterpretability.agents.proposer import CounterfactualDraft, HypothesisDraft
from openinterpretability.core.costs import ExternalUsage, RequestUsage
from openinterpretability.core.fence import fence
from openinterpretability.loops import draw_steps
from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops import experiment_run as er
from openinterpretability.loops.draw_review import ASKED_REVIEWER
from openinterpretability.planning.planner import Candidate
from openinterpretability.sessions import ask_mock_review as amr

REPORT = {
    "unit": "m L1/N2+", "max_activation": 4.0, "activation_threshold": 0.25,
    "first_token_floor": False, "claim": "detector", "min_specificity": 0.8,
    "min_sensitivity": 0.6, "min_hard_negatives": 6, "min_holdouts": 3, "specificity": 0.5,
    "sensitivity": 1.0, "balanced_accuracy": 0.75, "effective_hard_negatives": 6,
    "effective_holdouts": 3,
    "gates": {"enough_hard_negatives": True, "enough_holdouts": True, "specificity": False,
              "sensitivity": True},
    "failed_gates": ["specificity"], "passed": False,
    "probes": [{"text": "a near miss", "kind": "hard_negative", "expected_active": False,
                "measured": True, "fraction": 0.5, "strength": 2.0, "peak_token": " miss",
                "peak_position": 2, "active": True, "passed": False}],
}  # fmt: skip
PASSED = REPORT | {"passed": True, "failed_gates": []}


def _draft(explanation: str) -> str:
    pair = CounterfactualDraft(base_prompt="a b", counterfactual_prompt="a c",
                               expected_delta=0.5, rationale="r")  # fmt: skip
    draft = HypothesisDraft(explanation=explanation, activating_tokens=["b"],
                            mechanism="retrospective", counterfactuals=[pair] * 3)  # fmt: skip
    return draft.model_dump_json()


def _usage(tokens: int, source: str) -> str:
    request = RequestUsage(input_tokens=tokens, output_tokens=1)
    return ExternalUsage.of([request], model="deepseek-flash", source=source).model_dump_json()


class World:
    """An exchange folder, and the commands and sessions that a mock review runs."""

    def __init__(self, tmp_path, reports, revised=None, usage=True):
        self.out = tmp_path / "x"
        self.out.mkdir()
        self.draft = self.out / "ev.hypothesis.json"
        self.draft.write_text(_draft("first"))
        self.usage = self.out / "ev.hypothesis.usage.json"
        (self.out / "ev.prompt.md").write_text("THE EVIDENCE\n\n# Response\n\nWrite it once.\n")
        self.has_usage = usage
        if usage:
            self.usage.write_text(_usage(10, "one"))
        self.reports = list(reports)
        self.revised = [_draft("second"), _draft("third")] if revised is None else list(revised)
        self.ran: list[str] = []
        self.said: list[str] = []
        self.step = amr.mock_step(str(self.out), "deepseek")

    def sh(self, args):
        self.ran.append(" ".join(args))
        if "measure" in args:
            return self.reports.pop(0)
        if args[args.index("--agent") + 1] == "neuron-proposer":
            self.draft.write_text(self.revised.pop(0))
            if self.has_usage:
                self.usage.write_text(_usage(5, "two"))
            return "model: external/p"
        return "model: external/mock"

    def runner(self, resume=False):
        return er.Runner(sh=self.sh, command=self.ran.append, resume=resume)

    def kinds(self):
        return [c.split()[3] + (":" + c.split()[7] if " ask " in c else "") for c in self.ran]


@pytest.fixture(autouse=True)
def said(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(el, "say", lines.append)
    return lines


def _explanation(world):
    return json.loads(world.draft.read_text())["explanation"]


def test_a_draft_that_passes_is_not_revised(tmp_path, said):
    world = World(tmp_path, [json.dumps(PASSED)])
    run = world.runner()
    run.run(world.step)
    assert world.kinds() == ["review", "ask:neuron-reviewer", "measure"]
    assert _explanation(world) == "first"
    assert said == ["mock review 1: passed"]
    assert run.mock == amr.MockReview([f"{world.out}/mock/round-1.probes.json"], "external/mock")


def test_a_miss_is_revised_and_the_next_round_has_its_own_files(tmp_path, said):
    world = World(tmp_path, ["loading\n" + json.dumps(REPORT), json.dumps(PASSED)])
    run = world.runner()
    run.run(world.step)
    assert world.kinds() == ["review", "ask:neuron-reviewer", "measure", "ask:neuron-proposer",
                             "review", "ask:neuron-reviewer", "measure"]  # fmt: skip
    mock = f"{world.out}/mock"
    assert world.ran[3].endswith(f"--provider deepseek --agent neuron-proposer {world.out}/"
                                 "ev.revise-1.prompt.md")  # fmt: skip
    assert world.ran[4].endswith(f"--emit-prompt {mock}/round-2.prompt.md")
    assert world.ran[5].endswith(f"{mock}/round-2.prompt.md")
    assert world.ran[6].endswith(f"--probes {mock}/round-2.probes.json --json")
    assert _explanation(world) == "second"
    assert said == ["mock review 1: missed specificity", "mock review 2: passed"]
    assert run.mock.probes == [f"{mock}/round-1.probes.json", f"{mock}/round-2.probes.json"]


def test_the_rounds_stop_at_the_limit_with_the_last_revision(tmp_path):
    world = World(tmp_path, [json.dumps(REPORT)] * 3)
    world.runner().run(world.step)
    assert world.kinds().count("measure") == amr.MAX_MOCK_REVIEW_ROUNDS == 2
    assert _explanation(world) == "third"


def test_the_revision_prompt_holds_the_evidence_the_draft_and_the_fenced_probes(tmp_path):
    world = World(tmp_path, [json.dumps(REPORT), json.dumps(PASSED)])
    old = world.draft.read_text()
    world.runner().run(world.step)
    text = (world.out / "ev.revise-1.prompt.md").read_text()
    assert text.startswith("THE EVIDENCE\n")
    assert "Write it once." not in text  # the first prompt's response section is replaced
    assert text.count("# Response") == 1
    assert fence(old) in text
    assert fence(amr_report()) in text
    assert f"measure {world.out}/ev.json --hypothesis {world.draft}" in text
    assert text.endswith(f"in the same schema, to `{world.draft}`.\n")


def amr_report() -> str:
    from openinterpretability.sessions.mock_review import format_mock_review_report

    return format_mock_review_report(REPORT)


def test_the_revisions_usage_is_added_to_the_first(tmp_path):
    world = World(tmp_path, [json.dumps(REPORT), json.dumps(PASSED)])
    world.runner().run(world.step)
    total = ExternalUsage.model_validate_json(world.usage.read_text())
    assert (total.input_tokens, total.output_tokens, total.requests) == (15, 2, 2)
    assert (total.model, total.source) == ("deepseek-flash", "two")


def test_a_draft_with_no_usage_file_is_still_revised(tmp_path):
    world = World(tmp_path, [json.dumps(REPORT), json.dumps(PASSED)], usage=False)
    world.runner().run(world.step)
    assert _explanation(world) == "second" and not world.usage.exists()


def test_a_session_that_recorded_no_new_usage_is_not_counted_twice(tmp_path):
    world = World(tmp_path, [json.dumps(REPORT), json.dumps(PASSED)])
    world.has_usage = False  # the revision's session writes no usage file
    world.runner().run(world.step)
    assert ExternalUsage.model_validate_json(world.usage.read_text()).input_tokens == 10


def test_a_failed_round_keeps_the_draft_and_the_experiment_goes_on(tmp_path, said):
    world = World(tmp_path, ["no report"])
    run = world.runner()
    run.run(world.step)
    assert _explanation(world) == "first"
    assert run.mock.submit_options() == ""
    (line,) = said
    assert line.startswith("mock review 1 failed, so the last valid draft is kept: ")


def test_a_broken_revision_is_dropped_but_its_round_is_recorded(tmp_path, said):
    world = World(tmp_path, [json.dumps(REPORT)], revised=['{"explanation": "cut off'])
    run = world.runner()
    run.run(world.step)
    assert _explanation(world) == "first"
    assert run.mock.probes == [f"{world.out}/mock/round-1.probes.json"]
    assert "failed, so the last valid draft is kept" in said[-1]


def test_a_failure_in_round_two_keeps_the_first_revision(tmp_path):
    world = World(tmp_path, [json.dumps(REPORT), "no report"])
    world.runner().run(world.step)
    assert _explanation(world) == "second"


def test_the_submit_command_records_the_mock_review_and_the_real_reviewer_stays_unknown(tmp_path):
    world = World(tmp_path, [json.dumps(PASSED)])
    run = world.runner()
    run.run(world.step)
    assert run.models == {}  # the mock reviewer is not the real reviewer
    with pytest.raises(el.LoopError, match="no value for a placeholder"):
        run.run_command(f"uv run open-interpretability review --agent-model '{ASKED_REVIEWER}'")
    run.run_command("uv run open-interpretability audit --evidence e --hypothesis h --out s.json")
    run.run_command("uv run open-interpretability audit --model m --evidence-out e")
    probes = f"{world.out}/mock/round-1.probes.json"
    assert world.ran[-2].endswith(
        f"--out s.json --mock-probes {probes} --mock-reviewer-model external/mock"
    )
    assert world.ran[-1].endswith("--evidence-out e")


def test_resume_keeps_a_finished_mock_review(tmp_path, said):
    world = World(tmp_path, [json.dumps(PASSED)])
    first = world.runner()
    first.run(world.step)
    world.ran.clear()
    again = world.runner(resume=True)
    again.run(world.step)
    assert world.ran == [] and again.mock == first.mock
    assert said[-1] == f"resume: keeping the mock review in {world.out}/mock/mock.json"


def test_resume_reruns_mock_review_when_draft_or_evidence_is_newer(tmp_path):
    world = World(tmp_path, [json.dumps(PASSED)] * 3)
    world.runner().run(world.step)
    state = world.out / "mock" / "mock.json"
    os.utime(state, (1000, 1000))
    os.utime(world.draft, (2000, 2000))
    world.ran.clear()
    world.runner(resume=True).run(world.step)
    assert world.kinds() == ["review", "ask:neuron-reviewer", "measure"]
    os.utime(state, (2500, 2500))
    evidence = world.out / "ev.json"
    evidence.write_text("{}")
    os.utime(evidence, (3000, 3000))
    world.ran.clear()
    world.runner(resume=True).run(world.step)
    assert world.kinds() == ["review", "ask:neuron-reviewer", "measure"]


def test_a_run_that_does_not_resume_ignores_an_old_mock_review(tmp_path):
    world = World(tmp_path, [json.dumps(PASSED), json.dumps(PASSED)])
    world.runner().run(world.step)
    world.ran.clear()
    world.runner().run(world.step)
    assert world.kinds() == ["review", "ask:neuron-reviewer", "measure"]


def test_resume_with_no_finished_mock_review_runs_it(tmp_path):
    world = World(tmp_path, [json.dumps(PASSED)])
    world.runner(resume=True).run(world.step)
    assert world.kinds() == ["review", "ask:neuron-reviewer", "measure"]


@pytest.mark.parametrize(("kind", "steps"), [("explore", 4), ("sister", 3)])
def test_a_scan_draw_mock_reviews_under_the_proposers_provider_except_a_sister(kind, steps):
    choice = Candidate(kind, "m/a", 1.0, "r", [], slug="m/a/L0/N1-positive", record="r.json",
                       audit="--model m/a --layer 0 --neuron 1 --pole positive")  # fmt: skip
    found = draw_steps._scan(choice, "x", "c", None, "s.json", "deepseek")
    assert len(found) == steps
    assert (amr.mock_step("x", "deepseek") in found) == (kind == "explore")
    assert found[-1].note == ""  # the runner adds the mock options itself


def test_another_provider_can_mock_review_and_the_proposer_still_revises(tmp_path):
    world = World(tmp_path, [json.dumps(REPORT), json.dumps(PASSED)])
    run = world.runner()
    run.mock_reviewer = "zai"
    run.run(world.step)
    asked = [(c.split()[7], c.split()[5]) for c in world.ran if " ask " in c]
    assert asked == [("neuron-reviewer", "zai"), ("neuron-proposer", "deepseek"),
                     ("neuron-reviewer", "zai")]  # fmt: skip


def test_by_default_no_old_review_is_kept_and_the_proposers_provider_reviews(tmp_path):
    world = World(tmp_path, [json.dumps(PASSED)] * 2)
    for _ in range(2):  # the second call finds the first one's saved state
        amr.review_draft(world.step, world.ran.append, world.sh, world.sh, world.said.append)
    assert [c.split()[5] for c in world.ran if " ask " in c] == ["deepseek", "deepseek"]
