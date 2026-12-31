"""The circuit draw's task step tells the agent to check the task on the model (#4488)."""

import shlex

from openinterpretability.loops.draw_steps_helpers import _circuit
from openinterpretability.planning.planner import Candidate


def _candidate(record, prompt=None):
    return Candidate(
        kind="circuit", model="m/a", slug="m/a/C1", weight=1.0, rationale="r", record=record,
        prompt=prompt,
        commands=["open-interpretability circuits propose",
                  "open-interpretability circuits review"],
    )  # fmt: skip


def test_the_task_step_names_the_check_command_with_the_model_and_the_task_file():
    task, propose, review = _circuit(_candidate("wiki/circuits/m/C1/rec.json"), "ex/k")
    assert task.title == "Write the circuit's task"
    assert task.commands == ["uv run open-interpretability show wiki/circuits/m/C1"]
    assert task.note == (
        "Write ex/k/task.json, a CircuitTask (core/records/circuit_records.py): the behaviour the "
        "members carry, read from their records, and clean and corrupted prompt pairs of "
        "equal token length. A stale circuit's history is above: its members changed since. "
        "Then run `uv run open-interpretability circuits check-task --model m/a "
        "--task ex/k/task.json`, and fix each pair that it names (#4488)."
    )
    assert (propose.title, propose.commands, propose.note) == (
        "Propose the task hypothesis",
        ["uv run open-interpretability circuits propose"],
        "",
    )
    assert (review.title, review.commands) == (
        "Review it on the reviewer's probes",
        ["uv run open-interpretability circuits review"],
    )
    assert review.note == (
        "A reviewer of another model writes ex/k/probes.json, a CircuitProbes: holdout "
        "pairs of the same task, and negative tasks the circuit should not carry."
    )


def test_a_circuit_with_no_record_has_no_history_command():
    task, _, _ = _circuit(_candidate(None), "ex/k")
    assert task.commands == []


def test_a_session_draw_gives_the_clean_prompt_as_a_json_string():
    task, _, _ = _circuit(_candidate(None, 'say "é"'), "ex/k")
    assert (
        "The first pair's clean prompt is this text, exactly, as a JSON string: "
        '"say \\"é\\"". Its `good` is the model\'s top token. Then run `uv run'
    ) in task.note


def test_api_models_write_the_task_and_the_probes_with_commands():
    steps = _circuit(_candidate(None, "-it's a"), "ex/k", "a/p", "b/r")
    run = ["uv", "run", "open-interpretability", "circuits"]
    assert [s.title for s in steps] == [
        "Write the circuit's task",
        "Propose the task hypothesis",
        "Write the reviewer's probes",
        "Review it on the reviewer's probes",
    ]
    assert [shlex.split(c) for s in steps for c in s.commands] == [
        [*run, "write-task", "--model", "m/a", "--circuit", "C1", "--prompt=-it's a",
         "--agent-model", "a/p", "--explanation-out", "ex/k/explanation.txt",
         "--out", "ex/k/task.json"],
        [*run, "propose", "--model", "m/a", "--circuit", "C1", "--task", "ex/k/task.json",
         "--explanation-file", "ex/k/explanation.txt", "--agent-model", "a/p",
         "--out", "ex/k/hypothesis.json"],
        [*run, "write-probes", "--hypothesis", "ex/k/hypothesis.json", "--agent-model", "b/r",
         "--out", "ex/k/probes.json"],
        [*run, "review", "--hypothesis", "ex/k/hypothesis.json", "--probes", "ex/k/probes.json"],
    ]  # fmt: skip


def test_without_both_api_models_or_a_prompt_an_agent_writes_the_task():
    for prompt, proposer, reviewer in (("a", None, "b/r"), ("a", "a/p", None), (None, "p", "r")):
        steps = _circuit(_candidate(None, prompt), "ex/k", proposer, reviewer)
        assert len(steps) == 3 and "check-task" in steps[0].note


def test_the_steps_of_a_draw_pass_the_api_models_on():
    from openinterpretability.loops.draw_steps import steps
    from openinterpretability.planning.planner import Plan

    c = _candidate(None, "a b")
    plan = Plan(seed=1, choice=c, explored=False, candidates=[c])
    titles = [s.title for s in steps(plan, proposer="a/p", reviewer="b/r")]
    assert "Write the reviewer's probes" in titles
