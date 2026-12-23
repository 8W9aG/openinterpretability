"""The circuit draw's task step tells the agent to check the task on the model (#4488)."""

from openinterpretability.draw_steps_helpers import _circuit
from openinterpretability.planner import Candidate


def _candidate(record):
    return Candidate(
        kind="circuit", model="m/a", slug="m/a/C1", weight=1.0, rationale="r", record=record,
        commands=["open-interpretability circuits propose",
                  "open-interpretability circuits review"],
    )  # fmt: skip


def test_the_task_step_names_the_check_command_with_the_model_and_the_task_file():
    task, propose, review = _circuit(_candidate("wiki/circuits/m/C1/rec.json"), "ex/k")
    assert task.title == "Write the circuit's task"
    assert task.commands == ["uv run open-interpretability show wiki/circuits/m/C1"]
    assert task.note == (
        "Write ex/k/task.json, a CircuitTask (core/circuit_records.py): the behaviour the "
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
