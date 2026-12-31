"""Tests for the answer experiment's attempts in ``explain --run`` (#4891)."""

from __future__ import annotations

from types import SimpleNamespace

from openinterpretability.explain.running import explain_answers as ea
from openinterpretability.loops.loop_pending import PendingRecords


class FakeSession:
    """A session that writes a fixed result and returns a fixed exit code."""

    def __init__(self, lines: list[str], code: int = 0) -> None:
        self.lines, self.code, self.prompts = list(lines), code, []

    def run(self, prompt, cwd, result, log, ledger):  # noqa: ARG002
        self.prompts.append(prompt)
        result.write_text(self.lines.pop(0), encoding="utf-8")
        return self.code


def _step(n: int) -> dict:
    return {"prompt_id": "p1", "commands": ["do it"], "reason": f"attempt {n}"}


def _patch_result(monkeypatch) -> None:
    import openinterpretability.sessions.claude_sessions as cs

    monkeypatch.setattr(cs, "session_text", lambda path: path.read_text(encoding="utf-8"))
    monkeypatch.setattr(cs, "result_line", lambda text: text or None)


def _runs(tmp_path, session, again, monkeypatch):
    _patch_result(monkeypatch)
    sessions = SimpleNamespace(session=session, log_dir=tmp_path / "logs")
    resets, kept = [], []
    out = ea.run_attempts(_step(1), again, sessions, PendingRecords(), lambda: resets.append(1),
                          keep=kept.append)  # fmt: skip
    return out, resets, kept


def test_prompt_lists_commands_and_result_line() -> None:
    text = ea.attempt_prompt(_step(2))
    assert "$ do it" in text and "attempt 2" in text and "RESULT: p1 <verdict>" in text


def test_result_parts() -> None:
    assert ea.result_parts("p1 REJECTED u merged") == ("REJECTED", "u", True)
    assert ea.result_parts("p1 REJECTED u") is None


def test_two_attempts_until_verified(tmp_path, monkeypatch) -> None:
    session = FakeSession(["p1 REJECTED u1 open", "p1 VERIFIED u2 merged"])
    steps = iter([_step(2), {**_step(3), "commands": [], "reason": "a claim is VERIFIED"}])
    (landed, stopped), resets, kept = _runs(tmp_path, session, lambda: next(steps), monkeypatch)
    assert landed == ["answer p1 REJECTED u1 (open)", "answer p1 VERIFIED u2"]
    assert stopped == "a claim is VERIFIED"
    assert len(resets) == 2 and len(kept) == 2 and len(session.prompts) == 2


def test_failed_session_stops(tmp_path, monkeypatch) -> None:
    (landed, stopped), resets, _ = _runs(tmp_path, FakeSession([""], code=1), _step, monkeypatch)
    assert landed == [] and "exited 1" in stopped and resets == []


def test_session_landing_nothing_stops(tmp_path, monkeypatch) -> None:
    (landed, stopped), _, _ = _runs(tmp_path, FakeSession(["none no corpus"]), _step, monkeypatch)
    assert landed == [] and "landed no attempt" in stopped


def test_attempts_are_bounded(tmp_path, monkeypatch) -> None:
    from openinterpretability.core.records.answer_records import MAX_ATTEMPTS

    session = FakeSession(["p1 REJECTED u open"] * (MAX_ATTEMPTS + 2))
    (landed, _), _, _ = _runs(tmp_path, session, lambda: _step(9), monkeypatch)
    assert len(landed) == MAX_ATTEMPTS


def test_no_commands_runs_nothing(tmp_path, monkeypatch) -> None:
    _patch_result(monkeypatch)
    sessions = SimpleNamespace(session=FakeSession([]), log_dir=tmp_path)
    step = {**_step(1), "commands": [], "reason": "blocked"}
    assert ea.run_attempts(step, _step, sessions, PendingRecords(), lambda: None) == ([], "blocked")


class Ran:
    landed = ["unit"]

    def model_copy(self, update):
        return update


def test_no_sessions_or_runner_keeps_the_run() -> None:
    for sessions, runner in ((None, "r"), ("s", None)):
        assert ea.run_answers("ran", None, sessions, (runner, None), None, None) == "ran"


def test_attempts_land_in_the_run(monkeypatch, tmp_path) -> None:
    import openinterpretability.cli.runs.cli_explain as ce

    calls = []
    steps = SimpleNamespace(answer={"commands": ["c"]})
    monkeypatch.setattr(ce, "_analyse", lambda *a: steps)
    monkeypatch.setattr(ea, "run_attempts", lambda *a: calls.append(a) or (["answer"], "done"))
    out = ea.run_answers(Ran(), PendingRecords(), "sessions", ("runner", "means"), "ask", tmp_path)
    assert out == {"landed": ["unit", "answer"]}
    assert calls[0][0] is steps.answer and calls[0][2] == "sessions"
    assert calls[0][1]() is steps.answer  # the callback plans again with the records applied


def test_run_plan_runs_the_answers_only_after_a_clean_loop(tmp_path, monkeypatch) -> None:
    from openinterpretability.explain.running.explain_run import Prepared, run_plan

    codes = iter([0, 1])
    calls = []
    monkeypatch.setattr(
        "openinterpretability.cli.runs.cli_loop.run_loop", lambda *a, **k: next(codes)
    )
    monkeypatch.setattr("openinterpretability.planning.planner.configured_windows", lambda: {})
    ran = "openinterpretability.explain.running.explain_run._ran"
    monkeypatch.setattr(ran, lambda *a: SimpleNamespace(
        model_copy=lambda update: "ran"))  # fmt: skip
    monkeypatch.setattr(
        "openinterpretability.explain.running.explain_run._agents", lambda *a: ("p", "r", "S")
    )
    monkeypatch.setattr(
        ea,
        "run_answers",
        lambda *a: calls.append(a) or SimpleNamespace(model_copy=lambda update: "answered"),
    )
    ask, plan = SimpleNamespace(model="toy"), Prepared([], 0.9, lambda: 0.9, [], 0.9)
    args = (None, ask, ("a/p", "b/r", ""), 3, 5, tmp_path)
    assert run_plan(*args, prepared=plan, measure=("r", "m"))[0] == "answered"
    assert (
        len(calls) == 1 and calls[0][2] == "S" and calls[0][3] == ("r", "m") and calls[0][4] is ask
    )
    run_plan(*args, prepared=plan)  # the loop failed with code 1
    assert len(calls) == 1


def test_run_plan_hands_everything_to_the_loop(tmp_path, monkeypatch, capsys) -> None:
    from openinterpretability.explain.running import explain_slots
    from openinterpretability.explain.running.explain_run import Prepared, run_plan
    from openinterpretability.planning.explanation_targets import Target

    seen, pending = {}, PendingRecords({"wiki/a": b"x"})

    def fake_loop(proposer, reviewer, draws, **kwargs):
        seen.update(draws=draws, kwargs=kwargs)
        kwargs["out"]["loop"] = SimpleNamespace(options=SimpleNamespace(pending=pending))
        return 0

    def fake_ran(loop, before, code, local):
        seen["ran"] = (loop, before, code, local)
        return SimpleNamespace(model_copy=lambda update: update)

    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.run_loop", fake_loop)
    monkeypatch.setattr("openinterpretability.planning.planner.configured_windows", lambda: {})
    monkeypatch.setattr("openinterpretability.explain.running.explain_run._ran", fake_ran)
    monkeypatch.setattr(explain_slots, "from_env", lambda: "slot")
    monkeypatch.setattr(ea, "run_answers", lambda ran, *a: ran)
    chosen = [Target("m/L1/N1", "m", 1, "", "L1/N1"), Target("m/L2/N2", "m", 2, "", "L2/N2")]
    plan = Prepared(chosen, 0.9, SimpleNamespace(), [], 0.25)
    ask = SimpleNamespace(model="m")
    ran, code, kept = run_plan(None, ask, ("a/p", "b/r", ""), 3, 5, tmp_path, prepared=plan,
                               local=True)  # fmt: skip
    assert "L1/N1, L2/N2" in capsys.readouterr().out
    draws = seen["draws"]
    assert (draws.reviewer, draws.max_attempts, draws.limit, draws.shared) == ("b/r", 3, 5, "slot")
    assert seen["kwargs"]["local"] is True and "loop" in seen["kwargs"]["out"]
    assert seen["ran"][1:] == (0.25, 0, True) and seen["ran"][0] is not None
    assert kept is pending and code == 0 and "shares" in ran
