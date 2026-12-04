"""A draw locks its priority unit until its claim, so two draws can't take one unit (#8703)."""

import subprocess
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability import cli_registry, planner_claims, priorities
from openinterpretability import experiment_loop as el
from openinterpretability.cli import cli
from openinterpretability.draw_steps import _claim
from openinterpretability.planner import Candidate
from openinterpretability.planner_claims import LOCK_PREFIX, release_lock, take_lock
from openinterpretability.priorities import PriorityUnit

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
KEY = "Qwen--Qwen2.5-0.5B-L2-N7-positive"
REF = f"refs/heads/{LOCK_PREFIX}{KEY}"


def _git(cwd, *args) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          input="").stdout.strip()  # fmt: skip


@pytest.fixture
def clone(tmp_path, monkeypatch):
    """A clone of a bare repository, as the working directory, with that repository as origin."""
    for name in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{name}_NAME", "t")
        monkeypatch.setenv(f"GIT_{name}_EMAIL", "t@t")
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    work = tmp_path / "work"
    subprocess.run(["git", "clone", "-q", str(origin), str(work)], check=True, capture_output=True)
    monkeypatch.chdir(work)
    return origin


def test_one_draw_gets_the_lock_and_an_old_lock_is_replaced(clone):
    assert take_lock(KEY, NOW)
    first = _git(clone, "rev-parse", REF)
    assert (
        _git(clone, "log", "-1", "--format=%ct %s", first) == f"{int(NOW.timestamp())} Lock {KEY}"
    )
    assert not take_lock(KEY, NOW + timedelta(hours=1))  # another draw holds it
    assert not take_lock(KEY, NOW + timedelta(hours=2))  # not older than LOCK_HOURS
    assert _git(clone, "rev-parse", REF) == first
    assert take_lock(KEY, NOW + timedelta(hours=2, seconds=1))  # abandoned: it is replaced
    assert _git(clone, "rev-parse", REF) != first
    assert take_lock(KEY, NOW + timedelta(hours=3), hours=0.5)
    release_lock(KEY)
    assert _git(clone, "ls-remote", str(clone), REF) == ""
    release_lock(KEY)  # no lock: nothing happens
    assert take_lock(KEY, NOW)  # free again


def test_an_old_lock_is_replaced_only_in_its_own_place(clone, monkeypatch):
    assert take_lock(KEY, NOW)
    held = _git(clone, "rev-parse", REF)
    pushes = []
    real = planner_claims._pushed

    def pushed(sha, ref, lease=None):
        pushes.append(lease)
        return real(sha, ref, lease)

    monkeypatch.setattr(planner_claims, "_pushed", pushed)
    assert take_lock(KEY, NOW + timedelta(hours=3))
    assert pushes == [None, held]
    # A lease on a commit that origin no longer holds fails: another draw replaced it first.
    newer = _git(clone, "rev-parse", REF)
    third = _git(".", "commit-tree", _git(".", "mktree"), "-m", "another draw")
    assert not real(third, REF, lease=held)
    assert _git(clone, "rev-parse", REF) == newer


def test_a_draw_goes_on_unlocked_when_git_fails(clone, tmp_path, monkeypatch):
    monkeypatch.setattr(planner_claims, "_pushed", lambda sha, ref, lease=None: False)
    assert take_lock(KEY, NOW)  # the push failed, and origin holds no lock
    monkeypatch.chdir(tmp_path)  # not a git work tree
    assert take_lock(KEY, NOW)
    release_lock(KEY)


def _unit(index, rank) -> PriorityUnit:
    return PriorityUnit(model="Qwen/Qwen2.5-0.5B", slug=f"Qwen--Qwen2.5-0.5B/L2/N{index}-positive",
                        layer=2, index=index, pole="positive", rank=rank)  # fmt: skip


def test_a_draw_whose_lock_is_held_takes_the_next_unit():
    a, b, c = _unit(1, 10), _unit(2, 20), _unit(3, 30)
    tried = []

    def lock(key):
        tried.append(key)
        return key != "Qwen--Qwen2.5-0.5B-L2-N1-positive"

    stops = {c.slug}
    found = priorities.priority_choice([c, a, b], {}, set(), stops, [], NOW, {}, lock=lock)
    assert (found.slug, found.locked) == (b.slug, True)
    assert tried == ["Qwen--Qwen2.5-0.5B-L2-N1-positive", "Qwen--Qwen2.5-0.5B-L2-N2-positive"]
    unlocked = priorities.priority_choice([a], {}, set(), set(), [], NOW, {})
    assert (unlocked.slug, unlocked.locked) == (a.slug, False)
    assert (
        priorities.priority_choice([a], {}, set(), set(), [], NOW, {}, lock=lambda k: False) is None
    )


def test_the_claim_step_of_a_locked_draw_removes_the_lock():
    c = Candidate(kind="revise", model="m", weight=1.0, rationale="", commands=[])
    plain = _claim(c, KEY, 1, known=True).commands
    assert not any("unlock" in command for command in plain)
    locked = _claim(Candidate(**{**c.__dict__, "locked": True}), KEY, 1, known=True).commands
    assert locked == [*plain, f"uv run open-interpretability priorities unlock {KEY}"]
    assert locked[-2].startswith("gh pr create")  # the PR claims the unit first


def test_the_unlock_command_releases_the_lock(monkeypatch):
    released = []
    monkeypatch.setattr(planner_claims, "release_lock", released.append)
    out = CliRunner().invoke(cli, ["priorities", "unlock", KEY])
    assert out.exit_code == 0, out.output
    assert released == [KEY]


@pytest.mark.parametrize(("options", "locks"), [
    (["--steps"], True), ([], False), (["--steps", "--no-claims"], False),
])  # fmt: skip
def test_next_locks_only_a_draw_that_will_claim(monkeypatch, options, locks):
    from openinterpretability import planner

    seen = {}

    def plan_next(*a, **k):
        seen.update(k)
        raise SystemExit(0)  # the draw itself is not under test

    monkeypatch.setattr(planner, "plan_next", plan_next)
    monkeypatch.setattr(planner_claims, "unit_claims", lambda: [])
    monkeypatch.setattr(cli_registry, "_refuse_while_paused", lambda: None)
    CliRunner().invoke(cli, ["next", *options])
    assert seen["lock"] is (planner_claims.take_lock if locks else None)


def test_the_loop_draws_with_the_lock(monkeypatch):
    seen = []
    plan = SimpleNamespace(choice=SimpleNamespace(kind="explore", record=None))
    el.draw(el.Options("api/p", "api/r"), lambda *a, **k: seen.append(k) or plan, lambda: [])
    assert seen[-1]["lock"] is None
    monkeypatch.setattr(el, "draw", lambda *a, **k: seen.append(k) or (_ for _ in ()).throw(
        el.LoopError("stop")))  # fmt: skip
    monkeypatch.setattr(el, "reset", lambda: None)
    with pytest.raises(el.LoopError):
        el.iteration(el.Options("api/p", "api/r"), None, lambda: [])
    assert seen[-1] == {"lock": take_lock}
