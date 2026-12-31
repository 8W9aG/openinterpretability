"""``open-interpretability loop`` (issue #3246), in a temporary git repo.

The tests use a stubbed ``gh`` and fake commands.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability import runner_cache
from openinterpretability.loops import draw_steps
from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops import experiment_loop_helpers as helpers
from openinterpretability.loops.revision import previous_attempt
from openinterpretability.planning.planner import Candidate, Plan

SLUG = "toy/model/L0/N1-positive"
URL = "https://github.com/o/r/pull/7"

GH = """#!{python}
import json, os, sys
args = sys.argv[1:]
with open(os.environ["GH_LOG"], "a") as log:
    log.write(" ".join(args) + "\\n")
files = json.loads(os.environ.get("GH_FILES", '["wiki/experiments/x.json"]'))
if args[:2] == ["pr", "view"] and "url" in args:
    with open(os.environ["GH_LOG"]) as log:
        views = log.read().count("pr view --json url")
    if views <= int(os.environ.get("GH_MISSES", "0")):
        sys.exit('no pull requests found for branch "b"')
    print("{url}")
elif args[:2] == ["pr", "view"]:
    print(json.dumps({{"state": "OPEN", "isDraft": False, "mergeable": "MERGEABLE",
                      "files": [{{"path": p}} for p in files], "headRefOid": "abc"}}))
elif args[:2] == ["repo", "view"]:
    print(os.environ.get("GH_PERMISSION", "WRITE"))
"""


def _git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A worktree whose origin is a bare repo, with a stub ``gh`` first on PATH."""
    origin, work, bin_dir = tmp_path / "origin.git", tmp_path / "work", tmp_path / "bin"
    _git("init", "--bare", "-b", "main", str(origin))
    _git("clone", str(origin), str(work))
    for key, value in (("user.name", "t"), ("user.email", "t@example.com")):
        _git("config", key, value, cwd=work)
    (work / "wiki").mkdir()
    (work / "wiki" / "README.md").write_text("registry\n")
    _git("add", ".", cwd=work)
    _git("commit", "-m", "init", cwd=work)
    _git("push", "origin", "HEAD:main", cwd=work)
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(GH.format(python=sys.executable, url=URL))
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{Path('/usr/bin')}:{Path('/bin')}")
    monkeypatch.setenv("GH_LOG", str(tmp_path / "gh.log"))
    monkeypatch.setenv("OPENINTERPRETABILITY_STOP_FILE", str(tmp_path / "stop"))
    monkeypatch.chdir(work)
    return SimpleNamespace(origin=origin, work=work, gh_log=tmp_path / "gh.log", tmp=tmp_path)


def _plan(kind="explore", record=None):
    choice = Candidate(
        kind,
        "toy/model",
        1.0,
        "test",
        [],
        slug=None if kind == "explore" else SLUG,
        record=record,
        audit="--model toy/model --random --seed 1",
    )
    return Plan(seed=1, choice=choice, explored=kind == "explore", candidates=[])


@pytest.fixture
def fakes(monkeypatch):
    """Replace the in-process commands: ``verify`` writes a record file, the rest log."""
    ran: list[list[str]] = []

    def openinterpretability(args):
        ran.append(args)
        if args[0] in ("verify", "reevaluate"):
            out = Path("wiki/experiments") / SLUG.replace("/", "--", 1) / "rec.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("{}")
        if args[0] == "verify" and "--boom" in args:
            raise el.LoopError("verify failed")

    monkeypatch.setattr(el, "openinterpretability", openinterpretability)
    monkeypatch.setattr(el, "draw_slug", lambda choice: SLUG)
    monkeypatch.setattr(draw_steps, "draw_slug", lambda choice: SLUG)
    monkeypatch.setattr(
        el, "verdict_of", lambda kind, key, new=None: ("VERIFIED", f"Explore {key}")
    )
    return ran


def _loop(plan=None, **kw):
    options = el.Options("api/proposer", kw.pop("reviewer", "api/reviewer"), corpus="c.jsonl")
    return el.Loop(
        options,
        Path("../logs"),
        plan_next=lambda *a, **k: plan or _plan(),
        claims=lambda: [],
        sleep=lambda s: None,
        **kw,
    )


def test_one_iteration_claims_runs_posts_and_lands(repo, fakes, capsys):
    assert _loop(max_experiments=1).run() == 0
    out = capsys.readouterr().out
    assert f"RESULT: {SLUG} VERIFIED {URL} open" in out
    assert "loop: left for auto-merge, once CI passes" in out
    gh = repo.gh_log.read_text()
    assert "pr create --draft" in gh and "pr ready" in gh
    # #5826: the loop neither waits for CI nor merges. auto-merge.yml does, once CI passes.
    assert "pr checks" not in gh and "pr merge" not in gh
    assert [a[0] for a in fakes] == [
        "audit",
        "steering-effect",
        "verify",
        "wiki",
        "check",
        "evidence",
    ]
    assert "--agent-model" in fakes[0] and "api/reviewer" in fakes[1]
    log = subprocess.run(
        ["git", "log", "--format=%s"], capture_output=True, text=True, cwd=repo.work
    ).stdout
    assert log.split("\n")[:2] == [
        "Explore toy-model-L0-N1-positive",
        "Claim toy-model-L0-N1-positive",
    ]
    branches = subprocess.run(
        ["git", "branch", "--list", "experiment/*"], capture_output=True, text=True, cwd=repo.origin
    ).stdout
    assert "experiment/" in branches  # the PR's branch stays until its PR merges


def test_an_iteration_goes_on_when_github_does_not_show_the_new_pr_yet(
    repo, fakes, monkeypatch, capsys
):
    slept = []
    monkeypatch.setenv("GH_MISSES", "1")
    monkeypatch.setattr(el.time, "sleep", slept.append)
    assert _loop(max_experiments=1).run() == 0
    assert f"RESULT: {SLUG} VERIFIED {URL} open" in capsys.readouterr().out
    assert slept[0] == el.PR_WAITS[0]


def _pr_views(monkeypatch, answers):
    """Let ``gh pr view`` give ``answers`` in turn, raising the errors; return calls and waits."""
    calls, slept, shown = [], [], iter(answers)

    def sh(args):
        calls.append(args)
        answer = next(shown)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(el, "sh", sh)
    monkeypatch.setattr(el.time, "sleep", slept.append)
    return calls, slept


NO_PR_YET = '`gh pr view` failed: no pull requests found for branch "b"'


def test_pr_url_reads_again_until_github_shows_the_pr(monkeypatch):
    misses = len(el.PR_WAITS)  # the read after the last wait still counts
    calls, slept = _pr_views(monkeypatch, [el.LoopError(NO_PR_YET)] * misses + [URL])
    assert el.pr_url() == URL
    assert calls == [["gh", "pr", "view", "--json", "url", "-q", ".url"]] * (misses + 1)
    assert slept == [1, 2, 4, 8, 16]


def test_pr_url_gives_up_after_the_last_wait(monkeypatch):
    reads = len(el.PR_WAITS) + 1
    calls, slept = _pr_views(monkeypatch, [el.LoopError(NO_PR_YET)] * reads)
    with pytest.raises(el.LoopError, match="no pull requests found"):
        el.pr_url()
    assert len(calls) == reads and slept == list(el.PR_WAITS)


def test_pr_url_raises_any_other_failure_at_once(monkeypatch):
    calls, slept = _pr_views(monkeypatch, [el.LoopError("`gh pr view` failed: HTTP 401")])
    with pytest.raises(el.LoopError, match="HTTP 401"):
        el.pr_url()
    assert len(calls) == 1 and slept == []


@pytest.mark.parametrize(
    ("env", "reason"),
    [
        ({"GH_FILES": '["wiki/x.json", "openinterpretability/cli/__init__.py"]'}, "outside wiki/"),
        ({"GH_PERMISSION": "READ"}, "CI needs a maintainer's approval"),
    ],
)
def test_a_pr_that_may_not_merge_is_left_open(repo, fakes, monkeypatch, capsys, env, reason):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert _loop(max_experiments=1).run() == 0
    assert capsys.readouterr().out.strip().endswith(" open")
    gh = repo.gh_log.read_text()
    assert "pr merge" not in gh and "pr checks" not in gh
    assert "Left for a maintainer: " in gh and reason in gh


def test_a_failed_step_closes_the_pr_and_counts(repo, fakes, monkeypatch, capsys):
    real_steps = _steps_with("boom")
    calls = 0

    def bounded_steps(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 3:
            pytest.fail("loop did not stop after max_failures")
        return real_steps(*args, **kwargs)

    monkeypatch.setattr(el, "steps", bounded_steps)
    assert _loop(max_experiments=5, max_failures=2).run() == 1
    out = capsys.readouterr().out
    assert out.count("RESULT: none verify failed") == 2
    assert "pr close" in repo.gh_log.read_text()


def _steps_with(extra):
    real = el.steps

    def steps(*args, **kwargs):
        out = real(*args, **kwargs)
        review = next(s for s in out if any(" verify " in c for c in s.commands))
        review.commands[0] += f" --{extra}"
        return out

    return steps


def test_a_review_of_the_reviewers_own_record_is_drawn_again(monkeypatch):
    plans = iter([_plan("replicate", "own.json"), _plan("replicate", "other.json")])
    proposers = {"own.json": "api/reviewer", "other.json": "api/proposer"}
    monkeypatch.setattr(el, "proposer_of", proposers.get)
    options = el.Options("api/proposer", "api/reviewer")
    plan = el.draw(options, lambda *a, **k: next(plans), lambda: [])
    assert plan.choice.record == "other.json"
    with pytest.raises(el.LoopError) as error:
        el.draw(options, lambda *a, **k: _plan("replicate", "own.json"), lambda: [])
    assert str(error.value) == (
        "no draw that api/reviewer can run, in 5 tries: it needs an agent, or api/reviewer "
        f"proposed the record ({', '.join([f'replicate {SLUG}'] * 5)})"
    )


def test_the_planner_gets_the_check_of_what_the_loop_can_run(monkeypatch):  # #16315
    proposers = {"own.json": "api/reviewer", "other.json": "api/proposer"}
    monkeypatch.setattr(el, "proposer_of", proposers.get)
    seen = []
    el.draw(el.Options("api/proposer", "api/reviewer"),
            lambda *a, **k: seen.append(k["runnable"]) or _plan(), lambda: [])  # fmt: skip
    cases = [("replicate", "own.json"), ("replicate", "other.json"), ("revise", "own.json"),
             ("circuit", None), ("explore", None)]  # fmt: skip
    assert [seen[0](_plan(*case).choice) for case in cases] == [False, True, True, False, True]


def test_a_circuit_draw_is_drawn_again(monkeypatch):
    # Its task is written by an agent, which the API loop doesn't have (#4286).
    plans = iter([_plan("circuit", None), _plan("explore", None)])
    plan = el.draw(el.Options("api/p", "api/r"), lambda *a, **k: next(plans), lambda: [])
    assert plan.choice.kind == "explore"


def test_a_circuit_draw_with_a_prompt_runs():  # #4488: `circuits write-task` writes its task
    drawn = _plan("circuit", None)
    drawn = replace(drawn, choice=replace(drawn.choice, prompt="a b"))
    assert el.draw(el.Options("api/p", "api/r"), lambda *a, **k: drawn, lambda: []) is drawn


def test_rate_limits_back_off_then_stop(repo, monkeypatch, capsys):
    waits = []

    def limited(*args):
        raise el.LoopError("proposer failed") from RuntimeError("RateLimitError: 429")

    monkeypatch.setattr(el, "iteration", limited)
    loop = _loop(max_experiments=1)
    loop.sleep = waits.append
    assert loop.run() == 1
    assert waits == [60, 300, 900]
    assert "rate limited after 3 waits" in capsys.readouterr().out


def test_the_stop_file_stops_before_any_draw(repo, monkeypatch, capsys):
    (repo.tmp / "stop").touch()
    monkeypatch.setattr(el, "iteration", lambda *a: pytest.fail("drew after the stop file"))
    assert _loop().run() == 0
    assert "Stopping" in capsys.readouterr().out


def test_the_loops_stop_marker_stops_it_before_any_draw_and_goes(repo, monkeypatch, capsys):
    # #13536: `scripts/experiment-loop.sh --stop` stops one --ask loop, not every loop.
    monkeypatch.setattr(el, "iteration", lambda *a: pytest.fail("drew after the stop marker"))
    marker = repo.tmp / helpers.STOP_MARKER
    marker.touch()
    loop = _loop(stop_marker=marker)
    assert loop.run() == 0
    assert "Stopping: asked to stop (--stop)." in capsys.readouterr().out
    assert not marker.exists()


def test_a_loop_runs_on_while_its_stop_marker_is_missing(repo, monkeypatch):
    codes = [None, 7]  # an iteration that ends well, then one that stops the loop
    monkeypatch.setattr(el, "_loop_one", lambda loop: codes.pop(0))
    assert _loop(stop_marker=repo.tmp / helpers.STOP_MARKER).run() == 7 and codes == []


def test_reset_keeps_a_branch_that_another_worktree_has(repo):
    # #6039: git refuses to delete a branch that a worktree has checked out, even a stale one.
    from openinterpretability.loops.experiment_loop import reset

    _git("branch", "experiment/old", cwd=repo.work)
    _git("worktree", "add", "-b", "experiment/taken", str(repo.tmp / "other"), cwd=repo.work)
    reset()
    left = subprocess.run(["git", "branch", "--list", "experiment/*"], cwd=repo.work,
                          capture_output=True, text=True, check=True).stdout  # fmt: skip
    assert "experiment/taken" in left and "experiment/old" not in left


def test_reset_forgets_the_evidence_branches(repo, monkeypatch):
    # A slot runs for hours: each draw must see the blobs pushed since the last (#12273).
    forgot = []
    monkeypatch.setattr(el, "forget_branches", lambda: forgot.append(True))
    el.reset()
    assert forgot == [True]


def test_merge_blockers():
    record = "wiki/experiments/m/L1/N2-positive/1.json"
    view = {"files": [{"path": record}]}
    assert el.merge_blockers(view, "WRITE") == []
    assert el.merge_blockers(view, "") == [
        "CI needs a maintainer's approval (the token's permission is unknown)"
    ]


def test_only_the_maintainer_merges_records_that_ci_cannot_reproduce():
    """A contributor's PR may merge reproducible records only; the maintainer's, any (#4792)."""
    other = {"files": [{"path": "wiki/answers/m/abc/1.json"}],
             "isDraft": False, "mergeable": "MERGEABLE"}  # fmt: skip
    assert el.merge_blockers(other, "WRITE") == [
        "wiki/answers/m/abc/1.json is not a record that CI reproduces"
    ]
    assert el.merge_blockers(other, "ADMIN") == []


def test_external_models_are_refused():
    from openinterpretability.cli import cli

    result = CliRunner().invoke(cli, ["loop", "--proposer", "external/x", "--reviewer", "a/b"])
    assert result.exit_code == 2 and "external/x" in result.output


def test_result_lines():
    assert el.Result(None, "paused").line() == "RESULT: none paused"
    assert el.Result("s", "REJECTED", "u").line() == "RESULT: s REJECTED u open"


def test_the_runner_cache_is_off_until_kept(monkeypatch):
    loads = []
    load = runner_cache.cached(lambda model, device: loads.append(model) or object())
    monkeypatch.setattr(runner_cache, "_runners", None)
    assert load("m", "cpu") is not load("m", "cpu")
    runner_cache.keep()
    assert load("m", "cpu") is load("m", "cpu") and len(loads) == 3
    monkeypatch.setattr(runner_cache, "_runners", None)


def test_a_revision_sees_the_failed_gates_and_wrong_probes():
    probe = SimpleNamespace(
        kind="hard_negative",
        measured=True,
        passed=False,
        expected_active=False,
        activation=0.9,
        prompt="the bank of a river",
    )
    ok = SimpleNamespace(
        kind="positive_holdout",
        measured=True,
        passed=True,
        expected_active=True,
        activation=1.0,
        prompt="a bank loan",
    )
    verdict = SimpleNamespace(
        status="NEEDS_REVISION",
        adversarial_test_results=[probe, ok],
        metrics=SimpleNamespace(gates={"specificity": False, "x": True}),
    )
    record = SimpleNamespace(
        verdict=verdict, submission=SimpleNamespace(natural_language_explanation="Fires on 'bank'.")
    )
    brief = previous_attempt(record)
    assert "Fires on 'bank'." in brief and "Failed gates: specificity." in brief
    assert "the bank of a river" in brief and "a bank loan" not in brief
    assert "predicted inactive, activation 0.90" in brief


def test_is_rate_limit():
    class QuotaError(Exception):
        pass

    assert el.is_rate_limit(RuntimeError("Error code: 429"))
    assert el.is_rate_limit(RuntimeError("429 Too Many Requests"))
    assert el.is_rate_limit(RuntimeError("status_code=429"))
    assert el.is_rate_limit(RuntimeError("rate limit exceeded"))
    assert el.is_rate_limit(QuotaError("plain"))
    assert not el.is_rate_limit(RuntimeError("bad JSON"))
    # Digits inside a commit hash or larger number are not HTTP 429 (#15153).
    sha_404 = (
        "404 Client Error: Revision Not Found for url: "
        "https://huggingface.co/api/datasets/allenai/c4/revision/"
        "471813dd185b396650cd175ef54293ffb1125fb5"
    )
    assert not el.is_rate_limit(RuntimeError(sha_404))
    assert not el.is_rate_limit(RuntimeError("issue 14290 failed"))
    assert json.dumps(el.BACKOFF_MINUTES) == "[1, 5, 15]"


def test_an_iteration_says_each_stage_in_order(repo, fakes, capsys):
    # A slow iteration must not look like a stuck one (#3142).
    assert _loop(max_experiments=1).run() == 0
    out = capsys.readouterr().out
    stages = ["loop: drew explore", f"loop: claimed: {URL}", "loop: step 1/",
              "loop: posting the result", "loop: left for auto-merge, once CI passes",
              f"RESULT: {SLUG} VERIFIED {URL} open"]  # fmt: skip
    found = [out.index(stage) for stage in stages]
    assert found == sorted(found)


def test_a_command_that_runs_too_long_is_a_loop_error():
    with pytest.raises(el.LoopError, match="timed out"):
        el.sh([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2)


def test_a_command_that_fails_is_a_loop_error_with_its_last_line():
    code = "import sys; print('first'); sys.exit('the last line')"
    with pytest.raises(el.LoopError, match="failed: the last line"):
        el.sh([sys.executable, "-c", code])


def test_a_draft_pr_is_marked_ready_and_left_for_auto_merge(monkeypatch, capsys):
    calls = []

    def sh(args, check=True, timeout=None):
        calls.append(args)
        if args[:3] == ["gh", "pr", "view"]:
            return json.dumps({"state": "OPEN", "isDraft": True, "files": []})
        return "ADMIN" if args[:3] == ["gh", "repo", "view"] else ""

    monkeypatch.setattr(el, "sh", sh)
    assert el.land(URL) is False
    assert ["gh", "pr", "ready", URL] in calls
    assert not [args for args in calls if args[:3] == ["gh", "pr", "merge"]]
    assert "left for auto-merge" in capsys.readouterr().out


@pytest.fixture
def exit_command(monkeypatch):
    """A temporary ``zz-exit <code>`` command: it exits with a code from 0 up, else returns."""
    import click

    from openinterpretability.cli import cli

    @click.command(name="zz-exit")
    @click.argument("code", type=int)
    def zz_exit(code):
        if code >= 0:
            sys.exit(code)

    monkeypatch.setitem(cli.commands, "zz-exit", zz_exit)


def test_an_in_process_command_that_exits_non_zero_is_a_loop_error(exit_command, capsys):
    with pytest.raises(el.LoopError, match="`openinterpretability zz-exit` exited 3"):
        el.openinterpretability(["zz-exit", "3"])
    assert "$ openinterpretability zz-exit 3\n" in capsys.readouterr().out


def test_an_in_process_command_that_exits_zero_or_returns_is_fine(exit_command):
    assert el.openinterpretability(["zz-exit", "0"]) is None
    assert el.openinterpretability(["zz-exit", "--", "-1"]) is None


def test_proposer_of_reads_the_record_when_it_exists(tmp_path, record):
    path = tmp_path / "rec.json"
    path.write_text(record.model_dump_json())
    assert el.proposer_of(str(path)) == "openai/gpt-test"
    assert el.proposer_of(str(tmp_path / "missing.json")) is None
    assert el.proposer_of(None) is None


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_the_verdict_of_a_new_experiment_record(repo, record):
    from openinterpretability.core.schemas import ReviewMetrics

    _write(Path("wiki/experiments/m/a.json"), record.model_dump_json())
    assert el.new_files(Path("wiki/experiments")) == [Path("wiki/experiments/m/a.json")]
    assert el.verdict_of("explore", "k") == ("VERIFIED", "Explore k (VERIFIED, n/a)")
    metrics = ReviewMetrics(specificity=1.0, sensitivity=1.0, balanced_accuracy=0.875,
                            counterfactual_reproduction=1.0, lookahead_consistent=True,
                            independent_review=True, gates={})  # fmt: skip
    scored = record.model_copy(update={"verdict": record.verdict.model_copy(
        update={"metrics": metrics})})  # fmt: skip
    _write(Path("wiki/experiments/m/a.json"), scored.model_dump_json())
    assert el.verdict_of("explore", "k") == ("VERIFIED", "Explore k (VERIFIED, 0.88)")


def test_a_scan_that_stopped_has_a_stopped_verdict_and_no_record_is_an_error(repo):
    from openinterpretability.core.paths import draws_dir

    with pytest.raises(el.LoopError, match="wrote no record"):
        el.verdict_of("explore", "k")
    _write(draws_dir(Path("wiki")) / "d.json", "{}")
    assert el.verdict_of("explore", "k") == ("STOPPED", "Explore k (STOPPED)")


def test_say_also_writes_to_the_console_of_the_loop(capsys):
    import io

    console = io.StringIO()
    el._CONSOLE[:] = [sys.stdout, console]
    try:
        el.say("hello")
    finally:
        el._CONSOLE.clear()
    assert console.getvalue() == "loop: hello\n"
    assert capsys.readouterr().out == "loop: hello\n"


def test_a_pr_that_auto_merge_already_merged_counts_as_merged(monkeypatch):
    calls = []

    def sh(args, check=True, timeout=None):
        calls.append(args)
        return json.dumps({"state": "MERGED"}) if args[:2] == ["gh", "pr"] else ""

    monkeypatch.setattr(el, "sh", sh)
    assert el.land(URL) is True
    assert [c[:3] for c in calls] == [["gh", "pr", "view"]]  # no wait for the checks (#5826)


def test_a_draw_whose_unit_is_unknown_is_a_loop_error(repo, fakes, monkeypatch):
    monkeypatch.setattr(el, "draw_slug", lambda choice: None)
    with pytest.raises(el.LoopError, match="the unit of a explore draw on toy/model is unknown"):
        el.iteration(_loop().options, lambda *a, **k: _plan(), lambda: [])
    assert fakes == []


def test_an_until_verified_draw_ends_after_a_verified_first_turn(repo, fakes, capsys):
    options = el.Options("api/proposer", "api/reviewer", corpus="c.jsonl", until_verified=True)
    result = el.iteration(options, lambda *a, **k: _plan(), lambda: [])
    assert (result.slug, result.verdict, result.merged) == (SLUG, "VERIFIED", False)
    assert [a[0] for a in fakes] == [
        "audit",
        "steering-effect",
        "verify",
        "wiki",
        "check",
        "evidence",
    ]


def test_a_scan_that_stops_on_its_unit_is_posted_at_once(monkeypatch, capsys):
    from openinterpretability.scans.evidence import Unauditable

    ran, posted = [], []

    def run_command(command):
        ran.append(command)
        raise Unauditable("dead neuron", draw=None)

    monkeypatch.setattr(el, "run_command", run_command)
    monkeypatch.setattr(
        el, "post", lambda kind, key, ready: posted.append((kind, key, ready)) or "STOPPED"
    )
    work = [SimpleNamespace(title="scan", commands=["a", "b"])]
    assert el.run_work(work, "explore", "k") == "STOPPED"
    assert el.run_work(work, "explore", "k", ready=False) == "STOPPED"
    assert ran == ["a", "a"] and posted == [("explore", "k", True), ("explore", "k", False)]
    assert "The scan stopped on the unit: dead neuron\n" in capsys.readouterr().out


def test_the_loop_waits_while_paused_and_says_so_once(repo, monkeypatch, capsys):
    from openinterpretability.core import pause

    held = pause.Pause("maintenance", "me", "2026-11-21T00:00:00+00:00",
                       "2026-11-21T02:00:00+00:00")  # fmt: skip
    reads = iter([held, held, None])
    monkeypatch.setattr(pause, "read", lambda: next(reads))
    loop = _loop()
    waits = []
    loop.sleep = waits.append
    loop._wait_while_paused()
    assert waits == [60, 60]
    assert capsys.readouterr().out.count("New experiments are paused until") == 1


def test_the_next_draw_counts_the_open_prs_records_but_no_commit_holds_them(repo, fakes):
    # #5826: a landed PR's records are back in place while the next draw is chosen.
    # They are gone while the next experiment runs, so no PR commits another PR's records.
    record = Path("wiki/experiments") / SLUG.replace("/", "--", 1) / "rec.json"
    seen = []

    def plan_next(*a, **k):
        seen.append(record.exists())
        return _plan()

    options = el.Options("api/proposer", "api/reviewer", corpus="c.jsonl")
    el.iteration(options, plan_next, lambda: [])
    assert options.pending.files == {str(record): b"{}"}  # what the first PR added
    # Free the branch name in case both draws land in the same second.
    el.delete_branch()
    el.iteration(options, plan_next, lambda: [])
    assert seen == [False, True]  # the second draw saw the first PR's record
    committed = subprocess.run(["git", "show", "--name-only", "--format=", "HEAD"],
                               capture_output=True, text=True, check=True).stdout  # fmt: skip
    assert committed.strip() == str(record)  # the second experiment's own record only


# #5827: explain --local runs in the user's checkout, with no claim, push, PR or gh call.


def _local_loop(**kw):
    options = el.Options("api/proposer", "api/reviewer", corpus="c.jsonl", local=True)
    return el.Loop(options, Path("logs"), plan_next=lambda *a, **k: _plan(), claims=lambda: [],
                   sleep=lambda s: None, **kw)  # fmt: skip


def test_a_local_run_writes_each_record_with_no_git_or_gh(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))  # no gh and no git to call
    monkeypatch.setenv("OPENINTERPRETABILITY_STOP_FILE", str(tmp_path / "stop"))
    monkeypatch.setattr(el, "draw_slug", lambda choice: SLUG)
    ran, seen = [], []

    def openinterpretability(args):  # each verify writes its own record
        ran.append(args[0])
        if args[0] == "verify":
            out = Path("wiki/experiments") / SLUG.replace("/", "--", 1) / f"r{len(ran)}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("{}")

    def verdict_of(kind, key, new=None):
        seen.append(new(Path("wiki/experiments")))
        return "VERIFIED", f"Explore {key}"

    monkeypatch.setattr(el, "openinterpretability", openinterpretability)
    monkeypatch.setattr(el, "verdict_of", verdict_of)
    loop = _local_loop(max_experiments=2)
    assert loop.run() == 0
    records = [r.record for r in loop.results]
    assert len(set(records)) == 2 and all(r.endswith(".json") for r in records)
    assert [len(s) for s in seen] == [1, 1]  # each finds only the record its steps wrote
    assert "wiki" not in ran and "check" not in ran  # no post step
    assert f"RESULT: {SLUG} VERIFIED local {records[0]}" in capsys.readouterr().out


def test_a_local_draw_with_an_unknown_unit_is_a_loop_error(monkeypatch):
    monkeypatch.setattr(el, "reset", lambda: pytest.fail("local draw must not reset"))
    monkeypatch.setattr(el, "draw_slug", lambda choice: None)
    options = el.Options("p", "r", local=True)
    with pytest.raises(el.LoopError, match="is unknown"):
        el.iteration(options, lambda *a, **k: _plan(), lambda: [])


def test_a_local_loop_makes_no_worktree_and_reads_no_claims(monkeypatch, tmp_path):
    from openinterpretability.cli.runs import cli_loop

    def no_worktree(*a):
        raise AssertionError("a local run makes no worktree")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli_loop, "loop_worktree", no_worktree)
    monkeypatch.setattr(el.Loop, "run", lambda self: 0)
    out = {}
    assert cli_loop.run_loop("p", "r", lambda *a, **k: None, out=out, local=True) == 0
    loop = out["loop"]
    assert loop.options.local and loop.claims() == [] and loop.log_dir == tmp_path / "logs/loop"


# #5831: with no LiteLLM model, a headless Claude Code session runs each draw.

CLAUDE = """#!{python}
import json, os, sys
prompt = sys.stdin.read()
with open(os.environ["CLAUDE_LOG"], "a") as log:
    ledger = os.environ.get("OPENINTERPRETABILITY_COSTS_LOG", "")
    log.write(" ".join(sys.argv[1:]) + " | " + ledger + "\\n")
    log.write(prompt.replace("\\n", " ") + "\\n")
reply = os.environ.get("CLAUDE_REPLY", "done\\nRESULT: {slug} VERIFIED {url} open")
print(json.dumps({{"result": reply}}))
sys.exit(int(os.environ.get("CLAUDE_EXIT", "0")))
"""


@pytest.fixture
def claude(repo, monkeypatch):
    """A fake ``claude`` on PATH that logs its arguments and prompt, and replies RESULT."""
    path = repo.tmp / "bin" / "claude"
    path.write_text(CLAUDE.format(python=sys.executable, slug=SLUG, url=URL))
    path.chmod(0o755)
    monkeypatch.setenv("CLAUDE_LOG", str(repo.tmp / "claude.log"))
    monkeypatch.delenv("CLAUDE_BIN", raising=False)
    return repo.tmp / "claude.log"


def _session_loop(tmp, **kw):
    from openinterpretability.loops.loop_sessions import SUBAGENTS, SessionRun
    from openinterpretability.sessions.claude_sessions import Session

    run = SessionRun(Session("claude-haiku-5-5", 7), tmp / "sessions")
    options = el.Options(SUBAGENTS, SUBAGENTS, corpus="c.jsonl", sessions=run)
    return el.Loop(options, Path("../logs"), plan_next=lambda *a, **k: _plan(), claims=lambda: [],
                   sleep=lambda s: None, **kw)  # fmt: skip


def test_each_draw_runs_in_its_own_headless_claude_session(repo, fakes, claude, monkeypatch):
    from openinterpretability.loops import loop_sessions

    # Both draws are the same unit, so the session claims, as it did before #9218.
    monkeypatch.setattr(loop_sessions, "split_at_scan", lambda steps: ([], steps))
    loop = _session_loop(repo.tmp, max_experiments=2)
    assert loop.run() == 0
    assert [(r.slug, r.verdict, r.url, r.merged) for r in loop.results] == [
        (SLUG, "VERIFIED", URL, False)] * 2  # fmt: skip
    calls = claude.read_text().splitlines()
    args, prompt = calls[0], calls[1]
    assert len(calls) == 4  # two sessions, each its arguments and its prompt
    assert "-p --output-format json" in args and "--max-turns 7 --model claude-haiku-5-5" in args
    assert "--allowedTools" in args and ".costs.jsonl" in args  # the session's own ledger
    assert "Don't run `open-interpretability next`" in prompt and "Don't wait for CI" in prompt
    assert len(list((repo.tmp / "sessions").glob("*.json"))) == 2


@pytest.mark.parametrize(
    ("reply", "code", "error"),
    [("RESULT: none paused", "0", "ran no experiment"), ("no line", "0", "no RESULT line"),
     ("x", "3", "claude exited 3")],
)  # fmt: skip
def test_a_session_that_runs_nothing_or_fails_is_a_loop_error(repo, fakes, claude, monkeypatch,
                                                              reply, code, error):  # fmt: skip
    monkeypatch.setenv("CLAUDE_REPLY", reply)
    monkeypatch.setenv("CLAUDE_EXIT", code)
    with pytest.raises(el.LoopError, match=error):
        el.iteration(_session_loop(repo.tmp).options, lambda *a, **k: _plan(), lambda: [])


def test_a_session_draw_with_an_unknown_unit_is_a_loop_error(repo, fakes, monkeypatch):
    monkeypatch.setattr(el, "draw_slug", lambda choice: None)
    with pytest.raises(el.LoopError, match="is unknown"):
        el.iteration(_session_loop(repo.tmp).options, lambda *a, **k: _plan(), lambda: [])


# #9218: the claim and the scan run before the session; a stopped scan starts no session.


def test_a_session_draw_claims_and_scans_before_its_session(repo, fakes, claude):
    loop = _session_loop(repo.tmp, max_experiments=1)
    assert loop.run() == 0
    scans = [a for a in fakes if a[0] == "audit" and "--evidence-out" in a]
    assert len(scans) == 1  # the scan ran in this process, before the session
    prompt = claude.read_text().splitlines()[1]
    assert "ran before this session" in prompt and "claim's branch" in prompt
    assert "git switch -c" not in prompt and "--evidence-out" not in prompt
    assert "pr create --draft" in repo.gh_log.read_text()  # the claim's PR, made here


def _stopping_audit(fakes, monkeypatch):
    """Make the fake ``audit`` scan stop on its unit, as a default-on unit does."""
    from openinterpretability.scans.evidence import Unauditable

    logged = el.openinterpretability

    def audit(args):
        logged(args)
        if args[0] == "audit":
            stop = Path("wiki/stops/toy--model/L0/N1-positive/stop.json")
            stop.parent.mkdir(parents=True, exist_ok=True)
            stop.write_text("{}")
            raise Unauditable("toy/model/L0/N1-positive is default-on", None)

    monkeypatch.setattr(el, "openinterpretability", audit)
    monkeypatch.setattr(
        el, "verdict_of", lambda kind, key, new=None: ("STOPPED", f"Stop {kind} {key}")
    )


def test_a_session_draw_whose_scan_stops_posts_the_stop_with_no_session(
    repo, fakes, claude, monkeypatch, capsys
):
    _stopping_audit(fakes, monkeypatch)
    landed = []
    monkeypatch.setattr(el, "land", lambda url: landed.append(url) or True)
    loop = _session_loop(repo.tmp, max_experiments=1)
    assert loop.run() == 0
    assert not claude.exists()  # no claude process: the stop cost no tokens
    assert [(r.slug, r.verdict, r.url, r.merged) for r in loop.results] == [
        (SLUG, "STOPPED", URL, True)]  # fmt: skip
    assert landed == [URL]
    assert loop.failures == 0  # a stop is a result, so the loop never runs the unit again
    assert "pr ready" in repo.gh_log.read_text()
    out = capsys.readouterr().out
    assert f"loop: claimed: {URL}" in out and "loop: before the session: Scan" in out
    assert "no session starts" in out
    log = subprocess.run(
        ["git", "log", "--format=%s"], capture_output=True, text=True, cwd=repo.work
    ).stdout
    assert log.split("\n")[0] == "Stop explore toy-model-L0-N1-positive"


def test_a_session_draw_whose_scan_fails_closes_its_claim(repo, fakes, claude, monkeypatch):
    def broken(args):
        if args[0] == "audit":
            raise el.LoopError("the scan broke")

    monkeypatch.setattr(el, "openinterpretability", broken)
    real_sh, checks = el.sh, []

    def sh(args, check=True, timeout=None):
        if args[:3] == ["gh", "pr", "close"]:
            checks.append(check)  # a PR that won't close must not hide the scan's error
        return real_sh(args, check, timeout)

    monkeypatch.setattr(el, "sh", sh)
    with pytest.raises(el.LoopError, match="the scan broke"):
        el.iteration(_session_loop(repo.tmp).options, lambda *a, **k: _plan(), lambda: [])
    assert not claude.exists() and checks == [False]
    assert f"pr close {URL} --comment Abandoned" in repo.gh_log.read_text()
    branches = subprocess.run(["git", "branch", "--list", "experiment/*"],
                              capture_output=True, text=True, cwd=repo.origin).stdout  # fmt: skip
    assert branches == ""


def test_a_session_draw_with_no_scan_gives_the_session_every_step(repo, fakes, claude,
                                                                   monkeypatch):  # fmt: skip
    from openinterpretability.loops.draw_review import Step

    monkeypatch.setattr(el, "steps", lambda *a, **k: [Step("Claim it", ["git status"]),
                                                       Step("Post", ["git log"])])  # fmt: skip
    el.iteration(_session_loop(repo.tmp).options, lambda *a, **k: _plan(), lambda: [])
    prompt = claude.read_text().splitlines()[1]
    assert "1. Claim it" in prompt and "ran before this session" not in prompt
    assert fakes == []


def test_loop_iterations_forward_judge_model_to_steps(monkeypatch):
    from openinterpretability.loops import loop_local

    seen = []
    plan = _plan()
    claim = SimpleNamespace(commands=["git switch -c experiment/k"])
    monkeypatch.setattr(el, "reset", lambda: None)
    monkeypatch.setattr(el, "draw", lambda o, p, c, lock=None: plan)
    monkeypatch.setattr(el, "draw_slug", lambda c: SLUG)
    monkeypatch.setattr(
        el, "steps", lambda *a, **kw: seen.append((a[1:], kw)) or [claim, "w", "post"]
    )
    monkeypatch.setattr(el, "run_command", lambda c: None)
    monkeypatch.setattr(el, "pr_url", lambda: URL)
    monkeypatch.setattr(el, "run_work", lambda w, k, key, run=None, ready=True: "NEEDS_REVISION")
    monkeypatch.setattr(el, "run_steps", lambda w: None)
    monkeypatch.setattr(el, "verdict_of", lambda k, key, new=None: ("VERIFIED", "msg"))
    monkeypatch.setattr(el, "land", lambda u: False)
    monkeypatch.setattr(el, "say", lambda t: None)
    monkeypatch.setattr(el, "decide", lambda seed, uv: True)
    monkeypatch.setattr(el, "keep_going", lambda k, s, t, m: t == 1)
    monkeypatch.setattr(el, "next_turn", lambda slug, w: plan)
    monkeypatch.setattr(loop_local, "wiki_files", lambda: set())

    opts = el.Options("a/p", "b/r", until_verified=True, max_turns=2, judge="typesafe/jev-latest")
    monkeypatch.setattr(opts.pending, "keep", lambda: [])
    el.iteration(opts, lambda *a, **k: plan, lambda: [])
    loop_local.local_iteration(opts, lambda *a, **k: plan, lambda: [])
    expected = {"weekly_corpus": True, "judge": "typesafe/jev-latest"}
    assert len(seen) == 3 and all(kw == expected for _, kw in seen)


def test_openinterpretability_forwards_model_commands_to_shared_worker(tmp_path, monkeypatch):
    from openinterpretability import cli as cli_mod
    from openinterpretability import model_worker

    sock = str(tmp_path / "w.sock")
    forwarded = []
    local = []
    monkeypatch.setenv(model_worker.WORKER_ENV, sock)
    monkeypatch.setattr(cli_mod.cli, "main", lambda **kw: local.append(kw["args"]))

    # Forwarded command succeeds on the worker: cli.main is not called.
    monkeypatch.setattr(model_worker, "forward", lambda p, a: forwarded.append((p, a)) or 0)
    el.openinterpretability(["audit", "--model", "m"])
    assert forwarded == [(sock, ["audit", "--model", "m"])] and local == []

    # Forwarded command fails on the worker: LoopError with exit code.
    monkeypatch.setattr(model_worker, "forward", lambda p, a: 2)
    with pytest.raises(el.LoopError, match="audit.*exited 2"):
        el.openinterpretability(["audit", "--model", "m"])

    # Unreachable worker (None): falls back to in-process cli.main.
    monkeypatch.setattr(model_worker, "forward", lambda p, a: None)
    el.openinterpretability(["audit", "--model", "m"])
    assert local == [["audit", "--model", "m"]]

    # Non-forwarded command runs locally without calling forward.
    forwarded.clear()
    monkeypatch.setattr(model_worker, "forward", lambda p, a: forwarded.append((p, a)) or 0)
    el.openinterpretability(["wiki"])
    assert forwarded == [] and local[-1] == ["wiki"]


def _ready_calls(monkeypatch, heads):
    """Run ``mark_ready`` with a fake ``gh`` that shows ``heads`` in turn; return the calls."""
    calls, sleeps = [], []
    shown = iter(heads)

    def sh(args, check=True, timeout=None):
        calls.append(args)
        if args[:3] == ["git", "rev-parse", "HEAD"]:
            return "new"
        return next(shown) if args[:3] == ["gh", "pr", "view"] else ""

    monkeypatch.setattr(el, "sh", sh)
    monkeypatch.setattr(helpers, "HEAD_WAIT_SECONDS", 9)
    monkeypatch.setattr(helpers.time, "sleep", sleeps.append)
    return calls, sleeps


def test_mark_ready_waits_until_github_shows_the_pushed_head(monkeypatch):
    calls, sleeps = _ready_calls(monkeypatch, ["old", "new"])
    el.mark_ready(URL)
    view = ["gh", "pr", "view", URL, "--json", "headRefOid", "-q", ".headRefOid"]
    assert calls == [["git", "rev-parse", "HEAD"], view, view, ["gh", "pr", "ready", URL]]
    assert sleeps == [helpers.HEAD_POLL_SECONDS]


def test_mark_ready_gives_up_waiting_and_marks_the_pr_ready_anyway(monkeypatch):
    calls, sleeps = _ready_calls(monkeypatch, ["old"] * 3)
    el.mark_ready()
    assert sleeps == [helpers.HEAD_POLL_SECONDS] * 3
    assert calls[-1] == ["gh", "pr", "ready"]
    assert calls.count(["gh", "pr", "view", "--json", "headRefOid", "-q", ".headRefOid"]) == 3


def test_a_network_failure_waits_and_counts_no_failure(tmp_path, capsys):
    from openinterpretability.loops.rate_limits import NETWORK_BACKOFF_MINUTES

    slept = []
    loop = el.Loop(el.Options("p", "r"), tmp_path, sleep=slept.append)
    exc = el.LoopError("`git fetch origin` failed: and the repository exists.")
    for _ in NETWORK_BACKOFF_MINUTES:
        assert loop._failed(exc, tmp_path / "x.log") is None
    assert slept == [m * 60 for m in NETWORK_BACKOFF_MINUTES] and loop.failures == 0
    assert loop._failed(exc, tmp_path / "x.log") == 1  # every wait used: the loop stops
    out = capsys.readouterr().out
    assert f"No network; waiting 1 min ({tmp_path / 'x.log'})" in out
    assert f"RESULT: none no network after 5 waits ({tmp_path / 'x.log'})" in out


def test_a_rate_limit_names_its_log(tmp_path, capsys):
    loop = el.Loop(el.Options("p", "r"), tmp_path, sleep=lambda s: None)
    assert loop._failed(el.LoopError("HTTP 429"), tmp_path / "y.log") is None
    assert f"Rate limited; waiting 1 min ({tmp_path / 'y.log'})" in capsys.readouterr().out


def test_a_network_error_is_found_in_an_implicit_cause():
    from openinterpretability.loops.rate_limits import is_network_error

    try:
        try:
            raise OSError("ssh: connect to host github.com port 22: Connection refused")
        except OSError:
            raise el.LoopError("`git fetch origin` failed")  # noqa: B904 - chained implicitly
    except el.LoopError as exc:
        chained = exc
    assert is_network_error(chained)


def _stale_record_error():
    from pydantic import BaseModel, ConfigDict

    class AuditRecord(BaseModel):
        model_config = ConfigDict(extra="forbid")

    try:
        try:
            AuditRecord(joint_ablation_interaction=0.1)
        except ValueError:
            raise el.LoopError("the draw failed")  # noqa: B904 - chained implicitly
    except el.LoopError as exc:
        return exc


def test_records_that_need_newer_code_stop_the_loop_at_once(tmp_path, capsys):
    loop = el.Loop(el.Options("p", "r"), tmp_path, sleep=lambda s: pytest.fail("waited"))
    assert loop._failed(_stale_record_error(), tmp_path / "z.log") == 1  # #12374
    assert loop.failures == 0
    out = capsys.readouterr().out
    assert f"RESULT: none {helpers.STALE_CODE} ({tmp_path / 'z.log'})" in out


def test_a_session_that_ran_nothing_gives_its_attempt_back(tmp_path):
    returned = []
    plan_next = SimpleNamespace(unstart=returned.append)
    loop = el.Loop(el.Options("p", "r"), tmp_path, plan_next=plan_next, sleep=lambda s: None)
    exc = el.LoopError("no answer")
    exc.nothing_ran = "m/L0/N1-positive"
    loop._failed(exc, tmp_path / "z.log")
    assert returned == ["m/L0/N1-positive"]  # #6066


def test_a_stopping_or_failed_loop_flushes_its_result_line(tmp_path, monkeypatch):
    flushes = []
    out = SimpleNamespace(write=lambda text: None, flush=lambda: flushes.append(True))
    monkeypatch.setattr("sys.stdout", out)
    loop = el.Loop(el.Options("p", "r"), tmp_path, sleep=lambda s: None)
    loop._failed(_stale_record_error(), tmp_path / "z.log")
    assert flushes == [True]  # the loop runs for hours, so its last line must not wait
    loop._failed(el.LoopError("a real failure"), tmp_path / "z.log")
    assert flushes == [True, True]


def test_only_an_unknown_field_of_an_audit_record_needs_newer_code():
    from typing import Annotated, Literal

    from pydantic import BaseModel, ConfigDict, Field

    from openinterpretability.loops.rate_limits import needs_newer_code

    class KindA(BaseModel):
        kind: Literal["a"] = "a"

    class KindB(BaseModel):
        kind: Literal["b"] = "b"

    class AuditRecord(BaseModel):
        model_config = ConfigDict(extra="forbid")
        x: int = 0
        selection: Literal["random", "attribution", "manual"] = "random"
        item: Annotated[KindA | KindB, Field(discriminator="kind")] = KindA()

    class HypothesisDraft(BaseModel):
        model_config = ConfigDict(extra="forbid")

    def error(model, **values):
        try:
            model(**values)
        except ValueError as exc:
            return exc

    assert needs_newer_code(_stale_record_error())
    # New literal values (like "steered") and union variants also need newer code (#15144).
    assert needs_newer_code(error(AuditRecord, selection="steered"))
    assert needs_newer_code(error(AuditRecord, item={"kind": "future"}))
    assert not needs_newer_code(error(AuditRecord, x="not a number"))  # a bad value
    assert not needs_newer_code(error(HypothesisDraft, extra=1))  # an agent's bad answer


def test_reset_checks_for_updated_code_after_checkout(monkeypatch):
    from openinterpretability.loops import loop_restart

    order = []
    monkeypatch.setattr(el, "fetch_main_or_raise", lambda *a: order.append("fetch"))
    monkeypatch.setattr(el, "forget_branches", lambda: order.append("forget"))
    monkeypatch.setattr(el, "sh", lambda args, **k: order.append(args[:2]) or "")
    monkeypatch.setattr(el, "_prune_experiment_branches", lambda fn: order.append("prune"))
    monkeypatch.setattr(loop_restart, "check_code", lambda: order.append("check_code"))
    el.reset()
    assert order[-1] == "check_code" and ["git", "checkout"] in order


def test_draw_passes_its_lock_to_the_planner():
    seen = {}

    def plan_next(wiki, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(choice=SimpleNamespace(kind="explore", commands=[]))

    lock = object()
    el.draw(el.Options("p", "r"), plan_next, lambda: [], lock=lock)
    assert seen["lock"] is lock


def test_openinterpretability_retries_cuda_oom_with_smaller_batches(monkeypatch):
    from openinterpretability import cli as cli_mod
    from openinterpretability import runner_cache
    from openinterpretability.harness import devices

    monkeypatch.delenv("OPENINTERPRETABILITY_WORKER", raising=False)
    monkeypatch.delenv(devices.BATCH_SCALE_ENV, raising=False)
    monkeypatch.setattr(devices, "_used", {"cuda0"})
    monkeypatch.delenv(devices.FORCE_ENV, raising=False)

    releases = []
    messages = []
    scales = []
    monkeypatch.setattr(runner_cache, "release_gpu_memory", lambda: releases.append(True))
    monkeypatch.setattr(el, "say", messages.append)

    # Fails twice with CUDA OOM, succeeds on attempt 3 with batches 16x smaller.
    def flaky_cli(**_kw):
        scales.append(devices.batch_scale())
        if len(scales) <= el.OOM_RETRIES:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.13 GiB.")

    monkeypatch.setattr(cli_mod.cli, "main", flaky_cli)
    el.openinterpretability(["audit", "--model", "Qwen/Qwen2.5-3B"])
    assert scales == [1, devices.SMALLER_BATCHES, devices.SMALLER_BATCHES**2]
    assert len(releases) == el.OOM_RETRIES
    assert messages == [
        f"CUDA out of memory; retrying `audit` with batches {devices.SMALLER_BATCHES}x smaller",
        f"CUDA out of memory; retrying `audit` with batches {devices.SMALLER_BATCHES**2}x smaller",
    ]
    assert devices.BATCH_SCALE_ENV not in el.os.environ

    # Preserves a pre-existing BATCH_SCALE_ENV after retry.
    releases.clear()
    messages.clear()
    scales.clear()
    monkeypatch.setenv(devices.BATCH_SCALE_ENV, "2")

    def fail_once(**_kw):
        scales.append(devices.batch_scale())
        if len(scales) == 1:
            raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(cli_mod.cli, "main", fail_once)
    el.openinterpretability(["audit"])
    assert scales == [2, 2 * devices.SMALLER_BATCHES]
    assert releases == [True]
    assert el.os.environ[devices.BATCH_SCALE_ENV] == "2"

    # Exhausting OOM_RETRIES re-raises and restores BATCH_SCALE_ENV.
    releases.clear()
    scales.clear()

    def always_oom(**_kw):
        scales.append(devices.batch_scale())
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(cli_mod.cli, "main", always_oom)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        el.openinterpretability(["audit"])
    assert len(scales) == el.OOM_RETRIES + 1
    assert len(releases) == el.OOM_RETRIES
    assert el.os.environ[devices.BATCH_SCALE_ENV] == "2"

    # Non-OOM CUDA error and MPS OOM are not retried in-process.
    releases.clear()
    monkeypatch.setattr(
        cli_mod.cli, "main", lambda **_kw: (_ for _ in ()).throw(RuntimeError("CUDA illegal"))
    )
    with pytest.raises(RuntimeError, match="CUDA illegal"):
        el.openinterpretability(["audit"])
    assert releases == []

    monkeypatch.setattr(devices, "_used", {"mps"})
    monkeypatch.setattr(
        cli_mod.cli, "main", lambda **_kw: (_ for _ in ()).throw(RuntimeError("MPS out of memory"))
    )
    with pytest.raises(RuntimeError, match="MPS out of memory"):
        el.openinterpretability(["audit"])
    assert releases == []
