"""The auto-merge rules of ``.github/workflows/auto-merge.yml``.

The test runs the workflow's own scripts with a stand-in ``gh`` on ``PATH``. The stand-in
answers from a list of the PR's files. It gives this repository's files as the contents API
would give them at the base commit. It writes each ``gh pr merge`` call to a log, after the
token that the call used. It refuses a merge with the token that the state names as refused.
It refuses ``--auto`` with the message that the state names, as GitHub does when the PR can
merge now. With ``refuse_direct``, it refuses every merge with no ``--auto``.
It writes each ``gh workflow run`` call to a second log. The values of the workflow_run
job's API calls come from its state.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "auto-merge.yml"
FAKE_GH = """#!{python}
import json, os, sys
args = sys.argv[1:]
state = json.load(open(os.environ["FAKE_STATE"]))
if args[:2] == ["pr", "merge"]:
    token = os.environ.get("GH_TOKEN", "")
    with open(os.environ["FAKE_LOG"], "a") as log:
        log.write(token + " " + " ".join(args) + "\\n")
    if token == state.get("refused_token"):
        sys.exit(1)
    if "--auto" in args and state.get("auto_refusal"):
        sys.stderr.write(state["auto_refusal"] + "\\n")
        sys.exit(1)
    sys.exit(1 if "--auto" not in args and state.get("refuse_direct") else 0)
elif args[:2] == ["workflow", "run"]:
    with open(os.environ["FAKE_DEPLOY_LOG"], "a") as log:
        log.write(" ".join(args) + "\\n")
elif args[:2] == ["pr", "view"] and "changedFiles" in args:
    print(state["changed_files"])
elif args[:2] == ["pr", "view"] and "state,mergedBy,autoMergeRequest" in args:
    number = args[2]
    sequence = state.get("pull_sequences", {}).get(number)
    if sequence:
        views = state.setdefault("pull_views", {})
        index = views.get(number, 0)
        views[number] = index + 1
        json.dump(state, open(os.environ["FAKE_STATE"], "w"))
        print(json.dumps(sequence[min(index, len(sequence) - 1)]))
    else:
        print(json.dumps(state["pulls"][number]))
elif args[:2] == ["pr", "view"]:
    print("false")
elif args[0] == "api" and "/contents/" in args[1]:
    path = args[1].split("/contents/")[1].split("?")[0]
    sys.stdout.write(state["contents"][path])
elif args[0] == "api" and "/actions/runs/" in args[1]:
    print(json.dumps(state["run"]))
elif args[0] == "api" and args[1].endswith("/commits/main"):
    print(json.dumps({"sha": state["main_sha"]}))
elif args[0] == "api" and args[1].endswith("/pulls") and "/commits/" in args[1]:
    print(json.dumps([{"number": n} for n in state["commit_prs"]]))
elif args[0] == "api" and args[1].endswith("deploy.yml/runs?status=success&per_page=1"):
    print(json.dumps({"workflow_runs": state["deploy_success"]}))
elif args[0] == "api" and args[1].endswith("deploy.yml/runs?per_page=30"):
    print(json.dumps({"workflow_runs": state["deploy_runs"]}))
elif args[0] == "api":
    query = args[args.index("--jq") + 1]
    for f in state["files"]:
        if "select" in query:
            if f["status"] != "added":
                print(f["filename"])
        else:
            print(f["filename"])
            if f.get("previous_filename"):
                print(f["previous_filename"])
"""


def _script(start: str, job: str = "enable") -> str:
    """The run script of the step whose name starts with ``start``."""
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"][job]["steps"]
    return next(s["run"] for s in steps if s.get("name", "").startswith(start))


def _env() -> dict:
    """The job's environment, with the values that GitHub fills in left out."""
    return {k: v for k, v in yaml.safe_load(WORKFLOW.read_text())["jobs"]["enable"]["env"].items()
            if not str(v).startswith("${{")}  # fmt: skip


REPO = "8W9aG/openinterpretability"
MAINTAINER = "the-owner"  # github.repository_owner, which GitHub fills in
ROOT = WORKFLOW.parents[2]
RULE = "openinterpretability/core/record_kinds.py"


def _contents(pyproject: str | None = None) -> dict:
    """The files that the contents API gives at the base commit: this repository's own."""
    text = (ROOT / "pyproject.toml").read_text() if pyproject is None else pyproject
    return {"pyproject.toml": text, RULE: (ROOT / RULE).read_text()}


WORKFLOW_TOKEN = "workflow-token"  # github.token, which GitHub fills in


def _run(tmp_path, author, sender, files, changed_files=None, head_repo=REPO, contents=None,
         refused_token=None, auto_refusal=None, refuse_direct=False):  # fmt: skip
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir(exist_ok=True)
    gh.write_text(FAKE_GH.replace("{python}", sys.executable))
    gh.chmod(0o755)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"files": files, "changed_files": changed_files or len(files),
                                 "contents": contents or _contents(),
                                 "refused_token": refused_token,
                                 "auto_refusal": auto_refusal,
                                 "refuse_direct": refuse_direct}))  # fmt: skip
    log, github_env = tmp_path / "merge.log", tmp_path / "github.env"
    log.write_text("")
    github_env.write_text("")
    deploy_log = tmp_path / "deploy.log"
    deploy_log.write_text("")
    env = {
        **os.environ, **{k: str(v) for k, v in _env().items()},
        "PATH": f"{gh.parent}{os.pathsep}{os.environ['PATH']}",
        "FAKE_STATE": str(state), "FAKE_LOG": str(log),
        "FAKE_DEPLOY_LOG": str(deploy_log),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"), "GITHUB_ENV": str(github_env),
        "REPO": REPO, "PR": "7", "HEAD_SHA": "abc", "BASE_SHA": "base",
        "MAINTAINER": MAINTAINER, "AUTHOR": author, "SENDER": sender, "HEAD_REPO": head_repo,
        "GH_TOKEN": WORKFLOW_TOKEN,
    }  # fmt: skip
    # The first step reads the rule, and passes its function on through GITHUB_ENV.
    subprocess.run(["bash", "-c", _script("Read the project's rule")], env=env, cwd=tmp_path,
                   check=True)  # fmt: skip
    env |= dict(line.split("=", 1) for line in github_env.read_text().splitlines() if line)
    subprocess.run(["bash", "-c", _script("Auto-merge")], env=env, cwd=tmp_path, check=True)
    return log.read_text()


def _run_dispatch(tmp_path, pulls, prs=("7",), run=None, main_sha="main-sha",
                  deploy_success=(), deploy_runs=(), pull_sequences=None,
                  commit_prs=()):  # fmt: skip
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir(exist_ok=True)
    gh.write_text(FAKE_GH.replace("{python}", sys.executable))
    gh.chmod(0o755)
    state = tmp_path / "state.json"
    state.write_text(
        json.dumps(
            {
                "pulls": {str(k): v for k, v in pulls.items()},
                "pull_sequences": {str(k): v for k, v in (pull_sequences or {}).items()},
                "run": run or {"pull_requests": [{"number": n} for n in prs], "head_sha": "abc"},
                "commit_prs": list(commit_prs),
                "main_sha": main_sha,
                "deploy_success": [{"head_sha": sha} for sha in deploy_success],
                "deploy_runs": [{"head_sha": sha, "status": status} for sha, status in deploy_runs],
            }
        )
    )
    deploy_log = tmp_path / "deploy.log"
    deploy_log.write_text("")
    env = {
        **os.environ,
        "PATH": f"{gh.parent}{os.pathsep}{os.environ['PATH']}",
        "FAKE_STATE": str(state), "FAKE_DEPLOY_LOG": str(deploy_log),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        "REPO": REPO, "RUN_ID": "9", "GH_TOKEN": WORKFLOW_TOKEN,
        "AUTO_MERGE_WAIT": "0",
    }  # fmt: skip
    subprocess.run(["bash", "-c", _script("Dispatch deploy", job="dispatch-deploy")],
                   env=env, cwd=tmp_path, check=True)  # fmt: skip
    return deploy_log.read_text()


ADDED_WIKI = [{"filename": "wiki/experiments/m/L0/N1-positive/r.json", "status": "added"}]
CODE = [{"filename": "openinterpretability/cli/__init__.py", "status": "modified"}]

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def test_the_maintainer_is_the_owner_and_the_rule_comes_from_the_config():
    env = yaml.safe_load(WORKFLOW.read_text())["jobs"]["enable"]["env"]
    assert env["MAINTAINER"] == "${{ github.repository_owner }}"
    assert f'auto_merge_rule = "{RULE}:reproducible"' in (ROOT / "pyproject.toml").read_text()


def test_the_maintainers_own_pr_auto_merges(tmp_path):
    assert "--auto" in _run(tmp_path, MAINTAINER, MAINTAINER, CODE)


def test_the_maintainers_pr_that_someone_else_pushed_gets_the_rule(tmp_path):
    assert "--auto" not in _run(tmp_path, MAINTAINER, "someone", CODE)
    assert "--auto" in _run(tmp_path, MAINTAINER, "someone", ADDED_WIKI)


def test_with_no_rule_only_the_maintainer_and_dependabot_auto_merge(tmp_path):
    # The template's case: [tool.labinacan] names no auto_merge_rule.
    bare = '[project]\nname = "a-project"\n\n[tool.labinacan]\nname = "A Project"\n'
    contents = _contents(bare)
    assert "--auto" not in _run(tmp_path, "someone", "someone", ADDED_WIKI, contents=contents)
    assert "--auto" in _run(tmp_path, MAINTAINER, MAINTAINER, CODE, contents=contents)
    summary = (tmp_path / "summary.md").read_text()
    assert "Auto-merge on: opened by" in summary


def test_the_rule_is_read_at_the_base_commit_with_no_checkout():
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["enable"]["steps"]
    assert not any("uses" in s for s in steps)  # nothing of the PR is checked out
    read = _script("Read the project's rule")
    assert "contents/pyproject.toml?ref=$BASE_SHA" in read
    assert "contents/${rule%%:*}?ref=$BASE_SHA" in read


def test_dependabot_updates_auto_merge_when_dependabot_pushed(tmp_path):
    assert "--auto" in _run(tmp_path, "dependabot[bot]", "dependabot[bot]", CODE)


def test_a_dependabot_pr_that_someone_else_pushed_waits(tmp_path):
    assert "--auto" not in _run(tmp_path, "dependabot[bot]", "someone", CODE)


def test_a_dependabot_pr_from_a_fork_waits(tmp_path):
    assert "--auto" not in _run(tmp_path, "dependabot[bot]", "dependabot[bot]", CODE,
                                head_repo="someone/openinterpretability")  # fmt: skip


def test_an_experiment_from_anyone_auto_merges(tmp_path):
    assert "--auto" in _run(tmp_path, "someone", "someone", ADDED_WIKI)


def test_a_pr_with_more_files_than_the_api_lists_waits(tmp_path):
    assert "--auto" not in _run(tmp_path, "someone", "someone", ADDED_WIKI, changed_files=3001)


def test_a_code_change_from_anyone_waits(tmp_path):
    assert "--auto" not in _run(tmp_path, "someone", "someone", CODE)


def test_a_name_is_checked_whole_not_split_on_its_spaces(tmp_path):
    # " wiki/…" is a folder named " wiki", outside wiki/. Split on whitespace, it would read
    # as a record path and auto-merge.
    spaced = [{"filename": " wiki/experiments/m/L0/N1-positive/r.json", "status": "added"}]
    assert "--auto" not in _run(tmp_path, "someone", "someone", spaced)
    assert "--auto" in _run(tmp_path, "someone", "someone", ADDED_WIKI)


def test_the_workflow_token_turns_auto_merge_on_and_dispatches_no_deploy_yet(tmp_path):
    log = _run(tmp_path, MAINTAINER, MAINTAINER, CODE).splitlines()
    assert len(log) == 1
    assert log[0].startswith(f"{WORKFLOW_TOKEN} pr merge 7")
    assert "--auto" in log[0]
    assert "--match-head-commit abc" in log[0]
    summary = (tmp_path / "summary.md").read_text()
    assert "with the workflow token" in summary
    assert "deploy dispatches after the merge" in summary
    assert (tmp_path / "deploy.log").read_text() == ""


def test_a_pr_left_for_review_dispatches_no_deploy(tmp_path):
    assert _run(tmp_path, "someone", "someone", CODE) == ""
    assert (tmp_path / "deploy.log").read_text() == ""


def test_the_auto_merge_step_never_uses_the_ledger_token():
    assert "LEDGER_TOKEN" not in _script("Auto-merge")


CLEAN = "GraphQL: Pull request Pull request is in clean status (enablePullRequestAutoMerge)"
UNSTABLE = "GraphQL: Pull request Pull request is in unstable status (enablePullRequestAutoMerge)"


@pytest.mark.parametrize("refusal", [CLEAN, UNSTABLE])
def test_a_pr_that_can_merge_now_merges_directly_and_dispatches_deploy(tmp_path, refusal):
    log = _run(tmp_path, MAINTAINER, MAINTAINER, CODE, auto_refusal=refusal).splitlines()
    assert len(log) == 2
    assert log[0].startswith(f"{WORKFLOW_TOKEN} pr merge 7") and "--auto" in log[0]
    assert log[1] == (f"{WORKFLOW_TOKEN} pr merge 7 --repo {REPO} --squash --match-head-commit abc")
    deploy = (tmp_path / "deploy.log").read_text().splitlines()
    assert deploy == [f"workflow run deploy.yml --repo {REPO}"]
    summary = (tmp_path / "summary.md").read_text()
    assert "Merged now with the workflow token: dispatched deploy.yml." in summary


def test_another_refusal_fails_the_job_with_no_direct_merge(tmp_path):
    other = "GraphQL: Pull request is in blocked status (enablePullRequestAutoMerge)"
    with pytest.raises(subprocess.CalledProcessError):
        _run(tmp_path, MAINTAINER, MAINTAINER, CODE, auto_refusal=other)
    log = (tmp_path / "merge.log").read_text().splitlines()
    assert len(log) == 1 and "--auto" in log[0]
    assert (tmp_path / "deploy.log").read_text() == ""


def test_a_refused_direct_merge_fails_the_job_and_dispatches_no_deploy(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        _run(tmp_path, MAINTAINER, MAINTAINER, CODE, auto_refusal=CLEAN, refuse_direct=True)
    log = (tmp_path / "merge.log").read_text().splitlines()
    assert [line.split()[0] for line in log] == [WORKFLOW_TOKEN, WORKFLOW_TOKEN]
    assert ["--auto" in line for line in log] == [True, False]
    assert not (tmp_path / "summary.md").exists()
    assert (tmp_path / "deploy.log").read_text() == ""


BOT_MERGED = {
    "state": "MERGED",
    "mergedBy": {"login": "app/github-actions"},
    "autoMergeRequest": None,
}
MAINTAINER_MERGED = {
    "state": "MERGED",
    "mergedBy": {"login": MAINTAINER},
    "autoMergeRequest": None,
}
OPEN_WAITING = {"state": "OPEN", "mergedBy": None, "autoMergeRequest": {"id": 1}}
OPEN_NO_AUTO = {"state": "OPEN", "mergedBy": None, "autoMergeRequest": None}
CLOSED_UNMERGED = {"state": "CLOSED", "mergedBy": None, "autoMergeRequest": None}


def test_the_workflow_dispatches_deploy_for_a_bot_merge_completed_by_auto_merge(tmp_path):
    deploy = _run_dispatch(tmp_path, {"7": BOT_MERGED}, main_sha="main-1")
    assert deploy.splitlines() == [f"workflow run deploy.yml --repo {REPO}"]
    assert "PR #7 merged by the bot" in (tmp_path / "summary.md").read_text()


def test_the_workflow_waits_for_auto_merge_to_finish_and_then_dispatches(tmp_path):
    deploy = _run_dispatch(
        tmp_path,
        {"7": BOT_MERGED},
        pull_sequences={"7": [OPEN_WAITING, BOT_MERGED]},
        main_sha="main-1",
    )
    assert deploy.splitlines() == [f"workflow run deploy.yml --repo {REPO}"]


def test_a_workflow_run_with_no_merged_bot_pr_dispatches_nothing(tmp_path):
    for name, pull in [
        ("open", OPEN_NO_AUTO),
        ("closed", CLOSED_UNMERGED),
        ("maintainer", MAINTAINER_MERGED),
    ]:
        shared = tmp_path / name
        shared.mkdir(parents=True)
        assert _run_dispatch(shared, {"7": pull}, main_sha="main-1") == ""


def test_a_pr_that_auto_merge_never_merges_dispatches_nothing_after_the_wait(tmp_path):
    deploy = _run_dispatch(
        tmp_path,
        {"7": OPEN_WAITING},
        pull_sequences={"7": [OPEN_WAITING]},
        main_sha="main-1",
    )
    assert deploy == ""
    assert not (tmp_path / "summary.md").exists()


def test_a_workflow_run_for_a_pr_already_deployed_or_deploying_dispatches_nothing(tmp_path):
    for name, kwargs in [
        ("deployed", {"deploy_success": ["main-1"]}),
        ("deploying", {"deploy_runs": [("main-1", "in_progress")]}),
        ("queued", {"deploy_runs": [("main-1", "queued")]}),
    ]:
        path = tmp_path / name
        path.mkdir()
        assert _run_dispatch(path, {"7": BOT_MERGED}, main_sha="main-1", **kwargs) == ""


def test_a_workflow_run_without_listed_prs_finds_the_pr_through_the_commit(tmp_path):
    deploy = _run_dispatch(
        tmp_path,
        {"7": BOT_MERGED},
        run={"pull_requests": [], "head_sha": "abc"},
        commit_prs=[7],
        main_sha="main-1",
    )
    assert deploy.splitlines() == [f"workflow run deploy.yml --repo {REPO}"]


def test_a_new_merge_dispatches_when_main_moved_past_the_last_deploy(tmp_path):
    deploy = _run_dispatch(
        tmp_path,
        {"7": BOT_MERGED},
        main_sha="main-2",
        deploy_success=["main-1"],
        deploy_runs=[("main-1", "in_progress")],
    )
    assert deploy.splitlines() == [f"workflow run deploy.yml --repo {REPO}"]


def test_auto_merge_dispatches_deploy_with_actions_write_and_handles_workflow_runs():
    data = yaml.safe_load(WORKFLOW.read_text())
    assert data.get("on", data.get(True))["workflow_run"]["workflows"] == ["Checks", "CI"]
    enable = data["jobs"]["enable"]
    assert enable["permissions"]["actions"] == "write"
    assert "github.event_name == 'pull_request_target'" in enable["if"]
    dispatch = data["jobs"]["dispatch-deploy"]
    assert dispatch["permissions"]["actions"] == "write"
