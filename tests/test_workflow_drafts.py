"""A draft pull request starts no CI work, and never shows a required check as passed (#4690)."""

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).parents[1] / ".github" / "workflows"
REQUIRED = ("Lint and tests", "Experiment records", "Reproduce records")  # branch protection
TYPES = ["opened", "synchronize", "reopened", "ready_for_review"]


def _load(name: str) -> dict:
    data = yaml.safe_load((WORKFLOWS / name).read_text())
    return data | {"on": data.get("on", data.get(True))}  # YAML 1.1 reads "on" as True


def test_pull_request_runs_start_on_ready_for_review_too():
    for name in ("ci.yml", "labinacan-ci.yml", "secret-scan.yml", "codeql.yml"):
        trigger = _load(name)["on"]["pull_request"]
        assert trigger["types"] == TYPES, name


def test_every_job_that_a_pull_request_starts_skips_a_draft():
    for name in ("ci.yml", "labinacan-ci.yml", "secret-scan.yml", "codeql.yml"):
        for job_id, job in _load(name)["jobs"].items():
            condition = str(job.get("if", ""))
            starts_alone = "needs" not in job or "!cancelled()" in condition
            push_only = "github.event_name == 'push'" in condition
            if starts_alone and not push_only:
                assert "!github.event.pull_request.draft" in condition, f"{name}: {job_id}"


def test_auto_merge_waits_for_the_run_that_leaving_draft_starts():
    # A draft run's skipped jobs report success under the required names. So on
    # ready_for_review, auto-merge waits for the new CI run before it turns itself on.
    steps = _load("auto-merge.yml")["jobs"]["enable"]["steps"]
    names = [s.get("name", "") for s in steps]
    wait = names.index("Wait for the CI run that leaving draft starts")
    assert wait < next(i for i, n in enumerate(names) if n.startswith("Auto-merge if"))
    assert steps[wait]["if"] == "github.event.action == 'ready_for_review'"
    # Every pull_request run of the head commit, whichever workflow holds the checks (#6992).
    assert "actions/runs?head_sha=$HEAD_SHA&event=pull_request" in steps[wait]["run"]
    assert 'all(.status == \\"completed\\")' in steps[wait]["run"]
    names = [str(job["name"]) for w in ("ci.yml", "labinacan-ci.yml")
             for job in _load(w)["jobs"].values()]  # fmt: skip
    assert set(REQUIRED) <= set(names)  # static, so a skipped job still reports its name


def test_a_draft_time_run_cannot_cancel_the_ready_run():
    # #6179: the push and ready_for_review runs arrive a second apart. A shared group with
    # cancel-in-progress let the push's skipped run cancel the real one.
    for name in ("ci.yml", "labinacan-ci.yml", "codeql.yml"):
        group = _load(name)["concurrency"]
        assert group["group"].endswith("-${{ github.event.pull_request.draft }}"), name
        assert group["cancel-in-progress"] is True, name


def test_ci_reproduce_splits_by_model_and_keeps_required_gate():
    jobs = _load("ci.yml")["jobs"]
    gate = jobs["record-changes"]
    assert set(gate["outputs"]) >= {"records", "models", "shards"}

    per_model = jobs["reproduce-model"]
    assert per_model["needs"] == "record-changes"
    assert per_model["strategy"]["fail-fast"] is False
    matrix = str(per_model["strategy"]["matrix"]["include"])
    assert "needs.record-changes.outputs.shards" in matrix
    group = "reproduce-records-${{ matrix.model }}-${{ matrix.shard }}"
    assert per_model["concurrency"]["group"] == group
    assert per_model["timeout-minutes"] >= 90
    step_text = "\n".join(str(s) for s in per_model["steps"])
    assert "deploy-cache-" in step_text
    assert "evidence load-all" in step_text
    assert "--model-slug" in step_text
    assert '--shard "$SHARD"' in step_text

    agg = jobs["reproduce"]
    assert agg["name"] == "Reproduce records"
    assert set(agg["needs"]) == {"record-changes", "reproduce-model"}
    assert "always()" in agg["if"]
    assert "!github.event.pull_request.draft" in agg["if"]
    assert "needs.reproduce-model.result" in str(agg["steps"])


def test_deploy_prunes_old_deploy_caches_with_a_write_token_in_its_own_job():
    # Every deploy saves a 2.7 GB cache. Without a prune they fill the 10 GB limit (#8955).
    jobs = _load("deploy.yml")["jobs"]
    prune = jobs["prune-cache"]
    assert prune["needs"] == "deploy"
    assert prune["permissions"] == {"actions": "write"}
    assert "deploy-cache-" in str(prune["steps"])
    assert "actions" not in jobs["deploy"].get("permissions", {})
