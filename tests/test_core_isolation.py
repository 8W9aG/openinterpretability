"""The reviewer isolation hook, run in this process: it denies blocked calls and fails closed."""

import io
import json
import re
import runpy
import subprocess
import sys
import warnings

import pytest

from openinterpretability.core import isolation


@pytest.fixture
def repo(tmp_path, monkeypatch):
    (tmp_path / "submissions").mkdir()
    (tmp_path / "exchange/k").mkdir(parents=True)
    (tmp_path / ".claude/skills").mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    return tmp_path


def _run(monkeypatch, capsys, stdin: str, argv: list[str] | None = None):
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    assert isolation.main([] if argv is None else argv) == 0
    out = capsys.readouterr().out
    if argv and "--antigravity" in argv:
        return json.loads(out)
    return json.loads(out)["hookSpecificOutput"] if out else None


def _agy_event(
    tmp_path,
    *,
    cid: str = "sub-1",
    root_cid: str = "root-1",
    agent_type: str | None = "neuron-reviewer",
    parent_cid: str | None = None,
    tool_name: str = "read_file",
    tool_args: dict | None = None,
    cwd: str | None = None,
    workspace_paths: list[str] | None = None,
):
    brain = tmp_path / "brain"
    artifact_dir = brain / cid
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if agent_type is not None and cid != root_cid:
        holder = parent_cid or root_cid
        desc_dir = brain / holder / ".system_generated" / "subagents"
        desc_dir.mkdir(parents=True, exist_ok=True)
        (desc_dir / f"{cid}.json").write_text(
            json.dumps({"conversationId": cid, "subagentDescriptor": {"typeName": agent_type}})
        )
    event = {
        "conversationId": cid,
        "rootConversationId": root_cid,
        "artifactDirectoryPath": str(artifact_dir),
        "hookEventName": "PreToolUse",
        "toolCall": {"id": "call_1", "name": tool_name, "args": tool_args},
    }
    if cwd is not None:
        event["cwd"] = cwd
    if workspace_paths is not None:
        event["workspacePaths"] = workspace_paths
    return event


def test_the_hook_denies_a_read_of_a_submission(repo, monkeypatch, capsys):
    event = {"tool_name": "Read", "tool_input": {"file_path": "submissions/s"}, "cwd": str(repo)}
    decision = _run(monkeypatch, capsys, json.dumps(event))
    assert decision["hookEventName"] == "PreToolUse"
    assert decision["permissionDecision"] == "deny"
    reason = decision["permissionDecisionReason"]
    assert reason.startswith("Reviewer isolation (docs/PROTOCOL.md §2): submissions/s is blocked.")


def test_the_hook_allows_a_read_of_the_prompt_and_prints_nothing(repo, monkeypatch, capsys):
    event = {"tool_name": "Read", "tool_input": {"file_path": "exchange/k/review.prompt.md"}}
    monkeypatch.chdir(repo)  # an event with no cwd uses the current directory
    assert _run(monkeypatch, capsys, json.dumps(event)) is None


def test_the_hook_denies_when_the_event_is_not_json(repo, monkeypatch, capsys):
    decision = _run(monkeypatch, capsys, "not json")
    assert decision["permissionDecision"] == "deny"
    assert decision["permissionDecisionReason"].startswith(
        "The reviewer isolation check failed (JSONDecodeError("
    )


def test_running_the_module_exits_with_the_hooks_status(repo, monkeypatch, capsys):
    event = {"tool_name": "Grep", "tool_input": {"path": "submissions"}, "cwd": str(repo)}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(event)))
    monkeypatch.setattr(sys, "argv", ["isolation"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the module is already imported
        with pytest.raises(SystemExit) as exit_:
            runpy.run_module("openinterpretability.core.isolation", run_name="__main__")
    assert exit_.value.code == 0
    decision = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    assert decision["permissionDecision"] == "deny"
    assert f"{repo / 'submissions'} is blocked" in decision["permissionDecisionReason"]


def test_antigravity_allows_root_and_non_reviewer_subagents(repo):
    root_ev = _agy_event(
        repo,
        cid="root-1",
        root_cid="root-1",
        agent_type=None,
        tool_name="read_file",
        tool_args={"Path": "submissions/s.json"},
        cwd=str(repo),
    )
    assert isolation.antigravity_decision(root_ev, repo) == {"decision": "allow"}

    proposer_ev = _agy_event(
        repo,
        cid="sub-prop",
        root_cid="root-1",
        agent_type="neuron-proposer",
        tool_name="run_command",
        tool_args={"CommandLine": "ls"},
        cwd=str(repo),
    )
    assert isolation.antigravity_decision(proposer_ev, repo) == {"decision": "allow"}


@pytest.mark.parametrize("agent_type", ["neuron-reviewer", "answer-reviewer"])
@pytest.mark.parametrize(
    ("tool_name", "tool_args", "decision", "fragment"),
    [
        ("read_file", {"Path": "submissions/s.json"}, "deny", "submissions/s.json is blocked"),
        ("write_file", {"Path": "exchange/k/check.py"}, "deny", "exchange/k/check.py is blocked"),
        ("edit_file", {"Path": "wiki/experiments/m/r.json"}, "deny", "wiki/experiments/m/r.json"),
        ("view_file", {"AbsolutePath": "logs/loop/a.log"}, "deny", "logs/loop/a.log is blocked"),
        ("write_to_file", {"TargetFile": "dist/index.html"}, "deny", "dist/index.html is blocked"),
        ("replace_file_content", {"TargetFile": "submissions/x"}, "deny", "submissions/x"),
        ("multi_replace_file_content", {"TargetFile": "submissions/x"}, "deny", "submissions/x"),
        ("Read", {"file_path": "wiki/answers/p/a.json"}, "deny", "wiki/answers/p/a.json"),
        ("Write", {"file_path": "exchange/k/review.probes.json"}, "allow", ""),
        ("Edit", {"file_path": "exchange/k/review.probes.json"}, "allow", ""),
        ("read_file", {"Path": "exchange/k/review.prompt.md"}, "allow", ""),
        ("read_file", {"Path": ".claude/skills/x/SKILL.md"}, "allow", ""),
        ("read_file", {"Path": ""}, "deny", "read_file had no path."),
        ("read_file", {"Path": 123}, "deny", "read_file had no path."),
        ("read_file", None, "deny", "read_file had no path."),
        ("grep_search", {"SearchPath": "submissions"}, "deny", "submissions is blocked"),
        ("grep_search", {"Path": "submissions"}, "deny", "submissions is blocked"),
        ("Grep", {"path": "submissions"}, "deny", "submissions is blocked"),
        ("grep_search", {}, "deny", "is blocked"),
        ("grep_search", {"SearchPath": ".claude/skills"}, "allow", ""),
        ("send_message", {"Recipient": "root-1", "Message": "done"}, "allow", ""),
        ("manage_task", {"Action": "list"}, "allow", ""),
        ("find_by_name", {"SearchDirectory": "wiki"}, "allow", ""),
        ("list_dir", {"DirectoryPath": "wiki"}, "allow", ""),
        ("Glob", {"pattern": "**/*"}, "allow", ""),
        (
            "run_command",
            {"CommandLine": "cat submissions/s"},
            "deny",
            "tool run_command is not allowed",
        ),
        (
            "invoke_subagent",
            {"TypeName": "research"},
            "deny",
            "tool invoke_subagent is not allowed",
        ),
    ],
)
def test_antigravity_reviewer_tool_decisions(
    repo, agent_type, tool_name, tool_args, decision, fragment
):
    ev = _agy_event(
        repo,
        agent_type=agent_type,
        tool_name=tool_name,
        tool_args=tool_args,
        cwd=str(repo),
        workspace_paths=[str(repo)],
    )
    out = isolation.antigravity_decision(ev, repo)
    assert out["decision"] == decision
    if decision == "deny":
        assert out["reason"].startswith("Reviewer isolation (docs/PROTOCOL.md §2):")
        assert fragment in out["reason"]
    else:
        assert "reason" not in out


def test_antigravity_nested_subagent_and_workspace_paths_and_default_cwd(repo, tmp_path):
    # Nested subagent descriptor sits under its direct parent, not rootConversationId.
    other_ws = tmp_path / "other_ws"
    (other_ws / "submissions").mkdir(parents=True)
    ev = _agy_event(
        repo,
        cid="grandchild-1",
        root_cid="root-1",
        parent_cid="mid-1",
        agent_type="neuron-reviewer",
        tool_name="read_file",
        tool_args={"Path": str(other_ws / "submissions" / "leak.json")},
        cwd=None,
        workspace_paths=["", 123, str(other_ws)],
    )
    out = isolation.antigravity_decision(ev, repo)
    assert out["decision"] == "deny" and "leak.json is blocked" in out["reason"]

    # Relative path with no cwd resolves against checkout.
    rel_ev = _agy_event(
        repo,
        cid="grandchild-2",
        root_cid="root-1",
        parent_cid="mid-1",
        agent_type="neuron-reviewer",
        tool_name="read_file",
        tool_args={"Path": "submissions/rel.json"},
        cwd=None,
    )
    rel_out = isolation.antigravity_decision(rel_ev, repo)
    assert rel_out["decision"] == "deny" and "submissions/rel.json is blocked" in rel_out["reason"]

    # Relative path resolves against event cwd (a subdir), not checkout.
    subdir_ev = _agy_event(
        repo,
        cid="sub-cwd",
        root_cid="root-1",
        agent_type="neuron-reviewer",
        tool_name="read_file",
        tool_args={"Path": "rel.json"},
        cwd=str(repo / "submissions"),
    )
    subdir_out = isolation.antigravity_decision(subdir_ev, repo)
    assert subdir_out["decision"] == "deny" and "rel.json is blocked" in subdir_out["reason"]

    # Primary descriptor under rootConversationId takes priority over an earlier-sorted sibling.
    prio_ev = _agy_event(
        repo,
        cid="sub-prio",
        root_cid="root-1",
        agent_type="neuron-reviewer",
        tool_name="read_file",
        tool_args={"Path": "submissions/x.json"},
        cwd=str(repo),
    )
    decoy_dir = repo / "brain" / "000-decoy" / ".system_generated" / "subagents"
    decoy_dir.mkdir(parents=True, exist_ok=True)
    (decoy_dir / "sub-prio.json").write_text(
        json.dumps({"conversationId": "sub-prio", "subagentDescriptor": {"typeName": "research"}})
    )
    assert isolation.antigravity_decision(prio_ev, repo)["decision"] == "deny"


@pytest.mark.parametrize(
    ("mutator", "exc_type", "match"),
    [
        (lambda e: e.update(conversationId=""), ValueError, "invalid conversationId"),
        (lambda e: e.update(conversationId="../escape"), ValueError, "invalid conversationId"),
        (lambda e: e.update(conversationId=123), ValueError, "invalid conversationId"),
        (lambda e: e.update(rootConversationId="a/b"), ValueError, "invalid rootConversationId"),
        (lambda e: e.update(artifactDirectoryPath=""), ValueError, "missing artifactDirectoryPath"),
        (
            lambda e: e.update(artifactDirectoryPath=None),
            ValueError,
            "missing artifactDirectoryPath",
        ),
        (lambda e: e.update(toolCall="bad"), ValueError, "missing toolCall"),
        (lambda e: e["toolCall"].update(name=""), ValueError, "missing toolCall.name"),
        (lambda e: e["toolCall"].update(name=None), ValueError, "missing toolCall.name"),
        (
            lambda e: e["toolCall"].update(args=["bad"]),
            ValueError,
            "toolCall.args must be an object",
        ),
    ],
)
def test_antigravity_invalid_events_raise_to_fail_closed(repo, mutator, exc_type, match):
    ev = _agy_event(repo, tool_args={"Path": "exchange/k/review.prompt.md"}, cwd=str(repo))
    mutator(ev)
    with pytest.raises(exc_type, match=f"^{re.escape(match)}$"):
        isolation.antigravity_decision(ev, repo)


def test_antigravity_missing_or_incomplete_descriptor_raises(repo):
    ev = _agy_event(repo, cid="ghost-1", agent_type=None, cwd=str(repo))
    with pytest.raises(FileNotFoundError, match="missing subagent descriptor for ghost-1"):
        isolation.antigravity_decision(ev, repo)

    bad_dir = repo / "brain" / "root-1" / ".system_generated" / "subagents"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "ghost-1.json").write_text(json.dumps({"subagentDescriptor": {}}))
    with pytest.raises(ValueError, match="missing subagent typeName"):
        isolation.antigravity_decision(ev, repo)


def test_antigravity_main_cli_allows_denies_and_fails_closed(repo, monkeypatch, capsys):
    monkeypatch.chdir(repo)
    allow_ev = _agy_event(
        repo,
        tool_name="read_file",
        tool_args={"Path": "exchange/k/review.prompt.md"},
        cwd=str(repo),
    )
    assert _run(monkeypatch, capsys, json.dumps(allow_ev), ["--antigravity"]) == {
        "decision": "allow"
    }

    deny_ev = _agy_event(
        repo,
        tool_name="read_file",
        tool_args={"Path": "submissions/s.json"},
        cwd=str(repo),
    )
    denied = _run(monkeypatch, capsys, json.dumps(deny_ev), ["--antigravity"])
    assert denied["decision"] == "deny" and "submissions/s.json is blocked" in denied["reason"]

    broken = _run(monkeypatch, capsys, "not json", ["--antigravity"])
    assert broken["decision"] == "deny"
    assert broken["reason"].startswith("The reviewer isolation check failed (JSONDecodeError(")

    # Also verify subprocess invocation with --antigravity reading sys.argv[1:].
    proc = subprocess.run(
        [sys.executable, "-m", "openinterpretability.core.isolation", "--antigravity"],
        input=json.dumps(deny_ev),
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    sub_out = json.loads(proc.stdout)
    assert sub_out["decision"] == "deny" and "submissions/s.json is blocked" in sub_out["reason"]


def test_main_reads_the_antigravity_flag_from_the_command_line(repo, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["isolation", "--antigravity"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("not json"))
    assert isolation.main() == 0
    # Antigravity's denial, not Claude Code's, which nests it in "hookSpecificOutput".
    assert json.loads(capsys.readouterr().out)["decision"] == "deny"


@pytest.mark.parametrize(
    ("name", "expected_blocked"),
    [
        ("ev.prompt.md", True),
        ("EV.PROMPT.MD", True),
        ("ProposerAgent.prompt.md", True),
        ("Narrator.prompt.md", True),
        ("JudgeAgent.prompt.md", True),
        ("proposer-1.prompt.md", True),
        ("score.detection.prompt.md", True),
        ("score.fuzzing.prompt.md", True),
        ("score.control-null.prompt.md", True),
        ("unit.detection.prompt.md", True),
        ("unit.fuzzing.prompt.md", True),
        ("review.prompt.md", False),
        ("review.check.prompt.md", False),
        ("reviewer-1.prompt.md", False),
        ("round-1.prompt.md", False),
        ("review.probes.json", False),
    ],
)
def test_non_reviewer_prompts_in_exchange_are_blocked(repo, name, expected_blocked):
    target = f"exchange/k/{name}"
    assert (isolation.forbidden("Read", {"file_path": target}, repo, repo) is not None) is (
        expected_blocked
    )
    ev = _agy_event(repo, tool_name="read_file", tool_args={"Path": target}, cwd=str(repo))
    assert isolation.antigravity_decision(ev, repo)["decision"] == (
        "deny" if expected_blocked else "allow"
    )


def test_write_tools_only_allow_probe_sets_in_exchange(repo):
    for target in (
        "openinterpretability/core/isolation.py",
        ".agents/hooks.json",
        "README.md",
        "outside.probes.json",
        "exchange/k/review.prompt.md",
        "submissions/a.probes.json",
    ):
        assert isolation.forbidden("Write", {"file_path": target}, repo, repo) == target
        assert isolation.forbidden("Edit", {"file_path": target}, repo, repo) == target
        ev = _agy_event(repo, tool_name="write_file", tool_args={"Path": target}, cwd=str(repo))
        out = isolation.antigravity_decision(ev, repo)
        assert out["decision"] == "deny" and f"{target} is blocked" in out["reason"]

    # Missing or non-string path on Write/Edit fails closed.
    assert isolation.forbidden("Write", {}, repo, repo) == "Write"
    assert isolation.forbidden("Edit", {"file_path": ""}, repo, repo) == "Edit"
    assert isolation.forbidden("Write", {"file_path": 123}, repo, repo) == "Write"
    no_path = _agy_event(repo, tool_name="write_file", tool_args={}, cwd=str(repo))
    assert isolation.antigravity_decision(no_path, repo)["decision"] == "deny"
    assert "write_file had no path." in isolation.antigravity_decision(no_path, repo)["reason"]

    # Allowed write: probe set under exchange/.
    ok_ev = _agy_event(
        repo,
        tool_name="write_file",
        tool_args={"Path": "exchange/k/review.probes.json"},
        cwd=str(repo),
    )
    assert isolation.antigravity_decision(ok_ev, repo) == {"decision": "allow"}

    # An exchange dir symlinked to a folder ending in .probes.json cannot be overwritten directly.
    probes_dir = repo / "dir.probes.json"
    probes_dir.mkdir()
    ex_env_target = isolation._resolve(probes_dir, repo)
    assert isolation.allowed_write(ex_env_target, isolation._resolve(repo, repo)) is False


def test_exchange_dir_env_is_enforced_for_reads_writes_and_searches(repo, tmp_path, monkeypatch):
    custom = tmp_path / "custom-exchange"
    (custom / "k").mkdir(parents=True)
    monkeypatch.setenv("OPENINTERPRETABILITY_EXCHANGE_DIR", str(custom))

    ev_json = str(custom / "k" / "ev.json")
    ev_prompt = str(custom / "k" / "ev.prompt.md")
    rev_prompt = str(custom / "k" / "review.prompt.md")
    rev_probes = str(custom / "k" / "review.probes.json")

    assert isolation.forbidden("Read", {"file_path": ev_json}, repo, repo) == ev_json
    assert isolation.forbidden("Read", {"file_path": ev_prompt}, repo, repo) == ev_prompt
    assert isolation.forbidden("Read", {"file_path": rev_prompt}, repo, repo) is None
    assert isolation.forbidden("Write", {"file_path": rev_probes}, repo, repo) is None
    assert isolation.forbidden("Write", {"file_path": rev_prompt}, repo, repo) == rev_prompt
    assert isolation.forbidden("Grep", {"path": str(custom)}, repo, repo) is not None
    assert isolation.forbidden("Grep", {"path": ev_prompt}, repo, repo) is not None

    # Setting OPENINTERPRETABILITY_EXCHANGE_DIR to the default path does not duplicate it.
    monkeypatch.setenv("OPENINTERPRETABILITY_EXCHANGE_DIR", str(repo / "exchange"))
    assert len(isolation._exchange_dirs(isolation._resolve(repo, repo))) == 1

    # Pointing OPENINTERPRETABILITY_EXCHANGE_DIR inside submissions still denies writes there.
    monkeypatch.setenv("OPENINTERPRETABILITY_EXCHANGE_DIR", str(repo / "submissions"))
    sub_probes = str(repo / "submissions" / "review.probes.json")
    assert isolation.forbidden("Write", {"file_path": sub_probes}, repo, repo) == sub_probes


def test_antigravity_checks_all_present_path_keys_and_cross_root_blocks(repo, tmp_path):
    # Higher-priority benign key cannot shadow a blocked lower-priority key.
    read_ev = _agy_event(
        repo,
        tool_name="view_file",
        tool_args={"Path": "README.md", "AbsolutePath": "submissions/s.json"},
        cwd=str(repo),
    )
    out = isolation.antigravity_decision(read_ev, repo)
    assert out["decision"] == "deny" and "submissions/s.json is blocked" in out["reason"]

    write_ev = _agy_event(
        repo,
        tool_name="write_to_file",
        tool_args={"Path": "exchange/k/review.probes.json", "TargetFile": "README.md"},
        cwd=str(repo),
    )
    out = isolation.antigravity_decision(write_ev, repo)
    assert out["decision"] == "deny" and "README.md is blocked" in out["reason"]

    search_ev = _agy_event(
        repo,
        tool_name="Grep",
        tool_args={"SearchPath": ".claude/skills", "path": "submissions"},
        cwd=str(repo),
    )
    out = isolation.antigravity_decision(search_ev, repo)
    assert out["decision"] == "deny" and "submissions is blocked" in out["reason"]

    # Any empty or non-string path key denies the call.
    for tool_name, tool_args in (
        ("view_file", {"Path": "README.md", "AbsolutePath": ""}),
        ("Read", {"Path": "README.md", "file_path": 123}),
        ("Grep", {"SearchPath": ".claude/skills", "path": ""}),
        ("grep_search", {"SearchPath": 42}),
    ):
        bad = _agy_event(repo, tool_name=tool_name, tool_args=tool_args, cwd=str(repo))
        res = isolation.antigravity_decision(bad, repo)
        assert res["decision"] == "deny" and f"{tool_name} had no path." in res["reason"]

    # A write symlinked from one root's exchange into another workspace's blocked dir is denied.
    other_ws = tmp_path / "other_ws"
    (other_ws / "submissions").mkdir(parents=True)
    link = repo / "exchange" / "k" / "escape.probes.json"
    link.symlink_to(other_ws / "submissions" / "leak.probes.json")
    sym_ev = _agy_event(
        repo,
        tool_name="write_file",
        tool_args={"Path": str(link)},
        cwd=str(repo),
        workspace_paths=[str(other_ws)],
    )
    sym_out = isolation.antigravity_decision(sym_ev, repo)
    assert sym_out["decision"] == "deny"


@pytest.mark.parametrize("bad_id", ["..", ".", "sub*", "sub?", "sub[1]", "a/b", "a b"])
def test_safe_id_rejects_dots_globs_and_punctuation(repo, bad_id):
    ev = _agy_event(repo, tool_args={"Path": "exchange/k/review.prompt.md"}, cwd=str(repo))
    ev["conversationId"] = bad_id
    with pytest.raises(ValueError, match="^invalid conversationId$"):
        isolation.antigravity_decision(ev, repo)
