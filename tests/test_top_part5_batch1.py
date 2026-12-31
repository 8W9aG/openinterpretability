"""Unit tests for Part 5 Wave 1 top-level modules."""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
import torch

from openinterpretability import registry_query
from openinterpretability.cli.archive import cli_sisters
from openinterpretability.cli.runs import cli_explain_family
from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.core.records import evidence
from openinterpretability.core.records.explanation_records import (
    ExplainedUnit,
    ExplainRun,
    ExplanationRecord,
)
from openinterpretability.corpora import blends, corpus_presets
from openinterpretability.crossmodel import superposition_finders
from openinterpretability.explain.running import explain_share
from openinterpretability.scans import evidence_branch


def test_cli_explain_family_record_each_passes_corpus(monkeypatch):
    import openinterpretability.cli.runs.cli_explain as cli_explain_mod

    seen = []
    monkeypatch.setattr(cli_explain_mod, "_explain", lambda *a: seen.append(a))
    corpus = Path("my-corpus.jsonl")
    cli_explain_family._record_each(
        ["p1"], "m", -1, 0.8, corpus, 100, False, Path("wiki"), "cpu", "float32"
    )
    assert seen[0][6] == corpus


def test_cli_sisters_todo_paths_fallbacks_and_errors(tmp_path, monkeypatch):
    import openinterpretability.planning.planner as planner_mod

    seen_paths = []

    def fake_models(path):
        seen_paths.append(path)
        return []

    monkeypatch.setattr(planner_mod, "configured_models", fake_models)
    wiki = tmp_path / "wiki"
    assert cli_sisters._todo(wiki, "m1", ("m2",)) == [("m1", "m2")]
    assert seen_paths == [tmp_path / "pyproject.toml"]
    assert seen_paths[0].name == "pyproject.toml"

    monkeypatch.setattr(planner_mod, "configured_models", lambda _p: ["a", "b"])
    assert sorted(cli_sisters._todo(wiki, None, ("c",))) == [("a", "c"), ("b", "c")]

    monkeypatch.setattr(planner_mod, "configured_models", lambda _p: [])
    with pytest.raises(
        click.UsageError, match=r"^no model pairs to match; pass --model and --other$"
    ):
        cli_sisters._todo(wiki, None, ("c",))


def test_superposition_finders_l1_path_and_from_circuit(monkeypatch):
    with pytest.raises(
        ValueError, match=r"^a superposition has at least 2 members, so min_members must be ≥ 2$"
    ):
        superposition_finders.from_circuit([], min_members=1, source="s")

    rows = [
        {"table": "neuron", "layer": 0, "neuron_idx": i, "rank": i, "attribution": 1.0}
        for i in range(105)
    ]
    found = superposition_finders.from_circuit(rows, source="s")
    assert len(found) == 1 and len(found[0][1].members) == 100

    one_row = [{"table": "neuron", "layer": 0, "neuron_idx": 0, "rank": 0, "attribution": 1.0}]
    assert superposition_finders.from_circuit(one_row, source="s") == []
    two_rows = [
        {"table": "neuron", "layer": 0, "neuron_idx": 0, "rank": 0, "attribution": 1.0},
        {"table": "neuron", "layer": 0, "neuron_idx": 1, "rank": 1, "attribution": 2.0},
    ]
    assert len(superposition_finders.from_circuit(two_rows, source="s")) == 1

    z = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.5], [-1.0, -0.5]])
    y = torch.tensor([1.0, 0.0, 1.0, 0.0])
    seen_by = []
    step_num = 0

    def spy_shrink(w, by):
        nonlocal step_num
        step_num += 1
        if step_num % superposition_finders.ISTA_STEPS == 1:
            seen_by.append(by)
        if len(seen_by) >= 2:
            return torch.tensor([1.0, 0.0])
        return torch.zeros_like(w)

    monkeypatch.setattr(superposition_finders, "_shrink", spy_shrink)
    w = superposition_finders._l1_path(z, y, 1)
    assert w[0] == 1.0
    assert len(seen_by) == 2
    assert seen_by[1] == pytest.approx(seen_by[0] * superposition_finders.L1_DECAY)


def test_blends_sample_preset_and_build_blend(tmp_path, monkeypatch):
    preset = corpus_presets.Preset(
        dataset="org/ds",
        files="f.parquet",
        text_column="txt",
        revision="rev-default",
        docs_per_row_group=10,
        layout="book",
        lang_pattern=None,
        code_language_column="lang_col",
        chat_template=None,
    )
    monkeypatch.setitem(blends.PRESETS, "t-preset", preset)
    hub_calls = []

    def fake_hub(dataset, **kwargs):
        hub_calls.append((dataset, kwargs))
        return (
            ["doc1"],
            {"lang": ["en"], "code_language": ["py"]},
            {
                "dataset": dataset,
                "files": "f.parquet",
                "seed": kwargs["seed"],
                "max_chars": kwargs["max_chars"],
                "license": None,
            },
        )

    monkeypatch.setattr(blends, "_sample_hub", fake_hub)
    blends._sample_preset("t-preset", 1, 0, 100, True, {None: "should-not-use"})
    assert hub_calls[0][1]["layout"] == "book"
    assert hub_calls[0][1]["revision"] == "rev-default"
    assert hub_calls[0][1]["code_language_column"] == "lang_col"
    assert hub_calls[0][1]["detect_lang"] is False
    assert hub_calls[0][1]["detect_code"] is False
    assert hub_calls[0][1]["chat_template_revision"] is None

    blends._sample_preset("t-preset", 1, 0, 100, False, {"org/ds": "rev-pin"}, detect=True)
    assert hub_calls[1][1]["code_language_column"] is None
    assert hub_calls[1][1]["detect_code"] is False
    assert hub_calls[1][1]["detect_lang"] is True
    assert hub_calls[1][1]["revision"] == "rev-pin"

    no_col = corpus_presets.Preset(
        dataset="org/ds2",
        files="g.parquet",
        text_column="txt",
        revision="r2",
        docs_per_row_group=10,
        layout=None,
        lang_pattern=None,
        code_language_column=None,
        chat_template=None,
    )
    monkeypatch.setitem(blends.PRESETS, "t-nocol", no_col)
    blends._sample_preset("t-nocol", 1, 0, 100, True, {}, detect=False)
    assert hub_calls[2][1]["detect_code"] is False
    blends._sample_preset("t-nocol", 1, 0, 100, False, {}, detect=True)
    assert hub_calls[3][1]["detect_code"] is False
    blends._sample_preset("t-nocol", 1, 0, 100, True, {}, detect=True)
    assert hub_calls[4][1]["detect_code"] is True

    monkeypatch.setitem(blends.BLENDS, "tiny-v8", {"t-preset": 1, "t-nocol": 1})
    monkeypatch.setitem(blends.BLEND_ALIASES, "tiny", "tiny-v8")
    seen_jsonl = []
    orig_jsonl = blends.jsonl_bytes

    def spy_jsonl(part, ascii_flag, part_labels):
        seen_jsonl.append(ascii_flag)
        return orig_jsonl(part, ascii_flag, part_labels)

    monkeypatch.setattr(blends, "jsonl_bytes", spy_jsonl)
    write_calls = []

    def spy_write(texts, out, **kwargs):
        write_calls.append((texts, out, kwargs))
        return "written"

    monkeypatch.setattr(blends, "write_corpus", spy_write)
    assert blends.build_blend("tiny", tmp_path / "b.jsonl") == "written"
    assert seen_jsonl == [False, False]
    kw = write_calls[0][2]
    assert kw["ascii"] is False
    assert kw["dataset"] == "tiny-v8"
    assert kw["blend"] == "tiny-v8"
    assert kw["seed"] == 0
    assert kw["max_chars"] == 3000
    assert kw["docs_per_row_group"] is None
    assert kw["files"] == "org/ds,org/ds2"
    assert kw["license"] == "org/ds: not stated; org/ds2: not stated"
    assert len(kw["components"]) == 2
    assert kw["components"][0].ascii is False
    assert sum(c.documents for c in kw["components"]) == 2
    assert hub_calls[-2][1]["documents"] == 250

    write_calls.clear()
    blends.build_blend("tiny", tmp_path / "b2.jsonl", ascii=True)
    assert write_calls[0][2]["components"][0].ascii is True


def test_registry_query_exact_sql_source_like_search_and_label(tmp_path, monkeypatch):
    import openinterpretability.core.project as project_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(project_mod, "site_url", lambda: "https://example.com/X///")
    assert registry_query.default_source() == f"https://example.com/X/{registry_query.LATEST}"

    assert registry_query._like(r"a\b_c%d") == r"%a\\b\_c\%d%"

    sql, params = registry_query.build_query(
        model="m",
        layer=2,
        kind="mlp_neuron_pole",
        status="VERIFIED",
        text="cat",
        token=" def",
        all_records=False,
        limit=registry_query.MAX_LIMIT,
    )
    casts = {"reviewed_at": "VARCHAR", "balanced_accuracy": "DOUBLE"}
    selected = ", ".join(
        f"CAST({c} AS {casts[c]})" if c in casts else c for c in registry_query.COLUMNS
    )
    expected_sql = (
        f"SELECT {selected} FROM read_parquet(?) WHERE "
        "model_name = ? AND layer = ? AND kind = ? AND unit_status = ? "
        "AND explanation ILIKE ? ESCAPE '\\' "
        "AND list_contains(activating_tokens, ?) AND is_latest "
        "ORDER BY model_name, layer, neuron_idx, head_idx, pole, reviewed_at DESC LIMIT ?"
    )
    assert sql == expected_sql
    assert params == [
        "m",
        2,
        "mlp_neuron_pole",
        "VERIFIED",
        "%cat%",
        " def",
        registry_query.MAX_LIMIT,
    ]

    import duckdb

    class BadCon:
        def execute(self, _sql, _params=None):
            return SimpleNamespace(fetchall=lambda: [(1, 2)])

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda: BadCon())
    with pytest.raises(ValueError):
        registry_query.search(source="x.parquet")

    assert registry_query.unit_label({"layer": 1, "neuron_idx": 2, "pole": "positive"}) == "L1/N2+"
    assert registry_query.unit_label({"layer": 1, "neuron_idx": 2, "pole": None}) == "L1/N2"


def test_evidence_branch_git_blob_push_load_upload_and_publish(tmp_path, monkeypatch):
    run_calls = []

    def fake_run(cmd, **kwargs):
        run_calls.append((cmd, kwargs))
        return SimpleNamespace(stdout=b"ok\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert evidence_branch._git("status", env={"EXTRA_K": "v"}) == b"ok\n"
    assert run_calls[0][0] == ["git", "status"]
    assert run_calls[0][1]["env"]["EXTRA_K"] == "v"

    monkeypatch.undo()
    default_store = tmp_path / "default-store"
    custom_store = tmp_path / "custom-store"
    monkeypatch.setattr(evidence, "store_dir", lambda: default_store)
    get_calls = []
    monkeypatch.setattr(
        evidence, "get", lambda sha, store: get_calls.append((sha, store)) or b"payload"
    )
    git_calls = []

    def fake_git(*args, env=None, data=None):
        git_calls.append((args, env, data))
        if args[0] == "hash-object":
            return b"oid123\n"
        if args[0] == "write-tree":
            return b"tree123\n"
        if args[0] == "commit-tree":
            return b"commit123\n"
        if args[0] == "ls-remote":
            return b"oldhead refs/heads/evidence/b\n"
        if args[0] == "ls-tree":
            return b"100644 blob b1\ta\tb.json\n"
        if args[0] == "cat-file":
            return b"hello"
        if args[0] == "for-each-ref":
            return b"refs/evidence/b1\n"
        return b""

    monkeypatch.setattr(evidence_branch, "_git", fake_git)
    sha1 = evidence.sha256(b"hello")
    assert evidence_branch.blob_commit([sha1]) == "commit123"
    assert get_calls == [(sha1, None)]  # get reads the default store itself
    update_env = git_calls[1][1]
    assert set(update_env.keys()) == {"GIT_INDEX_FILE"}
    assert Path(update_env["GIT_INDEX_FILE"]).name == "index"
    assert git_calls[3][0] == ("commit-tree", "tree123", "-m", "Evidence blobs (issue #3254)")

    get_calls.clear()
    evidence_branch.blob_commit([sha1], root=custom_store)
    assert get_calls == [(sha1, custom_store)]

    git_calls.clear()
    assert evidence_branch.remote_head("evidence/b") == "oldhead"
    assert git_calls[0][0] == ("ls-remote", "--heads", "origin", "refs/heads/evidence/b")

    git_calls.clear()
    monkeypatch.setattr(evidence_branch, "load_branch", lambda _old: [])
    monkeypatch.setattr(evidence_branch, "blob_commit", lambda _shas, _root, _tensors: "c1")
    evidence_branch.push("b", [sha1], remote="upstream")
    assert ("ls-remote", "--heads", "upstream", "refs/heads/evidence/b") in [
        c[0] for c in git_calls
    ]
    assert ("fetch", "--quiet", "upstream", "refs/heads/evidence/b") in [c[0] for c in git_calls]

    git_calls.clear()
    evidence_branch.fetch_branches("upstream")
    assert git_calls[0][0] == (
        "fetch",
        "--quiet",
        "--force",
        "upstream",
        "refs/heads/evidence/*:refs/evidence/*",
    )

    monkeypatch.undo()
    monkeypatch.setattr(evidence_branch, "_git", fake_git)
    with pytest.raises(evidence.EvidenceMissing) as exc:
        evidence_branch.load_branch("ref1")
    assert "ref1:a\tb.json has the wrong hash" in str(exc.value)

    sha_a = "ab" + "0" * 62
    sha_b = "ab" + "1" * 62
    api_calls = []

    class FakeApi:
        def __init__(self, exists=True):
            self.exists = exists

        def repo_exists(self, repo_id, repo_type=None):
            api_calls.append(("exists", repo_id, repo_type))
            return self.exists

        def create_repo(self, repo_id, repo_type=None, private=None):
            api_calls.append(("create", repo_id, repo_type, private))

        def list_repo_files(self, repo_id, repo_type=None):
            api_calls.append(("list", repo_id, repo_type))
            return [f"ab/{sha_b}.bin"]

        def upload_folder(self, **kwargs):
            api_calls.append(("upload", kwargs))

    monkeypatch.setattr(evidence, "store_dir", lambda: default_store)
    monkeypatch.setattr(evidence, "blob_name", lambda sha: f"deep/{sha[:2]}/{sha}.json")
    get_calls.clear()
    monkeypatch.setattr(
        evidence, "get", lambda sha, store: get_calls.append((sha, store)) or b"bytes"
    )
    assert evidence_branch.upload([sha_a, sha_b], root=None, api=FakeApi(True)) == 2
    assert get_calls == [(sha_a, None), (sha_b, None)]  # get reads the default store itself
    assert api_calls[0] == ("exists", evidence.EVIDENCE_REPO, "dataset")
    up_kw = api_calls[1][1]
    assert up_kw["repo_id"] == evidence.EVIDENCE_REPO
    assert up_kw["repo_type"] == "dataset"
    assert up_kw["commit_message"] == "2 evidence blobs (issue #3254)"

    get_calls.clear()
    assert evidence_branch.upload([sha_a], root=custom_store, api=FakeApi(True)) == 1
    assert get_calls == [(sha_a, custom_store)]

    api_calls.clear()
    git_calls.clear()
    monkeypatch.setattr(evidence_branch, "record_refs", lambda _p: {sha_a, sha_b})
    load_calls = []

    def spy_load(ref, root=None, only=None):
        load_calls.append((ref, root, only))
        return [sha_a]

    upload_calls = []

    def spy_upload(shas, root=None, api=None, tensors=()):
        upload_calls.append((shas, root, api))
        return len(shas)

    monkeypatch.setattr(evidence_branch, "load_branch", spy_load)
    monkeypatch.setattr(evidence_branch, "upload", spy_upload)
    api = FakeApi(True)
    res = evidence_branch.publish_missing([], root=custom_store, api=api)
    assert res == (1, [])
    assert api_calls == [
        ("exists", evidence.EVIDENCE_REPO, "dataset"),
        ("list", evidence.EVIDENCE_REPO, "dataset"),
    ]
    assert git_calls[0][0] == ("for-each-ref", "--format=%(refname)", evidence_branch.LOCAL_REFS)
    assert load_calls == [("refs/evidence/b1", custom_store, {sha_a})]
    assert upload_calls == [([sha_a], custom_store, api)]


def test_explain_share_entries_files_landed_body_and_share(tmp_path, monkeypatch):
    assert explain_share.local_entries(None) == []
    run = ExplainRun(
        share_before=0.1,
        share_after=0.5,
        local=["slug1 VERIFIED  a b", "slug2 REJECTED d/e.json"],
        stopped="target",
    )
    entries = explain_share.local_entries(run)
    assert entries == [
        ("slug1", "VERIFIED", Path(" a b")),
        ("slug2", "REJECTED", Path("d/e.json")),
    ]

    here = os.getcwd()
    try:
        os.chdir(tmp_path)
        p1 = Path("nested/u1/20261120T000000Z.json")
        p2 = Path("nested/u2/20261120T000000Z.json")
        p1.parent.mkdir(parents=True)
        p2.parent.mkdir(parents=True)
        p1.write_text("{}")
        p2.write_text("{}")
        sig1 = Path("nested/u1/20261120T000000Z.json.sig")
        sig1.write_text("sig")
        run_files = ExplainRun(
            share_before=0.1,
            share_after=0.5,
            local=[f"s1 VERIFIED {p1}", f"s2 VERIFIED {p2}"],
            stopped="target",
        )
        sf = explain_share.share_files(run_files)
        assert sf == [p1, sig1, p2]
        assert sf[1].name == "20261120T000000Z.json.sig"

        Path("nested/u2/20261121T000000Z.json").write_text("{}")
        Path("nested/u2/20261122T000000Z.json").write_text("{}")
        since = explain_share.landed_since([sig1, p1, p2])
        assert since == [
            "nested/u2: 20261121T000000Z.json, 20261122T000000Z.json "
            "landed after 20261120T000000Z.json"
        ]

        rec = ExplanationRecord(
            model_name="m",
            prompt="hello",
            position=-1,
            answer=" world",
            written=datetime(2026, 11, 20, tzinfo=UTC),
            prompt_coverage=0.5,
            random_coverage=0.1,
            explained_share=0.5,
            blocked_share=0.0,
            package_version="0.6.4",
            units=[
                ExplainedUnit(
                    unit="L0/N1+", kind="pole", share=0.5, attribution=1.0, status="VERIFIED"
                )
            ],
            run=run_files,
        )
        import openinterpretability.cli.runs.cli_loop as cli_loop_mod
        import openinterpretability.explain.running.explain_land as land_mod
        import openinterpretability.loops.experiment_loop as exp_loop_mod

        monkeypatch.setattr(land_mod, "pr_body", lambda _r: "PR_BODY")
        body = explain_share._share_body(rec, sf, since)
        assert body == "\n".join(
            [
                "PR_BODY",
                "",
                "Shared from an `explain --local` run (#5827): 2 experiment record(s).",
                f"- `{p1.as_posix()}`",
                f"- `{p2.as_posix()}`",
                "",
                "**Landed since.** These units gained a record on main after the local "
                "one, because a local run claims nothing:",
                f"- {since[0]}",
            ]
        )

        rec_file = tmp_path / "rec.json"
        rec_file.write_text(rec.model_dump_json())
        wt = tmp_path / "wt"
        wt.mkdir()
        target_rel = explain_share.record_path(DEFAULT_WIKI_DIR, rec)
        (wt / target_rel.parent).mkdir(parents=True)

        sh_cmds, oi_cmds = [], []
        monkeypatch.setattr(cli_loop_mod, "loop_worktree", lambda: (wt, wt))
        monkeypatch.setattr(exp_loop_mod, "reset", lambda: None)
        monkeypatch.setattr(exp_loop_mod, "sh", lambda cmd: sh_cmds.append(cmd))
        monkeypatch.setattr(exp_loop_mod, "openinterpretability", lambda cmd: oi_cmds.append(cmd))
        monkeypatch.setattr(exp_loop_mod, "pr_url", lambda: "https://pr/1")
        monkeypatch.setattr(exp_loop_mod, "land", lambda _u: True)
        monkeypatch.setattr(land_mod, "branch_name", lambda _r: "br1")

        url, merged = explain_share.share(rec_file)
        assert (url, merged) == ("https://pr/1", True)
        title = f"Explanation: m · {rec.prompt_id} (shared from a local run)"
        assert sh_cmds[:4] == [
            ["git", "switch", "--quiet", "-c", "br1-share"],
            ["git", "add", str(DEFAULT_WIKI_DIR)],
            ["git", "commit", "--quiet", "-m", title],
            ["git", "push", "--quiet", "-u", "origin", "HEAD"],
        ]
        assert sh_cmds[4][:5] == ["gh", "pr", "create", "--title", title]
        assert sh_cmds[4][5] == "--body"
        assert oi_cmds == [["wiki"], ["check", "--base-ref", "origin/main"]]
        written = (wt / target_rel).read_text()
        assert written == explain_share._shared(rec).model_dump_json(indent=1) + "\n"
    finally:
        os.chdir(here)
