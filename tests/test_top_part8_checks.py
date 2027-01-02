"""Unit tests for openinterpretability.checking.checks (Part 8 Batch 2)."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from openinterpretability.builder.archive.wiki import archive_path
from openinterpretability.checking import checks
from openinterpretability.checking.signing import SignatureError, SignatureOutsideWindow
from openinterpretability.core.analysis.draws import (
    ChosenStop,
    UnauditableDraw,
    draw_path,
    stop_path,
)
from openinterpretability.core.identifiers import HeadIdentifier
from openinterpretability.core.paths import experiments_dir
from openinterpretability.core.records.ledger import DrawEntry, ledger_path
from openinterpretability.core.schemas import ExperimentProvenance


def test_checks_registry_branch_scope_links_legacy_records_draws_ledger_stops(
    tmp_path, record, monkeypatch
):
    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir()

    # check_registry: forwards (wiki_dir, report, scope) and allowed_signers_text(..., base_ref).
    calls = []
    f_change = wiki_dir / "experiments" / "a.json"
    monkeypatch.setattr(checks, "_branch_changes", lambda _w, _b: [("A", f_change)])
    for fn_name in (
        "_check_no_links",
        "_check_records",
        "_check_pages",
        "_check_draws",
        "_check_stops",
        "_check_ledger",
        "check_circuits",
        "check_answers",
        "check_explanations",
    ):
        monkeypatch.setattr(
            checks,
            fn_name,
            lambda w, r, sc=None, _n=fn_name: calls.append((_n, w, r, sc)),
        )
    monkeypatch.setattr(checks, "check_errata", lambda *a: None)
    monkeypatch.setattr(checks, "_check_write_once", lambda *a: None)
    monkeypatch.setattr(
        checks,
        "allowed_signers_text",
        lambda path, ref=None: calls.append(("signers", path, ref)) or "",
    )
    monkeypatch.setattr(checks, "_check_new_signatures", lambda *a: None)
    monkeypatch.setattr(checks, "_check_agent_names", lambda *a: None)
    monkeypatch.setattr(checks, "_check_model_fields", lambda *a: None)

    rep_reg = checks.check_registry(
        wiki_dir,
        base_ref="origin/main",
        legacy_audits_dir=tmp_path / "no_audits",
        allowed_signers=tmp_path / "signers",
    )
    expected_scope = {f_change}
    for fn_name in (
        "_check_no_links",
        "_check_stops",
        "_check_ledger",
        "check_circuits",
        "check_answers",
        "check_explanations",
    ):
        assert (fn_name, wiki_dir, rep_reg, expected_scope) in calls
    assert ("signers", tmp_path / "signers", "origin/main") in calls
    monkeypatch.undo()

    # _branch_changes: exact git args and partition (not rpartition) on multi-tab line.
    git_calls = []

    def fake_git(*args):
        git_calls.append(args)
        if args[0] == "merge-base":
            return "BASE123\n"
        if args[0] == "diff":
            return "A\tdir/a\tb.json\n"
        return "wiki/new.json\n"

    monkeypatch.setattr(checks, "_git", fake_git)
    bc = checks._branch_changes(wiki_dir, "origin/main")
    assert git_calls == [
        ("merge-base", "origin/main", "HEAD"),
        ("diff", "--name-status", "--no-renames", "BASE123"),
        ("ls-files", "--others", "--exclude-standard", "--", str(wiki_dir)),
    ]
    assert bc == [("A", Path("dir/a\tb.json")), ("A", Path("wiki/new.json"))]
    monkeypatch.undo()

    # _git: asserts subprocess.run gets lowercase "git" and returns decoded stdout.
    sub_calls = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: sub_calls.append((cmd, kw)) or SimpleNamespace(stdout=b"ok\n"),
    )
    assert checks._git("status") == "ok\n"
    assert sub_calls == [(["git", "status"], {"check": True, "capture_output": True})]
    monkeypatch.undo()

    # _scope: excludes status == "D" (exact uppercase D).
    sc = checks._scope([("D", wiki_dir / "del.json"), ("A", wiki_dir / "add.json")], wiki_dir)
    assert sc == {wiki_dir / "add.json"}

    # _check_no_links: respects scope and reports exact message.
    target_f = tmp_path / "t.txt"
    target_f.write_text("x")
    l1, l2 = wiki_dir / "l1.link", wiki_dir / "l2.link"
    l1.symlink_to(target_f)
    l2.symlink_to(target_f)
    rep_l = checks.CheckReport()
    checks._check_no_links(wiki_dir, rep_l, {l1})
    assert [(p.path, p.message) for p in rep_l.problems] == [
        (l1, "wiki files must be regular files, not symbolic links")
    ]
    l1.unlink()
    l2.unlink()

    # _check_legacy: only *.json files reported with exact message.
    aud = tmp_path / "audits"
    aud.mkdir()
    (aud / "old.json").write_text("{}")
    (aud / "notes.txt").write_text("hi")
    rep_leg = checks.CheckReport()
    checks._check_legacy(aud, rep_leg)
    assert [(p.path, p.message) for p in rep_leg.problems] == [
        (
            aud / "old.json",
            "audits/ is retired; experiments live in wiki/experiments/. Run "
            "`open-interpretability wiki --import-dir audits`, then delete audits/",
        )
    ]

    # _check_records: 2 invalid (continue not break), 2 no-verdict (continue not break),
    # missing page exact message, front matter mismatch + exact lowercase .md path.
    exp_root = experiments_dir(wiki_dir)
    exp_root.mkdir(parents=True)
    bad1, bad2 = exp_root / "01_bad.json", exp_root / "02_bad.json"
    bad1.write_text("{bad")
    bad2.write_text("{bad")
    nv1, nv2 = exp_root / "03_nv.json", exp_root / "04_nv.json"
    rec_nv = record.model_copy(update={"verdict": None})
    nv1.write_text(rec_nv.model_dump_json())
    nv2.write_text(rec_nv.model_dump_json())
    rec_ok_path = archive_path(wiki_dir, record)
    rec_ok_path.parent.mkdir(parents=True, exist_ok=True)
    rec_ok_path.write_text(record.model_dump_json())

    rep_r = checks.CheckReport()
    checks._check_records(wiki_dir, rep_r)
    msgs_r = {(p.path, p.message) for p in rep_r.problems}
    assert (bad1, "invalid experiment record") in msgs_r
    assert (bad2, "invalid experiment record") in msgs_r
    assert (
        nv1,
        "experiment record has no verdict; run `open-interpretability verify` first",
    ) in msgs_r
    assert (
        nv2,
        "experiment record has no verdict; run `open-interpretability verify` first",
    ) in msgs_r
    assert (
        rec_ok_path,
        "experiment record has no page; run `open-interpretability wiki`",
    ) in msgs_r

    # Add page with wrong front matter to verify exact .md suffix case & meta.get(key) in message.
    page_ok = rec_ok_path.with_suffix(".md")
    page_ok.write_text('---\nstatus: "WRONG"\n---\nbody\n')
    rep_fm = checks.CheckReport()
    checks._check_records(wiki_dir, rep_fm, {rec_ok_path})
    fm_probs = [p for p in rep_fm.problems if "front matter status=" in p.message]
    assert len(fm_probs) == 1
    assert fm_probs[0].path.name.endswith(".md")
    assert fm_probs[0].message == "front matter status='WRONG' but record has 'VERIFIED'"

    # _check_draws: 2 draws (invalid first kills continue->break, non-random exact msg, += 1).
    prov_chosen = ExperimentProvenance(
        corpus="c",
        corpus_sha256="a" * 64,
        n_snippets=1,
        tokens_scanned=10,
        selection="manual",
        dtype="float32",
        harness_version="0.6.4",
    )
    prov_rand = prov_chosen.model_copy(update={"selection": "random"})
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    draw_bad_sel = UnauditableDraw(
        identifier=record.submission.identifier,
        outcome="dead",
        provenance=prov_chosen,
        timestamp=t0,
    )
    d_path = draw_path(wiki_dir, draw_bad_sel)
    d_path.parent.mkdir(parents=True, exist_ok=True)
    d_invalid = d_path.parent / "00_bad.json"
    d_invalid.write_text("{bad")
    d_path.write_text(draw_bad_sel.model_dump_json())
    rep_d = checks.CheckReport()
    checks._check_draws(wiki_dir, rep_d)
    assert rep_d.draws == 2
    assert (d_invalid, "invalid draw record") in [(p.path, p.message) for p in rep_d.problems]
    assert (d_path, "only random draws are recorded") in [
        (p.path, p.message) for p in rep_d.problems
    ]

    # _check_ledger: scope filtering, 2 entries (+= 1, invalid first kills continue->break).
    entry = DrawEntry(timestamp=t0, seed=1, kind="explore", model="m/a")
    l_path = ledger_path(wiki_dir, entry)
    l_path.parent.mkdir(parents=True, exist_ok=True)
    l_bad = l_path.parent / "00_bad.json"
    l_bad.write_text("{bad")
    l_path.write_text(entry.model_dump_json())
    rep_l_sc = checks.CheckReport()
    checks._check_ledger(wiki_dir, rep_l_sc, {l_path})
    assert rep_l_sc.ledger == 1 and rep_l_sc.problems == []
    rep_l_all = checks.CheckReport()
    checks._check_ledger(wiki_dir, rep_l_all)
    assert rep_l_all.ledger == 2
    assert [(p.path, p.message) for p in rep_l_all.problems] == [(l_bad, "invalid ledger entry")]

    # _check_stops: scope filtering, 2 stops (invalid first), random msg, missing page + .md suffix.
    stop_rand = ChosenStop(
        identifier=record.submission.identifier,
        outcome="dead",
        provenance=prov_rand,
        timestamp=t0,
    )
    s_path = stop_path(wiki_dir, stop_rand)
    s_path.parent.mkdir(parents=True, exist_ok=True)
    s_bad = s_path.parent / "00_bad.json"
    s_bad.write_text("{bad")
    s_path.write_text(stop_rand.model_dump_json())
    rep_s_sc = checks.CheckReport()
    checks._check_stops(wiki_dir, rep_s_sc, {s_path})
    assert rep_s_sc.stops == 1

    seen_exists_suffixes = []
    orig_exists = Path.exists

    def spy_exists(self):
        seen_exists_suffixes.append(self.suffix)
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", spy_exists)
    rep_s_all = checks.CheckReport()
    checks._check_stops(wiki_dir, rep_s_all)
    monkeypatch.undo()
    assert rep_s_all.stops == 2
    assert ".md" in seen_exists_suffixes and ".MD" not in seen_exists_suffixes
    s_msgs = [(p.path, p.message) for p in rep_s_all.problems]
    assert (s_bad, "invalid stop record") in s_msgs
    assert (s_path, "a random draw belongs in wiki/draws/") in s_msgs
    assert (s_path, "stop record has no page") in s_msgs


def test_checks_supersedes_pages_agents_model_fields_write_once_sigs_and_changed(
    tmp_path, record, monkeypatch
):
    wiki_dir = tmp_path / "wiki"
    exp_root = experiments_dir(wiki_dir)
    exp_root.mkdir(parents=True)

    # _check_supersedes: revises == path.stem must fail (kills >= -> >).
    rec_self = record.model_copy(
        update={
            "submission": record.submission.model_copy(update={"supersedes": "20260101T000000Z"})
        }
    )
    rep_sup = checks.CheckReport()
    checks._check_supersedes(exp_root / "20260101T000000Z.json", rec_self, rep_sup)
    assert len(rep_sup.problems) == 1
    assert "not an earlier experiment" in rep_sup.problems[0].message

    # _check_pages: README.md skipped (continue not break), bad front matter (ValueError & empty),
    # missing .json exact lowercase suffix, orphan .json.sig respects scope.
    (exp_root / "README.md").write_text("# index\n")
    p_bad_fm = exp_root / "z_orphan.md"
    p_bad_fm.write_text("---\n: bad: [yaml\n---\n")
    p_empty_fm = exp_root / "z_empty.md"
    p_empty_fm.write_text("no front matter\n")
    sig1 = exp_root / "a.json.sig"
    sig2 = exp_root / "b.json.sig"
    sig1.write_text("sig")
    sig2.write_text("sig")

    seen_suffixes = []
    orig_exists = Path.exists

    def spy_exists(self):
        seen_suffixes.append(self.suffix)
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", spy_exists)
    rep_p = checks.CheckReport()
    checks._check_pages(wiki_dir, rep_p, {exp_root / "README.md", p_bad_fm, p_empty_fm, sig1})
    monkeypatch.undo()
    assert rep_p.pages == 2
    assert ".json" in seen_suffixes and ".JSON" not in seen_suffixes
    p_msgs = [(p.path, p.message) for p in rep_p.problems]
    assert (p_bad_fm, "experiment page has no valid front matter") in p_msgs
    assert (p_empty_fm, "experiment page has no valid front matter") in p_msgs
    assert (p_bad_fm, "missing experiment record z_orphan.json") in p_msgs
    assert (sig1, "signature for a missing record a.json") in p_msgs
    assert all(p.path != sig2 for p in rep_p.problems)

    # _agent_names: verdict=None and verdict with explanation_scores.judge_model.
    rec_nv = record.model_copy(update={"verdict": None})
    assert checks._agent_names(rec_nv) == {
        "submitting_agent_model": record.submission.submitting_agent_model,
        "reviewer_agent_model": None,
        "judge_model": None,
    }
    rec_with_judge = record.model_copy(
        update={
            "verdict": record.verdict.model_copy(
                update={
                    "explanation_scores": SimpleNamespace(judge_model="judge-m"),
                }
            )
        }
    )
    assert checks._agent_names(rec_with_judge)["judge_model"] == "judge-m"

    # _check_agent_names & _check_model_fields: invalid record first (kills continue->break),
    # head record checks model_n_heads required (kills is_head = None / XX / UPPER).
    bad_rec = exp_root / "bad.json"
    bad_rec.write_text("{bad")
    bad_agent = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={"submitting_agent_model": "bad/unqualified name with spaces"}
            )
        }
    )
    p_agent = exp_root / "agent.json"
    p_agent.write_text(bad_agent.model_dump_json())
    monkeypatch.setattr(checks, "spelling_problem", lambda m: "bad name" if "spaces" in m else None)
    rep_an = checks.CheckReport()
    checks._check_agent_names([bad_rec, p_agent], rep_an)
    monkeypatch.undo()
    assert any(p.path == p_agent for p in rep_an.problems)

    head_rec = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={
                    "identifier": HeadIdentifier(model_name="m/a", layer=0, head_idx=1),
                    "model_num_layers": 2,
                    "model_mlp_width": 8,
                    "model_n_heads": None,
                }
            )
        }
    )
    head_dir = exp_root / "head_sub"
    head_dir.mkdir()
    p_head = head_dir / "head.json"
    p_head.write_text(
        json.dumps(
            {
                "submission": {
                    "model_num_layers": 2,
                    "model_mlp_width": 8,
                    "model_n_heads": None,
                }
            }
        )
    )
    monkeypatch.setattr(
        checks,
        "_load",
        lambda p: head_rec if p == p_head else None,
    )
    rep_mf = checks.CheckReport()
    checks._check_model_fields([bad_rec, p_head], rep_mf)
    monkeypatch.undo()
    assert any(p.path == p_head and "model_n_heads is null" in p.message for p in rep_mf.problems)

    # _check_write_once: exercises every continue->break and every exact error message.
    outside = tmp_path / "outside.json"
    rec_json = wiki_dir / "experiments" / "r.json"
    rec_sig = wiki_dir / "experiments" / "r.json.sig"
    readme = wiki_dir / "experiments" / "README.md"
    misc_txt = wiki_dir / "experiments" / "note.txt"
    del_md = wiki_dir / "experiments" / "del.md"
    mod_md = wiki_dir / "experiments" / "mod.md"
    mod_md.write_text(f"changed head\n{checks.DISCUSSION_HEADING}\nnotes\n")
    monkeypatch.setattr(
        checks, "_git", lambda *_a: f"original head\n{checks.DISCUSSION_HEADING}\nnotes\n"
    )
    rep_wo = checks.CheckReport()
    checks._check_write_once(
        wiki_dir,
        "origin/main",
        [
            ("M", outside),
            ("M", rec_json),
            ("M", rec_sig),
            ("A", readme),
            ("A", misc_txt),
            ("D", del_md),
            ("M", mod_md),
        ],
        rep_wo,
    )
    monkeypatch.undo()
    wo_msgs = [(p.path, p.message) for p in rep_wo.problems]
    assert (rec_json, "archived experiment records are write-once") in wo_msgs
    assert (rec_sig, "record signatures are write-once") in wo_msgs
    assert (
        readme,
        "generated wiki indexes are not committed; `git rm --cached` it",
    ) in wo_msgs
    assert (
        del_md,
        "experiment pages are write-once and must not be deleted; this branch deletes a file"
        " that origin/main has. If the deletion is not intended, restore the file:"
        f" `git checkout origin/main -- {del_md.as_posix()}`",
    ) in wo_msgs
    assert (
        mod_md,
        "experiment pages are write-once; only the Discussion section may be edited",
    ) in wo_msgs

    # _check_new_signatures: M non-sig, A non-sig, A orphan sig, A outside-window sig, A bad sig.
    rec_a = exp_root / "sig_a.json"
    rec_a.write_text("{}")
    sig_a = exp_root / "sig_a.json.sig"
    sig_a.write_text("s")
    rec_b = exp_root / "sig_b.json"
    rec_b.write_text("{}")
    sig_b = exp_root / "sig_b.json.sig"
    sig_b.write_text("s")
    sig_orphan = exp_root / "orphan.json.sig"
    sig_orphan.write_text("s")
    non_sig = exp_root / "plain.txt"
    non_sig.write_text("x")

    verified_paths = []

    def fake_verify(path, _allowed):
        verified_paths.append(path)
        if path == rec_a:
            raise SignatureOutsideWindow("old key", None)
        raise SignatureError("bad sig")

    monkeypatch.setattr(checks, "verify_record", fake_verify)
    rep_sig = checks.CheckReport()
    checks._check_new_signatures(
        [
            ("M", sig_a),
            ("A", non_sig),
            ("A", sig_orphan),
            ("A", sig_a),
            ("A", sig_b),
        ],
        "signers",
        rep_sig,
    )
    monkeypatch.undo()
    assert verified_paths == [rec_a, rec_b]
    assert [(p.path, p.message) for p in rep_sig.problems] == [(sig_b, "bad sig")]

    # changed_records: exact git diff flags and reproducible dirs.
    cr_calls = []
    monkeypatch.setattr(
        checks, "_git", lambda *a: cr_calls.append(a) or "wiki/experiments/x.json\nwiki/x.md\n"
    )
    got_cr = checks.changed_records(wiki_dir, "origin/main")
    assert got_cr == [Path("wiki/experiments/x.json")]
    assert cr_calls[0][:6] == (
        "diff",
        "--name-only",
        "--no-renames",
        "--diff-filter=AMT",
        "origin/main...HEAD",
        "--",
    )
    assert len(cr_calls[0]) > 6
