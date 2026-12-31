"""Unit tests for experiment_loop and explanation_targets (Part 9 Batch 1)."""

from __future__ import annotations

import builtins
import contextlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from openinterpretability.core.paths import DEFAULT_WIKI_DIR, draws_dir, stops_dir
from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops import experiment_loop_helpers as helpers
from openinterpretability.planning import explanation_targets as et
from openinterpretability.planning.planner import Candidate, Plan


def test_experiment_loop_helpers_commands_and_loop(tmp_path, monkeypatch):
    # Result.line(): merged=True vs merged=False exact text.
    assert el.Result("s", "VERIFIED", "https://pr/1", merged=True).line() == (
        "RESULT: s VERIFIED https://pr/1 merged"
    )
    assert el.Result("s", "VERIFIED", "https://pr/1", merged=False).line() == (
        "RESULT: s VERIFIED https://pr/1 open"
    )

    # sh(): timeout truncates args[:3]; failure uses last line or "no output".
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("cmd", 1)),
    )
    with pytest.raises(el.LoopError, match=r"^`a b c` timed out$"):
        el.sh(["a", "b", "c", "d"], timeout=1)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="line1\nline2\n"),
    )
    with pytest.raises(el.LoopError, match=r"^`a b c` failed: line2$"):
        el.sh(["a", "b", "c", "d"])

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="   "),
    )
    with pytest.raises(el.LoopError, match=r"^`a b c` failed: no output$"):
        el.sh(["a", "b", "c", "d"])
    monkeypatch.undo()

    # openinterpretability(): forwards prog_name and standalone_mode=False.
    import openinterpretability.cli as cli_mod

    main_calls = []
    monkeypatch.setattr(
        cli_mod.cli,
        "main",
        lambda **kw: main_calls.append(kw),
    )
    el.openinterpretability(["wiki"])
    assert main_calls == [
        {"args": ["wiki"], "prog_name": "open-interpretability", "standalone_mode": False}
    ]
    monkeypatch.undo()

    # reset, pr_url, new_files, post, delete_branch, land: exact sh() arguments.
    monkeypatch.setattr(helpers, "HEAD_WAIT_SECONDS", 0)  # undo() dropped conftest's (#11406)
    sh_calls = []

    def spy_sh(args, check=True, timeout=None):
        sh_calls.append((list(args), check))
        if args[:2] == ["git", "worktree"]:
            return "branch refs/heads/experiment/keep\n"
        if args[:2] == ["git", "for-each-ref"]:
            return "experiment/drop experiment/keep\n"
        if args[:3] == ["git", "rev-parse", "--abbrev-ref"]:
            return "experiment/cur"
        if args[:3] == ["gh", "pr", "view"] and "--json" in args and "state,isDraft,files" in args:
            return json.dumps(
                {
                    "state": "OPEN",
                    "isDraft": False,
                    "files": [{"path": "outside.py"}],
                }
            )
        if args[:3] == ["gh", "repo", "view"]:
            return "READ"
        return "https://pr/9"

    monkeypatch.setattr(el, "fetch_main_or_raise", lambda *_a: None)
    monkeypatch.setattr(el, "sh", spy_sh)
    el.reset()
    assert (["git", "checkout", "--quiet", "--force", "--detach", "origin/main"], True) in sh_calls
    assert (["git", "clean", "-fdq"], True) in sh_calls
    assert (["git", "worktree", "list", "--porcelain"], True) in sh_calls
    assert (
        ["git", "for-each-ref", "--format=%(refname:short)", "refs/heads/experiment/"],
        True,
    ) in sh_calls
    assert (["git", "branch", "-D", "experiment/drop"], True) in sh_calls

    sh_calls.clear()
    assert el.pr_url() == "https://pr/9"
    assert sh_calls == [(["gh", "pr", "view", "--json", "url", "-q", ".url"], True)]

    sh_calls.clear()
    el.new_files(Path("wiki/x"))
    assert sh_calls == [(["git", "ls-files", "--others", "--exclude-standard", "wiki/x"], True)]

    sh_calls.clear()
    el.delete_branch()
    assert sh_calls == [
        (["git", "rev-parse", "--abbrev-ref", "HEAD"], True),
        (["git", "push", "--quiet", "origin", "--delete", "experiment/cur"], False),
    ]

    # post(): checks base-ref, verdict_of, git add/commit/push, and gh pr ready.
    sh_calls.clear()
    oi_calls, vo_calls = [], []
    monkeypatch.setattr(el, "openinterpretability", oi_calls.append)
    monkeypatch.setattr(
        el, "verdict_of", lambda k, key: vo_calls.append((k, key)) or ("VERIFIED", "msg1")
    )
    assert el.post("explore", "k1") == "VERIFIED"
    assert oi_calls == [["wiki"], ["check", "--base-ref", "origin/main"], ["evidence", "push"]]
    assert vo_calls == [("explore", "k1")]
    assert sh_calls == [
        (["git", "add", str(DEFAULT_WIKI_DIR)], True),
        (["git", "commit", "--quiet", "-m", "msg1"], True),
        (["git", "push", "--quiet"], True),
        (["gh", "pr", "ready"], True),
    ]
    sh_calls.clear()  # an until-verified turn leaves the PR a draft (#9892)
    assert el.post("explore", "k1", ready=False) == "VERIFIED"
    assert ["gh", "pr", "ready"] not in [args for args, _ in sh_calls] and sh_calls

    # land(): exact gh commands, comment body with "; " join + ".", and say() message.
    sh_calls.clear()
    said_msgs = []
    monkeypatch.setattr(el, "say", said_msgs.append)
    assert el.land("https://pr/9") is False
    assert (
        ["gh", "pr", "view", "https://pr/9", "--json", "state,isDraft,files"],
        True,
    ) in sh_calls
    assert (
        ["gh", "repo", "view", "--json", "viewerPermission", "-q", ".viewerPermission"],
        True,
    ) in sh_calls
    comment_cmd = [c for c, _ in sh_calls if c[:3] == ["gh", "pr", "comment"]][0]
    expected_reasons = el.merge_blockers(
        {"state": "OPEN", "isDraft": False, "files": [{"path": "outside.py"}]},
        "READ",
    )
    assert len(expected_reasons) >= 2
    expected_joined = "; ".join(expected_reasons)
    assert comment_cmd == [
        "gh",
        "pr",
        "comment",
        "https://pr/9",
        "--body",
        f"Left for a maintainer: {expected_joined}.",
    ]
    assert said_msgs == [f"left for a maintainer: {expected_joined}"]
    monkeypatch.undo()

    # merge_blockers(): missing "files" key defaults to [].
    assert el.merge_blockers({}, "ADMIN") == []

    # verdict_of(): exact LoopError messages and stops_dir check.
    with pytest.raises(el.LoopError, match=r"^the draw's steps wrote no circuit record$"):
        el.verdict_of("circuit", "k", new=lambda _p: [])
    with pytest.raises(el.LoopError, match=r"^the draw's steps wrote no explanation$"):
        el.verdict_of("explanation", "k", new=lambda _p: [])
    with pytest.raises(el.LoopError, match=r"^the draw's steps wrote no record$"):
        el.verdict_of("explore", "k", new=lambda _p: [])
    stops_seen = []

    def only_stops(prefix):
        stops_seen.append(prefix)
        return [Path("s.json")] if prefix == stops_dir(DEFAULT_WIKI_DIR) else []

    assert el.verdict_of("explore", "k", new=only_stops) == ("STOPPED", "Explore k (STOPPED)")
    assert stops_dir(DEFAULT_WIKI_DIR) in stops_seen and draws_dir(DEFAULT_WIKI_DIR) in stops_seen

    # draw(): forwards DEFAULT_WIKI_DIR, epsilon, and claims().
    pn_calls = []
    cand = Candidate(
        kind="explore",
        model="m/a",
        slug="m/a/L0/N0-positive",
        weight=1.0,
        rationale="r",
        commands=[],
    )
    plan_ok = Plan(seed=7, choice=cand, candidates=[cand], explored=True)
    opts = el.Options(proposer="p", reviewer="r", epsilon=0.25)
    got_p = el.draw(
        opts,
        lambda wd, epsilon=None, claims=None, lock=None, runnable=None: (
            pn_calls.append((wd, epsilon, claims)) or plan_ok
        ),
        lambda: {"c1"},
    )
    assert got_p is plan_ok and pn_calls == [(DEFAULT_WIKI_DIR, 0.25, {"c1"})]

    # iteration(): tests draw_slug(choice), corpus default/custom, steps args, run_work, decide,
    # more_turns, gh pr close on error, and merged forwarding.
    it_calls = []
    pending_fake = SimpleNamespace(
        applied=contextlib.nullcontext,
        keep=lambda: it_calls.append("keep"),
    )
    opts_it = el.Options(
        proposer="prop",
        reviewer="rev",
        corpus=None,
        until_verified=0.5,
        max_turns=3,
        pending=pending_fake,
    )
    monkeypatch.setattr(el, "reset", lambda: None)
    monkeypatch.setattr(el, "draw", lambda *_a, **_k: plan_ok)
    monkeypatch.setattr(
        el, "draw_slug", lambda c: it_calls.append(("slug", c)) or "m/a/L0/N0-positive"
    )
    monkeypatch.setattr(
        el,
        "steps",
        lambda p, corp, prop, rev, *, weekly_corpus=False: (
            it_calls.append(("steps", p, corp, prop, rev, weekly_corpus))
            or [
                SimpleNamespace(commands=[]),
                SimpleNamespace(title="w", commands=[]),
                SimpleNamespace(commands=[]),
            ]
        ),
    )
    monkeypatch.setattr(el, "pr_url", lambda: "https://pr/1")
    monkeypatch.setattr(el, "say", lambda _s: None)
    monkeypatch.setattr(
        el,
        "run_work",
        lambda w, k, key, run=None, ready=True: (
            it_calls.append(("work", w, k, key, ready)) or "NEEDS_REVISION"
        ),
    )
    monkeypatch.setattr(
        el,
        "decide",
        lambda seed, uv: it_calls.append(("decide", seed, uv)) or True,
    )
    monkeypatch.setattr(
        el,
        "more_turns",
        lambda o, k, sl, st, url=None: it_calls.append(("more", k, sl, st)) or "VERIFIED",
    )
    monkeypatch.setattr(el, "land", lambda _u: True)

    res_it = el.iteration(opts_it, None, None)
    assert res_it == el.Result("m/a/L0/N0-positive", "VERIFIED", "https://pr/1", True)
    assert ("slug", cand) in it_calls
    assert ("steps", plan_ok, "corpus.jsonl", "prop", "rev", True) in it_calls
    assert any(x[0] == "work" and x[2] == "explore" for x in it_calls if isinstance(x, tuple))
    assert [x[4] for x in it_calls if x[0] == "work"] == [False]  # ready once, by land (#9892)
    assert ("decide", 7, 0.5) in it_calls
    assert ("more", "explore", "m/a/L0/N0-positive", "NEEDS_REVISION") in it_calls

    # iteration() with custom corpus and failure -> gh pr close with check=False and exact flags.
    it_calls.clear()
    close_calls = []
    opts_err = el.Options(proposer="p", reviewer="r", corpus="custom.jsonl", pending=pending_fake)
    monkeypatch.setattr(
        el, "run_work", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("bad"))
    )
    monkeypatch.setattr(
        el, "sh", lambda args, check=True: close_calls.append((list(args), check)) or ""
    )
    monkeypatch.setattr(el, "delete_branch", lambda: None)
    with pytest.raises(RuntimeError, match="bad"):
        el.iteration(opts_err, None, None)
    assert ("steps", plan_ok, "custom.jsonl", "p", "r", False) in it_calls
    assert close_calls == [
        (
            [
                "gh",
                "pr",
                "close",
                "https://pr/1",
                "--comment",
                "Abandoned by `open-interpretability loop`: bad",
            ],
            False,
        )
    ]
    monkeypatch.undo()

    # more_turns(): next_turn args, None branch say(), non-None branch corpus/steps/run_work/say().
    mt_calls, mt_said = [], []
    monkeypatch.setattr(el, "say", mt_said.append)
    monkeypatch.setattr(
        el,
        "next_turn",
        lambda sl, wd: mt_calls.append(("nt", sl, wd)) or None,
    )
    assert (
        el.more_turns(
            el.Options(proposer="p", reviewer="r", max_turns=3), "explore", "s/1", "NEEDS_REVISION"
        )
        == "NEEDS_REVISION"
    )
    assert mt_calls == [("nt", "s/1", DEFAULT_WIKI_DIR)]
    assert mt_said == ["no superseding follow-up for s/1: the draw ends at turn 1"]

    mt_calls.clear()
    mt_said.clear()
    cand_rev = Candidate(
        kind="revise", model="m/a", slug="s/1", weight=1.0, rationale="r", commands=[]
    )
    plan_rev = Plan(seed=1, choice=cand_rev, candidates=[cand_rev], explored=False)
    monkeypatch.setattr(el, "next_turn", lambda sl, wd: plan_rev)
    monkeypatch.setattr(
        el,
        "steps",
        lambda p, corp, prop, rev, *, weekly_corpus=False: (
            mt_calls.append(("steps", p, corp, prop, rev, weekly_corpus)) or ["C", "W1", "P"]
        ),
    )
    monkeypatch.setattr(
        el,
        "run_work",
        lambda w, k, key, run=None, ready=True: mt_calls.append(("work", w, k, key)) or "VERIFIED",
    )
    assert (
        el.more_turns(
            el.Options(proposer="prop", reviewer="rev", corpus=None, max_turns=3),
            "explore",
            "m/a/L0/N0-positive",
            "NEEDS_REVISION",
        )
        == "VERIFIED"
    )
    assert mt_said == ["turn 2/3: revise after NEEDS_REVISION"]
    assert ("steps", plan_rev, "corpus.jsonl", "prop", "rev", True) in mt_calls
    assert ("work", ["W1"], "revise", "m-a-L0-N0-positive") in mt_calls

    mt_calls.clear()
    assert (
        el.more_turns(
            el.Options(proposer="prop", reviewer="rev", corpus="my.jsonl", max_turns=3),
            "explore",
            "m/a/L0/N0-positive",
            "NEEDS_REVISION",
        )
        == "VERIFIED"
    )
    assert ("steps", plan_rev, "my.jsonl", "prop", "rev", False) in mt_calls
    monkeypatch.undo()

    # run_steps(): step numbering starts at 1 (not 0).
    rs_said = []
    monkeypatch.setattr(el, "say", rs_said.append)
    monkeypatch.setattr(el, "run_command", lambda _c: None)
    el.run_steps([SimpleNamespace(title="T1", commands=[])])
    assert rs_said == ["step 1/1: T1"]
    monkeypatch.undo()

    # is_rate_limit(): matches lowercase rate-limit word and class name (type(seen).__name__).
    class QuotaError(Exception):
        pass

    assert el.is_rate_limit(QuotaError("plain")) is True
    assert el.is_rate_limit(RuntimeError("ordinary")) is False

    # stop_file(): default path ends with "stop" (lowercase).
    monkeypatch.delenv("OPENINTERPRETABILITY_STOP_FILE", raising=False)
    assert el.stop_file().name == "stop"

    # Loop._one(), _failed(), _wait_while_paused(): stamp, UTC, log dir, prints.
    import openinterpretability.core.pause as pause_mod

    prints = []
    orig_print = builtins.print

    def spy_print(*a, **kw):
        prints.append((a, kw))
        return orig_print(*a, **kw)

    monkeypatch.setattr(builtins, "print", spy_print)
    nested_logs = tmp_path / "l1" / "l2"
    loop = el.Loop(
        options=el.Options(proposer="p", reviewer="r"), log_dir=nested_logs, max_failures=2
    )
    loop.failures, loop.backoffs = 1, 1

    def ok_iter(*_a):
        sys.stderr.write("STDERR-CAPTURED\n")
        return el.Result("s/1", "VERIFIED", "https://pr/1", True)

    tz_seen = []

    class SpyDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            tz_seen.append(tz)
            return super().now(tz)

    orig_dt_mod = sys.modules["datetime"]
    monkeypatch.setitem(sys.modules, "datetime", SimpleNamespace(UTC=UTC, datetime=SpyDateTime))
    monkeypatch.setattr(el, "iteration", ok_iter)
    try:
        assert loop._one() is None
    finally:
        monkeypatch.setitem(sys.modules, "datetime", orig_dt_mod)
    assert tz_seen == [UTC]
    assert loop.done == 1 and loop.failures == 0 and loop.backoffs == 0
    log_files = list(nested_logs.glob("*.log"))
    assert len(log_files) == 1
    assert (
        len(log_files[0].stem) == 16
        and log_files[0].stem[8] == "T"
        and log_files[0].stem.endswith("Z")
    )
    assert "STDERR-CAPTURED" in log_files[0].read_text()
    assert prints[-1] == (("RESULT: s/1 VERIFIED https://pr/1 merged",), {"flush": True})

    # Finished branch in _one(): sets self.finished, prints with flush=True, returns 0.
    monkeypatch.setattr(el, "iteration", lambda *_a: (_ for _ in ()).throw(el.Finished("all done")))
    assert loop._one() == 0
    assert loop.finished == "all done"
    assert prints[-1] == (("RESULT: none finished: all done",), {"flush": True})

    # _one() passes log path to _failed(); _failed() skips unstart without nothing_ran.
    unstart_calls = []
    loop.plan_next = SimpleNamespace(unstart=unstart_calls.append)
    monkeypatch.setattr(el, "iteration", lambda *_a: (_ for _ in ()).throw(RuntimeError("boom")))
    assert loop._one() is None
    assert unstart_calls == []
    assert str(nested_logs) in prints[-1][0][0]
    assert loop._failed(RuntimeError("boom2"), nested_logs / "x.log") == 1

    # _wait_while_paused(): prints paused.describe() once with flush=True.
    prints.clear()
    pause_seq = iter(
        [
            SimpleNamespace(describe=lambda: "PAUSED-MSG"),
            SimpleNamespace(describe=lambda: "PAUSED-MSG"),
            None,
        ]
    )
    monkeypatch.setattr(pause_mod, "read", lambda: next(pause_seq))
    loop.sleep = lambda _s: None
    monkeypatch.setenv("OPENINTERPRETABILITY_STOP_FILE", str(tmp_path / "no_stop"))
    loop._wait_while_paused()
    assert prints == [(("PAUSED-MSG",), {"flush": True})]
    monkeypatch.undo()


def test_explanation_targets_meters_status_gain_and_draws(tmp_path, monkeypatch):
    import openinterpretability.explain as explain_mod
    import openinterpretability.explain.explain_coverage as ec_mod
    import openinterpretability.explain.explain_groups as eg_mod
    import openinterpretability.planning.planner as planner_mod
    import openinterpretability.planning.planner_superpositions as ps_mod

    # explained_now & _group_status: verifies wiki_dir & model forwarding and default "unstudied".
    rl_calls, cl_calls = [], []
    monkeypatch.setattr(
        explain_mod,
        "registry_labels",
        lambda wd, m: rl_calls.append((wd, m)) or {"m--a/L0/N1-positive": ("VERIFIED", "e")},
    )
    monkeypatch.setattr(
        eg_mod,
        "circuit_labels",
        lambda wd, m: cl_calls.append((wd, m)) or {},
    )
    g_sup = SimpleNamespace(kind="superposition", slug="m--a/L0/S1", units=[(0, 1, "positive")])
    g_cir = SimpleNamespace(kind="circuit", slug="m--a/C1", units=[(0, 2, "positive")])
    assert et._group_status(g_sup, {}, {}) == "unstudied"
    assert et._group_status(g_cir, {}, {}) == "unstudied"

    order = [((0, 1, "positive"), 1.0, "VERIFIED", True)]
    done = et.explained_now("m/a", order, [g_sup], tmp_path)
    assert rl_calls == [(tmp_path, "m/a")] and cl_calls == [(tmp_path, "m/a")]
    assert (0, 1, "positive") in done
    monkeypatch.undo()

    # ShareMeter: forwards wiki_dir and handles zero total safely.
    en_calls = []
    monkeypatch.setattr(
        et,
        "explained_now",
        lambda m, o, g, wd: en_calls.append((m, o, g, wd)) or {(0, 1, "positive")},
    )
    sm = et.ShareMeter("m/a", order, [g_sup], tmp_path)
    assert sm() == 1.0 and en_calls[-1] == ("m/a", order, [g_sup], tmp_path)
    sm_zero = et.ShareMeter("m/a", [], [], tmp_path)
    assert sm_zero() == 0.0

    # CoverageMeter: forwards all args to explained_now and prompt_coverage, checks None coverage,
    # empty random_draws default 0.0, and strict coverage > best.
    pc_calls = []
    pc_ret = [{"coverage": 0.5, "random_draws": []}]
    monkeypatch.setattr(
        ec_mod,
        "prompt_coverage",
        lambda runner, prompt, means, token, pos, ord_arg, draws=None, minimal=True: (
            pc_calls.append((runner, prompt, means, token, pos, ord_arg, draws, minimal))
            or pc_ret[0]
        ),
    )
    cm = et.CoverageMeter(
        model="m/a",
        order=[((0, 1, "positive"), 1.0, "VERIFIED", False)],
        groups=[g_sup],
        wiki_dir=tmp_path,
        runner="RUN",
        prompt="P",
        means="MEANS",
        token=7,
        position=3,
        draws=12,
    )
    assert cm() == 0.5
    assert en_calls[-1] == ("m/a", cm.order, [g_sup], tmp_path)
    assert pc_calls[-1] == (
        "RUN",
        "P",
        "MEANS",
        7,
        3,
        [((0, 1, "positive"), 1.0, "VERIFIED", True)],
        12,
        False,
    )
    pc_ret[0] = {"coverage": None, "random_draws": [0.1]}
    assert cm() == 0.0
    pc_ret[0] = {"coverage": 0.4, "random_draws": [0.4]}
    assert cm() == 0.0
    monkeypatch.undo()

    # expected_gain: multiplies -gain * chance(slug, state) (not divides, passes state not None).
    odds_calls = []
    odds = SimpleNamespace(
        chance=lambda sl, st: odds_calls.append((sl, st)) or 0.5,
    )
    t1 = et.Target(
        slug="m--a/L0/N1-positive",
        label="L0/N1+",
        model="m/a",
        layer=0,
        audit="open-interpretability audit --model m/a --layer 0 --neuron 1",
        gain=2.0,
    )
    assert et.expected_gain(odds, t1, "STATE") == -1.0
    assert odds_calls == [("m--a/L0/N1-positive", "STATE")]

    # TargetedDraws: _rejoin, _pick, _say_start, and _choice branches.
    rejoin_said = []
    monkeypatch.setattr(el, "say", rejoin_said.append)
    td = et.TargetedDraws(
        targets=[t1],
        reviewer="rev-m",
        done={t1.slug: "VERIFIED"},
        limit=0,
        window=64,
    )
    td._rejoin({t1.slug: SimpleNamespace(standing=("VERIFIED",))})
    assert t1.slug in td.done and rejoin_said == []
    td._rejoin({t1.slug: SimpleNamespace(standing=("REJECTED",))})
    assert t1.slug not in td.done and rejoin_said == ["L0/N1+ lost VERIFIED: a target again"]

    # _say_start: limit=0 uses len(targets), limit=5 uses limit.
    rejoin_said.clear()
    td.started, td.attempts[t1.slug] = 1, 2
    td._say_start(t1)
    assert rejoin_said[-1] == "experiment 1/1: L0/N1+, attempt 2"
    td.limit = 5
    td._say_start(t1)
    assert rejoin_said[-1] == "experiment 1/5: L0/N1+, attempt 2"

    # _pick: claimed first target continues to second target (kills continue -> break).
    t2 = et.Target(
        slug="m--a/L0/N2-positive",
        label="L0/N2+",
        model="m/a",
        layer=0,
        audit="open-interpretability audit --model m/a --layer 0 --neuron 2",
        gain=1.0,
    )
    td_pick = et.TargetedDraws(targets=[t1, t2], reviewer="rev-m")
    picked = td_pick._pick(
        {}, set(), {planner_mod.claim_key(t1.slug)}, (), datetime.now(UTC), set()
    )
    assert picked is not None and picked[0].slug == t2.slug

    # _choice(): unstudied neuron, superposition candidate, and own-review skip.
    c_unst = td_pick._choice(t1, None, set(), (), datetime.now(UTC))
    assert c_unst.kind == "explore" and c_unst.model == "m/a" and c_unst.weight == 0.0
    assert c_unst.rationale == (
        "a unit that the answer chose, unstudied: its audit records selection attribution"
    )
    assert c_unst.skills == planner_mod.SKILLS["explore"] and c_unst.layer == 0

    sup_calls = []
    t_sup = et.Target(
        slug="m--a/L0/S1",
        label="L0/S1",
        model="m/a",
        layer=0,
        audit="",
        definition={"id": 1},
    )
    monkeypatch.setattr(
        ps_mod,
        "definition_identifier",
        lambda d: sup_calls.append(("def", d)) or "IDENT_SUP",
    )
    monkeypatch.setattr(
        ps_mod,
        "default_definitions",
        lambda m: sup_calls.append(("defs", m)) or "DEFS_DIR",
    )
    monkeypatch.setattr(
        ps_mod,
        "_candidate",
        lambda ident, defn, defs_dir, win: (
            sup_calls.append(("cand", ident, defn, defs_dir, win)) or "CAND_SUP"
        ),
    )
    td_sup = et.TargetedDraws(targets=[t_sup], reviewer="rev-m", window=128)
    assert td_sup._choice(t_sup, None, set(), (), datetime.now(UTC)) == "CAND_SUP"
    assert ("def", {"id": 1}) in sup_calls
    assert ("cand", "IDENT_SUP", {"id": 1}, "DEFS_DIR", 128) in sup_calls

    cf_calls, prop_calls = [], []
    c_own = Candidate(
        kind="independent_review",
        model="m/a",
        slug=t1.slug,
        weight=2.0,
        rationale="r1",
        commands=[],
        record="own.json",
    )
    c_next = Candidate(
        kind="revise",
        model="m/a",
        slug=t1.slug,
        weight=1.0,
        rationale="r2",
        commands=[],
        record="other.json",
    )
    monkeypatch.setattr(
        planner_mod,
        "candidates_for",
        lambda st, slugs, cl, now: cf_calls.append(st) or [c_own, c_next],
    )
    monkeypatch.setattr(
        el,
        "proposer_of",
        lambda rec: prop_calls.append(rec) or ("rev-m" if rec == "own.json" else "other-m"),
    )
    chosen = td_pick._choice(t1, "UNIT_STATE", set(), (), datetime.now(UTC))
    assert chosen is c_next and cf_calls == ["UNIT_STATE"] and prop_calls == ["own.json"]
    monkeypatch.undo()
