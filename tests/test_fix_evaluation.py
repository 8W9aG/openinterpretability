"""Tests for evaluation-mode fixing (#5238)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.fix import eval_run as er
from openinterpretability.fix import evaluation as ev
from openinterpretability.patches.schema import Op, Patch
from openinterpretability.patches.store import PatchStore
from tests.test_interference import _runner


@pytest.fixture
def runner():
    r = _runner(0)
    for p in r.model.parameters():
        p.requires_grad_(False)
    return r


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _steer_patch(
    base: str, op_id: str, value: float, width: int = 8, target: str = "blocks.0.mlp.hook_out"
) -> Patch:
    # Zero-mean alternating vector survives final LayerNorm cleanly.
    vec = [value if i % 2 == 0 else -value for i in range(width)]
    op = Op(
        op_id=op_id,
        type="steer",
        targets=[target],
        params={"vector": vec},
    )
    return Patch(base=base, ops=[op], message={"op_id": op_id}).sealed()


def test_load_evaluation_parses_metadata_proxies_and_errors(tmp_path):
    p = tmp_path / "eval.jsonl"
    p.write_text(
        "\n"
        + json.dumps({"table": "metadata", "scorer": "logprob"})
        + "\n"
        + json.dumps(
            {
                "id": "q1",
                "prompt": "a b",
                "answer": " c",
                "wrong": " d",
                "route": ["L0-N1"],
                "direct_answer": False,
                "subject_enriched": False,
                "answer_in_logit_lens": False,
                "traffic": 0.25,
                "proxies": [
                    {"prompt": "p1", "answer": " c", "route": ["L0-N1"], "kind": "failure"},
                    {"prompt": "hn1", "answer": " d", "route": ["L0-N1"], "kind": "hard_negative"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    items, scorer = ev.load_evaluation(p)
    assert scorer == "logprob"
    assert len(items) == 1
    assert items[0].item_id == "q1"
    assert items[0].traffic == 0.25
    assert len(items[0].proxies) == 2
    assert items[0].proxies[1].kind == "hard_negative"

    bad_scorer = _write_jsonl(
        tmp_path / "bad.jsonl",
        [{"table": "metadata", "scorer": "bogus"}, {"prompt": "a", "answer": " b"}],
    )
    with pytest.raises(ValueError, match="unknown scorer"):
        ev.load_evaluation(bad_scorer)

    empty = _write_jsonl(tmp_path / "empty.jsonl", [{"table": "metadata", "scorer": "exact_match"}])
    with pytest.raises(ValueError, match="has no items"):
        ev.load_evaluation(empty)


def _prompt_tokens(runner) -> tuple[str, str, str]:
    """Return a prompt, a char that encodes to its top token, and a char for another token."""
    for prompt in ("a b", "c d", "e f", "g h"):
        logits = ev.last_logits(runner.model, runner.tokenizer, [prompt])[0]
        top_id = int(logits.argmax().item())
        by_id = {ev.token(runner.tokenizer, c): c for c in "abcdefghijklmno"}
        if top_id in by_id:
            other_id = next(i for i in by_id if i != top_id)
            return prompt, by_id[top_id], by_id[other_id]
    raise AssertionError("no prompt had a round-trippable top token")


def test_score_item_and_score_evaluation_all_scorers(runner):
    prompt, top_tok, other_tok = _prompt_tokens(runner)

    right_item = ev.EvalItem("r1", prompt, top_tok, wrong=other_tok)
    wrong_item = ev.EvalItem("w1", prompt, other_tok, wrong=top_tok)

    for scorer in ("exact_match", "logprob"):
        sr = ev.score_item(runner.model, runner.tokenizer, right_item, scorer)
        sw = ev.score_item(runner.model, runner.tokenizer, wrong_item, scorer)
        assert sr.right is True
        assert sw.right is False
        assert isinstance(sr.borderline, bool)

    # free_decode compares decoded greedy output against answer text
    top_id = ev.token(runner.tokenizer, top_tok)
    dec_right = ev.EvalItem("fd1", prompt, runner.tokenizer.decode([top_id]))
    dec_wrong = ev.EvalItem("fd2", prompt, "zzz")
    seen_special: list[bool | None] = []
    orig_encode = runner.tokenizer.encode

    def spy_encode(text, add_special_tokens=True):
        seen_special.append(add_special_tokens)
        return orig_encode(text, add_special_tokens=add_special_tokens)

    runner.tokenizer.encode = spy_encode
    try:
        sr_fd = ev.score_item(runner.model, runner.tokenizer, dec_right, "free_decode")
        assert sr_fd.right is True
        assert sr_fd.predicted == runner.tokenizer.decode([top_id])
        assert all(flag is False for flag in seen_special)
        assert (
            ev.score_item(runner.model, runner.tokenizer, dec_wrong, "free_decode").right is False
        )
        # Empty target still decodes exactly 1 token (kills max(1, len) -> max(0|2, len))
        empty_pred, empty_right = ev._free_decode(
            runner.model, runner.tokenizer, ev.EvalItem("fd0", prompt, "")
        )
        assert len(empty_pred) == 1 and empty_right is False
    finally:
        runner.tokenizer.encode = orig_encode

    # logprob without explicit wrong token falls back to max competitor
    no_wrong = ev.EvalItem("r2", prompt, top_tok)
    assert ev.score_item(runner.model, runner.tokenizer, no_wrong, "logprob").right is True

    with pytest.raises(ValueError, match="unknown scorer"):
        ev.score_item(runner.model, runner.tokenizer, right_item, "nope")

    summary = ev.score_evaluation(
        runner.model, runner.tokenizer, [right_item, wrong_item], "exact_match"
    )
    assert summary["n"] == 2
    assert summary["right"] == ["r1"]
    assert summary["wrong"] == ["w1"]
    assert summary["accuracy"] == 0.5
    assert len(summary["ci95"]) == 2
    assert summary["ci95"][0] < 0.5 < summary["ci95"][1]

    empty_summary = ev.score_evaluation(runner.model, runner.tokenizer, [], "exact_match")
    assert empty_summary["accuracy"] == 0.0
    assert empty_summary["ci95"] == [0.0, 0.0]


def test_route_overlap_null_classification_and_grouping():
    assert ev.route_overlap(("L0-N1", "L1-H2"), ("L1-H2",)) == 0.5
    assert ev.route_overlap((), ("L0-N1",)) == 0.0
    assert ev.calibrate_overlap_null([("L0-N1",)]) == 0.0

    # Four disjoint routes across a pool of 16 units -> low random null
    routes = [
        ("U0", "U1", "U2", "U3"),
        ("U4", "U5", "U6", "U7"),
        ("U8", "U9", "U10", "U11"),
        ("U12", "U13", "U14", "U15"),
    ]
    null_cut = ev.calibrate_overlap_null(routes, seed=0)
    assert 0.0 <= null_cut < 1.0

    # Classification branches
    assert ev.classify_family([ev.EvalItem("1", "p", "a")]) == "unclassified"
    assert ev.classify_family([ev.EvalItem("1", "p", "a", direct_answer=False)]) == "knowledge"
    assert (
        ev.classify_family([ev.EvalItem("1", "p", "a", direct_answer=True, route=("L0-N1",))])
        == "reasoning"
    )
    both_item = ev.EvalItem("1", "p", "a", direct_answer=False, answer_in_logit_lens=True)
    assert ev.classify_family([both_item]) == "both"
    assert (
        ev.classify_family([ev.EvalItem("1", "p", "a", direct_answer=True, subject_enriched=False)])
        == "reasoning"
    )
    assert (
        ev.classify_family([ev.EvalItem("1", "p", "a", answer_in_logit_lens=False)])
        == "unclassified"
    )

    # Empty grouping
    assert ev.group_families([]) == ([], 0.0)
    assert ev.group_families([], threshold=0.4) == ([], 0.4)

    # Two families + one proxy-promoted singleton + one overfit singleton
    f1_a = ev.EvalItem(
        "f1a",
        "p1",
        "a",
        route=("A0", "A1", "A2"),
        traffic=0.9,
        direct_answer=False,
        proxies=(
            ev.ProxyItem("px1", "a", route=("A0", "A1", "A2")),
            ev.ProxyItem("px2", "a", route=("A0", "A1")),
            ev.ProxyItem("bad", "a", route=("Z9",)),
            ev.ProxyItem("hn", "b", route=("A0",), kind="hard_negative"),
        ),
    )
    f1_b = ev.EvalItem("f1b", "p2", "a", route=("A0", "A1", "A2"), traffic=0.9, direct_answer=False)
    s_promoted = ev.EvalItem(
        "sp",
        "p3",
        "a",
        route=("B0", "B1", "B2"),
        traffic=0.2,
        direct_answer=True,
        proxies=(ev.ProxyItem("pb1", "a", route=("B0", "B1", "B2")),),
    )
    s_overfit = ev.EvalItem("so", "p4", "a", route=("C0", "C1", "C2"), traffic=0.5)

    families, cut = ev.group_families([f1_a, f1_b, s_promoted, s_overfit], threshold=0.4)
    assert cut == 0.4
    assert len(families) == 3
    # Ordered by lowest traffic first: 0.2 -> 0.5 -> 0.9
    assert [f.traffic for f in families] == [0.2, 0.5, 0.9]
    assert families[0].singleton is True and families[0].overfit is False
    assert families[1].singleton is True and families[1].overfit is True
    assert families[2].singleton is False and families[2].overfit is False
    assert len(families[2].fit_proxies) == 1
    assert len(families[2].heldout_proxies) == 1
    assert len(families[2].hard_negatives) == 1


def test_hidden_cosine_check_detects_opposite_edits(runner):
    width = runner.model.config.hidden_size
    base = "tiny@main"
    # Tiny perturbation on the final layer stays locally linear across platforms.
    p_pos = _steer_patch(base, "pos", 0.001, width, target="blocks.1.mlp.hook_out")
    p_neg = _steer_patch(base, "neg", -0.001, width, target="blocks.1.mlp.hook_out")
    p_zero = _steer_patch(base, "zero", 0.0, width, target="blocks.1.mlp.hook_out")

    pos_ops = [(f"{p_pos.id}:pos", p_pos.ops[0])]
    neg_ops = [(f"{p_neg.id}:neg", p_neg.ops[0])]
    zero_ops = [(f"{p_zero.id}:zero", p_zero.ops[0])]

    assert ev.hidden_cosine_check(runner.model, runner.tokenizer, [], pos_ops, neg_ops) == {
        "cosine": 0.0,
        "null_p05": 0.0,
        "conflict": False,
    }
    assert (
        ev.hidden_cosine_check(runner.model, runner.tokenizer, ["a b"], zero_ops, pos_ops)[
            "conflict"
        ]
        is False
    )

    opp = ev.hidden_cosine_check(runner.model, runner.tokenizer, ["a b"], pos_ops, neg_ops, seed=0)
    assert opp["cosine"] < -0.5
    assert opp["conflict"] is True

    same = ev.hidden_cosine_check(runner.model, runner.tokenizer, ["a b"], pos_ops, pos_ops, seed=0)
    assert same["cosine"] > 0.9
    assert same["conflict"] is False


def test_check_plateau_rules():
    assert ev.check_plateau([])["reason"] == "no_rounds"
    assert (
        ev.check_plateau([{"generalisation": 0.5, "fixed_items": 0.5, "heldout_proxies": 0.5}])[
            "reason"
        ]
        == "improving"
    )
    # Improving on generalisation resets stale counter
    improving = [
        {"generalisation": 0.4, "fixed_items": 0.4, "heldout_proxies": 0.4},
        {"generalisation": 0.6, "fixed_items": 0.6, "heldout_proxies": 0.6},
    ]
    res = ev.check_plateau(improving, patience=2, delta=0.01)
    assert res["stopped"] is False
    assert res["best_generalisation"] == 0.6

    # Fitting items only: fixed_items rises while heldout_proxies stays flat
    overfitting = [
        {"generalisation": 0.5, "fixed_items": 0.5, "heldout_proxies": 0.5},
        {"generalisation": 0.55, "fixed_items": 0.7, "heldout_proxies": 0.5},
    ]
    res_of = ev.check_plateau(overfitting, patience=2, delta=0.01)
    assert res_of["stopped"] is True
    assert res_of["reason"] == "fitting_items_only"
    assert res_of["fitting_items_only"] is True

    # Plateau after patience flat rounds
    flat = [
        {"generalisation": 0.5, "fixed_items": 0.5, "heldout_proxies": 0.5},
        {"generalisation": 0.5, "fixed_items": 0.5, "heldout_proxies": 0.5},
        {"generalisation": 0.5, "fixed_items": 0.5, "heldout_proxies": 0.5},
    ]
    res_p = ev.check_plateau(flat, patience=2, delta=0.01)
    assert res_p["stopped"] is True
    assert res_p["reason"] == "plateau"


def test_run_evaluation_fix_end_to_end_synthetic(runner, tmp_path):
    prompt, top_tok, wrong_tok = _prompt_tokens(runner)

    eval_file = _write_jsonl(
        tmp_path / "synthetic.jsonl",
        [
            {"table": "metadata", "scorer": "exact_match"},
            # One already-right item -> becomes retain set
            {"id": "ok1", "prompt": prompt, "answer": top_tok, "route": ["R0"]},
            # Family 1 (2 items sharing route A0..A2 + proxies)
            {
                "id": "f1a",
                "prompt": prompt,
                "answer": wrong_tok,
                "wrong": top_tok,
                "route": ["A0", "A1", "A2"],
                "direct_answer": False,
                "traffic": 0.2,
                "proxies": [
                    {
                        "prompt": prompt,
                        "answer": wrong_tok,
                        "wrong": top_tok,
                        "route": ["A0", "A1", "A2"],
                    },
                    {
                        "prompt": prompt,
                        "answer": wrong_tok,
                        "wrong": top_tok,
                        "route": ["A0", "A1", "A2"],
                    },
                ],
            },
            {
                "id": "f1b",
                "prompt": prompt,
                "answer": wrong_tok,
                "wrong": top_tok,
                "route": ["A0", "A1", "A2"],
                "direct_answer": False,
                "traffic": 0.2,
            },
            # Family 2 (2 items sharing route B0..B2 + proxy)
            {
                "id": "f2a",
                "prompt": prompt,
                "answer": wrong_tok,
                "wrong": top_tok,
                "route": ["B0", "B1", "B2"],
                "direct_answer": True,
                "answer_in_logit_lens": True,
                "traffic": 0.5,
                "proxies": [
                    {
                        "prompt": prompt,
                        "answer": wrong_tok,
                        "wrong": top_tok,
                        "route": ["B0", "B1", "B2"],
                    },
                ],
            },
            {
                "id": "f2b",
                "prompt": prompt,
                "answer": wrong_tok,
                "wrong": top_tok,
                "route": ["B0", "B1", "B2"],
                "direct_answer": True,
                "answer_in_logit_lens": True,
                "traffic": 0.5,
            },
            # Singleton with no proxies -> overfit
            {
                "id": "s1",
                "prompt": prompt,
                "answer": wrong_tok,
                "wrong": top_tok,
                "route": ["C0", "C1", "C2"],
                "traffic": 0.8,
            },
        ],
    )
    out = tmp_path / "out"
    summary = er.run_evaluation_fix(
        runner, "tiny", eval_file, out, rank=1, steps=2, patience=1, max_rounds=2, seed=0
    )
    assert (out / "baseline.json").is_file()
    assert (out / "families.json").is_file()
    assert (out / "matrix.json").is_file()
    assert (out / "summary.json").is_file()

    assert summary["baseline"]["right"] == 1
    assert summary["baseline"]["wrong"] == 5
    assert summary["families"] == 3
    assert summary["generic_families"] == 2
    assert summary["overfit_singletons"] == 1
    assert summary["merged_patch"] is not None
    assert summary["joint_patch"] is not None
    assert len(summary["rounds"]) >= 1
    assert len(summary["conflicts"]) >= 1
    assert len(summary["cosine_checks"]) == 3

    matrix = json.loads((out / "matrix.json").read_text(encoding="utf-8"))
    assert "merged" in matrix and "joint" in matrix
    assert set(matrix["merged"].keys()) == {"ok1", "f1a", "f1b", "f2a", "f2b", "s1"}

    rev = getattr(runner.model.config, "_commit_hash", None) or "main"
    store = PatchStore(out / "branches", f"tiny@{rev}")
    branches = store.branches()
    assert "merged" in branches
    assert "joint" in branches
    assert any(b.startswith("family/") for b in branches)


def test_run_evaluation_fix_all_right_and_single_family(runner, tmp_path):
    prompt, top_tok, wrong_tok = _prompt_tokens(runner)

    # All items already right -> 0 rounds
    all_right = _write_jsonl(
        tmp_path / "right.jsonl",
        [{"id": "ok1", "prompt": prompt, "answer": top_tok}],
    )
    s0 = er.run_evaluation_fix(runner, "tiny", all_right, tmp_path / "out0", steps=1, max_rounds=2)
    assert s0["families"] == 0
    assert s0["merged_patch"] is None
    assert s0["rounds"] == []

    # Single failing item (single branch -> merged points directly to that patch, stops at plateau)
    one_wrong = _write_jsonl(
        tmp_path / "one.jsonl",
        [{"id": "w1", "prompt": prompt, "answer": wrong_tok, "route": ["U0"]}],
    )
    width = runner.model.config.hidden_size
    s1 = er.run_evaluation_fix(
        runner,
        "tiny",
        one_wrong,
        tmp_path / "out1",
        patience=1,
        max_rounds=3,
        fit_fn=lambda _r, base, fam, _ret, _rk, _st: _steer_patch(base, fam.family_id, 0.0, width),
    )
    assert s1["families"] == 1
    assert s1["overfit_singletons"] == 1
    assert s1["merged_patch"] is not None
    assert s1["plateau"]["stopped"] is True
    assert s1["plateau"]["reason"] == "plateau"
    assert len(s1["rounds"]) == 2

    # Natural loop exit when max_rounds is reached before plateau
    s_one_round = er.run_evaluation_fix(
        runner,
        "tiny",
        one_wrong,
        tmp_path / "out_one_round",
        patience=2,
        max_rounds=1,
        fit_fn=lambda _r, base, fam, _ret, _rk, _st: _steer_patch(base, fam.family_id, 0.0, width),
    )
    assert len(s_one_round["rounds"]) == 1
    assert s_one_round["plateau"]["stopped"] is False

    # Direct test of empty _merge_branches
    store = PatchStore(tmp_path / "empty_store", "tiny@main")
    assert er._merge_branches(store, [], runner.model, runner.tokenizer, [], 0) == (None, [], [])


def test_cli_fix_evaluate_command(runner, tmp_path, monkeypatch):
    prompt, top_tok, _ = _prompt_tokens(runner)
    eval_file = _write_jsonl(
        tmp_path / "cli_eval.jsonl",
        [{"id": "ok1", "prompt": prompt, "answer": top_tok}],
    )
    monkeypatch.setattr(
        "openinterpretability.cli.runs.cli_fix_evaluate._load_runner", lambda *a, **k: runner
    )
    res = CliRunner().invoke(
        cli,
        ["fix", "evaluate", str(eval_file), "--out", str(tmp_path / "cli_out"), "--steps", "1"],
    )
    assert res.exit_code == 0, res.output
    assert "evaluation fix: 0 families" in res.output

    bad_file = _write_jsonl(
        tmp_path / "cli_bad.jsonl", [{"table": "metadata", "scorer": "exact_match"}]
    )
    res_bad = CliRunner().invoke(
        cli,
        ["fix", "evaluate", str(bad_file), "--out", str(tmp_path / "cli_out_bad")],
    )
    assert res_bad.exit_code != 0
    assert "has no items" in res_bad.output
