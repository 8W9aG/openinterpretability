"""Tests of the fix planner (``openinterpretability/fix/plan.py``, #13180) and arm K."""

from __future__ import annotations

import json

import pytest
import torch

from openinterpretability import explain as ex
from openinterpretability.fix import arms as fa
from openinterpretability.fix import family as ff
from openinterpretability.fix import layer as fl
from openinterpretability.fix import measures as fm
from openinterpretability.fix import plan as fp
from openinterpretability.fix import wordings as fw
from openinterpretability.interference import keep
from openinterpretability.patches.apply import applied
from openinterpretability.patches.graph import Graph
from tests.conftest import VOCAB
from tests.test_interference import _runner

LAYOUT = ff.Layout(copy_heads=((1, 0),), fact_layers=(0, 1))


@pytest.fixture(autouse=True)
def stores(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENINTERPRETABILITY_EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(keep, "WINDOW", 16)


def _params(new):
    """A new layer's tensors by the names of the ``add_layer`` op."""
    return dict(zip(("W1", "b1", "W2", "b2"), (t.detach() for t in new.parameters()), strict=True))


@pytest.fixture
def runner():
    r = _runner(0)
    for p in r.model.parameters():
        p.requires_grad_(False)
    return r


def _row(wording, first, second, right, copied, kind):
    return {
        "table": "wording",
        "wording": wording,
        "prompt": f"{first}{second} {wording[0]}",
        "first": first,
        "second": second,
        "right": right,
        "copied": copied,
        "kind": kind,
    }


@pytest.fixture
def files(tmp_path):
    """A family of 4 train, 2 held-out and 2 retain pairs, and 3 wordings of it."""
    fam = [{"table": "metadata"}]
    split = {
        ("a", "b"): "train",
        ("c", "d"): "train",
        ("e", "f"): "train",
        ("g", "h"): "train",
        ("i", "j"): "heldout",
        ("k", "l"): "heldout",
        ("m", "n"): "retain",
        ("o", "p"): "retain",
        ("q", "r"): "heldout",
    }
    for (x, y), sp in split.items():
        kind = "right_copy" if sp == "retain" or (x, y) == ("q", "r") else "wrong_copy"
        right, copied = ("y", "x") if kind == "wrong_copy" else ("q", "q")
        fam.append(
            {
                "table": "prompt",
                "prompt": f"{x}{y} o",
                "first": x,
                "second": y,
                "right": right,
                "copied": copied,
                "kind": kind,
                "split": sp,
            }
        )
    rows = [{"table": "metadata"}]
    for w in ("original", "two", "three"):
        for (x, y), sp in split.items():
            kind = "right_copy" if sp == "retain" or (x, y) == ("q", "r") else "wrong_copy"
            right, copied = ("y", "x") if kind == "wrong_copy" else ("q", "q")
            rows.append(_row(w, x, y, right, copied, kind))
    f, wd = tmp_path / "family.jsonl", tmp_path / "wordings.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in fam))
    wd.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return f, wd


def test_read_wordings_splits_by_pair(files):
    w = fw.read_wordings(*files)
    assert list(w.wrong) == ["original", "two", "three"]
    assert len(w.train_pairs) == 4 and w.retain_pairs == {("m", "n"), ("o", "p")}
    assert [i.prompt for i in w.train] == ["ab o", "cd o", "ef o", "gh o"]
    assert [r["prompt"] for r in w.right["two"]] == ["mn t", "op t", "qr t"]


def test_read_wordings_needs_original(files, tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(_row("two", "a", "b", "y", "x", "wrong_copy")) + "\n")
    with pytest.raises(ValueError, match="no 'original' wording"):
        fw.read_wordings(files[0], bad)


def test_read_wordings_wording_without_right_copies(files, tmp_path):
    extra = tmp_path / "w.jsonl"
    extra.write_text(
        files[1].read_text() + json.dumps(_row("four", "a", "b", "y", "x", "wrong_copy")) + "\n"
    )
    assert fw.read_wordings(files[0], extra).right["four"] == []


def test_fit_family_takes_the_fold_then_the_family_train(files):
    w = fw.read_wordings(*files)
    fam = fw.fit_family(w, ["two"])
    assert [i.prompt for i in fam.train] == [
        "ab t",
        "cd t",
        "ef t",
        "gh t",
        "ab o",
        "cd o",
        "ef o",
        "gh o",
    ]
    assert [i.prompt for i in fam.retain] == ["mn o", "op o", "mn t", "op t"]
    assert fam.heldout == [] and fam.right_heldout == []


def test_fit_family_skips_family_prompts_already_in_the_fold(files):
    w = fw.read_wordings(*files)
    fam = fw.fit_family(w, ["original"])
    assert [i.prompt for i in fam.train] == ["ab o", "cd o", "ef o", "gh o"]


def test_unseen_leaves_out_fitted_and_kept_pairs(files):
    w = fw.read_wordings(*files)
    wrong, right = fw.unseen(w, ["three"])
    assert [r["prompt"] for r in wrong] == ["ij t", "kl t"]
    assert [r["prompt"] for r in right] == ["qr t"]


def test_folds_split_the_other_wordings():
    names = ["original", *"abcdefghijklm"]
    a, b = fw.folds(names)
    assert len(a) == 7 and len(b) == 6 and sorted(a + b) == list("abcdefghijklm")
    assert fw.folds(names) == [a, b]
    assert fw.folds(names, seed=12) != [a, b]


def test_folds_of_the_published_wordings_are_the_pilot_s():
    names = [
        "original",
        "but",
        "while",
        "two sentences",
        "every",
        "if then",
        "everyone knows",
        "teacher",
        "unlike",
        "question",
        "list",
        "three items",
        "longer story",
        "swapped verb",
    ]
    assert fw.folds(names) == [
        ["two sentences", "everyone knows", "but", "teacher", "list", "if then", "while"],
        ["every", "longer story", "three items", "swapped verb", "question", "unlike"],
    ]


def test_gate_and_pooled_edges():
    assert not fp.gate_failed({"interference": fp.GATE_KL, "heldout_right_kept": fp.GATE_KEPT})
    assert fp.gate_failed({"interference": fp.GATE_KL + 1e-9, "heldout_right_kept": 1.0})
    assert fp.gate_failed({"interference": 0.0, "heldout_right_kept": fp.GATE_KEPT - 1e-9})
    assert fm.pooled(0.5, 1, 1.0, 3) == 0.875


def test_ladder_puts_the_new_layer_before_the_controls():
    rungs = fp.ladder(LAYOUT, layers=3, heads=2, n_heads=2)
    assert [(r.name, r.kind, r.arm) for r in rungs] == [
        ("E", "prefix", "B"),
        ("F", "closed", "memit"),
        ("F-alpha", "closed", "alphaedit"),
        ("B", "trained", "B"),
        ("C", "trained", "C"),
        ("mlp-early", "trained", "B"),
        ("heads-early", "trained", "B"),
        ("heads-all", "trained", "B"),
        ("layer", "layer", "B"),
        ("G", "written", "B"),
        ("H", "table", "B"),
        ("I", "corrector", "B"),
        ("J", "circuit", "B"),
        ("A", "trained", "A"),
        ("D", "trained", "D"),
        ("P", "trained", "B"),
    ]
    names = [r.name for r in rungs]
    assert not rungs[names.index("G")].trains and not rungs[names.index("H")].trains
    assert rungs[names.index("I")].trains and rungs[names.index("J")].trains
    layer = rungs[names.index("layer")]
    assert layer.placements == (0, 1, 2) and layer.trains
    assert not rungs[0].trains and not rungs[1].trains
    early = rungs[names.index("heads-early")].sites
    assert all(t.startswith("blocks.0.") for t, _ in early) and (1, 0) not in early
    assert (("blocks.1.attn.W_O", 0)) not in rungs[names.index("heads-all")].sites
    assert rungs[names.index("P")].placebo
    assert fp.setting(fp.Rung("layer", "layer"), 2, False) == "layer2-mu1"
    assert fp.setting(fp.Rung("layer", "layer"), 2, True) == "layer2-gated"
    assert fp.setting(fp.Rung("G", "written"), None, False) == "G"


def test_train_rung_passes_gentle_and_replicate_to_layer_and_corrector(monkeypatch, tmp_path):
    from openinterpretability.fix import gated as fg

    seen = []

    def fake_layer(runner, fam, rank, lam, steps, gentle=None, replicate=0):
        seen.append(("layer", rank, lam, steps, gentle, replicate))
        return "L"

    def fake_gated(runner, fam, windows, lam, steps, gentle=None, replicate=0):
        seen.append(("corrector", lam, steps, gentle, replicate))
        return "I"

    monkeypatch.setattr(fl, "fit_layer", fake_layer)
    monkeypatch.setattr(fg, "fit_gated", fake_gated)
    train_win = torch.ones((2, 4), dtype=torch.long)
    ctx = fp.Context("r", "m", None, LAYOUT, train_win, train_win, [], tmp_path, 7)
    fam = ff.Family([], [], [])
    assert fp.train_rung(ctx, fp.Rung("layer", "layer"), 1, fam, 3.0, 2) == "L"
    assert fp.train_rung(ctx, fp.Rung("I", "corrector"), None, fam, 3.0, 2) == "I"
    assert seen == [
        ("layer", 1, fp.LAMBDA, 7, fa.Gentle(3.0, train_win), 2),
        ("corrector", fp.LAMBDA, 7, fa.Gentle(3.0, train_win), 2),
    ]


def _fake(log):
    def fit(rung, rank, fold, mu, replicate):
        log.append((rung.name, rank, fold, mu, replicate))
        bad = rung.name == "B" and mu == fp.MU and fold == 1
        return {
            "rung": rung.name,
            "kind": rung.kind,
            "rank": rank,
            "fold": fold,
            "mu": mu,
            "replicate": replicate,
            "control": rung.control,
            "draft": f"{rung.name}{fold}",
            "generality": 0.5 + 0.1 * (rank or 0),
            "interference": 0.2 if bad else 0.01,
            "heldout_right_kept": 1.0,
        }

    return fit


def test_run_ladder_refits_only_past_the_gate_and_resumes():
    rungs = [
        fp.Rung("E", "prefix"),
        fp.Rung("B", "trained"),
        fp.Rung("layer", "layer", placements=(0,)),
    ]
    log, done = [], {}
    rows = list(fp.run_ladder(rungs, (1,), _fake(log), done, replicates=2))
    assert ("B", 1, 1, fp.REFIT_MU, 0) in log and ("B", 1, 1, fp.REFIT_MU, 1) in log
    assert ("B", 1, 0, fp.REFIT_MU, 0) not in log
    assert ("E", None, 0, fp.MU, 0) in log and ("E", None, 0, fp.MU, 1) not in log
    assert ("layer", 0, 1, fp.MU, 1) in log
    assert len(rows) == len(log) == len(done)
    again = []
    assert list(fp.run_ladder(rungs, (1,), _fake(again), done, replicates=2)) == []
    assert again == []


def test_plan_rows_gated_points_and_chosen_draft():
    rungs = [fp.Rung("B", "trained"), fp.Rung("C", "trained"), fp.Rung("A", "trained")]
    done = {}
    list(fp.run_ladder(rungs, (1,), _fake([]), done, replicates=2))
    rows = fp.plan_rows(list(done.values()))
    names = {r["setting"] for r in rows}
    assert names == {"B-r1-mu1", "B-r1-gated", "C-r1-mu1", "A-r1-mu1"}
    gated = [r for r in rows if r["setting"] == "B-r1-gated"]
    assert sorted((r["fold"], r["replicate"], r["interference"]) for r in gated) == [
        (0, 0, 0.01),
        (0, 1, 0.01),
        (1, 0, 0.01),
        (1, 1, 0.01),
    ]
    assert {r["control"] for r in rows if r["setting"] == "A-r1-mu1"} == {True}
    assert fp.chosen_draft(rows, "B-r1-gated") == "B0"
    assert fp.chosen_draft(rows, "nothing") is None


def test_chosen_draft_takes_replicate_zero():
    rows = [
        {"setting": "s", "fold": 0, "replicate": 1, "draft": "one"},
        {"setting": "s", "fold": 0, "replicate": 0, "draft": "zero"},
    ]
    assert fp.chosen_draft(rows, "s") == "zero"


def test_new_layer_starts_at_zero_and_matches_the_add_layer_op(runner, tmp_path):
    model = runner.model
    graph = Graph(model)
    new = fl.NewLayer(graph, 0, 12, 32, seed=3)
    x = torch.randint(1, VOCAB, (2, 8))
    base = model(x).logits
    with new:
        assert torch.equal(model(x).logits, base)
    with torch.no_grad():
        new.w2.normal_()
        new.b2.normal_()
    with new, torch.no_grad():
        trained = model(x).logits
    assert not torch.allclose(trained, base)
    params = {
        k: t.detach() for k, t in zip(("W1", "b1", "W2", "b2"), new.parameters(), strict=True)
    }
    fit = ff.Fit("K", {"layer": 0}, [(new.target, params)], kind="layer")
    path = tmp_path / "k.json"
    path.write_text(json.dumps(ff.draft(fit, "m@abc", ff.Family([], [], []))))
    patch, ops = ff.checked(path, model)
    assert patch.ops[0].type == "add_layer" and patch.ops[0].targets == ["blocks.0.hook_resid_post"]
    with applied(model, ops), torch.no_grad():
        assert torch.allclose(model(x).logits, trained, atol=1e-5)
    with new:
        with new.paused():
            assert torch.equal(model(x).logits, base)
        assert torch.allclose(model(x).logits, trained)
    assert torch.equal(model(x).logits, base)


def test_fit_layer_stops_once_the_fit_prompts_are_right(runner, monkeypatch):
    family = ff.Family([ff.Item("ab has", "y", "x"), ff.Item("cd has", "y", "x")], [], [])
    monkeypatch.setattr(fl, "STOP_SHARE", 0.0)
    fit = fl.fit_layer(runner, family, 1, 0.0, steps=12)
    assert fit.kind == "layer" and len(fit.losses) == fa.CHECK_EVERY
    assert fit.settings == {"lambda": 0.0, "layer": 1, "steps": fa.CHECK_EVERY}
    monkeypatch.setattr(fl, "STOP_SHARE", 1.1)
    assert len(fl.fit_layer(runner, family, 1, 0.0, steps=7).losses) == 7


def test_right_share_counts_top_tokens(runner):
    tok = runner.tokenizer
    items = [ff.Item("ab has", "y", "x"), ff.Item("cd has", "z", "x")]
    got = ff.top_tokens(runner.model, tok, [i.prompt for i in items])
    want = sum(g == ff.token(tok, i.right) for g, i in zip(got, items, strict=True)) / 2
    assert fa.right_share(runner.model, tok, items) == want
    assert fa.right_share(runner.model, tok, []) == 0.0


def test_replicates_move_the_random_streams(runner):
    family = ff.Family(
        [ff.Item(f"a{c} has", "y", "x") for c in "bcdefg"], [], [ff.Item("q has", "q", "q")]
    )
    windows = torch.randint(1, VOCAB, (20, 8))
    gentle = fa.Gentle(1.0, windows, per_step=2, retain_per_step=1)
    one = fa.fit_trained(runner, "B", family, LAYOUT, 0.1, 1, 3, gentle, replicate=0)
    same = fa.fit_trained(runner, "B", family, LAYOUT, 0.1, 1, 3, gentle, replicate=0)
    other = fa.fit_trained(runner, "B", family, LAYOUT, 0.1, 1, 3, gentle, replicate=1)
    assert one.losses == same.losses and one.losses != other.losses


def test_train_windows_take_the_second_half(tmp_path, monkeypatch, runner):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in ["aaaa", "bbbbbbbbbbb"]))
    monkeypatch.setattr(fw, "TRAIN_WINDOW", 4)
    monkeypatch.setattr(fw, "TRAIN_DOC_TOKENS", 9)
    got = fw.train_windows(runner.tokenizer, corpus, "cpu")
    b = runner.tokenizer.encode("b")[0]
    assert got.tolist() == [[b] * 4, [b] * 4]


def test_text_change_is_zero_without_a_patch_and_positive_with_one(runner):
    windows = torch.randint(1, VOCAB, (5, 8))
    assert fm.text_change(runner.model, windows, None) == 0.0
    new = fl.NewLayer(Graph(runner.model), 0, 12, 32)
    with torch.no_grad():
        new.w2.normal_()
    params = {
        k: t.detach() for k, t in zip(("W1", "b1", "W2", "b2"), new.parameters(), strict=True)
    }
    op = ff.draft(
        ff.Fit("K", {}, [(new.target, params)], kind="layer"), "m@a", ff.Family([], [], [])
    )
    from openinterpretability.patches.history import replay
    from openinterpretability.patches.schema import Patch

    patch = Patch(**op).sealed()
    ops = replay(patch.id, {patch.id: patch}.__getitem__)
    one = fm.text_change(runner.model, windows, ops, batch=2)
    assert one > 0 and fm.text_change(runner.model, windows, ops, batch=5) == pytest.approx(one)


def test_prefix_change_is_zero_for_an_empty_effect(runner):
    windows = torch.randint(1, VOCAB, (3, 8))
    assert fm.prefix_change(runner.model, runner.tokenizer, windows, "ab ") > 0
    assert fm.share_right(runner.model, runner.tokenizer, []) == 0.0


@pytest.mark.parametrize("name", ["E", "F", "B", "layer", "G", "H", "I", "J", "P"])
def test_fit_one_gives_a_full_row_for_each_kind(name, runner, files, tmp_path):
    w = fw.read_wordings(*files)
    torch.manual_seed(1)
    ctx = fp.Context(
        runner,
        "m",
        w,
        LAYOUT,
        torch.randint(1, VOCAB, (4, 8)),
        torch.randint(1, VOCAB, (20, 8)),
        [torch.randint(1, VOCAB, (2, 8))],
        tmp_path / "plan",
        2,
    )
    rung = {r.name: r for r in fp.ladder(LAYOUT, 2, 2, n_heads=2)}[name]
    rank = {"E": None, "F": 1, "layer": 1, "G": None, "H": None, "I": None, "J": None}.get(name, 1)
    row = fp.fit_one(ctx, rung, rank, 0, fp.MU, 0)
    assert row["rung"] == name and row["fold"] == 0 and row["replicate"] == 0
    assert row["n_heldout"] == 2 and row["n_unseen"] == 2 and row["n_fit"] == 8
    assert row["generality"] == fm.pooled(row["heldout"], 2, row["unseen_wordings"], 2)
    assert row["control"] == (name == "P")
    if name == "E":
        assert row["draft"] is None and row["prefix"] and row["steps"] is None
    else:
        assert (tmp_path / "plan" / "drafts").exists() and row["draft"].endswith("-mu1.json")
        assert row["prefix"] is None
    if name in ("B", "layer", "P"):
        assert row["steps"] in (1, 2)
    if name == "F":
        assert row["steps"] is None and row["interference"] >= 0


def test_closed_form_chunks_give_the_same_keys_and_one_change_per_prompt(runner, monkeypatch):
    from openinterpretability.fix import closed_form as fc

    prompts = ["ab has", "cd has", "efg has", "h has", "ij has"]
    whole = fc.keys_at(runner.model, runner.tokenizer, prompts, 0)
    monkeypatch.setattr(fc, "PROMPT_CHUNK", 2)
    assert torch.allclose(fc.keys_at(runner.model, runner.tokenizer, prompts, 0), whole, atol=1e-6)
    items = [ff.Item(p, "y", "x") for p in prompts]
    deltas = fc.target_deltas(runner.model, runner.tokenizer, items, 0, steps=2)
    assert deltas.shape == (32, 5)
    first = fc.chunk_deltas(runner.model, runner.tokenizer, items[:2], 0, steps=2)
    assert torch.allclose(deltas[:, :2], first)


def test_steps_order_ranks_and_replicates():
    rungs = [
        fp.Rung("E", "prefix"),
        fp.Rung("F", "closed"),
        fp.Rung("B", "trained"),
        fp.Rung("layer", "layer", placements=(0, 1)),
    ]
    got = [(r.name, k, f, n) for r, k, f, n in fp.steps(rungs, (1, 4), 2, 2)]
    assert got[:2] == [("E", None, 0, 0), ("E", None, 1, 0)]
    assert [k for name, k, f, n in got if name == "F" and f == 0] == [1, 4, None]
    assert len([g for g in got if g[0] == "B"]) == 2 * 2 * 2
    assert [k for name, k, f, n in got if name == "layer" and f == 0 and n == 0] == [0, 1]


def test_read_family_splits_by_kind_and_split(tmp_path):
    rows = [
        {"table": "metadata"},
        {
            "table": "prompt",
            "prompt": "t",
            "right": "a",
            "copied": "b",
            "kind": "wrong_copy",
            "split": "train",
        },
        {
            "table": "prompt",
            "prompt": "h",
            "right": "a",
            "copied": "b",
            "kind": "wrong_copy",
            "split": "heldout",
        },
        {
            "table": "prompt",
            "prompt": "r",
            "right": "c",
            "copied": "c",
            "kind": "right_copy",
            "split": "retain",
        },
        {
            "table": "prompt",
            "prompt": "s",
            "right": "c",
            "copied": "c",
            "kind": "right_copy",
            "split": "heldout",
        },
    ]
    f = tmp_path / "family.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    fam = ff.read_family(f)
    assert fam.train == [ff.Item("t", "a", "b")] and fam.heldout == [ff.Item("h", "a", "b")]
    assert fam.retain == [ff.Item("r", "c", "c")]
    assert fam.right_heldout == [ff.Item("s", "c", "c")]


@pytest.fixture
def deterministic_off(monkeypatch):
    """``fix plan`` turns on deterministic kernels for the process. Turn them off after."""
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    yield
    torch.use_deterministic_algorithms(False)


def test_fix_plan_command_end_to_end(files, tmp_path, runner, monkeypatch, deterministic_off):
    from click.testing import CliRunner

    import openinterpretability.cli as cli_module
    from openinterpretability.cli import cli

    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        "".join(json.dumps({"text": "the cat sat on a mat " * 6}) + "\n" for _ in range(4))
    )
    monkeypatch.setattr(cli_module, "_load_runner", lambda *a: runner)
    monkeypatch.setattr(fw, "TRAIN_WINDOW", 8)
    out = tmp_path / "plan"
    args = [
        "fix",
        "plan",
        "--family",
        str(files[0]),
        "--wordings",
        str(files[1]),
        "--out",
        str(out),
        "--corpus",
        str(corpus),
        "--tokens",
        "64",
        "--steps",
        "2",
        "--ranks",
        "1",
        "--rungs",
        "E,mlp-early,layer",
        "--replicates",
        "1",
        "--no-report",
        "--wiki-dir",
        str(tmp_path / "wiki"),
    ]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert torch.are_deterministic_algorithms_enabled()
    # The plan's end writes a draft fix record (#13182).
    assert "fix record:" in result.output
    records = list((tmp_path / "wiki" / "fixes").rglob("*.json"))
    assert len(records) == 1
    from openinterpretability.core.records.fix_records import FixRecord

    rec = FixRecord.model_validate_json(records[0].read_text())
    assert rec.chosen is not None and len(rec.chosen.outputs) == 3
    assert not rec.chosen.outputs[0].heldout and rec.chosen.outputs[0].prompt == "ab o"
    assert [o.prompt for o in rec.chosen.outputs if o.heldout] == ["ij o", "kl o"]
    fits = [json.loads(line) for line in (out / "fits.jsonl").read_text().splitlines()]
    assert {f["rung"] for f in fits} == {"E", "mlp-early", "layer"}
    assert {f["rank"] for f in fits if f["rung"] == "layer"} == {0, 1}
    summary = json.loads((out / "summary.json").read_text())
    assert summary["chosen"] in summary["frontier"] and "chosen_draft" in summary
    assert len(summary["chosen_outputs"]) == 3
    assert (out / "plan.jsonl").exists() and "chosen:" in result.output
    again = CliRunner().invoke(cli, [*args, "--no-record"])
    assert again.exit_code == 0 and "FIT" not in again.output
    assert "fix record:" not in again.output
    assert len((out / "fits.jsonl").read_text().splitlines()) == len(fits)


def test_chosen_prefix_and_patched_outputs(runner, files, tmp_path, monkeypatch):
    rows = [
        {"setting": "E", "fold": 1, "replicate": 0, "prefix": "wrong"},
        {"setting": "E", "fold": 0, "replicate": 1, "prefix": "wrong"},
        {"setting": "E", "fold": 0, "replicate": 0, "prefix": "pref "},
        {"setting": "B", "fold": 0, "replicate": 0, "prefix": None},
    ]
    assert fm.chosen_prefix(rows, "E") == "pref "
    assert fm.chosen_prefix(rows, "B") == ""
    assert fm.chosen_prefix(rows, "missing") == ""
    assert fm.patched_outputs(runner.model, runner.tokenizer, []) == []
    w = fw.read_wordings(*files)
    ctx = fp.Context(
        runner, "m", w, LAYOUT, torch.randint(1, VOCAB, (2, 8)),
        torch.randint(1, VOCAB, (4, 8)), [], tmp_path / "plan", 1,
    )  # fmt: skip
    new = fl.NewLayer(Graph(runner.model), 0, 12, 32, seed=1)
    with torch.no_grad():
        new.w2.normal_(std=5.0)
        new.b2.normal_(std=5.0)
    params = _params(new)
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(
        json.dumps(ff.draft(ff.Fit("K", {}, [(new.target, params)], kind="layer"), "m@a",
                            ff.Family([], [], [])))
    )  # fmt: skip
    out = fm.chosen_outputs(ctx, draft_path, limit=1)
    assert [(o["prompt"], o["heldout"], o["before"], o["target"]) for o in out] == [
        ("ab o", False, "x", "y"),
        ("ij o", True, "x", "y"),
    ]
    assert all(len(o["after"]) == 1 for o in out)
    plain = fm.chosen_outputs(ctx, None, limit=1)
    assert [o["after"] for o in out] != [o["after"] for o in plain]  # the draft is applied
    seen = []
    real = ff.top_tokens

    def spy(model, tokenizer, texts):
        seen.append(texts)
        return real(model, tokenizer, texts)

    monkeypatch.setattr(ff, "top_tokens", spy)
    pref_out = fm.chosen_outputs(ctx, None, prefix="ab y. ")
    assert [o["prompt"] for o in pref_out] == ["ab o", "ij o", "kl o"]
    assert seen == [["ab y. ab o", "ab y. ij o", "ab y. kl o"]]
    want = [runner.tokenizer.decode([t]) for t in real(runner.model, runner.tokenizer, seen[0])]
    assert [o["after"] for o in pref_out] == want


def test_train_answers_reads_the_base_model_then_the_fixed_model(runner, tmp_path):
    items = [ff.Item("ab o", "y", "x"), ff.Item("cd o", "z", "x")]
    prompts = [i.prompt for i in items]
    tok = runner.tokenizer

    def tops(texts):
        return [tok.decode([t]) for t in ff.top_tokens(runner.model, tok, texts)]

    base = tops(prompts)
    plain = fm.train_answers(runner.model, tok, items)
    assert plain == [
        {"prompt": "ab o", "target": "y", "before": base[0], "after": base[0]},
        {"prompt": "cd o", "target": "z", "before": base[1], "after": base[1]},
    ]
    seen = []
    real = ff.top_tokens

    def spy(model, tokenizer, texts):
        seen.append(texts)
        return real(model, tokenizer, texts)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ff, "top_tokens", spy)
        fm.train_answers(runner.model, tok, items, prefix="ab y. ")
    assert seen == [prompts, ["ab y. " + p for p in prompts]]

    new = fl.NewLayer(Graph(runner.model), 0, 12, 32, seed=1)
    with torch.no_grad():
        new.w2.normal_(std=5.0)
        new.b2.normal_(std=5.0)
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(
        json.dumps(
            ff.draft(
                ff.Fit("K", {}, [(new.target, _params(new))], kind="layer"),
                "m@a",
                ff.Family([], [], []),
            )
        )
    )
    ops = fm.draft_ops(draft_path)
    fixed = fm.train_answers(runner.model, tok, items, ops)
    with applied(runner.model, ops):
        assert [a["after"] for a in fixed] == tops(prompts)
    assert [a["after"] for a in fixed] != base
    assert [a["before"] for a in fixed] == base
    assert tops(prompts) == base  # the patch is off again


def _finish(ctx, tmp_path, fits, monkeypatch, report=True, floor=0.5):
    """Run ``finish_plan`` with spies on its measures and its interference report."""
    from openinterpretability.cli.runs.cli_fix import finish_plan

    calls = {}

    def spy(name, result):
        def record(*args, **kwargs):
            calls[name] = args
            return result

        return record

    monkeypatch.setattr(fm, "chosen_outputs", spy("outputs", [{"o": 1}]))
    monkeypatch.setattr(fm, "train_answers", spy("answers", [{"a": 1}]))
    monkeypatch.setattr("openinterpretability.fix.harness.report", spy("report", {"kl": 0.1}))
    out = tmp_path / "plan"
    out.mkdir(exist_ok=True)
    summary = finish_plan(ctx, out, fits, report, "m", tmp_path / "corpus.jsonl", 64,
                          tmp_path / "wiki", "cpu", floor)  # fmt: skip
    assert json.loads((out / "summary.json").read_text(encoding="utf-8")) == summary
    rows = [json.loads(line) for line in (out / "plan.jsonl").read_text().splitlines()]
    return summary, rows, calls


def _fit(rung, kind, rank, generality, interference, draft=None, prefix=None):
    return {"rung": rung, "kind": kind, "rank": rank, "fold": 0, "mu": 1.0,
            "generality": generality, "interference": interference, "control": False,
            "draft": draft, "prefix": prefix}  # fmt: skip


def test_finish_plan_records_the_chosen_fix_its_answers_and_its_report(
    runner, files, tmp_path, monkeypatch
):
    ctx = fp.Context(runner, "m", fw.read_wordings(*files), LAYOUT, None, None, [],
                     tmp_path / "plan", 1)  # fmt: skip
    from openinterpretability.patches.schema import Op, Patch

    draft = tmp_path / "B.json"
    op = Op(op_id="b0", type="scale", targets=["blocks.0.mlp.W_out"], params={"factor": 2.0})
    draft.write_text(Patch(base="m@a", ops=[op]).model_dump_json(exclude={"id"}))
    fits = [
        _fit("B", "trained", 1, 0.9, 0.05, draft=str(draft)),
        _fit("E", "prefix", None, 0.2, 0.0),
    ]
    unreported, _, calls = _finish(ctx, tmp_path, fits, monkeypatch, report=False)
    assert "report" not in calls and "chosen_interference" not in unreported
    summary, rows, calls = _finish(ctx, tmp_path, fits, monkeypatch)
    assert [r["setting"] for r in rows] == ["B-r1-mu1", "E"]
    assert summary["chosen"] == "B-r1-mu1" and summary["chosen_draft"] == str(draft)
    assert summary["chosen_outputs"] == [{"o": 1}] and calls["outputs"] == (ctx, draft, "")
    assert summary["train_answers"] == [{"a": 1}]
    model, tokenizer, items, ops, prefix = calls["answers"]
    assert (model, tokenizer, items, prefix) == (runner.model, runner.tokenizer,
                                                 ctx.wordings.train, "")  # fmt: skip
    assert [o.op_id for _, o in ops] == ["b0"]
    assert summary["chosen_interference"] == {"kl": 0.1}
    assert calls["report"] == ("m", draft, tmp_path / "plan" / "reports" / "B.jsonl",
                               tmp_path / "corpus.jsonl", 64, tmp_path / "wiki", "cpu")  # fmt: skip


def test_finish_plan_passes_a_prefix_and_skips_the_report_with_no_draft(
    runner, files, tmp_path, monkeypatch
):
    ctx = fp.Context(runner, "m", fw.read_wordings(*files), LAYOUT, None, None, [],
                     tmp_path / "plan", 1)  # fmt: skip
    fits = [_fit("E", "prefix", None, 0.9, 0.0, prefix="ab y. ")]
    summary, _, calls = _finish(ctx, tmp_path, fits, monkeypatch)
    assert summary["chosen"] == "E" and summary["chosen_draft"] is None
    assert calls["outputs"] == (ctx, None, "ab y. ")
    assert calls["answers"][3:] == (None, "ab y. ")
    assert "report" not in calls and "chosen_interference" not in summary

    fits[0]["control"] = True  # a plan of controls only chooses nothing
    summary, _, calls = _finish(ctx, tmp_path, fits, monkeypatch)
    assert summary["chosen"] is None and calls == {}
    assert "chosen_outputs" not in summary and "train_answers" not in summary
