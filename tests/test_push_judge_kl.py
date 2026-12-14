"""Push-and-judge at matched KL with two judges (scripts/push_judge_kl.py, #8840)."""

import contextlib
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import click
import pytest
import torch
from click.testing import CliRunner

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("push_judge_kl", SCRIPTS / "push_judge_kl.py")
pk = importlib.util.module_from_spec(spec)
sys.modules["push_judge_kl"] = pk
spec.loader.exec_module(pk)
ks = sys.modules["push_judge_kl_scores"]  # the script imports it from beside itself


class _Tok:
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text, add_special_tokens=True):  # noqa: ARG002
        return [1 + (ord(c) % 5) for c in text]

    def decode(self, ids):
        return "".join("abcdefg"[i] for i in ids)


class _Runner:
    """A test double: the next token's logits grow with neuron 2, which the hook pushes."""

    def __init__(self):
        self.tokenizer, self.device, self.model = _Tok(), "cpu", object()
        self.hook, self.model_revision = None, "rev"

    def mlp_width(self, layer):  # noqa: ARG002
        return 4

    def hooks(self, interventions=None):
        self.hook = next(iter(interventions.values())) if interventions else None
        return contextlib.nullcontext()

    def forward(self, inputs):
        ids = inputs["input_ids"]
        act = torch.zeros(ids.shape[0], ids.shape[1], 4)
        if self.hook is not None:
            act = self.hook(act)
        logits = torch.zeros(ids.shape[0], ids.shape[1], 7)
        logits[..., 1] = 2.0
        logits[..., 3] = act[..., 2]
        return logits


def _row(unit, group, role, kl=0.5):
    return {
        "unit_id": unit,
        "group": group,
        "role": role,
        "explanation": "cats",
        "pushed": [f"{unit}-{i}" for i in range(2)],
        "kl": kl,
        "drift": 1.0,
    }


def _answer(match, effect=1, behaviour="topic"):
    return {"effect": effect, "behaviour": behaviour, "match": match}


def _write_answers(folder, by_unit):
    keys = json.loads((folder / "keys.json").read_text())
    answers = [{"id": i, **by_unit[u]} for i, u in keys.items()]
    (folder / "answer-00.json").write_text(json.dumps({"answers": answers}))


def _verified(wiki, layer, idx, pole, text="cats", peak=1.0):
    folder = wiki / "experiments" / "Qwen--Qwen2.5-0.5B" / f"L{layer}" / f"N{idx}-{pole}"
    folder.mkdir(parents=True)
    sub = {"natural_language_explanation": text, "max_activation": peak}
    record = {"verdict": {"status": "VERIFIED"}, "submission": sub}
    (folder / "1.json").write_text(json.dumps(record))


def test_groups_hold_every_pole_and_draw_the_same_partners_each_time():
    verified = {1: {(2, "positive"), (0, "negative")}, 0: {(3, "positive")}}
    groups = pk.groups_of(verified, {0: 6, 1: 6}, seed=0)
    assert [g[0] for g in groups] == [(0, 3, "positive"), (1, 0, "negative"), (1, 2, "positive")]
    assert all(len(mates) == pk.PARTNERS for _, mates in groups)
    for (layer, _, _), mates in groups:
        assert not set(mates) & verified[layer]
    assert pk.groups_of(verified, {0: 6, 1: 6}, seed=0) == groups


def test_a_group_is_done_only_with_all_its_units():
    rows = [_row("a", 0, "verified"), _row("b", 0, "random"), _row("c", 0, "random")]
    rows.append(_row("d", 1, "verified"))
    assert pk.done_groups(rows) == {0}


def test_drift_share_counts_replies_that_change_at_the_start():
    def encode(t):
        return [ord(c) for c in t]

    assert pk.drift_share(["abc", "abc"], ["abc", "xbc"], encode) == 0.5


def test_a_unit_is_pushed_to_the_target_kl_toward_its_pole(monkeypatch):
    monkeypatch.setattr(pk, "MAX_NEW_TOKENS", 2)
    runner = _Runner()
    encoded = [runner.tokenizer.encode(p) for p in pk.PROMPTS[:2]]
    toward = pk.push_unit(runner, encoded, 0, 2, "positive", 1.0)
    assert toward["kl"] == pytest.approx(pk.TARGET_KL, rel=0.06)
    assert toward["offset"] > 0
    assert len(toward["pushed"]) == 2
    # Toward the negative pole the activation goes down, so token 3 loses, not wins.
    away = pk.push_unit(runner, encoded, 0, 2, "negative", 1.0)
    assert toward["pushed"][0] != away["pushed"][0]


def test_the_batches_give_the_baseline_once_and_hide_the_role(tmp_path):
    rows = [_row("L0/N1-positive", 0, "verified"), _row("L0/N2-negative", 0, "random")]
    items = ks.judge_items(rows, seed=0)
    assert [i["id"] for i in items] == ["item-0000", "item-0001"]
    assert ks.judge_items(rows, seed=0) == items
    baseline = [f"base{i}" for i in range(len(pk.PROMPTS))]
    count = ks.write_batches(items, {"prompts": pk.PROMPTS, "baseline": baseline}, tmp_path, 1)
    assert count == 2
    keys = json.loads((tmp_path / "keys.json").read_text())
    assert sorted(keys.values()) == sorted(r["unit_id"] for r in rows)
    text = (tmp_path / "batch-01.prompt.md").read_text()
    assert text.count("baseline: 'base0'") == 1 and text.count("## item-") == 1
    assert "verified" not in text and "random" not in text
    assert str((tmp_path / "answer-01.json").resolve()) in text
    assert "each of the 1 items" in text


def test_answers_are_checked_and_keyed_by_unit(tmp_path):
    (tmp_path / "keys.json").write_text(json.dumps({"item-0000": "a", "item-0001": "b"}))
    good = [{"id": "item-0000", **_answer(2)}, {"id": "item-0001", **_answer(0)}]
    (tmp_path / "answer-00.json").write_text(json.dumps({"answers": good}))
    # ask writes a usage file beside each answer; it has no answers and is skipped.
    (tmp_path / "answer-00.usage.json").write_text(json.dumps({"requests": 1}))
    assert ks.read_answers(tmp_path)["a"]["match"] == 2
    (tmp_path / "answer-00.json").write_text(json.dumps({"answers": good[:1]}))
    with pytest.raises(click.ClickException, match="1 items have no answer"):
        ks.read_answers(tmp_path)
    for bad in (_answer(4), _answer(1, effect=-1), _answer(1, behaviour="odd")):
        (tmp_path / "answer-00.json").write_text(
            json.dumps({"answers": [{"id": "item-0000", **bad}, good[1]]})
        )
        with pytest.raises(click.ClickException, match="a bad answer"):
            ks.read_answers(tmp_path)


def test_kappa():
    assert ks.cohen_kappa([True, False], [True, False]) == 1.0
    assert ks.cohen_kappa([True, True], [True, True]) is None
    # Observed 0.5, chance 0.5: no agreement beyond chance.
    assert ks.cohen_kappa([True, False, True, False], [True, True, False, False]) == 0.0
    assert ks.cohen_kappa([True, False], [False, True]) == -1.0


def test_the_second_sample_adds_every_contradicted_pole():
    rows = [_row(f"p{g}", g, "verified") for g in range(10)]
    rows += [_row(f"r{g}", g, "random") for g in range(10)]
    first = {r["unit_id"]: _answer(0 if r["unit_id"] in ("p1", "p2", "r3") else 2) for r in rows}
    assert ks.contradicted(rows, first) == ["p1", "p2"]
    sample, flagged = ks.second_sample(rows, first, seed=0)
    assert len(sample) == round(ks.SECOND_SHARE * len(rows))
    assert sample == sorted(sample)
    assert set(flagged) == {"p1", "p2"} - set(sample)
    assert not set(flagged) & set(sample)
    assert ks.second_sample(rows, first, seed=0) == (sample, flagged)


def test_the_summary_compares_poles_with_partners_and_lists_the_review():
    rows = []
    for g in range(4):
        rows += [_row(f"p{g}", g, "verified"), _row(f"a{g}", g, "random", kl=0.2)]
        rows.append(_row(f"b{g}", g, "random"))
    first = {r["unit_id"]: _answer(0, effect=1) for r in rows}
    first["p0"] = _answer(3, effect=3)
    first["p1"] = _answer(2, effect=1)
    first["a1"] = _answer(2, effect=2)
    second = {"p2": _answer(0), "p3": _answer(2), "p0": _answer(3), "a0": _answer(0)}
    out = ks.summary(rows, first, second, ["p0", "a0"])
    assert out["poles"] == 4 and out["partner_units"] == 8
    assert out["pole_match"] == 2 and out["partner_match"] == 1
    assert out["match_beats"] == 1  # p1 ties with a1
    assert out["effect_beats"] == 1
    assert out["contradicted"] == 2
    assert out["review"] == ["p2"]  # the second judge saw a match in p3
    assert out["below_target"] == [f"a{g}" for g in range(4)]
    assert out["kl_min"] == 0.2 and out["kl_max"] == 0.5
    agree = out["agreement"]
    assert agree["items"] == 2 and agree["pole_items"] == 1 and agree["agree"] == 2
    assert agree["kappa"] == 1.0 and agree["exact_match_score"] == 2
    group = ks.compare(rows, first)[1]
    assert group["partners"] == ["a1", "b1"] and group["partner_match"] == [2, 0]


def test_merge_orders_the_groups_and_refuses_bad_parts():
    meta = {"meta": True, "baseline": ["x"]}
    one = (meta, [_row("p1", 1, "verified"), _row("a1", 1, "random")])
    two = (meta, [_row("a0", 0, "random"), _row("p0", 0, "verified")])
    _, rows = pk.merge_parts([one, two])
    assert [r["unit_id"] for r in rows] == ["p0", "a0", "p1", "a1"]
    with pytest.raises(click.ClickException, match="different metadata"):
        pk.merge_parts([one, ({"meta": True, "baseline": ["y"]}, [])])
    with pytest.raises(click.ClickException, match="more than one part"):
        pk.merge_parts([one, one])


def test_the_commands_run_from_push_to_score(tmp_path, monkeypatch):
    import openinterpretability.cli
    import openinterpretability.coverage

    monkeypatch.setattr(pk, "MAX_NEW_TOKENS", 2)
    monkeypatch.setattr(pk, "PROMPTS", pk.PROMPTS[:2])
    monkeypatch.setattr(openinterpretability.cli, "_load_runner", lambda *a: _Runner())
    verified = {3: {(2, "positive"), (1, "negative")}}
    monkeypatch.setattr(openinterpretability.coverage, "verified_poles", lambda *a: verified)
    _verified(tmp_path, 3, 2, "positive")
    _verified(tmp_path, 3, 1, "negative", text="dogs")
    cli = CliRunner()

    def run(*args):
        result = cli.invoke(pk.cli, [str(a) for a in args])
        assert result.exit_code == 0, result.output
        return result

    parts = [tmp_path / "p0.jsonl", tmp_path / "p1.jsonl"]
    for k, part in enumerate(parts):
        run("push", "--out", part, "--wiki", tmp_path, "--shard", k, 2, "--threads", 1)
    # A part that stopped part way runs its group again, and a done group is kept.
    meta, rows = pk.read_rows(parts[0])
    parts[0].write_text("".join(json.dumps(r) + "\n" for r in [meta, *rows[:-1]]))
    run("push", "--out", parts[0], "--wiki", tmp_path, "--shard", 0, 2, "--limit", 1)
    assert pk.read_rows(parts[0])[1] == rows
    run("push", "--out", parts[1], "--wiki", tmp_path, "--shard", 1, 2)
    assert len(pk.read_rows(parts[1])[1]) == 1 + pk.PARTNERS
    merged = tmp_path / "rows.jsonl"
    run("merge", *parts, "--out", merged)
    meta, units = pk.read_rows(merged)
    assert meta["target_kl"] == pk.TARGET_KL and len(meta["baseline"]) == 2
    assert [u["group"] for u in units] == [0, 0, 0, 1, 1, 1]
    assert units[0]["explanation"] == "dogs" and units[0]["role"] == "verified"
    answers = tmp_path / "answers"
    run("batches", "--rows", merged, "--out", answers / "first")
    first = {u["unit_id"]: _answer(2) for u in units}
    first[units[0]["unit_id"]] = _answer(0)
    _write_answers(answers / "first", first)
    run("second", "--rows", merged, "--first", answers / "first", "--out", answers / "second")
    sample = json.loads((answers / "second" / "sample.json").read_text())
    keys = json.loads((answers / "second" / "keys.json").read_text())
    assert set(keys.values()) == set(sample["random"]) | set(sample["flagged"])
    assert units[0]["unit_id"] in keys.values()
    _write_answers(answers / "second", {u: _answer(1) for u in keys.values()})
    # The committed rows are compressed, so score reads them that way here.
    packed = tmp_path / "rows.jsonl.gz"
    packed.write_bytes(gzip.compress(merged.read_bytes()))
    assert pk.read_rows(packed) == pk.read_rows(merged)
    scores = tmp_path / "scores.jsonl"
    result = run("score", "--rows", packed, "--answers", answers, "--out", scores)
    assert '"poles": 2' in result.output
    written = [json.loads(line) for line in scores.read_text().splitlines()]
    assert written[0]["summary"]["review"] == [units[0]["unit_id"]]
    assert written[1]["second_match"] == 1
    assert len(written) == 3
