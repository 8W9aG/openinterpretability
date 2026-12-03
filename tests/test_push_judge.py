"""The push-and-judge pilot (scripts/push_judge.py and push_judge_scores.py, #6032)."""

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "push_judge.py"
spec = importlib.util.spec_from_file_location("push_judge", SCRIPT)
pj = importlib.util.module_from_spec(spec)
sys.modules["push_judge"] = pj
spec.loader.exec_module(pj)
sc = sys.modules["push_judge_scores"]  # the script imports it from beside itself


def test_the_sample_spreads_over_layers_and_takes_all_of_a_small_layer():
    verified = {0: {(1, "positive"), (2, "negative"), (3, "positive")}, 1: {(5, "positive")}}
    picked = pj.sample_poles(verified, 4, seed=0)
    assert len(picked) == 3  # layer 1 has one pole only
    assert sum(p[0] == 0 for p in picked) == 2
    assert (1, 5, "positive") in picked
    assert pj.sample_poles(verified, 4, seed=0) == picked


def test_the_extra_poles_go_to_random_layers():
    verified = {layer: {(i, "positive") for i in range(5)} for layer in range(3)}
    picked = pj.sample_poles(verified, 4, seed=1)
    counts = sorted(sum(p[0] == layer for p in picked) for layer in range(3))
    assert counts == [1, 1, 2]


def test_partners_are_different_and_never_verified():
    layer_verified = {(0, "positive"), (0, "negative"), (1, "positive")}
    mates = pj.partners(layer_verified, 3, 3, random.Random(0))
    assert len(set(mates)) == 3
    assert not set(mates) & layer_verified


def test_direction_and_drift():
    assert pj.direction("positive") == 1
    assert pj.direction("negative") == -1
    assert not pj.drift([1, 2, 3, 9], [1, 2, 3, 8], tokens=3)
    assert pj.drift([1, 2, 3], [1, 2, 4], tokens=3)
    assert pj.drift([1, 2], [1, 2, 3], tokens=3)


def test_beating_is_strict_and_the_null_counts_a_unique_maximum():
    assert sc.beats_partners(3, [2, 1])
    assert not sc.beats_partners(2, [2, 1])
    assert sc.null_share(3, [2, 1]) == pytest.approx(1 / 3)
    assert sc.null_share(2, [2, 1]) == 0.0
    assert sc.null_share(0, [0, 0]) == 0.0
    assert sc.best([]) == 0.0
    assert sc.best([1, 3, 2]) == 3


def test_the_push_hook_adds_to_one_neuron_per_row():
    hook = pj.push_hook(1, torch.tensor([0.0, 2.0]))
    act = torch.zeros(2, 3, 4)
    out = hook(act)
    assert out[1, :, 1].tolist() == [2.0, 2.0, 2.0]
    assert out[0].abs().sum() == 0
    assert out[1, :, [0, 2, 3]].abs().sum() == 0
    assert act.abs().sum() == 0  # the input is not changed


def _row(unit_id, group, role, effect_drift):
    pushed = {f"k{k:g}{'+' if s > 0 else '-'}": ["a"] * len(pj.PROMPTS) for k, s in pj.settings()}
    return {
        "unit_id": unit_id,
        "group": group,
        "role": role,
        "explanation": "fires on cats",
        "baseline": ["b"] * len(pj.PROMPTS),
        "pushed": pushed,
        "drift": {key: [effect_drift] * len(pj.PROMPTS) for key in pushed},
    }


def test_judge_items_are_blind_and_keyed(tmp_path):
    rows = [_row("L0/N1-positive", 0, "verified", True), _row("L0/N2-negative", 0, "random", False)]
    items = sc.judge_items(rows, pj.PROMPTS, seed=0)
    assert len(items) == 2 * len(pj.settings())
    assert [i["id"] for i in items] == [f"item-{n:04d}" for n in range(len(items))]
    text = sc.batch_text(items[:2], tmp_path / "answer-0.json", len(pj.PROMPTS))
    assert "item-0000" in text and "fires on cats" in text
    assert "verified" not in text and "L0/N" not in text
    assert str(tmp_path / "answer-0.json") in text


def test_scores_compare_each_pole_with_its_partners(tmp_path):
    rows = [
        _row("L0/N1-positive", 0, "verified", True),
        _row("L0/N2-negative", 0, "random", False),
        _row("L0/N3-positive", 0, "random", False),
        _row("L1/N1-positive", 1, "verified", False),
        _row("L1/N2-positive", 1, "random", True),
        _row("L1/N3-positive", 1, "random", False),
    ]
    items = sc.judge_items(rows, pj.PROMPTS, seed=0)
    effect = {"L0/N1-positive": 3, "L1/N2-positive": 2}
    match = {"L0/N1-positive": 2, "L0/N2-negative": 2}
    answers = []
    for item in items:
        unit = item["key"].split("|")[0]
        answers.append(
            {
                "id": item["id"],
                "effect": effect.get(unit, 0),
                "behaviour": "topic" if unit in effect else "none",
                "match": match.get(unit, 0),
            }
        )
    (tmp_path / "answer-0.json").write_text(json.dumps(answers))
    read = sc.read_answers(tmp_path)
    keys = {i["id"]: i["key"] for i in items}
    scores = sc.unit_scores(rows, {keys[i]: a for i, a in read.items()})
    assert scores["L0/N1-positive"] == {
        "effect": 3,
        "match": 2,
        "drift": 1.0,
        "behaviours": ["topic"],
        "match_by_setting": {key: 2 for key in rows[0]["pushed"]},
    }
    groups = sc.compare(rows, scores)
    assert [g["beats"] for g in groups] == [True, False]
    assert [g["drift_beats"] for g in groups] == [True, False]
    result = sc.summary(groups)
    assert result["poles"] == 2 and result["beats"] == 1 and result["matched"] == 1
    assert result["beats_null"] == pytest.approx(1 / 3)  # each group has one unit on top
    assert result["pole_match_share"] == 0.5
    assert result["partner_match_share"] == 0.25
    assert result["drift_beats"] == 1
    assert (result["pole_match"], result["partner_match"], result["partner_units"]) == (1, 1, 4)
    assert 0.0 < result["match_fisher_p"] <= 1.0
    assert result["match_beats"] == 0  # group 0 ties with a partner on match
    assert result["match_beats_null"] == 0.0
    for counts in result["match_by_setting"].values():
        assert counts["pole"] == [1, 2] and counts["partner"] == [1, 4]


def test_a_pole_that_matches_better_than_both_partners_beats_them_on_match():
    rows = [
        _row("L0/N1-positive", 0, "verified", False),
        _row("L0/N2-positive", 0, "random", False),
        _row("L0/N3-positive", 0, "random", False),
    ]
    keys = [f"{r['unit_id']}|{k}" for r in rows for k in r["pushed"]]
    answers = {
        k: {"effect": 1, "behaviour": "topic", "match": 3 * k.startswith("L0/N1")} for k in keys
    }
    groups = sc.compare(rows, sc.unit_scores(rows, answers))
    assert groups[0]["match_beats"] and groups[0]["match_null"] == pytest.approx(1 / 3)
    assert sc.summary(groups)["match_beats"] == 1


def test_no_beating_pole_gives_no_match_interval():
    groups = [
        {
            "beats": False,
            "match": 0,
            "null": 0.0,
            "partner_match": [0],
            "drift_beats": False,
            "drift_null": 0.0,
            "match_beats": False,
            "match_null": 0.0,
            "match_by_setting": {"k2+": 0},
            "partner_match_by_setting": [{"k2+": 0}],
        }
    ]
    assert sc.summary(groups)["matched_interval"] is None


def test_an_unknown_behaviour_is_refused(tmp_path):
    (tmp_path / "answer-0.json").write_text(
        json.dumps([{"id": "item-0000", "effect": 1, "behaviour": "x", "match": 0}])
    )
    with pytest.raises(ValueError, match="unknown behaviour"):
        sc.read_answers(tmp_path)


def test_the_record_is_the_newest_verified_one(tmp_path):
    folder = tmp_path / "experiments" / "Qwen--Qwen2.5-0.5B" / "L3" / "N7-negative"
    folder.mkdir(parents=True)

    def record(status, text, peak):
        sub = {"natural_language_explanation": text, "max_activation": peak}
        return {"verdict": {"status": status}, "submission": sub}

    old, new = record("VERIFIED", "old", -1.5), record("REJECTED", "new", -9.0)
    (folder / "20260101T000000Z.json").write_text(json.dumps(old))
    (folder / "20260201T000000Z.json").write_text(json.dumps(new))
    assert pj.verified_record(tmp_path, 3, 7, "negative") == ("old", 1.5)
    with pytest.raises(FileNotFoundError):
        pj.verified_record(tmp_path, 3, 8, "negative")


def test_replies_split_into_baseline_pushed_and_drift():
    per = 1 + len(pj.settings())
    texts = []
    for i in range(len(pj.PROMPTS)):
        texts += [f"base{i}"] + [f"base{i}" if j == 1 else f"push{i}" for j in range(1, per)]
    baseline, pushed, drifts = pj.split_replies(texts, lambda t: [ord(c) for c in t])
    assert baseline == [f"base{i}" for i in range(len(pj.PROMPTS))]
    first, *rest = [pj.setting_key(k, s) for k, s in pj.settings()]
    assert pushed[first] == baseline and drifts[first] == [False] * len(pj.PROMPTS)
    for key in rest:
        assert pushed[key][0] == "push0" and all(drifts[key])
    assert pj.setting_key(2.0, 1) == "k2+" and pj.setting_key(4.0, -1) == "k4-"


def test_batches_split_the_items_and_keep_their_keys(tmp_path):
    rows = [_row("L0/N1-positive", 0, "verified", True), _row("L0/N2-negative", 0, "random", False)]
    items = sc.judge_items(rows, pj.PROMPTS, seed=0)
    sc.write_batches(items, tmp_path / "b", 3, len(pj.PROMPTS))
    keys = json.loads((tmp_path / "b" / "keys.json").read_text())
    assert len(keys) == len(items)
    texts = [(tmp_path / "b" / f"batch-{b}.prompt.md").read_text() for b in range(3)]
    assert sum(t.count("## item-") for t in texts) == len(items)
    assert str((tmp_path / "b" / "answer-2.json").resolve()) in texts[2]


class _Tok:
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text, add_special_tokens=True):  # noqa: ARG002
        return [1 + (ord(c) % 5) for c in text]

    def decode(self, ids):
        return "".join("abcdefg"[i] for i in ids)


class _Runner:
    """A test double: the next token is the pushed neuron's value, read by the hook."""

    def __init__(self):
        self.tokenizer, self.device, self.model = _Tok(), "cpu", object()
        self.hook, self.model_revision = None, "rev"

    def mlp_width(self, layer):  # noqa: ARG002
        return 4

    def hooks(self, interventions=None):
        import contextlib

        (self.hook,) = interventions.values()
        return contextlib.nullcontext()

    def forward(self, inputs):
        ids = inputs["input_ids"]
        act = self.hook(torch.zeros(ids.shape[0], ids.shape[1], 4))
        nxt = 1 + act[:, :, 2].abs().clamp(max=5).long()
        return torch.nn.functional.one_hot(nxt, 7).float()


def test_a_group_pushes_the_pole_and_its_partners_as_hard(tmp_path, monkeypatch):
    monkeypatch.setattr(pj, "MAX_NEW_TOKENS", 2)
    folder = tmp_path / "experiments" / "Qwen--Qwen2.5-0.5B" / "L3" / "N2-positive"
    folder.mkdir(parents=True)
    sub = {"natural_language_explanation": "cats", "max_activation": 1.0}
    (folder / "1.json").write_text(
        json.dumps({"verdict": {"status": "VERIFIED"}, "submission": sub})
    )
    rows = pj.push_group(
        _Runner(), tmp_path, 5, (3, 2, "positive"), [(2, "negative"), (1, "positive")]
    )
    assert [r["role"] for r in rows] == ["verified", "random", "random"]
    assert all(r["push_unit"] == 1.0 and r["explanation"] == "cats" for r in rows)
    pole, mate, other = rows
    assert pole["baseline"][0] == "bb"  # no push: next token id 1
    assert pole["pushed"]["k2+"][0] == "dd" and pole["pushed"]["k4+"][0] == "ff"
    assert mate["pushed"]["k2+"][0] == "dd"  # the same size, the other sign
    assert other["pushed"]["k2+"] == other["baseline"]  # neuron 1 is not read
    assert all(pole["drift"]["k2+"]) and not any(other["drift"]["k2+"])
    meta = pj.metadata("abc", 407)
    assert meta["revision"] == "abc" and meta["verified_poles"] == 407 and meta["meta"]


def test_push_then_score_writes_rows_batches_and_a_summary(tmp_path, monkeypatch):
    from click.testing import CliRunner

    import openinterpretability.cli
    import openinterpretability.coverage

    monkeypatch.setattr(pj, "MAX_NEW_TOKENS", 2)
    monkeypatch.setattr(pj, "SAMPLE", 1)
    monkeypatch.setattr(openinterpretability.cli, "_load_runner", lambda *a: _Runner())
    monkeypatch.setattr(
        openinterpretability.coverage, "verified_poles", lambda *a: {3: {(2, "positive")}}
    )
    folder = tmp_path / "experiments" / "Qwen--Qwen2.5-0.5B" / "L3" / "N2-positive"
    folder.mkdir(parents=True)
    sub = {"natural_language_explanation": "cats", "max_activation": 1.0}
    (folder / "1.json").write_text(
        json.dumps({"verdict": {"status": "VERIFIED"}, "submission": sub})
    )
    out, batches, scores = tmp_path / "rows.jsonl", tmp_path / "b", tmp_path / "scores.jsonl"
    cli = CliRunner()
    args = ["push", "--out", out, "--batches", batches, "--wiki", tmp_path]
    result = cli.invoke(pj.cli, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines[0]["meta"] and len(lines) == 1 + 1 + pj.PARTNERS
    keys = json.loads((batches / "keys.json").read_text())
    score_args = ["score", "--rows", out, "--batches", batches, "--out", scores]
    answers = [{"id": i, "effect": 1, "behaviour": "topic", "match": 0} for i in sorted(keys)]
    (batches / "answer-0.json").write_text(json.dumps(answers[1:]))
    missing = cli.invoke(pj.cli, [str(a) for a in score_args])
    assert missing.exit_code != 0 and "1 items have no answer" in missing.output
    (batches / "answer-0.json").write_text(json.dumps(answers))
    result = cli.invoke(pj.cli, [str(a) for a in score_args])
    assert result.exit_code == 0, result.output
    written = [json.loads(line) for line in scores.read_text().splitlines()]
    assert written[0]["summary"]["poles"] == 1
    assert len(written) == 1 + 1 + pj.PARTNERS
