"""Explain a benchmark's failures and group them into families (#15498)."""

import json
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from click.testing import CliRunner

from openinterpretability import explain as ex
from openinterpretability.capability.definitions import LAMBADA, Question
from openinterpretability.explain.explain_groups import HEAD
from openinterpretability.fix import cli_diagnose
from openinterpretability.fix import diagnose as dg

TEXTS = ["a b c d e f g h", "h g f e d c b a", "a c e g b d f h"] * 20


def found(index, right=False, route=("a", "b"), in_context=True, copied=False):
    return dg.Diagnosis(index, right, in_context, copied, 1 if right else 2, tuple(route))


@pytest.mark.parametrize(
    ("right", "in_context", "copied", "name"),
    [
        (True, True, True, "right"),
        (False, True, False, "missed copy"),
        (False, True, True, "missed copy, copied another"),
        (False, False, False, "new word"),
        (False, False, True, "new word, copied another"),
    ],
)
def test_behaviour_names_what_the_model_did(right, in_context, copied, name):
    assert found(0, right, in_context=in_context, copied=copied).behaviour == name


def test_the_diagnosis_part_is_a_seeded_fifth_in_order():
    part = dg.diagnosis_part(5153)
    assert len(part) == 1031 and part == sorted(set(part)) and part[-1] < 5153
    assert part == dg.diagnosis_part(5153)
    assert part != dg.diagnosis_part(5153, seed=1)
    assert len(dg.diagnosis_part(100, share=0.5)) == 50


def test_pick_takes_each_group_from_the_part_only():
    marks = "01" * 20
    chosen = dg.pick(range(10, 30), marks, lambda i: i != 10, each=4)
    wrong, right = chosen[:4], chosen[4:]
    assert len(right) == 4 and wrong == sorted(wrong) and right == sorted(right)
    assert {marks[i] for i in wrong} == {"0"} and {marks[i] for i in right} == {"1"}
    assert all(10 < i < 30 for i in chosen)
    assert chosen == dg.pick(range(10, 30), marks, lambda i: i != 10, each=4)
    assert chosen != dg.pick(range(10, 30), marks, lambda i: i != 10, each=4, seed=0)


def test_pick_takes_a_whole_group_that_is_smaller_than_the_sample():
    assert dg.pick([0, 1, 2], "001", lambda i: True, each=9) == [0, 1, 2]


def test_unit_names_tell_a_head_from_a_pole():
    assert dg.unit_name((3, 7, "negative")) == "L3-N7-negative"
    assert dg.unit_name((3, 7, HEAD)) == "L3-H7"


def test_mean_overlap_leaves_out_an_items_own_pair_only():
    routes = [("a", "b"), ("a", "b"), ("c",)]
    assert dg.mean_overlap(routes, routes) == pytest.approx(1 / 3)
    assert dg.mean_overlap(routes, [("a", "b")]) == pytest.approx(2 / 3)
    assert dg.mean_overlap(routes[:1], [("a", "b")]) == 1.0
    one = routes[:1]
    assert dg.mean_overlap(one, one) is None


def test_families_are_ordered_by_size_and_compared_with_the_right_items():
    # Two routes of six units that share none, so each group is over any null.
    low, high = [f"a{i}" for i in range(6)], [f"b{i}" for i in range(6)]
    control = found(7, right=True, route=[*high[:3], "z1", "z2", "z3"])
    items = [found(9, route=high), *(found(i, route=low, copied=i == 3) for i in (5, 3, 4)),
             found(1, route=high), control]  # fmt: skip
    rows, cut = dg.family_rows(items)
    assert 0 <= cut < 1
    assert [r["items"] for r in rows] == [[3, 4, 5], [1, 9]]
    assert rows[0]["behaviours"] == {"missed copy": 2, "missed copy, copied another": 1}
    assert rows[0]["overlap_inside"] == 1.0 and rows[0]["overlap_right"] == 0.0
    assert rows[1]["overlap_right"] == pytest.approx(3 / 9)
    assert rows[1]["shared_units"] == high


def test_shared_units_are_in_at_least_half_of_the_items(monkeypatch):
    monkeypatch.setattr(
        dg, "group_families",
        lambda items, seed: ([type("F", (), {"items": items, "route": ("a", "b", "c")})], 0.1),
    )  # fmt: skip
    routes = [("a", "b"), ("a", "b"), ("a", "c"), ("a",)]
    rows, _ = dg.family_rows([found(i, route=r) for i, r in enumerate(routes)])
    assert rows[0]["shared_units"] == ["a", "b"]
    assert rows[0]["overlap_right"] is None


def test_the_rows_give_the_settings_then_the_items_then_the_families():
    items = [found(2), found(6, right=True)]
    rows = dg.diagnosis_rows(items, {"model": "m"})
    assert [r["table"] for r in rows] == ["metadata", "item", "item", "family"]
    assert rows[0] == {"table": "metadata", "model": "m", "overlap_null": 0.0}
    assert rows[1]["index"] == 2 and rows[1]["behaviour"] == "missed copy"
    assert rows[1]["route"] == ("a", "b") and rows[2]["behaviour"] == "right"
    assert rows[3]["family"] == 0 and rows[3]["items"] == [2]


@pytest.fixture
def means(toy_runner, tmp_path, monkeypatch):
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    return ex.unit_means(toy_runner, "toy", TEXTS, 200)


def test_an_item_is_explained_by_the_units_of_the_models_own_answer(toy_runner, means):
    context = "a b c d"
    logits = ex.logits_with(toy_runner, context, {}, -1)
    order = logits.argsort(descending=True).tolist()
    ids = toy_runner.tokenizer.encode(context, add_special_tokens=False)
    words = {toy_runner.tokenizer.encode(w, add_special_tokens=False)[0]: w for w in "abcdefgh"}
    target = next(t for t in order[1:] if t in words)
    item = Question(context, (words[target],))
    result = dg.diagnose_item(toy_runner, means, 12, item, top=3)
    scores, _ = ex.attribute(toy_runner, context, means, order[0], -1)
    strongest = max(scores, key=lambda unit: abs(scores[unit][0]))
    assert result.index == 12 and not result.right
    assert result.right_rank == order.index(target) + 1
    assert result.right_in_context == (target in ids)
    assert result.answer_in_context == (order[0] in ids)
    assert len(result.route) == 3 and result.route[0] == dg.unit_name(strongest)


@pytest.fixture
def setup(toy_runner, tmp_path, monkeypatch):
    """The command's inputs: a benchmark of 40 items, its score and the toy model."""
    from openinterpretability.capability.needed import pin
    from openinterpretability.core.records.capability_records import from_results, write
    from tests.test_capability import environment

    items = [Question("a b c d", ("abcdefgh"[i % 8],)) for i in range(40)]
    benchmark = replace(LAMBADA, items=40)
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    monkeypatch.setitem(cli_diagnose.BENCHMARKS, benchmark.name, benchmark)
    monkeypatch.setattr("openinterpretability.capability.run.read_items", lambda b: items)
    monkeypatch.setattr(cli_diagnose, "_load_runner", lambda *a: toy_runner)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS))
    wiki = tmp_path / "wiki"
    when = datetime(2026, 12, 25, tzinfo=UTC)
    write(wiki, from_results(pin(benchmark), "org/toy", None, "0001" * 10, environment(), when))
    return ["--model", "org/toy", "--corpus", str(corpus), "--mean-tokens", "200",
            "--wiki-dir", str(wiki), "--out", str(tmp_path / "out" / "run")]  # fmt: skip


def test_the_command_writes_the_diagnosis_without_item_text(setup, tmp_path):
    result = CliRunner().invoke(cli_diagnose.diagnose_command, [*setup, "--each", "3"])
    assert result.exit_code == 0, result.output
    text = (tmp_path / "out" / "run" / "diagnosis.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows[0]["benchmark"] == "lambada-openai" and rows[0]["model"] == "org/toy"
    assert rows[0]["diagnosis_items"] == 8 and rows[0]["each"] == 3
    explained = [r["index"] for r in rows if r["table"] == "item"]
    assert explained and set(explained) <= set(dg.diagnosis_part(40))
    assert "a b c d" not in text
    assert "items explained" in result.output and "family 0:" in result.output


def test_the_command_needs_the_models_score(setup):
    result = CliRunner().invoke(cli_diagnose.diagnose_command, [*setup, "--model", "org/none"])
    assert result.exit_code == 1
    assert "no lambada-openai score of org/none" in result.output
    assert "capability run --benchmark lambada-openai --model org/none" in result.output


def test_the_command_stops_when_no_wrong_item_can_be_explained(setup, monkeypatch, tmp_path):
    monkeypatch.setattr(dg, "one_token", lambda tokenizer, item: False)
    result = CliRunner().invoke(cli_diagnose.diagnose_command, setup)
    assert result.exit_code == 1
    assert "no wrong item of the diagnosis part has a one-token answer" in result.output
    assert not (tmp_path / "out").exists()


def test_a_choice_benchmark_is_not_offered():
    assert cli_diagnose.GREEDY == ["lambada-openai"]
