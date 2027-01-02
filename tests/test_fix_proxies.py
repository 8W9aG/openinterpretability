"""Proxy prompts for a benchmark's missed copies (#15498, part 3)."""

import json
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability import explain as ex
from openinterpretability.capability.definitions import LAMBADA, Question
from openinterpretability.explain.explain_groups import HEAD
from openinterpretability.fix.benchmark import cli_proxies
from openinterpretability.fix.benchmark import proxies as px


def _words(text, add_special_tokens):
    assert add_special_tokens is False  # a special token would join the passage
    return text.split()


WORDS = SimpleNamespace(encode=_words, decode=lambda ids: " ".join(ids))
TEXTS = ["a b c d e f g h", "h g f e d c b a", "a c e g b d f h"] * 20


def test_a_unit_name_gives_back_its_key():
    assert px.parse_unit("L3-N7-negative") == (3, 7, "negative")
    assert px.parse_unit("L12-H0") == (12, 0, HEAD)


def test_the_common_units_are_counted_once_for_each_route():
    routes = [("a", "a", "b"), ("b", "c"), ("b", "a"), ("d",)]
    assert px.common_units(routes, top=3) == ["b", "a", "c"]
    assert px.common_units(routes) == ["b", "a", "c", "d"]


@pytest.mark.parametrize(
    ("target", "context", "expected"),
    [(2, [2], True), (1, [1], False), (2, [0], False), (3, [3, 3], True)],
)
def test_a_missed_copy_is_in_the_passage_and_ranked_near_the_top(target, context, expected):
    assert px.is_missed_copy([0.0, 3.0, 2.0, 1.0], target, context) is expected


def test_a_missed_copy_has_a_rank_inside_the_bounds(monkeypatch):
    logits = [float(-i) for i in range(40)]
    assert px.is_missed_copy(logits, 1, [1]) is True  # rank 2: the lowest rank that counts
    assert px.is_missed_copy(logits, 0, [0]) is False  # rank 1
    assert px.is_missed_copy(logits, 29, [29]) is True  # rank 30
    assert px.is_missed_copy(logits, 30, [30]) is False  # rank 31


def test_the_cosine_and_the_mean():
    assert px.cosine([1, 0], [0, 1]) == 0.0
    assert px.cosine([2, 0], [1, 0]) == 1.0
    assert px.cosine([1, 0], [-3, 0]) == -1.0
    assert px.cosine([0, 0], [1, 1]) == 0.0
    assert px.mean_vector([[1, 3], [3, 5], [2, 1]]) == [2.0, 3.0]


def test_the_null_is_a_quantile_of_shuffled_cosines():
    reference = [3.0, 2.0, 1.0, 0.0, -1.0]
    effects = [[3.0, 2.0, 1.0, 0.0, -1.0]]
    assert px.null_cosine(reference, [], shuffles=5) == 1.0
    cut = px.null_cosine(reference, effects, shuffles=200)
    assert 0.0 < cut < 1.0
    assert cut == px.null_cosine(reference, effects, shuffles=200)
    assert cut != px.null_cosine(reference, effects, shuffles=200, seed=1)
    assert px.null_cosine(reference, effects, shuffles=200, quantile=0.5) < cut
    one = px.null_cosine(reference, effects, shuffles=1, quantile=0.99)
    assert one == px.null_cosine(reference, effects, shuffles=1, quantile=0.0)


def test_a_site_is_a_passage_and_the_next_token_that_it_holds():
    rng = random.Random(0)
    assert px.copy_sites(WORDS, "a b c a", rng, low=3, high=9) == [("a b c", "a")]
    assert px.copy_sites(WORDS, "a b c d", rng, low=3, high=9) == []
    assert px.copy_sites(WORDS, "a b a", rng, low=3, high=9) == []  # too short
    assert px.copy_sites(WORDS, "a b a c", rng, low=1, high=2) == [("a b", "a")]
    assert px.copy_sites(WORDS, "a b c d e a", rng, low=3, high=4) == []  # too long


def test_one_site_comes_from_each_text_and_the_guard_drops_the_benchmarks():
    find = lambda text, rng: [(text, 1), (text + "!", 2)][: 1 + (text == "keep")]  # noqa: E731
    sites, dropped = px.gather(["a dog", "The  cat sat down", "keep"], find, ["the cat sat"])
    assert sites == [("a dog", 1), ("keep", 1), ("keep!", 2)] and dropped == 1
    seen = []
    px.gather(["x", "y"], lambda t, rng: seen.append(rng.random()) or [], [], seed=3)
    px.gather(["x", "y"], lambda t, rng: seen.append(rng.random()) or [], [], seed=3)
    assert seen[:2] == seen[2:] and seen[0] != seen[1]


def test_the_rows_give_the_settings_the_units_and_each_proxy_with_its_match():
    units, reference = list("uvwxyz"), [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    near = {"prompt": "p", "token": "t", "rank": 4, "effect": reference}
    far = {"prompt": "q", "token": "s", "rank": 5, "effect": [-v for v in reference]}
    plain = {"prompt": "r", "token": "t", "rank": 1}
    rows = px.proxy_rows({"model": "m"}, units, reference, [near, far], [plain], shuffles=100)
    assert [r["table"] for r in rows] == ["metadata", "units", "proxy", "proxy", "proxy"]
    assert rows[0]["model"] == "m" and rows[0]["proxies"] == 2 and rows[0]["matched"] == 1
    assert 0 < rows[0]["cosine_null"] < 1
    assert rows[1] == {"table": "units", "units": units, "reference": reference}
    assert (rows[2]["arm"], rows[2]["cosine"], rows[2]["matched"]) == ("mechanism", 1.0, True)
    assert (rows[3]["cosine"], rows[3]["matched"]) == (-1.0, False)
    assert rows[4] == {"table": "proxy", "arm": "surface", **plain}


@pytest.fixture
def means(toy_runner, tmp_path, monkeypatch):
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    return ex.unit_means(toy_runner, "toy", TEXTS, 200)


def test_an_effect_is_the_change_of_the_log_probability_of_the_token(toy_runner, means):
    units = [
        f"L{la}-N{n}-{pole}" for la in (0, 1) for n in range(4) for pole in ("positive", "negative")
    ]
    vector = px.effect_vector(toy_runner, means, "a b c d", 5, units)
    base = ex.logits_with(toy_runner, "a b c d", {}, -1).log_softmax(-1)[5]
    for name, effect in zip(units, vector, strict=True):
        hooks = ex.mean_ablation([px.parse_unit(name)], means, toy_runner)
        ablated = ex.logits_with(toy_runner, "a b c d", hooks, -1)
        assert effect == pytest.approx(float(ablated.log_softmax(-1)[5] - base))
    assert any(vector)


def test_the_diagnosis_gives_the_settings_and_the_missed_copies(tmp_path):
    file = tmp_path / "d.jsonl"
    rows = [{"table": "metadata", "model": "m"},
            {"table": "item", "behaviour": "right", "index": 1},
            {"table": "item", "behaviour": "new word", "index": 2},
            {"table": "item", "behaviour": "missed copy, copied another", "index": 3},
            {"table": "family"}]  # fmt: skip
    file.write_text("\n".join(json.dumps(r) for r in rows))
    meta, items = cli_proxies.read_diagnosis(file)
    assert meta == {"table": "metadata", "model": "m"} and [i["index"] for i in items] == [3]
    file.write_text("\n".join(json.dumps(r) for r in rows[:3]))
    result = CliRunner().invoke(
        cli_proxies.proxies_command, ["--diagnosis", str(file), "--out", str(tmp_path)]
    )
    assert result.exit_code == 1 and "has no wrong item that missed a copy" in result.output


@pytest.fixture
def setup(toy_runner, tmp_path, monkeypatch):
    """The command's inputs: 40 items, a diagnosis of three of them and the toy model."""
    items = [Question("a b c d", ("abcdefgh"[i % 8],)) for i in range(40)]
    benchmark = replace(LAMBADA, items=40)
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    monkeypatch.setitem(cli_proxies.BENCHMARKS, benchmark.name, benchmark)
    monkeypatch.setattr("openinterpretability.capability.run.read_items", lambda b: items)
    monkeypatch.setattr(cli_proxies, "_load_runner", lambda *a: toy_runner)
    monkeypatch.setattr(px, "is_missed_copy", lambda logits, token, context: True)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS))
    route = ["L0-N0-positive", "L0-N1-negative", "L1-N2-positive"]
    rows = [{"table": "metadata", "benchmark": "lambada-openai", "model": "org/toy"},
            *({"table": "item", "behaviour": "missed copy", "index": i, "route": route}
              for i in (3, 5, 9))]  # fmt: skip
    diagnosis = tmp_path / "diagnosis.jsonl"
    diagnosis.write_text("\n".join(json.dumps(r) for r in rows))
    return ["--model", "org/toy", "--corpus", str(corpus), "--mean-tokens", "200",
            "--diagnosis", str(diagnosis), "--out", str(tmp_path / "out")]  # fmt: skip


def test_the_command_writes_proxies_without_benchmark_text(setup, tmp_path):
    result = CliRunner().invoke(cli_proxies.proxies_command, [*setup, "--proxies", "5"])
    assert result.exit_code == 0, result.output
    rows = [
        json.loads(line) for line in (tmp_path / "out" / "proxies.jsonl").read_text().splitlines()
    ]
    assert rows[0]["table"] == "metadata" and rows[0]["proxies"] == 5 and rows[0]["failures"] == 3
    assert rows[0]["dropped_by_guard"] == 0 and rows[0]["sites"] >= 5
    assert rows[1]["units"] == ["L0-N0-positive", "L0-N1-negative", "L1-N2-positive"]
    arms = [r["arm"] for r in rows if r["table"] == "proxy"]
    assert arms == ["mechanism"] * 5 + ["surface"] * 5
    assert "5 missed-copy proxies from" in result.output and "dropped by the guard" in result.output


def test_the_command_stops_when_the_diagnosis_is_of_another_model(setup):
    result = CliRunner().invoke(cli_proxies.proxies_command, [*setup, "--model", "org/other"])
    assert (
        result.exit_code == 1 and "is of org/toy on lambada-openai, not org/other" in result.output
    )


def test_the_command_stops_when_no_passage_is_a_missed_copy(setup, monkeypatch, tmp_path):
    monkeypatch.setattr(px, "is_missed_copy", lambda logits, token, context: False)
    result = CliRunner().invoke(cli_proxies.proxies_command, setup)
    assert result.exit_code == 1 and "no corpus passage is a missed copy" in result.output
    assert not (tmp_path / "out").exists()


def test_the_mean_and_the_cosine_need_vectors_of_one_length():
    with pytest.raises(ValueError):
        px.mean_vector([[1, 2], [3]])
    with pytest.raises(ValueError):
        px.cosine([1, 2], [3])


def test_the_top_quantile_of_the_null_is_its_largest_value():
    reference, effects = [3.0, 2.0, 1.0, 0.0], [[3.0, 2.0, 1.0, 0.0]]
    ends = [
        (
            px.null_cosine(reference, effects, seed, 2, 0.0),
            px.null_cosine(reference, effects, seed, 2, 1.0),
        )
        for seed in range(10)
    ]
    assert all(low <= high for low, high in ends) and any(low < high for low, high in ends)


def test_the_rows_use_the_null_of_the_default_settings_and_of_the_given_ones():
    reference = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    effects = [{"prompt": "p", "token": "t", "rank": 4, "effect": reference}]
    plain = px.proxy_rows({}, list("uvwxyz"), reference, effects, [])[0]["cosine_null"]
    assert plain == px.null_cosine(reference, [reference])
    given = px.proxy_rows({}, list("uvwxyz"), reference, effects, [], seed=2, shuffles=30)
    assert given[0]["cosine_null"] == px.null_cosine(reference, [reference], seed=2, shuffles=30)


def test_a_cosine_equal_to_the_null_does_not_match(monkeypatch):
    monkeypatch.setattr(px, "null_cosine", lambda *args: 1.0)
    proxy = {"prompt": "p", "token": "t", "rank": 4, "effect": [1.0, 0.0]}
    rows = px.proxy_rows({}, ["u", "v"], [1.0, 0.0], [proxy], [])
    assert rows[0]["matched"] == 0 and rows[2]["matched"] is False


def test_an_effect_ablates_one_unit_at_a_time_with_the_runner(toy_runner, means, monkeypatch):
    seen = []
    real = ex.mean_ablation
    monkeypatch.setattr(
        ex,
        "mean_ablation",
        lambda units, m, runner=None: seen.append((units, runner)) or real(units, m, runner),
    )
    px.effect_vector(toy_runner, means, "a b c d", 5, ["L0-N1-positive", "L1-N2-negative"])
    assert seen == [([(0, 1, "positive")], toy_runner), ([(1, 2, "negative")], toy_runner)]
