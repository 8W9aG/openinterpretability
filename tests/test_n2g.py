"""N2G baseline: patterns, prediction, the answer rules, the build and the command (#3219)."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest
from click.testing import CliRunner

from openinterpretability.baseline import BaselineRow
from openinterpretability.n2g import (
    WILDCARD,
    Graph,
    Pattern,
    describe,
    detection_answer,
    floor_share,
    fuzzing_answer,
    pattern_from,
    predict,
    report,
)


def test_a_pattern_keeps_important_tokens_and_stops_at_the_earliest():
    p = pattern_from(["q", "Y", "a", "b", "X"], [0.1, 0.6, 0.1, 0.5, 0.0], 2.0)
    # Read backward: X, b (important), a (wildcard), Y (important); q is earlier, dropped.
    assert p.tokens == ["X", "b", WILDCARD, "Y"] and p.activation == 2.0
    assert pattern_from(["a", "X"], [0.49, 0.0], 1.0).tokens == ["X"]  # 0.49 < 0.5
    with pytest.raises(ValueError, match="one importance per token"):
        pattern_from(["a"], [], 1.0)
    with pytest.raises(ValueError, match="activating token"):
        pattern_from([], [], 1.0)


def test_prediction_takes_the_most_specific_match():
    unigram = Pattern(tokens=["X"], activation=3.0)
    wild = Pattern(tokens=["X", WILDCARD], activation=0.5)
    exact = Pattern(tokens=["X", "a"], activation=1.0)
    patterns = [unigram, wild, exact]
    assert predict(patterns, ["a", "X", "b", "X", "X"]) == [0.0, 1.0, 0.0, 0.5, 0.5]
    assert predict(patterns, ["X"]) == [3.0]  # too short for the longer patterns
    assert predict(patterns, ["a", "X"], start=2) == [0.0, 0.0]  # nothing before start
    tie = [Pattern(tokens=["X"], activation=0.2), unigram]
    assert predict(tie, ["X"]) == [3.0]


def test_the_answer_rules():
    patterns = [Pattern(tokens=["X"], activation=1.0), Pattern(tokens=["Y"], activation=0.2)]
    assert detection_answer(patterns, ["a", "X"], 0.5)
    assert not detection_answer(patterns, ["a", "Y"], 0.5)
    assert detection_answer(patterns, ["a", "Y"], 0.2)  # at the threshold counts
    assert not detection_answer(patterns, ["X", "a"], 0.5, start=1)
    assert fuzzing_answer(patterns, ["X", "a", "X"], [0, 2], 0.5)
    assert not fuzzing_answer(patterns, ["X", "a", "X"], [0, 1], 0.5)
    assert not fuzzing_answer(patterns, ["X"], [], 0.5)  # no marks is never correct
    assert not fuzzing_answer(patterns, ["X", "a"], [0], 0.5, start=1)  # 0 before start
    assert fuzzing_answer(patterns, ["Y"], [0], 0.2)  # at the threshold counts


def test_describe_lists_the_strongest_patterns():
    graph = Graph(slug="s", examples_sha256="h", patterns=[
        Pattern(tokens=["X", WILDCARD, "Y"], activation=2.0),
        Pattern(tokens=["a"], activation=0.1),
        Pattern(tokens=["b"], activation=1.0),
    ])  # fmt: skip
    assert describe(graph, shown=2) == "N2G graph of 3 patterns: 'Y' * 'X'; 'b'"


def _row(status, agent, baseline, fuzzing=(None, None)):
    return BaselineRow(
        experiment_id="e", slug="s", status=status, selection="random", dev=False, reading="r",
        agent_explanation="a", baseline_explanation="b", judge_model=None,
        agent={"detection": agent, "fuzzing": fuzzing[0], "embedding": None},
        baseline={"detection": baseline, "fuzzing": fuzzing[1], "embedding": None},
    )  # fmt: skip


def test_the_floor_is_the_share_of_the_agents_lead_over_chance():
    rows = [_row("VERIFIED", 0.9, 0.7), _row("VERIFIED", 0.7, 0.5), _row("REJECTED", 0.5, 1.0)]
    assert floor_share(rows, "detection") == pytest.approx(0.1 / 0.3)  # means 0.8 and 0.6
    assert floor_share(rows, "fuzzing") is None  # no pairs
    assert floor_share([_row("VERIFIED", 0.5, 0.9)], "detection") is None  # agent at chance
    page = report(rows, patterns=7, empty=1)
    assert "| Held-out experiments | detection | 3 |" in page
    assert "3 experiments, 7 patterns in all. 1 experiments" in page
    assert (
        "\n**Floor.** Over VERIFIED experiments, N2G reaches this share of the "
        "agent's lead over chance (0.5): detection 33%."
    ) in page
    assert "fuzzing" not in page.split("**Floor.**")[1]
    assert "**Floor.**" not in report([_row("REJECTED", 0.9, 0.5)], patterns=0, empty=0)


def test_the_report_states_its_method():
    page = report([_row("VERIFIED", 0.9, 0.7, fuzzing=(0.7, 0.6))], patterns=1, empty=0)
    lines = page.splitlines()
    assert lines[0] == "# Neuron to Graph (N2G) as a non-LLM explainer baseline"
    method = (
        "`openinterpretability/n2g.py`, `openinterpretability/harness/scanning/n2g.py` and docs/"
    )
    assert f"Method: {method}PROTOCOL.md" in page
    assert "detection 50%, fuzzing 50%." in page
    for phrase in (
        "Each unit's top examples become an N2G graph",
        "Each example is pruned to the shortest context",
        "token is masked in turn. A token stays exact",
        "is scored on the same held-out windows as the agent's explanation, by a rule fixed "
        "before scoring. Detection: active",
        "graph with no pattern, because the unit was not active on its top examples run on "
        "their own. N2G answers inactive",
        "a unit with several experiments counts more than once.",
    ):
        assert phrase in page, phrase


# The fake tokenizer's ids of the characters the toy unit reads.
A, X, Y = 8, 14, 15


@dataclass(frozen=True)
class ToyUnit:
    """Strength 1 at X two tokens after Y, ``alone`` at any other X, 0 elsewhere."""

    skip_first: bool = False
    alone: float = 0.4

    def strengths(self, runner, inputs):  # noqa: ARG002
        import torch

        ids = inputs["input_ids"]
        out = torch.zeros(ids.shape)
        out[ids == X] = self.alone
        after = (ids[:, 2:] == X) & (ids[:, :-2] == Y)
        out[:, 2:][after] = 1.0
        return out


def test_an_example_is_pruned_and_masked_into_a_pattern(toy_runner):
    # "aYaX": "X" and "aX" hold 0.4 of 1.0, under half; "YaX" holds it all.
    # Masking Y drops X to 0.4 (importance 0.6); masking a changes nothing.
    from openinterpretability.harness.scanning.n2g import (
        build_graph,
        example_pattern,
        examples_sha256,
    )

    assert examples_sha256(["a"]) != examples_sha256(["b"])
    p = example_pattern(toy_runner, ToyUnit(), "aYaX")
    assert p.tokens == [chr(96 + X), WILDCARD, chr(96 + Y)] and p.activation == 1.0
    assert example_pattern(toy_runner, ToyUnit(), "aaa") is None  # never active
    assert example_pattern(toy_runner, ToyUnit(skip_first=True), "X") is None  # only token
    # With the floor, the shortest context has two tokens: "aX" holds 0.4 of 0.4.
    floor = example_pattern(toy_runner, ToyUnit(skip_first=True), "aX")
    assert floor.tokens == [chr(96 + X)] and floor.activation == pytest.approx(0.4)
    graph = build_graph(toy_runner, ToyUnit(), "toy", ["aaa", "aX", "bX", "aYaX"])
    assert sorted(len(p.tokens) for p in graph.patterns) == [1, 3]  # "aX" and "bX" are one
    assert max(p.activation for p in graph.patterns if len(p.tokens) == 1) == pytest.approx(0.4)


def test_a_context_longer_than_the_cap_is_cut_and_kept_whole(toy_runner, monkeypatch):
    from openinterpretability.harness.scanning import n2g

    monkeypatch.setattr(n2g, "MAX_CONTEXT", 2)
    # No context of at most 2 tokens holds half of 1.0, so the longest (2 tokens) is kept.
    p = n2g.example_pattern(toy_runner, ToyUnit(), "YaX")
    assert p.tokens == [chr(96 + X)] and p.activation == pytest.approx(0.4)
    # When the kept context is not active at all, no token counts as important.
    dead = n2g.example_pattern(toy_runner, ToyUnit(alone=0.0), "YaX")
    assert dead.tokens == [chr(96 + X)] and dead.activation == 0.0


def test_the_pad_token_masks(toy_runner, monkeypatch):
    from openinterpretability.harness.scanning.n2g import _pad_id

    assert _pad_id(toy_runner) == 0  # the fake tokenizer has neither id
    monkeypatch.setattr(toy_runner.tokenizer, "eos_token_id", 5, raising=False)
    assert _pad_id(toy_runner) == 5
    monkeypatch.setattr(toy_runner.tokenizer, "pad_token_id", 3, raising=False)
    assert _pad_id(toy_runner) == 3


def test_the_command_builds_each_graph_once_and_scores_the_stored_windows(
    tmp_path, record, toy_runner, monkeypatch
):
    from openinterpretability.cli import cli
    from tests.test_cli_baseline import _archive, _record

    loads = []
    monkeypatch.setattr("openinterpretability.cli._load_runner",
                        lambda *a, **k: loads.append(a) or toy_runner)  # fmt: skip
    monkeypatch.setattr("openinterpretability.reproduce.pinned_environment",
                        lambda r: ("rev1", "float32"))  # fmt: skip
    built = []
    texts = [e.text for e in record.submission.top_examples]

    def build(runner, unit, slug, given):  # noqa: ARG001
        assert unit.skip_first is not None and given == texts
        built.append(slug)
        return Graph(slug=slug, examples_sha256="h", patterns=[Pattern(tokens=["t"], activation=1)])

    monkeypatch.setattr("openinterpretability.harness.scanning.n2g.build_graph", build)
    wiki = _archive(tmp_path, _record(record, neuron=2), _record(record, neuron=2, hours=1),
                    _record(record, neuron=3))  # fmt: skip
    args = ["n2g-baseline", "--wiki-dir", wiki, "--work-dir", wiki / "work",
            "--out", wiki / "out" / "n2g"]  # fmt: skip
    (wiki / "work" / "graphs" / "toy" / "L1" / "N2-positive").mkdir(parents=True)

    def run():
        result = CliRunner().invoke(cli, [str(a) for a in args])
        assert result.exit_code == 0, result.output
        assert "Building the N2G graph of" not in result.stdout
        echoes.append(result.stderr.count("Building the N2G graph of"))
        lines = (wiki / "out" / "n2g.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]

    echoes = []
    rows = run()
    assert loads[0][3] == "rev1" and echoes == [2]
    cached = next((wiki / "work").rglob("*.json")).read_text()
    assert cached.startswith('{\n "slug"')  # indented, to read and diff
    assert sorted(built) == ["toy/L1/N2-positive", "toy/L1/N3-positive"] and len(loads) == 1
    assert len(rows) == 3
    # Every window is "t" at 1.0 and the threshold is 0.5, so N2G answers active each time.
    # Two of the four detection windows are active. The fuzzing windows mark no token, so
    # N2G answers "not correct" each time, which is right for one of the two.
    assert all(r["baseline"] == {"detection": 0.5, "fuzzing": 0.5, "embedding": None} for r in rows)
    assert rows[0]["detection_answer"] == [1, 1, 1, 1] and rows[0]["fuzzing_answer"] == [0, 0]
    page = (wiki / "out" / "n2g.md").read_text()
    assert "3 experiments, 2 patterns in all. 0 experiments" in page
    rows_again = run()  # the cached graphs are read, nothing is built or loaded again
    assert len(built) == 2 and len(loads) == 1 and rows_again == rows


def test_a_row_answers_inactive_below_the_threshold(record):
    from openinterpretability.cli_baseline import n2g_row
    from tests.test_baseline import scores
    from tests.test_cli_baseline import _record

    stored = scores()
    marked = [w.model_copy(update={"highlighted": [0]}) for w in stored.fuzzing_windows]
    stored = stored.model_copy(update={"fuzzing_windows": marked})
    weak = Graph(slug="s", examples_sha256="h", patterns=[Pattern(tokens=["t"], activation=0.3)])
    row = n2g_row(_record(record, explanation_scores=stored), weak)  # the threshold is 0.5
    assert row.detection_answer == [0, 0, 0, 0] and row.fuzzing_answer == [0, 0]
    assert row.baseline_explanation == row.reading == describe(weak)
