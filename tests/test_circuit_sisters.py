"""Sister circuits: a circuit experiment's task run on another model (circuit_sisters.py, #4440)."""

import json
import random
from datetime import UTC, datetime

import pytest
from click.testing import CliRunner

from openinterpretability import cli as cli_module
from openinterpretability.cli import cli
from openinterpretability.core.records import circuit_records as cr
from openinterpretability.crossmodel import circuit_sisters as cs
from openinterpretability.crossmodel.head_sisters import HeadSisterMatch, HeadSisterRow
from openinterpretability.crossmodel.sisters import SisterMatch, SisterRow
from openinterpretability.harness import circuit_measures as cm
from openinterpretability.harness.hooks import NeuronHookRunner
from tests.conftest import FakeTokenizer

SOURCE, OTHER = "src/model", "other/model"
PAIRS = [
    cr.PromptPair(clean="abcd", corrupted="xbcd", good="e", bad="f"),
    cr.PromptPair(clean="bcde", corrupted="ycde", good="g", bad="h"),
    cr.PromptPair(clean="abcdef", corrupted="zbcdef", good="g", bad="h"),
]
COMMON = dict(model_revision=None, corpus="c", corpus_sha256="0", tokens=10, coverage=1.0)


def _record(model=SOURCE, circuit="C1", members=("L0/N1", "L1/H0", "L1/N5"), when=1):
    task = cr.CircuitTask(name="t", description="d", pairs=PAIRS)
    hypothesis = cr.CircuitHypothesis(
        model_name=model, circuit_id=circuit, task=task, members=list(members),
        explanation="e", submitting_agent_model="external/a",
    )  # fmt: skip
    probes = cr.CircuitProbes(holdouts=PAIRS[:1], negative_tasks=[task], reviewer_agent_model="b")
    measures = cr.CircuitMeasures(holdout_faithfulness=0, holdout_necessity=0.5,
                                  null_necessities=[], negative_necessities={})  # fmt: skip
    verdict = cr.CircuitVerdict(status="VERIFIED", gates={}, policy=cr.CircuitPolicy(),
                                measures=measures, reviewer_agent_model="b",
                                timestamp=datetime(2026, 1, when, tzinfo=UTC))  # fmt: skip
    return cr.CircuitRecord(hypothesis=hypothesis, probes=probes, verdict=verdict)


@pytest.fixture
def runner(tiny_gpt2):
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def _pole_row(slug, other, layer, index, back=None, pearson=0.9, revision="r1"):
    match = SisterMatch(layer=layer, neuron_idx=index, pole="positive", pearson=pearson,
                        back_slug=back or slug, back_pearson=0.9)  # fmt: skip
    return SisterRow(slug=slug, other=other, other_revision=revision, matches=[match],
                     rotated=0.1, **COMMON)  # fmt: skip


def _head_row(slug, other, layer, head, back=None, revision="r1"):
    match = HeadSisterMatch(layer=layer, head_idx=head, pearson=0.9, back_slug=back or slug,
                            back_pearson=0.9)  # fmt: skip
    return HeadSisterRow(slug=slug, other=other, other_revision=revision, matches=[match],
                         rotated=0.1, layers=2, other_layers=2, **COMMON)  # fmt: skip


def _unit(necessity, null=0.1):
    return cs.UnitSet(members=[], necessity=necessity, faithfulness=0, null=null, overlap=0)


def test_fit_pairs_drops_unequal_prompts_and_equal_targets_and_groups_by_length():
    pairs = [*PAIRS, PAIRS[0].model_copy(update={"corrupted": "xbc"}),
             PAIRS[0].model_copy(update={"bad": "e"})]  # fmt: skip
    assert cs.fit_pairs(FakeTokenizer(), pairs) == {4: PAIRS[:2], 6: PAIRS[2:]}


def test_groups_weight_each_part_by_its_pair_count(monkeypatch):
    values = {"a": 1.0, "b": 4.0}
    monkeypatch.setattr(cm, "ablated", lambda runner, task, means, members, keep: values[task])
    groups = cs.Groups(["a", "b"], [3, 1], [None, None])
    assert groups.ablated(None) == pytest.approx(7 / 4)
    with pytest.raises(ValueError):
        cs.Groups(["a", "b"], [3], [None, None]).ablated(None)


def test_groups_sum_attribution_over_the_parts(monkeypatch):
    unit = cm.Member("N", 0, 1)
    monkeypatch.setattr(cm, "attribution", lambda runner, task: {unit: task})
    assert cs.Groups([1.5, 2.0], [1, 1], [None, None]).attribution(None) == {unit: 3.5}


def test_a_unit_set_passes_above_the_floor_and_above_its_null():
    policy = cr.CircuitPolicy()
    assert _unit(policy.min_necessity, null=0).passes(policy)
    assert not _unit(policy.min_necessity - 1e-6, null=-1).passes(policy)
    assert not _unit(0.5, null=0.5).passes(policy)


def test_the_sister_circuit_is_the_passing_circuit_of_highest_necessity():
    row = cs.SisterCircuitRow.model_construct(
        circuits={"C1": _unit(0.3), "C2": _unit(0.6), "C3": _unit(0.9, null=0.95)}
    )
    assert row.sister_circuit() == "C2"
    assert row.sister_circuit(cr.CircuitPolicy(min_necessity=0.7)) is None


def test_members_map_through_their_sisters_and_the_positive_pole_wins():
    neurons = {
        "src/L0/N1-negative": [_pole_row("src/L0/N1-negative", OTHER, 1, 7)],
        "src/L0/N1-positive": [
            _pole_row("src/L0/N1-positive", OTHER, 1, 8),
            _pole_row("src/L0/N1-positive", "third", 0, 9),
        ],  # fmt: skip
        "src/L0/N2-negative": [_pole_row("src/L0/N2-negative", OTHER, 1, 3)],
        "src/L0/N3-positive": [_pole_row("src/L0/N3-positive", OTHER, 1, 4, back="x")],
    }
    heads = [_head_row("src/L1/H0", OTHER, 1, 1), _head_row("src/L1/H1", OTHER, 0, 0, back="x"),
             _head_row("src/L1/H2", "third", 0, 0)]  # fmt: skip
    members = ["L0/N1", "L0/N2", "L0/N3", "L0/N4", "L1/H0", "L1/H1", "L1/H2"]
    assert cs.sister_map("src", members, OTHER, neurons, heads) == {
        "L0/N1": "L1/N8", "L0/N2": "L1/N3", "L1/H0": "L1/H1",
    }  # fmt: skip


def test_a_row_measures_the_task_members_the_sisters_and_each_circuit(runner):
    circuits = {"C1": [cm.Member("N", 0, 2), cm.Member("H", 1, 1)], "C2": []}
    row = cs.sister_row(runner, "20260101T000000Z", _record(), OTHER,
                        mapped={"L0/N1": "L1/N3"}, circuits=circuits, null_sets=3,
                        revision="r1")  # fmt: skip
    assert (row.source, row.experiment, row.status, row.task) == (
        "src--model/C1",
        "20260101T000000Z",
        "VERIFIED",
        "t",
    )
    assert (row.other, row.other_revision, row.pairs, row.pairs_kept) == (OTHER, "r1", 3, 3)
    assert 0 <= row.positive_share <= 1 and len(row.task_members.members) == 3
    assert row.task_members.overlap == 3
    assert row.sister_mapped.members == ["L1/N3"] and list(row.circuits) == ["C1"]
    assert row.circuits["C1"].members == ["L0/N2", "L1/H1"]


def test_a_row_rounds_its_measures_and_a_task_with_no_sisters_has_none(runner):
    row = cs.sister_row(runner, "e", _record(), OTHER, mapped={}, circuits={}, null_sets=1,
                        revision=None)  # fmt: skip
    assert row.sister_mapped is None and row.circuits == {}
    unit = row.task_members
    for value in (row.clean_metric, row.positive_share, unit.necessity, unit.faithfulness,
                  unit.null):  # fmt: skip
        assert value == round(value, 4)


def test_a_rows_task_metrics_are_the_mean_and_the_share_above_0(runner, monkeypatch):
    metrics = [-1.0, 0.0, 0.5, 2.123456]
    monkeypatch.setattr(cs.Groups, "clean_metrics", lambda self, runner: metrics)
    row = cs.sister_row(runner, "e", _record(), OTHER, mapped={}, circuits={}, null_sets=1,
                        revision=None)  # fmt: skip
    assert (row.pairs_kept, row.clean_metric, row.positive_share) == (4, 0.4059, 0.5)


def test_every_unit_set_of_a_row_uses_the_rows_seed(runner, monkeypatch):
    seeds = []
    real = cs.unit_set

    def spy(*args):
        seeds.append(args[-1])
        return real(*args)

    monkeypatch.setattr(cs, "unit_set", spy)
    cs.sister_row(runner, "e", _record(), OTHER, mapped={"L0/N1": "L1/N3"},
                  circuits={"C1": [cm.Member("N", 0, 2)]}, null_sets=1, revision=None,
                  seed=7)  # fmt: skip
    assert seeds == [7, 7, 7]


def test_a_unit_sets_null_comes_from_random_sets_like_it(runner, monkeypatch):
    groups = cs.Groups.of(runner, cs.fit_pairs(runner.tokenizer, PAIRS))
    members = [cm.Member("N", 0, 1), cm.Member("H", 1, 0)]
    drawn = []
    real = cm.random_like

    def spy(runner_, members_, rng):
        drawn.append(members_)
        return real(runner_, members_, rng)

    monkeypatch.setattr(cm, "random_like", spy)
    found = cs.unit_set(runner, groups, members, members[:1], null_sets=5, seed=0)
    assert drawn == [members] * 5 and found.overlap == 1

    def ablate(chosen=(), keep=False):
        return groups.ablated(runner, chosen, keep)

    ref = cm.ratios(ablate, members)
    assert (found.necessity, found.faithfulness) == (
        round(ref["necessity"], 4),
        round(ref["faithfulness"], 4),
    )
    rng = random.Random(0)
    nulls = [cm.ratios(ablate, real(runner, members, rng))["necessity"] for _ in range(5)]
    assert found.null == round(cr.null_threshold(nulls, cr.CircuitPolicy().null_quantile), 4)


def test_a_task_that_the_other_model_cant_tokenize_is_refused(runner):
    record = _record()
    record.hypothesis.task.pairs[:] = [PAIRS[0].model_copy(update={"corrupted": "x"})]
    with pytest.raises(ValueError, match="keeps none"):
        cs.sister_row(runner, "e", record, OTHER, mapped={}, circuits={}, null_sets=1,
                      revision=None)  # fmt: skip


def test_latest_records_keeps_the_newest_experiment_of_each_circuit(tmp_path):
    for record, name in [(_record(), "20260101T000000Z"), (_record(when=2), "20260102T000000Z"),
                         (_record(circuit="C2"), "20260101T000000Z")]:  # fmt: skip
        path = tmp_path / "circuits" / "src--model" / record.hypothesis.circuit_id / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(record.model_dump_json())
    found = cs.latest_records(tmp_path)
    assert [(e, r.hypothesis.circuit_id) for e, r in found] == [
        ("20260102T000000Z", "C1"),
        ("20260101T000000Z", "C2"),
    ]


def test_registry_circuits_are_parsed_from_unit_pages(tmp_path):
    path = tmp_path / "other--model.jsonl"
    event = {
        "date": "2026-01-01",
        "event": "new",
        "id": "C1",
        "members": ["models/other--model/L1/N3.html", "models/other--model/L0/H1.html"],
    }
    path.write_text(json.dumps(event) + "\n")
    assert cs.registry_circuits(OTHER, tmp_path) == {
        "C1": [cm.Member("H", 0, 1), cm.Member("N", 1, 3)]
    }


def test_the_search_writes_each_pair_once_and_skips_a_records_own_model(runner, tmp_path):
    out, loads = tmp_path / "rows.jsonl", []

    def load(name, revision):
        loads.append((name, revision))
        return runner

    rows = {"src/L0/N1-positive": [_pole_row("src/L0/N1-positive", OTHER, 1, 3, revision="r2"),
                                   _pole_row("src/L0/N1-positive", OTHER, 1, 3, revision="r2"),
                                   _pole_row("src/L0/N1-positive", "third", 1, 3)]}  # fmt: skip
    # The head rows pin r1 three times and the pole rows pin r2 twice, so r1 wins.
    heads = [_head_row(f"src/L1/H{h}", OTHER, 1, 1, revision="r1") for h in (0, 5, 6)]
    records = [("e1", _record(model="src")), ("e2", _record(model=OTHER))]
    kwargs = dict(neuron_rows=rows, head_rows=heads, circuits_dir=tmp_path, null_sets=1,
                  echo=lambda _: None)  # fmt: skip
    assert cs.circuit_sisters(records, load, out, [OTHER], **kwargs) == 1
    assert loads == [(OTHER, "r1")]
    [row] = cs.load_rows(out)
    assert (row.source, row.other, row.other_revision, row.mapped) == (
        "src/C1",
        OTHER,
        "r1",
        {"L0/N1": "L1/N3", "L1/H0": "L1/H1"},
    )
    assert cs.circuit_sisters(records, load, out, [OTHER], **kwargs) == 0
    assert loads == [(OTHER, "r1")]  # nothing left, so no model is loaded


def test_the_search_takes_the_policys_null_sets_by_default(runner, tmp_path, monkeypatch):
    found = []
    monkeypatch.setattr(cs, "sister_row", lambda *a, null_sets, **k: found.append(null_sets))
    with pytest.raises(AttributeError):  # the spy returns no row to write
        cs.circuit_sisters([("e1", _record())], lambda name, revision: runner,
                           tmp_path / "rows.jsonl", [OTHER], neuron_rows={}, head_rows=[],
                           circuits_dir=tmp_path, echo=lambda _: None)  # fmt: skip
    assert found == [cr.CircuitPolicy().null_sets]


def test_the_command_runs_every_configured_model_and_needs_a_record(runner, tmp_path,
                                                                     monkeypatch):  # fmt: skip
    loads = []

    def load(model, device, dtype, revision=None):
        loads.append((model, device, dtype))
        return runner

    monkeypatch.setattr(cli_module, "_load_runner", load)
    monkeypatch.chdir(tmp_path)
    wiki, out = tmp_path / "wiki", tmp_path / "rows.jsonl"
    args = ["circuit-sisters", "--wiki-dir", str(wiki), "--out", str(out), "--null-sets", "1"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0 and "no circuit experiments" in result.output
    path = wiki / "circuits" / "src--model" / "C1" / "20260101T000000Z.json"
    path.parent.mkdir(parents=True)
    path.write_text(_record().model_dump_json())
    (tmp_path / "pyproject.toml").write_text(
        '[tool.openinterpretability]\nmodels = ["src/model", "other/model"]\n'
    )
    result = CliRunner().invoke(cli, [*args, "--device", "cpu", "--dtype", "bfloat16"])
    assert result.exit_code == 0, result.output
    assert loads == [(OTHER, "cpu", "bfloat16")] and "1 rows" in result.output
