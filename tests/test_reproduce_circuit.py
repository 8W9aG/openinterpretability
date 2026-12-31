"""Reproducing a circuit record: its review run again and compared (#4314)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openinterpretability.circuit_review import review
from openinterpretability.cli.archive.cli_reproduce import _Reproducer
from openinterpretability.core.record_kinds import reproducible
from openinterpretability.core.records import circuit_records as cr
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.reproduction.reproduce import Tolerance
from openinterpretability.reproduction.reproduce_circuit import check_path
from tests.conftest import FakeTokenizer

PAIR = cr.PromptPair(clean="abcd", corrupted="xbcd", good="e", bad="f")
TASK = cr.CircuitTask(name="t", description="d", pairs=[PAIR])
OTHER_PAIR = cr.PromptPair(clean="bcda", corrupted="bcdx", good="a", bad="b")
OTHER = cr.CircuitTask(name="o", description="d", pairs=[OTHER_PAIR])
HYPOTHESIS = cr.CircuitHypothesis(model_name="toy/model", circuit_id="C1", explanation="e",
                                  submitting_agent_model="external/a", task=TASK,
                                  members=["L0/N1", "L1/H0"])  # fmt: skip
PROBES = cr.CircuitProbes(holdouts=[PAIR], negative_tasks=[TASK, OTHER],
                          reviewer_agent_model="external/b")  # fmt: skip


@pytest.fixture
def runner(tiny_gpt2):
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


@pytest.fixture
def written(tmp_path, runner):
    """A circuit record reviewed by the tiny model, under wiki/circuits/, as JSON."""
    record = review(runner, HYPOTHESIS, PROBES, cr.CircuitPolicy())
    path = tmp_path / "wiki" / "circuits" / "toy--model" / "C1" / "20261220T000000Z.json"
    path.parent.mkdir(parents=True)
    path.write_text(record.model_dump_json(indent=1), encoding="utf-8")
    return path


class Stub:
    """The parts of ``_Reproducer`` that a circuit check reads."""

    def __init__(self, runner, refusal=None):
        self.runner, self.refusal, self.loads, self.asked = runner, refusal, [], []
        self.tolerance = Tolerance()

    def model_refusal(self, model, revision):
        self.asked.append((model, revision))
        return self.refusal

    def load(self, model, revision, dtype, attn):
        self.loads.append((model, revision, dtype, attn))
        return self.runner


def _edit(path: Path, change) -> Path:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _measures(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["verdict"]["measures"]


def test_an_unchanged_record_reproduces_in_float32(written, runner):
    stub = Stub(runner)
    assert check_path(stub, written) == ("REPRODUCED", [], [])
    assert stub.asked == [("toy/model", None)]
    assert stub.loads == [("toy/model", None, "float32", None)]


def test_the_pinned_revision_is_checked_and_loaded(written, runner):
    def change(data):
        data["hypothesis"]["model_revision"] = "abc123"

    stub = Stub(runner)
    assert check_path(stub, _edit(written, change)) == ("REPRODUCED", [], [])
    assert stub.asked == [("toy/model", "abc123")]
    assert stub.loads == [("toy/model", "abc123", "float32", None)]


@pytest.mark.parametrize("name", ["holdout_faithfulness", "holdout_necessity"])
def test_an_edited_measure_fails(written, runner, name):
    true = _measures(written)[name]

    def change(data):
        data["verdict"]["measures"][name] = true + 0.05

    status, problems, _ = check_path(Stub(runner), _edit(written, change))
    assert status == "FAILED"
    assert problems == [f"{name}: recorded {true + 0.05}, reproduced {true}"]


def test_an_invented_negative_task_measure_fails(written, runner):
    def change(data):
        data["verdict"]["measures"]["negative_necessities"]["invented"] = 0.0

    status, problems, _ = check_path(Stub(runner), _edit(written, change))
    assert status == "FAILED"
    assert problems == ["negative_necessities[invented]: recorded 0.0, reproduced None"]


def test_a_changed_status_and_gate_fail(written, runner):
    data = json.loads(written.read_text(encoding="utf-8"))["verdict"]
    status_was, gate_was = data["status"], data["gates"]["specificity"]
    status_now = "VERIFIED" if status_was != "VERIFIED" else "REJECTED"

    def change(data):
        data["verdict"]["status"] = status_now
        data["verdict"]["gates"]["specificity"] = not gate_was

    status, problems, _ = check_path(Stub(runner), _edit(written, change))
    assert status == "FAILED"
    assert problems == [
        f"status: recorded {status_now}, reproduced {status_was}",
        f"gate specificity: recorded {not gate_was}, reproduced {gate_was}",
    ]


def test_a_gate_on_one_side_only_fails(written, runner):
    def change(data):
        data["verdict"]["gates"]["invented"] = True

    status, problems, _ = check_path(Stub(runner), _edit(written, change))
    assert status == "FAILED"
    assert problems == ["gate invented: recorded True, reproduced None"]


def test_another_circuit_protocol_fails_unmeasured(written, runner):
    def change(data):
        data["verdict"]["policy"]["protocol_version"] = "0.9"

    stub = Stub(runner)
    status, problems, _ = check_path(stub, _edit(written, change))
    assert status == "FAILED" and stub.loads == []
    assert problems == [
        f"judged under circuit protocol 0.9, but this harness implements "
        f"{cr.CIRCUIT_PROTOCOL_VERSION}"
    ]


def test_a_non_default_circuit_policy_fails_unmeasured(written, runner):
    def change(data):
        data["verdict"]["policy"]["min_necessity"] = 0.0

    stub = Stub(runner)
    status, problems, _ = check_path(stub, _edit(written, change))
    assert status == "FAILED" and stub.loads == []
    assert problems == [
        f"its circuit policy is not protocol {cr.CIRCUIT_PROTOCOL_VERSION}'s default policy"
    ]


def test_a_refused_model_fails_unloaded(written, runner):
    stub = Stub(runner, refusal="model toy/model is not on the allow-list")
    assert check_path(stub, written) == ("FAILED", ["model toy/model is not on the allow-list"], [])
    assert stub.loads == []


def test_an_invalid_record_fails(written, runner):
    written.write_text("{}", encoding="utf-8")
    assert check_path(Stub(runner), written) == ("FAILED", ["invalid circuit record"], [])


def test_a_pair_of_two_token_counts_fails(written, runner):
    def change(data):
        data["probes"]["holdouts"][0]["corrupted"] = "xbcde"

    status, problems, _ = check_path(Stub(runner), _edit(written, change))
    assert status == "FAILED"
    assert problems == ["every prompt must have the same token count; got [4, 5]"]


def test_reproduce_reaches_the_circuit_check(written, runner, monkeypatch):
    reproducer = _Reproducer(signers="", landed={}, tolerance=Tolerance(), scan_corpora={},
                             allowed_models=(), device="cpu")  # fmt: skip
    monkeypatch.setattr(_Reproducer, "load", lambda self, *args: runner)
    assert reproducer.check(written) == ("REPRODUCED", [], [])


def test_circuit_records_are_reproducible_kinds():
    assert reproducible("wiki/circuits/m/C1/20261220T000000Z.json")
    assert not reproducible("wiki/circuits/m/C1/notes.md")
