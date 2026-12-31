"""The leave-one-out over reviewers (scripts/reviewer_leave_one_out.py, issue #8698)."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from click.testing import CliRunner

_SPEC = importlib.util.spec_from_file_location(
    "reviewer_leave_one_out",
    Path(__file__).parents[1] / "scripts" / "reviewer_leave_one_out.py",
)
rlo = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rlo)

NAMES = list(rlo.REVIEWERS)


def _gates(**failed) -> dict:
    return {"gates": {g: g not in failed for g in rlo.PROBE_GATES}}


def _unit(name: str, **arms) -> dict:
    """A unit row whose arms are ``True`` (caught) or ``False`` (passed) per reviewer."""
    return {
        "unit": name,
        "arms": {r: _gates(**({"specificity": 1} if c else {})) for r, c in arms.items()},
    }


def _partner(idx: int, pole: str):
    return SimpleNamespace(
        neuron_idx=idx, pole=pole, model_dump=lambda: {"neuron_idx": idx, "pole": pole}
    )


def _submission(partners, neuron_idx=5, pole="positive"):
    ident = SimpleNamespace(neuron_idx=neuron_idx, pole=pole)
    return SimpleNamespace(identifier=ident, correlated_neurons=partners)


def test_partner_of_takes_first_partner_with_the_same_pole_and_another_neuron():
    sub = _submission([_partner(5, "positive"), _partner(7, "negative"), _partner(9, "positive")])
    assert rlo.partner_of(sub) == {"neuron_idx": 9, "pole": "positive"}


def test_partner_of_is_none_without_a_match():
    assert rlo.partner_of(_submission([_partner(7, "negative")])) is None
    assert rlo.partner_of(_submission([])) is None


def test_caught_when_any_probe_gate_fails():
    assert not rlo.caught(_gates())
    for gate in rlo.PROBE_GATES:
        assert rlo.caught(_gates(**{gate: 1}))


def test_caught_by_chosen_gates_only():
    row = _gates(sensitivity=1)
    assert not rlo.caught(row, ("specificity",))
    assert rlo.caught(row, ("specificity", "sensitivity"))


def test_leave_one_out_by_one_gate():
    units = [
        {"unit": "s00", "arms": {"sonnet": _gates(specificity=1), "opus": _gates(sensitivity=1)}},
    ]
    both = rlo.leave_one_out(units, ["sonnet", "opus"])
    assert both["caught_by_all"] == 1
    spec = rlo.leave_one_out(units, ["sonnet", "opus"], ("specificity",))
    assert spec["reviewers"]["sonnet"]["only"] == 1
    assert spec["reviewers"]["opus"]["caught"] == 0


def test_caught_ignores_the_proposers_gates():
    row = {"gates": {g: True for g in rlo.PROBE_GATES} | {"counterfactual_reproduction": False}}
    assert not rlo.caught(row)


def test_verdicts_by_reviewer():
    unit = _unit("s00", sonnet=True, opus=False)
    assert rlo.verdicts(unit) == {"sonnet": True, "opus": False}


def test_leave_one_out_counts_only_catches_and_agreement():
    units = [
        _unit("s00", sonnet=True, opus=False, haiku=False),  # only sonnet
        _unit("s01", sonnet=True, opus=True, haiku=True),  # all
        _unit("s02", sonnet=False, opus=False, haiku=False),  # none
        _unit("s03", sonnet=False, opus=True, haiku=True),  # two
        _unit("s04", sonnet=True, opus=False),  # no haiku: left out
    ]
    out = rlo.leave_one_out(units, NAMES)
    assert out["units"] == 4
    assert out["reviewers"]["sonnet"] == {"caught": 2, "only": 1, "only_units": ["s00"]}
    assert out["reviewers"]["opus"] == {"caught": 2, "only": 0, "only_units": []}
    assert out["reviewers"]["haiku"]["caught"] == 2
    assert (out["caught_by_all"], out["caught_by_none"], out["caught_by_some"]) == (1, 1, 3)
    assert out["pairs"] == {"sonnet/opus": 2, "sonnet/haiku": 2, "opus/haiku": 4}


def test_load_units_and_report(tmp_path, monkeypatch):
    work = tmp_path / "work"
    for name, caught in (("s00", True), ("s01", False)):
        out = work / name
        for reviewer in NAMES:
            (out / reviewer).mkdir(parents=True)
            row = _gates(**({"sensitivity": 1} if caught else {}))
            (out / reviewer / "result.json").write_text(json.dumps(row))
        (out / "unit.json").write_text(json.dumps({"unit": name}))
    (work / "s00" / "reused.json").write_text(json.dumps({"outcome": "x"}))
    monkeypatch.setattr(rlo, "WORK", work)

    units = rlo.load_units()
    assert [u["unit"] for u in units] == ["s00", "s01"]
    assert units[0][rlo.REUSED] == {"outcome": "x"}
    assert units[1][rlo.REUSED] is None
    assert set(units[0]["arms"]) == set(NAMES)

    target = tmp_path / "out.jsonl"
    result = CliRunner().invoke(rlo.cli, ["report", "--out", str(target)])
    assert result.exit_code == 0, result.output
    assert len(target.read_text().splitlines()) == 2
    summary = json.loads(result.output.split("\n", 1)[1])
    assert summary["all probe gates"]["caught_by_all"] == 1
    assert summary["all probe gates"]["caught_by_none"] == 1
    assert summary["sensitivity"]["caught_by_all"] == 1
    assert set(summary) == {"all probe gates", *rlo.PROBE_GATES}


def test_load_units_skips_reviewers_without_a_result(tmp_path, monkeypatch):
    out = tmp_path / "s00"
    (out / "sonnet").mkdir(parents=True)
    (out / "sonnet" / "result.json").write_text(json.dumps(_gates()))
    (out / "unit.json").write_text(json.dumps({"unit": "s00"}))
    monkeypatch.setattr(rlo, "WORK", tmp_path)
    (unit,) = rlo.load_units()
    assert list(unit["arms"]) == ["sonnet"]


class _Ident(SimpleNamespace):
    def model_copy(self, update):
        return _Ident(**{**vars(self), **update})

    def __str__(self):
        return f"{self.model_name}/N{self.neuron_idx}"


def _ident(neuron_idx=5):
    return _Ident(model_name="m", layer=2, neuron_idx=neuron_idx, pole="positive")


class _Sub(SimpleNamespace):
    def model_copy(self, update):
        return _Sub(**{**vars(self), **update})

    def model_dump_json(self, indent=None):
        return json.dumps({"id": self.identifier.neuron_idx})


def _record(sha="builtin"):
    sub = _Sub(
        identifier=_ident(),
        correlated_neurons=[_partner(9, "positive")],
        provenance=SimpleNamespace(corpus_sha256=sha),
        top_examples=[SimpleNamespace(text="a"), SimpleNamespace(text="b")],
    )
    return SimpleNamespace(submission=sub)


def _scan(*texts, peak=1.0):
    examples = [SimpleNamespace(text=t, max_activation=peak) for t in texts]
    return SimpleNamespace(examples=examples, values=None)


def test_unit_row_counts_the_top_examples_that_both_neurons_share():
    sub = _record().submission
    row = rlo.unit_row("s00", Path("rec.json"), sub, {"neuron_idx": 9}, _scan("b", "c", "d"))
    assert row == {
        "unit": "s00",
        "record": "rec.json",
        "model": "m",
        "layer": 2,
        "neuron": 5,
        "pole": "positive",
        "partner": {"neuron_idx": 9},
        "top_example_overlap": 1,
        "top_examples": 3,
    }


def _patch_arm(monkeypatch, valid=True):
    import null_calibration

    import openinterpretability.agents.reviewer as reviewer
    import openinterpretability.core.schemas as schemas

    class Probes:
        @staticmethod
        def model_validate_json(text):
            if not valid:
                raise ValueError("bad json")
            return SimpleNamespace(probes=["p"])

    record = SimpleNamespace(verdict=SimpleNamespace(reviewer_agent_model="rev-model"))
    monkeypatch.setattr(reviewer, "ProbeSet", Probes)
    monkeypatch.setattr(
        schemas,
        "AuditRecord",
        SimpleNamespace(model_validate_json=lambda text: record),
    )
    monkeypatch.setattr(null_calibration, "probes_from_verdict", lambda verdict: ["old"])
    calls = []

    def review(sub, runner, probes, model_name):
        calls.append((probes, model_name))
        return {"outcome": "REJECTED"}

    monkeypatch.setattr(null_calibration, "review_probes", review)
    return calls


def test_measure_arm_writes_a_reviewers_result(tmp_path, monkeypatch):
    calls = _patch_arm(monkeypatch)
    where = tmp_path / "opus"
    where.mkdir()
    (where / "review.probes.json").write_text("{}")
    rlo._measure_arm({}, SimpleNamespace(identifier="id"), None, "opus", where, tmp_path)
    assert calls == [(["p"], rlo.REVIEWERS["opus"])]
    assert json.loads((where / "result.json").read_text()) == {"outcome": "REJECTED"}


def test_measure_arm_measures_the_probes_of_a_on_b(tmp_path, monkeypatch):
    calls = _patch_arm(monkeypatch)
    record = tmp_path / "record.json"
    record.write_text("{}")
    unit = {"record": str(record)}
    rlo._measure_arm(unit, SimpleNamespace(identifier="id"), None, rlo.REUSED, tmp_path, tmp_path)
    assert calls == [(["old"], "rev-model")]
    assert (tmp_path / "reused.json").exists()


def test_measure_arm_skips_invalid_probes(tmp_path, monkeypatch):
    calls = _patch_arm(monkeypatch, valid=False)
    where = tmp_path / "haiku"
    where.mkdir()
    (where / "review.probes.json").write_text("{}")
    rlo._measure_arm({}, SimpleNamespace(identifier="id"), None, "haiku", where, tmp_path)
    assert calls == []
    assert not (where / "result.json").exists()


def test_measure_loads_each_model_once_and_skips_finished_units(tmp_path, monkeypatch):
    import openinterpretability.cli as cli
    import openinterpretability.core.schemas as schemas

    monkeypatch.setattr(rlo, "WORK", tmp_path)
    for name in ("s00", "s01", "s02"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "unit.json").write_text("{}")
        (tmp_path / name / "submission.json").write_text("{}")
    (tmp_path / "s00" / "opus").mkdir()
    (tmp_path / "s00" / "opus" / "review.probes.json").write_text("{}")
    (tmp_path / "s01" / "opus").mkdir()
    (tmp_path / "s01" / "opus" / "review.probes.json").write_text("{}")
    (tmp_path / "s01" / "opus" / "result.json").write_text("{}")
    (tmp_path / "s01" / "reused.json").write_text("{}")  # nothing left to measure on s01
    (tmp_path / "s02" / "reused.json").write_text("{}")
    sub = SimpleNamespace(identifier=SimpleNamespace(model_name="m"))
    monkeypatch.setattr(
        schemas, "NeuronAuditSubmission", SimpleNamespace(model_validate_json=lambda t: sub)
    )
    loaded, arms = [], []
    monkeypatch.setattr(cli, "_load_runner", lambda *a: loaded.append(a) or "runner")
    monkeypatch.setattr(rlo, "_measure_arm", lambda *a: arms.append(a[3]))
    rlo.measure.callback()
    assert loaded == [("m", "auto", "float32")]
    assert arms == ["opus", rlo.REUSED]


def _patch_prepare(monkeypatch, tmp_path, scans):
    import null_calibration

    import openinterpretability.cli as cli
    import openinterpretability.cli.auditing.cli_evidence as cli_evidence
    import openinterpretability.cli.auditing.cli_review as cli_review
    import openinterpretability.scans.evidence as evidence

    class Unauditable(Exception):
        pass

    pairs = [(Path(f"r{i}.json"), _record(sha="builtin" if i else "other")) for i in range(5)]
    pairs.append((Path("none.json"), SimpleNamespace(submission=_submission([]))))
    monkeypatch.setattr(null_calibration, "verified_units", lambda wiki, models: pairs)
    monkeypatch.setattr(null_calibration, "scan_request", lambda sub, null, source: source)
    monkeypatch.setattr(null_calibration, "scan_texts", lambda run, request, samples: [])
    monkeypatch.setattr(null_calibration, "null_submission", lambda sub, null, scan: sub)
    monkeypatch.setattr(cli, "_load_runner", lambda *a: "runner")
    monkeypatch.setattr(cli_evidence, "open_scan_cache", lambda flag: None)
    prompts = []
    monkeypatch.setattr(
        cli_review, "write_review_prompt", lambda sub, path, n, flag: prompts.append(path)
    )
    queue = iter(scans)
    monkeypatch.setattr(evidence, "read_corpus", lambda path: (None, None, "builtin"))
    monkeypatch.setattr(evidence, "run_scan", lambda *a: next(queue))
    monkeypatch.setattr(evidence, "Unauditable", Unauditable)

    def check(null, values, peak):
        if peak == 2.0:
            raise Unauditable

    monkeypatch.setattr(evidence, "check_default_on", check)
    monkeypatch.setattr(rlo, "WORK", tmp_path / "work")
    return prompts


def test_prepare_keeps_live_scans_and_drops_dead_and_default_on_ones(tmp_path, monkeypatch):
    scans = [_scan(), _scan("a", peak=0.0), _scan("a", peak=2.0), _scan("a", "x"), _scan("b")]
    prompts = _patch_prepare(monkeypatch, tmp_path, scans)
    (tmp_path / "wiki").mkdir()
    (tmp_path / "corpus.jsonl").write_text("")
    args = ["--wiki", tmp_path / "wiki", "--corpus", tmp_path / "corpus.jsonl", "--n", "2"]
    result = CliRunner().invoke(rlo.prepare, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    assert "2 units; dropped {'dead': 2, 'default_on': 1}" in result.output
    work = tmp_path / "work"
    assert sorted(p.name for p in work.iterdir()) == ["s00", "s01"]
    assert json.loads((work / "s00" / "unit.json").read_text())["top_example_overlap"] == 1
    assert len(prompts) == 2 * len(rlo.REVIEWERS)


def test_prepare_skips_a_unit_that_is_already_written(tmp_path, monkeypatch):
    prompts = _patch_prepare(monkeypatch, tmp_path, [_scan("a")])
    (tmp_path / "work" / "s00").mkdir(parents=True)
    (tmp_path / "work" / "s00" / "unit.json").write_text("{}")
    (tmp_path / "wiki").mkdir()
    (tmp_path / "corpus.jsonl").write_text("")
    args = ["--wiki", str(tmp_path / "wiki"), "--corpus", str(tmp_path / "corpus.jsonl")]
    result = CliRunner().invoke(rlo.prepare, args + ["--n", "2"])
    assert result.exit_code == 0, result.output
    assert "2 units" in result.output
    assert len(prompts) == len(rlo.REVIEWERS)
