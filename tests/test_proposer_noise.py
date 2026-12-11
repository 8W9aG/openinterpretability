"""The proposer side of prompt A/B noise (scripts/proposer_noise.py, #5766)."""

import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

ROOT = Path(__file__).parents[1]
_SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("proposer_noise", _SCRIPTS / "proposer_noise.py")
pn = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pn)

# A stored record, kept as a fixture because mutation testing doesn't copy wiki/experiments.
NEURON = ROOT / "tests" / "fixtures" / "pythia-70m-L2-N664-record.json"
HEAD = ROOT / "tests" / "fixtures" / "qwen2.5-1.5b-L13-H7-record.json"
PYTHIA = "EleutherAI/pythia-70m"


class _Id(SimpleNamespace):
    def __str__(self):
        return self.unit


def _record(model, unit, protocol=pn.PROTOCOL, selection="random"):
    sub = SimpleNamespace(
        identifier=_Id(model_name=model, unit=unit, layer=3, neuron_idx=7, pole="negative"),
        provenance=SimpleNamespace(selection=selection),
    )
    verdict = SimpleNamespace(policy=SimpleNamespace(protocol_version=protocol))
    return SimpleNamespace(submission=sub, verdict=verdict)


def test_sample_draws_distinct_eligible_units_of_each_model(monkeypatch):
    monkeypatch.setattr(pn, "MODELS", ("m1", "m2"))
    records = [
        ("p1", _record("m1", "u1")),
        ("p1b", _record("m1", "u1")),  # the same unit again: its first record stays
        ("p2", _record("m1", "u2")),
        ("p3", _record("m1", "u3", protocol="0.8")),  # an old protocol
        ("p4", _record("m1", "u4", selection="manual")),  # not a random unit
        ("p5", _record("m2", "u5")),
        ("p6", _record("m2", "u6")),
        ("p7", _record("other", "u7")),  # a model outside the sample
    ]
    drawn = pn.sample(records, 2, seed=1)
    assert sorted(path for path, _ in drawn) == ["p1", "p2", "p5", "p6"]
    assert [r.submission.identifier.model_name for _, r in drawn] == ["m1", "m1", "m2", "m2"]
    assert drawn == pn.sample(records, 2, seed=1)  # the seed fixes the draw


def test_records_keeps_the_neuron_poles_of_the_models(tmp_path, monkeypatch):
    monkeypatch.setattr(pn, "MODELS", (PYTHIA, "Qwen/Qwen2.5-1.5B"))
    pole = tmp_path / "EleutherAI--pythia-70m" / "L2" / "N1-positive"
    pole.mkdir(parents=True)
    shutil.copy(NEURON, pole / "r.json")
    head = tmp_path / "Qwen--Qwen2.5-1.5B" / "L13" / "N5-positive"  # a head, wherever it is
    head.mkdir(parents=True)
    shutil.copy(HEAD, head / "h.json")
    other = tmp_path / "openai-community--gpt2" / "L2" / "N1-positive"  # not in MODELS
    other.mkdir(parents=True)
    shutil.copy(NEURON, other / "r.json")
    found = list(pn.records(tmp_path))
    assert [path for path, _ in found] == [pole / "r.json"]


def test_audit_command_scans_the_unit_on_the_shared_corpus(tmp_path):
    cmd = pn.audit_command(_record("m", "u"), tmp_path / "ev.json")
    joined = " ".join(cmd)
    assert "--model m --layer 3 --neuron 7 --pole negative" in joined
    assert f"--corpus {pn.CORPUS} --window-tokens {pn.WINDOW_TOKENS}" in joined
    assert f"--evidence-out {tmp_path / 'ev.json'}" in joined


def test_sample_cmd_audits_p1_once_and_copies_it(tmp_path, monkeypatch):
    record = _record("m", "u")
    monkeypatch.setattr(pn, "WORK", tmp_path)
    monkeypatch.setattr(pn, "records", lambda _wiki: iter([]))
    monkeypatch.setattr(pn, "sample", lambda rows, per, seed: [(Path("rec.json"), record)])
    ran = []

    def audit(cmd, **kw):
        ran.append(cmd)
        evidence = Path(cmd[cmd.index("--evidence-out") + 1])
        evidence.write_text('{"e": 1}')
        evidence.with_name("ev.prompt.md").write_text(
            f"answer in {evidence.parent}/ev.hypothesis.json"
        )

    monkeypatch.setattr(pn.subprocess, "run", audit)
    assert CliRunner().invoke(pn.cli, ["sample", "--no-run"]).exit_code == 0
    assert ran == []
    assert not (tmp_path / "u00" / "p2").exists()
    result = CliRunner().invoke(pn.cli, ["sample"])
    assert result.exit_code == 0, result.output
    assert len(ran) == 1
    assert (tmp_path / "u00" / "record.txt").read_text() == "rec.json"
    assert "u00: u" in result.output
    for k in (2, 3):
        folder = tmp_path / "u00" / f"p{k}"
        assert (folder / "ev.json").read_text() == '{"e": 1}'
        assert (folder / "ev.prompt.md").read_text() == f"answer in {folder}/ev.hypothesis.json"
    assert CliRunner().invoke(pn.cli, ["sample"]).exit_code == 0
    assert len(ran) == 1  # p1 has its prompt: no second audit


def test_copy_proposal_keeps_a_folder_that_has_its_prompt(tmp_path):
    for k in (1, 2):
        (tmp_path / "u03" / f"p{k}").mkdir(parents=True)
        (tmp_path / "u03" / f"p{k}" / "ev.prompt.md").write_text(f"u03/p{k}/ own")
    (tmp_path / "u03" / "p1" / "ev.json").write_text("{}")
    pn.copy_proposal(tmp_path / "u03")
    assert (tmp_path / "u03" / "p2" / "ev.prompt.md").read_text() == "u03/p2/ own"
    assert not (tmp_path / "u03" / "p2" / "ev.json").exists()
    assert (tmp_path / "u03" / "p3" / "ev.prompt.md").read_text() == "u03/p3/ own"


def test_submit_turns_each_new_hypothesis_into_a_submission(tmp_path, monkeypatch):
    for k in (1, 2):
        (tmp_path / "u00" / f"p{k}").mkdir(parents=True)
        (tmp_path / "u00" / f"p{k}" / "ev.hypothesis.json").write_text("{}")
    (tmp_path / "u00" / "p2" / "submission.json").write_text("{}")  # done already
    monkeypatch.setattr(pn, "WORK", tmp_path)
    ran = []
    monkeypatch.setattr(pn.subprocess, "run", lambda cmd, **kw: ran.append(cmd))
    result = CliRunner().invoke(pn.cli, ["submit", "--agent-model", "external/x"])
    assert result.exit_code == 0, result.output
    (cmd,) = ran
    joined = " ".join(cmd)
    assert f"--evidence {tmp_path / 'u00' / 'p1' / 'ev.json'}" in joined
    assert "--agent-model external/x" in joined
    assert f"--out {tmp_path / 'u00' / 'p1' / 'submission.json'}" in joined


def _submission():
    from openinterpretability.core.schemas import AuditRecord

    return AuditRecord.model_validate_json(NEURON.read_text()).submission


def test_with_rivals_puts_the_other_proposals_in_order():
    subs = [_submission().model_copy(update={"natural_language_explanation": e})
            for e in ("a", "b", "c")]  # fmt: skip
    assert pn.with_rivals(subs, 1).rival_explanations == ["a", "c"]
    assert pn.with_rivals(subs, 0).rival_explanations == ["b", "c"]
    assert pn.with_rivals(subs, 2).natural_language_explanation == "c"
    assert subs[1].rival_explanations != ["a", "c"]  # the original is unchanged


def _write_subs(unit, explanations):
    for k, e in enumerate(explanations, start=1):
        (unit / f"p{k}").mkdir(parents=True)
        sub = _submission().model_copy(update={"natural_language_explanation": e})
        (unit / f"p{k}" / "submission.json").write_text(sub.model_dump_json())


def test_prepare_review_writes_a_prompt_with_the_other_proposals_as_rivals(tmp_path, monkeypatch):
    _write_subs(tmp_path / "u00", ["first reading", "second reading", "third reading"])
    (tmp_path / "u01" / "p1").mkdir(parents=True)  # not every proposal is submitted
    monkeypatch.setattr(pn, "WORK", tmp_path)
    result = CliRunner().invoke(pn.cli, ["prepare-review"])
    assert result.exit_code == 0, result.output
    assert "u01: not every proposal is submitted, skipped" in result.output
    assert "u00: 3 reviewer prompts" in result.output
    prompt = (tmp_path / "u00" / "p2" / "review.prompt.md").read_text()
    assert "first reading" in prompt and "third reading" in prompt
    assert str(tmp_path / "u00" / "p2" / "review.probes.json") in prompt
    assert not (tmp_path / "u01" / "p1" / "review.prompt.md").exists()


@pytest.mark.parametrize(
    ("target", "source", "expected"),
    [(0, 0, True), (1, 0, False), (2, 0, True), (0, 1, False), (2, 1, True),
     (0, 2, False), (1, 2, True)],
)  # fmt: skip
def test_labels_for_reads_the_rival_label_in_proposal_order(target, source, expected):
    # source's own label is True; its rivals are the other proposals in order
    rivals = {0: [False, True], 1: [False, True], 2: [False, True]}[source]
    probe = {"expected_active": True, "rival_expected_active": rivals}
    assert pn.labels_for(target, source, probe) is expected


def test_labels_for_gives_none_without_a_full_set_of_rival_labels():
    probe = {"expected_active": True, "rival_expected_active": [False]}
    assert pn.labels_for(1, 0, probe) is None
    assert pn.labels_for(0, 0, probe) is True  # its own label still counts
    assert pn.labels_for(1, 0, {"expected_active": True}) is None


def _probe(source, active, own, rivals):
    return {"source": source, "active": active, "expected_active": own,
            "rival_expected_active": rivals}  # fmt: skip


def test_scores_pool_every_reviewer_and_keep_each_own_review():
    probes = [
        _probe(0, True, True, [True, False]),
        _probe(0, False, False, [True, False]),
        _probe(1, True, True, [False, True]),
        _probe(1, False, True, []),  # no rival labels: counts for proposal 1 only
        _probe(2, False, False, [False, True]),
    ]
    s = pn.scores(probes)
    # proposal 0: labels T, F, F, -, F against actual T, F, T, -, F
    assert s[0]["pooled_probes"] == 4
    assert s[0]["pooled"] == pytest.approx((0.5 + 1.0) / 2)
    assert s[0]["own"] == pytest.approx(1.0)
    # proposal 1: labels T, T, T, T, T against T, F, T, F, F: recall 1 and 0
    assert s[1]["pooled"] == pytest.approx(0.5)
    assert s[1]["pooled_probes"] == 5
    assert s[1]["own"] == pytest.approx(0.5)
    # proposal 2: labels F, F, T, -, F against T, F, T, -, F
    assert s[2]["pooled"] == pytest.approx((0.5 + 1.0) / 2)


def test_scores_give_none_with_no_probes():
    assert pn.scores([]) == {k: {"pooled": None, "pooled_probes": 0, "own": None}
                             for k in range(pn.PROPOSALS)}  # fmt: skip


def test_pooled_sd_leaves_out_single_values():
    sd, df = pn.pooled_sd([[0.5, 0.7], [0.1, 0.2, 0.3], [0.9]])
    assert df == 3
    assert sd == pytest.approx(math.sqrt((0.02 + 0.02) / 3))


def test_chi2_interval_brackets_the_sd_and_narrows_with_df():
    lo, hi = pn.chi2_interval(0.1, 40)
    assert lo < 0.1 < hi
    assert lo == pytest.approx(0.0821, abs=0.002)  # exact chi-square: 0.0821 to 0.1272
    assert hi == pytest.approx(0.1272, abs=0.003)
    lo2, hi2 = pn.chi2_interval(0.1, 400)
    assert hi2 - lo2 < hi - lo


def test_units_needed_matches_ab_variance():
    # ab-variance.md: an SD of 0.103 needs 34 units, and 0.081 needs 21
    assert pn.units_needed(0.103) == 34
    assert pn.units_needed(0.081) == 21
    assert pn.units_needed(0.1, shift=0.1) == 8


def _row(pooled, own, outcomes):
    return {
        "unit": "u", "explanations": ["a", "b", "c"],
        "reviews": [{"outcome": o} for o in outcomes],
        "scores": {str(k): {"pooled": p, "own": o, "pooled_probes": 90}
                   for k, (p, o) in enumerate(zip(pooled, own, strict=True))},
    }  # fmt: skip


def test_summary_gives_the_proposer_sd_and_the_units_needed():
    rows = [
        _row([0.6, 0.7, 0.8], [0.5, 0.7, 0.9], ["VERIFIED", "VERIFIED", "REJECTED"]),
        _row([0.9, 0.9, 0.9], [0.9, 0.8, None], ["VERIFIED"] * 3),
    ]
    s = pn.summary(rows)
    assert s["units"] == 2
    assert s["proposer_sd"] == pytest.approx(math.sqrt(0.02 / 4))
    assert s["proposer_sd_df"] == 4
    assert s["paired_sd_shared_probes"] == pytest.approx(math.sqrt(2) * s["proposer_sd"])
    assert s["units_shared_probes"] == pn.units_needed(s["paired_sd_shared_probes"])
    sep = math.sqrt(2 * s["proposer_sd"] ** 2 + pn.REVIEWER_SD[30] ** 2)
    assert s["paired_sd_separate_reviews_30"] == pytest.approx(sep)
    assert s["units_separate_reviews_30"] == pn.units_needed(sep)
    assert s["both_vary_df"] == 3  # the None leaves one own review out
    assert s["both_vary_sd_own_reviews"] == pytest.approx(math.sqrt((0.08 + 0.005) / 3))
    assert s["verified_pairs_agree"] == pytest.approx(4 / 6)
    assert s["verified_reviews"] == 5
    assert s["statuses"] == {"VERIFIED": 5, "NEEDS_REVISION": 0, "REJECTED": 1}
    assert s["rows"][1]["own"] == [0.9, 0.8, None]


def test_summary_has_no_agreement_without_pairs():
    s = pn.summary([_row([0.5, 0.6, 0.7], [0.5, 0.6, 0.7], [])])
    assert s["verified_pairs_agree"] is None


def test_report_writes_every_measured_unit(tmp_path, monkeypatch):
    for i in range(2):
        (tmp_path / f"u{i:02d}").mkdir()
        row = _row([0.6, 0.7, 0.8 - i / 10], [0.6, 0.7, 0.8], ["VERIFIED"] * 3)
        (tmp_path / f"u{i:02d}" / "result.json").write_text(json.dumps(row))
    (tmp_path / "u02").mkdir()  # not measured yet
    monkeypatch.setattr(pn, "WORK", tmp_path)
    out = tmp_path / "report.json"
    result = CliRunner().invoke(pn.cli, ["report", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["units"] == 2
    assert '"rows"' not in result.output  # the rows go to the file only


@pytest.mark.parametrize("rows", [[], [{"unit": "a", "pooled": [0.5]}, {"unit": "b"}]])
def test_dump_report_puts_each_row_on_one_line(rows):
    result = {"units": len(rows), "ci95": [0.1, 0.2], "rows": rows}
    text = pn.dump_report(result)
    assert json.loads(text) == result
    assert text.endswith("}\n")
    for row in rows:
        assert f"    {json.dumps(row)}" in [line.rstrip(",") for line in text.splitlines()]


def test_measure_pools_the_probes_and_reviews_each_proposal(tmp_path, monkeypatch):
    import null_calibration

    import openinterpretability.agents.review_measurements as rm
    import openinterpretability.cli as oi_cli
    from openinterpretability.agents.reviewer import DEFAULT_POLICY

    unit = tmp_path / "u00"
    _write_subs(unit, ["a", "b", "c"])
    (unit / "record.txt").write_text("rec.json")
    for k in range(1, 4):
        probes = [{"text": f"t{k}{i}", "rationale": "r", "expected_active": i % 2 == 0,
                   "rival_expected_active": [True, False]} for i in range(10)]  # fmt: skip
        (unit / f"p{k}" / "review.probes.json").write_text(json.dumps({"probes": probes}))
    waiting = tmp_path / "u01"  # a reviewer has not answered yet
    _write_subs(waiting, ["a", "b", "c"])
    done = tmp_path / "u02"  # measured already
    _write_subs(done, ["a", "b", "c"])
    (done / "result.json").write_text("{}")
    monkeypatch.setattr(pn, "WORK", tmp_path)
    loads = []
    monkeypatch.setattr(oi_cli, "_load_runner", lambda m, *_: loads.append(m) or "runner")
    monkeypatch.setattr(rm, "settle_first_token_floor", lambda sub, runner, pol: (sub, "u", 2.0))
    threshold = DEFAULT_POLICY.activation_threshold * 2.0

    def measure(runner, unit_obj, probes, scale, thr):
        assert (unit_obj, scale, thr) == ("u", 2.0, pytest.approx(threshold))
        # the first probe of each set is unmeasured, and every third is active
        return [SimpleNamespace(measured=i > 0, activation=2.0 if i % 3 == 0 else 0.0)
                for i in range(len(probes))], None, None  # fmt: skip

    monkeypatch.setattr(rm, "measure_probes", measure)
    monkeypatch.setattr(
        null_calibration, "review_probes",
        lambda sub, runner, probes, model: {"outcome": "VERIFIED", "model": model,
                                            "explanation": sub.natural_language_explanation},
    )  # fmt: skip
    result = CliRunner().invoke(pn.cli, ["measure", "--agent-model", "external/r"])
    assert result.exit_code == 0, result.output
    assert loads == [PYTHIA]
    assert "u00: ['VERIFIED', 'VERIFIED', 'VERIFIED']" in result.output
    out = json.loads((unit / "result.json").read_text())
    assert out["explanations"] == ["a", "b", "c"]
    assert out["record"] == "rec.json"
    assert out["reviewer"] == "external/r"
    assert [r["explanation"] for r in out["reviews"]] == ["a", "b", "c"]
    assert len(out["probes"]) == 27  # 9 measured of each 10
    assert [p["source"] for p in out["probes"]] == [0] * 9 + [1] * 9 + [2] * 9
    assert [p["active"] for p in out["probes"][:3]] == [False, False, True]
    assert out["probes"][0]["text"] == "t11"
    assert out["scores"]["0"]["pooled_probes"] == 27
    assert not (waiting / "result.json").exists()
    assert json.loads((done / "result.json").read_text()) == {}
