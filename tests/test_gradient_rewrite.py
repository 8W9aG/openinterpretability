"""The #8790 rewrite of records with fields from wrong CUDA gradients."""

import json
import subprocess
from pathlib import Path

import pytest

from openinterpretability import gradient_rewrite as gr
from openinterpretability.core.schemas import AdversarialTestResult, AuditRecord

WIRING = {"method": "activations", "upstream_neurons": [], "downstream_neurons": [], "prompts": 2}


def test_parse_list_keeps_the_known_fields_only():
    text = (
        json.dumps({"record": "a.json", "fields": ["verdict.wiring", "verdict.status"]})
        + "\n\n"
        + json.dumps({"record": "b.json", "fields": list(gr.FIELDS)})
        + "\n"
    )
    assert gr.parse_list(text) == {"a.json": ("verdict.wiring",), "b.json": gr.FIELDS}


@pytest.mark.parametrize(
    ("before", "after", "fields", "expected"),
    [
        ('{"verdict": {"wiring": 1, "x": 2}}', '{"verdict": {"wiring": 3, "x": 2}}', True, True),
        ('{"verdict": {"wiring": 1, "x": 2}}', '{"verdict": {"wiring": 3, "x": 4}}', True, False),
        ('{"verdict": {"wiring": 1}}', '{"verdict": {"wiring": 1}}', True, False),
        ('{"verdict": {"wiring": 1}}', '{"verdict": {"wiring": 3}}', False, False),
        ('{"verdict": {"wiring": 1}}', "not json", True, False),
        ('{"verdict": {"x": 1}}', '{"verdict": {"x": 1, "wiring": 3}}', True, False),
        ('{"verdict": null}', '{"verdict": null, "y": 1}', True, False),
    ],
)
def test_only_fields_changed(before, after, fields, expected):
    names = ("verdict.wiring",) if fields else ()
    assert gr.only_fields_changed(before, after, names) is expected


def _git(*args):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], check=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repository with one record, listed on ``main``."""
    monkeypatch.chdir(tmp_path)
    record = Path("wiki/r.json")
    record.parent.mkdir()
    record.write_text('{"verdict": {"wiring": 1, "x": 2}}\n')
    gr.LIST.parent.mkdir(parents=True)
    gr.LIST.write_text(json.dumps({"record": "wiki/r.json", "fields": ["verdict.wiring"]}) + "\n")
    _git("init", "-q", "-b", "main")
    _git("add", ".")
    _git("commit", "-qm", "base")
    return record


def test_listed_at_reads_the_base_ref(repo):
    gr.LIST.write_text("")  # a change on the branch is not read
    assert gr.listed_at("main") == {"wiki/r.json": ("verdict.wiring",)}
    assert gr.listed_at("nope") == {}


def test_allowed_rewrite(repo):
    listed = gr.listed_at("main")
    repo.write_text('{"verdict": {"wiring": 3, "x": 2}}\n')
    assert gr.allowed_rewrite(repo, "main", listed)
    assert not gr.allowed_rewrite(repo, "main", {})
    repo.write_text('{"verdict": {"wiring": 3, "x": 5}}\n')
    assert not gr.allowed_rewrite(repo, "main", listed)
    repo.unlink()
    assert not gr.allowed_rewrite(repo, "main", listed)


def test_allowed_rewrite_needs_the_record_on_the_base_ref(repo):
    new = Path("wiki/new.json")
    new.write_text('{"verdict": {"wiring": 3}}\n')
    assert not gr.allowed_rewrite(new, "main", {"wiki/new.json": ("verdict.wiring",)})


@pytest.mark.parametrize("ascii_", [True, False])
def test_rewritten_keeps_the_other_bytes(ascii_):
    data = {"submission": {"text": "naïve “quote”", "input_attribution": 1}, "verdict": {}}
    text = json.dumps(data, ensure_ascii=ascii_) + "\n"
    assert gr.rewritten(text, {}) == text
    new = gr.rewritten(text, {"submission.input_attribution": {"a": 2}})
    data["submission"]["input_attribution"] = {"a": 2}
    assert new == json.dumps(data, ensure_ascii=ascii_) + "\n"


def test_review_prompts_are_the_counterfactuals_then_the_active_probes(record):
    def result(kind, prompt, active=True):
        return AdversarialTestResult(kind=kind, prompt=prompt, passed=True, expected_active=active)

    results = [
        *record.verdict.adversarial_test_results,
        result("positive_holdout", "h"),
        result("hard_negative", "i"),
        result("counterfactual", "c"),
        result("positive_holdout", "n", None),
    ]
    verdict = record.verdict.model_copy(update={"adversarial_test_results": results})
    record = record.model_copy(update={"verdict": verdict})
    assert gr.review_prompts(record) == ['"Hello," she said.', "h", "i"]


def test_recompute_measures_each_field_as_the_audit_did(monkeypatch, record):
    from openinterpretability.core.attribution import InputAttribution
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.core.wiring import Wiring
    from openinterpretability.harness import input_attribution as ia
    from openinterpretability.harness import wiring_activations as wa

    attribution = InputAttribution(baseline_token="_", tolerance=0.1, examples=[], distances=[])
    calls = []

    def fake_attribution(runner, examples, layer, neuron_idx, pole, *, skip_first):
        calls.append(("ia", runner, len(examples), layer, neuron_idx, pole, skip_first))
        return attribution

    def fake_wiring(runner, unit, prompts, threshold):
        calls.append(("wiring", runner, type(unit).__name__, prompts, threshold))
        return Wiring.model_validate(WIRING)

    monkeypatch.setattr(ia, "input_attribution", fake_attribution)
    monkeypatch.setattr(wa, "activation_wiring", fake_wiring)
    values = gr.recompute("runner", record, gr.FIELDS)
    assert values == {
        "submission.input_attribution": json.loads(attribution.model_dump_json()),
        "verdict.wiring": json.loads(Wiring.model_validate(WIRING).model_dump_json()),
    }
    threshold = ReviewPolicy().activation_threshold * 2.5
    assert calls == [
        ("ia", "runner", 1, 3, 117, "positive", False),
        ("wiring", "runner", "NeuronUnit", ['"Hello," she said.'], threshold),
    ]
    calls.clear()
    assert list(gr.recompute("runner", record, ("verdict.wiring",))) == ["verdict.wiring"]
    assert [c[0] for c in calls] == ["wiring"]
    calls.clear()
    only = ("submission.input_attribution",)
    assert list(gr.recompute("runner", record, only)) == list(only)
    assert [c[0] for c in calls] == ["ia"]


def test_runner_key(record):
    assert gr._runner_key(record) == ("Qwen/Qwen2.5-0.5B", None, "float32", None)


def test_runner_key_reads_the_provenance(record):
    from openinterpretability.core.schemas import ExperimentProvenance

    prov = ExperimentProvenance(
        model_revision="abc", dtype="bfloat16", corpus="c", n_snippets=1, tokens_scanned=1,
        selection="random", harness_version="0",
    )  # fmt: skip
    sub = record.submission.model_copy(update={"provenance": prov})
    record = record.model_copy(update={"submission": sub})
    assert gr._runner_key(record) == ("Qwen/Qwen2.5-0.5B", "abc", "bfloat16", None)


def _write(path: Path, record: AuditRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json.loads(record.model_dump_json())) + "\n")


def test_rewrite_all_rewrites_signs_logs_and_resumes(tmp_path, monkeypatch, record):
    monkeypatch.chdir(tmp_path)
    signed, unsigned, skipped = Path("w/a.json"), Path("w/b.json"), Path("w/c.json")
    for path in (signed, unsigned, skipped):
        _write(path, record)
    Path("w/a.json.sig").write_text("old")
    monkeypatch.setattr(
        gr, "recompute", lambda runner, rec, fields: {"verdict.wiring": WIRING} if fields else {}
    )
    loads, signs, lines = [], [], []
    log = Path("done.txt")
    listed = {
        "w/a.json": ("verdict.wiring",),
        "w/b.json": ("verdict.wiring",),
        "w/c.json": ("verdict.wiring",),
        "w/d.json": (),
    }
    wrote = gr.rewrite_all(
        listed, lambda key: loads.append(key) or "runner", signs.append, {"w/c.json"},
        lines.append, log,
    )  # fmt: skip
    assert wrote == ["w/a.json", "w/b.json"]
    assert loads == [gr._runner_key(record)]  # one load for both records
    assert signs == [signed]
    assert lines == ["[1/2] w/a.json", "[2/2] w/b.json"]
    assert log.read_text() == "w/a.json\nw/b.json\n"
    assert json.loads(signed.read_text())["verdict"]["wiring"] == WIRING
    assert json.loads(skipped.read_text())["verdict"]["wiring"] is None
    assert gr.rewrite_all(listed, None, None, {"w/a.json", "w/b.json", "w/c.json"}) == []


def test_rewrite_all_loads_each_model_when_the_key_changes(tmp_path, monkeypatch, record):
    monkeypatch.chdir(tmp_path)
    _write(Path("a.json"), record)
    _write(Path("b.json"), record)
    keys = iter([("m", None, "float32", None), ("n", None, "float32", None)])
    monkeypatch.setattr(gr, "_runner_key", lambda rec: next(keys))
    monkeypatch.setattr(gr, "recompute", lambda runner, rec, fields: {})
    loads = []
    gr.rewrite_all(
        {"a.json": ("verdict.wiring",), "b.json": ("verdict.wiring",)},
        lambda key: loads.append(key) or key[0], lambda path: None, set(), lambda line: None,
    )  # fmt: skip
    assert [k[0] for k in loads] == ["m", "n"]


def test_without_rewrites_keeps_the_other_changes(repo):
    other = Path("wiki/o.json")
    other.write_text("{}\n")
    assert gr.without_rewrites([repo, other], "main") == [repo, other]
    repo.write_text('{"verdict": {"wiring": 3, "x": 2}}\n')
    assert gr.without_rewrites([repo, other], "main") == [other]


def test_shown_runs_git_show(monkeypatch):
    calls = []

    class Done:
        stdout = b"text"

    monkeypatch.setattr(gr.subprocess, "run", lambda *a, **k: calls.append((a, k)) or Done())
    assert gr._shown("main", Path("a/b.json")) == "text"
    assert calls == [((["git", "show", "main:a/b.json"],), {"capture_output": True})]


def test_runner_key_reads_the_attention_of_the_unit(monkeypatch, record):
    from openinterpretability.harness import units

    monkeypatch.setattr(units, "attn_implementation", lambda ident: ident.model_name)
    assert gr._runner_key(record)[3] == "Qwen/Qwen2.5-0.5B"


def test_without_blanks_the_listed_fields_only():
    record = {"verdict": {"wiring": 1, "x": 2}, "submission": None}
    assert gr._without(record, ("verdict.wiring", "submission.input_attribution")) == {
        "verdict": {"wiring": None, "x": 2},
        "submission": None,
    }
    assert record["verdict"]["wiring"] == 1
