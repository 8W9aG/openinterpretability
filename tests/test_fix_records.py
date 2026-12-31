"""Tests of fix records: the schema, ``fix record`` and the check (#13182)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from click.testing import CliRunner

from openinterpretability.checking.checks import CheckReport, check_registry
from openinterpretability.checking.fix_checks import check_fixes
from openinterpretability.cli import cli
from openinterpretability.core.records.explanation_records import ExplanationRecord
from openinterpretability.core.records.explanation_records import record_path as explanation_path
from openinterpretability.core.records.fix_records import FixRecord, fix_id, record_path
from openinterpretability.fix.record import evidence, explained_sample, write_fix
from openinterpretability.patches.schema import Op, Patch
from openinterpretability.patches.store import PatchStore

MODEL = "EleutherAI/pythia-70m"
POINTS = [{"name": "E", "generality": 0.3, "interference": 0.0, "control": False},
          {"name": "B-r1-mu1", "generality": 0.9, "interference": 0.05, "control": False},
          {"name": "P-r1-mu1", "generality": 1.0, "interference": 0.0,
           "control": True}]  # fmt: skip
FAMILY_ROWS = [{"table": "metadata"},
               {"table": "prompt", "prompt": "A spider has eight legs and a dog has",
                "right": " four", "copied": " legs", "kind": "wrong_copy", "split": "train"},
               {"table": "prompt", "prompt": "A car has four wheels and a bike has",
                "right": " two", "copied": " wheels", "kind": "wrong_copy", "split": "train"},
               {"table": "prompt", "prompt": "q", "right": " c", "copied": " c",
                "kind": "right_copy", "split": "retain"}]  # fmt: skip


@pytest.fixture(autouse=True)
def _no_signing(monkeypatch):
    monkeypatch.setenv("OPENINTERPRETABILITY_AUTO_SIGN", "0")


def _plan(tmp_path, chosen="B-r1-mu1", draft=True, base=f"{MODEL}@abc123", factor=1.0):
    """A plan folder with a summary and a draft, and the family file it used."""
    plan = tmp_path / "plan"
    (plan / "drafts").mkdir(parents=True)
    family = tmp_path / "family.jsonl"
    family.write_text("".join(json.dumps(r) + "\n" for r in FAMILY_ROWS))
    path = plan / "drafts" / "B.json"
    op = Op(op_id="b0", type="scale", targets=["blocks.0.mlp.W_out"], params={"factor": factor})
    path.write_text(Patch(base=base, ops=[op]).model_dump_json(exclude={"id"}))
    summary = {"points": POINTS, "frontier": ["E", "B-r1-mu1"], "knee": "E",
               "floor": 0.8, "chosen": chosen, "chosen_draft": str(path) if draft else None,
               "chosen_interference": {"units": 3, "broken": 0}}  # fmt: skip
    (plan / "summary.json").write_text(json.dumps(summary))
    return plan, family


def _explanation(wiki, prompt, coverage, when):
    rec = ExplanationRecord(model_name=MODEL, prompt=prompt, position=-1, answer=" four",
                            explained_share=0.5, blocked_share=0.0, prompt_coverage=coverage,
                            random_coverage=0.0, units=[], package_version="0",
                            written=when)  # fmt: skip
    path = explanation_path(wiki, rec)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rec.model_dump_json())
    return rec


def _record(plan, family, wiki):
    """Run ``fix record`` on a plan folder."""
    args = ["fix", "record", str(plan), "--family", str(family), "--model", MODEL,
            "--wiki-dir", str(wiki), "--no-land"]  # fmt: skip
    return CliRunner().invoke(cli, args)


def _problems(wiki):
    report = CheckReport()
    check_fixes(wiki, report)
    return [p.message for p in report.problems]


def _rewrite(path, **changes):
    """Change the record at ``path`` in place, keeping it valid JSON."""
    data = json.loads(path.read_text())
    for key, value in changes.items():
        *parents, last = key.split(".")
        node = data
        for p in parents:
            node = node[p]
        node[last] = value
    path.write_text(json.dumps(data))


def test_fix_record_seals_the_patch_and_writes_a_draft_record(tmp_path):
    plan, family = _plan(tmp_path)
    wiki = tmp_path / "wiki"
    when = datetime(2026, 12, 1, tzinfo=UTC)
    _explanation(wiki, FAMILY_ROWS[1]["prompt"], 0.4, when)
    best = _explanation(wiki, FAMILY_ROWS[1]["prompt"], 0.7, datetime(2026, 12, 2, tzinfo=UTC))
    result = _record(plan, family, wiki)
    assert result.exit_code == 0, result.output
    path = next((wiki / "fixes").rglob("*.json"))
    assert f"fix record: {path}" in result.output
    assert path.read_text().startswith('{\n "problem": {\n  "model_name"')  # one-space indent
    record = FixRecord.model_validate_json(path.read_text())
    assert record_path(wiki, record) == path
    assert path.parent.parent.name == "EleutherAI--pythia-70m"
    assert record.status == "draft"
    assert record.written.utcoffset() is not None
    assert record.problem.model_revision == "abc123"
    assert record.problem.example.right == " four"
    assert record.plan.chosen == record.chosen.setting == "B-r1-mu1"
    patch = PatchStore(wiki, f"{MODEL}@any").get(record.chosen.patch_id)
    assert patch.evidence["interference"] == {"units": 3, "broken": 0}
    assert record.chosen.interference == {"units": 3, "broken": 0}
    assert record.evidence[0].explanation == f"{best.prompt_id}/{best.id}"
    assert record.evidence[0].coverage == 0.7
    assert record.evidence[1].explanation is None and record.evidence[1].coverage is None
    assert record.explained_share == 0.5
    assert _problems(wiki) == []
    assert check_registry(wiki, legacy_audits_dir=tmp_path / "none").problems == []


def test_a_choice_with_no_patch_gives_a_record_with_no_patch(tmp_path):
    plan, family = _plan(tmp_path, draft=False)
    wiki = tmp_path / "wiki"
    path = write_fix(plan, family, MODEL, wiki, sign=False)
    record = FixRecord.model_validate_json(path.read_text())
    assert record.chosen.patch_id is None
    assert record.problem.model_revision == "main"
    assert not (wiki / "patches").exists()
    assert _problems(wiki) == []
    _rewrite(path, status="fixed")
    assert _problems(wiki) == ["a fixed record needs a sealed patch"]


def test_a_plan_with_no_choice_gives_no_chosen_fix(tmp_path):
    plan, family = _plan(tmp_path, draft=False)
    summary = json.loads((plan / "summary.json").read_text())
    summary.update(points=POINTS[2:], frontier=[], knee=None, chosen=None)
    (plan / "summary.json").write_text(json.dumps(summary))
    path = write_fix(plan, family, MODEL, tmp_path / "wiki", sign=False)
    assert FixRecord.model_validate_json(path.read_text()).chosen is None
    assert _problems(tmp_path / "wiki") == []


def test_the_record_is_signed_when_signing_is_on(tmp_path, monkeypatch):
    plan, family = _plan(tmp_path)
    signed = []
    monkeypatch.setattr("openinterpretability.checking.signing.auto_sign", signed.append)
    path = write_fix(plan, family, MODEL, tmp_path / "wiki")
    assert signed[0].parent.parent.name == "patches"
    assert signed[1] == path
    signed.clear()
    write_fix(plan, family, MODEL, tmp_path / "unsigned", sign=False)
    assert signed == []


def test_a_record_is_never_overwritten(tmp_path, monkeypatch):
    plan, family = _plan(tmp_path)
    when = datetime(2026, 12, 3, tzinfo=UTC)
    monkeypatch.setattr("openinterpretability.fix.record.now", lambda: when)
    first = write_fix(plan, family, MODEL, tmp_path / "wiki", sign=False)
    result = _record(plan, family, tmp_path / "wiki")
    assert result.exit_code == 1
    assert "records are write-once" in result.output
    # A later version of the same fix goes in the same folder.
    monkeypatch.setattr("openinterpretability.fix.record.now", lambda: when.replace(second=1))
    assert write_fix(plan, family, MODEL, tmp_path / "wiki", sign=False).parent == first.parent


def test_fix_record_refuses_a_folder_with_no_summary(tmp_path):
    _, family = _plan(tmp_path)
    result = _record(tmp_path, family, tmp_path / "w")
    assert result.exit_code == 1
    assert "has no summary.json: run fix plan first" in result.output


def test_fix_record_refuses_a_draft_of_another_model(tmp_path):
    plan, family = _plan(tmp_path, base="other/model@x")
    result = _record(plan, family, tmp_path / "w")
    assert result.exit_code == 1
    assert f"the chosen draft is for other/model@x, not {MODEL}" in result.output


def test_the_revision_is_all_after_the_first_at_sign(tmp_path):
    plan, family = _plan(tmp_path, base=f"{MODEL}@abc@1")
    path = write_fix(plan, family, MODEL, tmp_path / "w", sign=False)
    assert FixRecord.model_validate_json(path.read_text()).problem.model_revision == "abc@1"


def test_check_registry_runs_the_fix_check_on_the_branch_scope(recorded, monkeypatch):
    import openinterpretability.checking.checks as checks

    wiki, path = recorded
    path.write_text("{}")
    assert any("not a valid fix record" in p.message
               for p in check_registry(wiki, legacy_audits_dir=wiki / "none").problems)  # fmt: skip
    # On a branch, only the changed files count: here none.
    monkeypatch.setattr(checks, "_branch_changes", lambda *a: [])
    monkeypatch.setattr(checks, "_check_write_once", lambda *a: None)
    monkeypatch.setattr(checks, "_check_new_signatures", lambda *a: None)
    monkeypatch.setattr(checks, "allowed_signers_text", lambda *a: "")
    monkeypatch.setattr(checks, "check_errata", lambda *a: None)
    monkeypatch.setattr(checks, "check_takedowns", lambda *a: None)
    report = check_registry(wiki, base_ref="HEAD", legacy_audits_dir=wiki / "none")
    assert not any("fix record" in p.message for p in report.problems)


def test_fix_record_refuses_a_family_with_no_train_failure(tmp_path):
    plan, family = _plan(tmp_path)
    family.write_text(json.dumps(FAMILY_ROWS[3]) + "\n")
    result = _record(plan, family, tmp_path / "w")
    assert result.exit_code == 1
    assert "has no train failure" in result.output


def test_evidence_ignores_other_models_and_takes_the_best_record(tmp_path):
    wiki = tmp_path / "wiki"
    when = datetime(2026, 12, 1, tzinfo=UTC)
    _explanation(wiki, "p", 0.2, when)
    other = ExplanationRecord(model_name="openai-community/gpt2", prompt="q", position=-1,
                              answer="a", explained_share=0.1, blocked_share=0.0,
                              prompt_coverage=0.9, random_coverage=0.0, units=[],
                              package_version="0", written=when)  # fmt: skip
    path = explanation_path(wiki, other)
    path.parent.mkdir(parents=True)
    path.write_text(other.model_dump_json())
    got = evidence(wiki, MODEL, ["p", "q"])
    assert [e.coverage for e in got] == [0.2, None]


@pytest.fixture
def recorded(tmp_path):
    plan, family = _plan(tmp_path)
    wiki = tmp_path / "wiki"
    return wiki, write_fix(plan, family, MODEL, wiki, sign=False)


def test_the_check_finds_a_record_stamped_in_the_future(recorded):
    wiki, path = recorded
    later = path.with_name("20990101T000000Z.json")
    path.rename(later)
    _rewrite(later, written="2099-01-01T00:00:00Z")
    assert _problems(wiki) == ["it is stamped 20990101T000000Z, which is in the future"]


def test_the_check_finds_a_record_at_the_wrong_path(recorded):
    wiki, path = recorded
    moved = path.with_name("20000101T000000Z.json")
    path.rename(moved)
    assert _problems(wiki) == [f"should be at {path}"]


def test_the_check_rederives_the_choice(recorded):
    wiki, path = recorded
    _rewrite(path, **{"plan.chosen": "E", "chosen.setting": "E"})
    assert _problems(wiki) == ["the points give the choice 'B-r1-mu1', not 'E'"]
    _rewrite(path, **{"plan.chosen": "B-r1-mu1", "chosen.setting": "B-r1-mu1",
                      "plan.knee": "B-r1-mu1"})  # fmt: skip
    assert _problems(wiki) == ["the points give the knee 'E', not 'B-r1-mu1'"]
    _rewrite(path, **{"plan.floor": 0.95, "plan.knee": "E"})
    assert _problems(wiki) == ["the points give the choice 'E', not 'B-r1-mu1'"]
    _rewrite(path, **{"plan.floor": 0.8, "plan.knee": "E", "plan.frontier": ["B-r1-mu1"]})
    assert _problems(wiki) == ["the points give the frontier ['E', 'B-r1-mu1'], not ['B-r1-mu1']"]


def test_the_check_needs_the_chosen_fix_to_match_the_plan(recorded):
    wiki, path = recorded
    _rewrite(path, **{"chosen.setting": "E"})
    assert _problems(wiki) == ["the chosen fix is 'E', but the plan chose 'B-r1-mu1'"]


def test_the_check_needs_the_patch_in_the_store(recorded):
    wiki, path = recorded
    _rewrite(path, **{"chosen.patch_id": "0" * 64})
    (problem,) = _problems(wiki)
    assert problem.startswith("its patch 000000000000 can't be read: no single patch")


def test_a_fixed_record_needs_a_fixed_patch(recorded):
    wiki, path = recorded
    record = FixRecord.model_validate_json(path.read_text())
    _rewrite(path, status="fixed")
    assert _problems(wiki) == [f"it is fixed, but its patch {record.chosen.patch_id[:12]} is None"]
    store = PatchStore(wiki, f"{MODEL}@any")
    old = store.get(record.chosen.patch_id)
    fixed = old.model_copy(update={"id": "", "evidence": {"verdict": "fixed"}}).sealed()
    store.write(fixed, sign=False)
    _rewrite(path, **{"chosen.patch_id": fixed.id})
    assert _problems(wiki) == []


def test_the_check_reports_a_bad_record_and_a_stray_file_and_skips_signatures(recorded):
    wiki, path = recorded
    path.with_name(path.name + ".sig").write_text("sig")
    (path.parent / "0-notes.txt").write_text("x")  # sorts before the bad record
    bad = path.with_name("19990101T000000Z.json")
    data = json.loads(path.read_text())
    del data["written"]  # one error only, so the message is the first error's
    bad.write_text(json.dumps(data))
    (path.parent / "z-notes.txt").write_text("x")  # sorts after: the check goes on
    stray = "only fix records (.json) and signatures belong in fixes/"
    assert _problems(wiki) == [stray, "not a valid fix record: Field required", stray]


def test_the_check_reads_only_the_scope(recorded):
    wiki, path = recorded
    path.write_text("{}")
    report = CheckReport()
    check_fixes(wiki, report, scope=set())
    assert report.problems == []
    later = path.with_name("29990101T000000Z.json")
    later.write_text("{}")
    check_fixes(wiki, report, scope={later})
    assert [p.path for p in report.problems] == [later]


def test_a_wiki_with_no_fixes_has_no_problems(tmp_path):
    assert _problems(tmp_path) == []


def test_the_fix_id_comes_from_the_model_and_the_family(recorded):
    _, path = recorded
    record = FixRecord.model_validate_json(path.read_text())
    assert record.id == fix_id(MODEL, record.problem.family_sha256) == path.parent.name


def test_fix_record_stores_patched_outputs_and_loads_older_records(tmp_path):
    plan, family = _plan(tmp_path)
    summary = json.loads((plan / "summary.json").read_text())
    outputs = [
        {"prompt": FAMILY_ROWS[1]["prompt"], "before": " legs", "after": " four",
         "target": " four", "heldout": False},
        {"prompt": "A cat has four legs and a duck has", "before": " legs", "after": " two",
         "target": " two", "heldout": True},
    ]  # fmt: skip
    summary["chosen_outputs"] = outputs
    (plan / "summary.json").write_text(json.dumps(summary))
    wiki = tmp_path / "wiki"
    path = write_fix(plan, family, MODEL, wiki, sign=False)
    record = FixRecord.model_validate_json(path.read_text())
    assert [(o.prompt, o.before, o.after, o.target, o.heldout) for o in record.chosen.outputs] == [
        (FAMILY_ROWS[1]["prompt"], " legs", " four", " four", False),
        ("A cat has four legs and a duck has", " legs", " two", " two", True),
    ]
    assert _problems(wiki) == []
    # Older records have no ``outputs`` key under ``chosen`` and must still load.
    raw = json.loads(path.read_text())
    raw["chosen"].pop("outputs")
    path.write_text(json.dumps(raw))
    assert FixRecord.model_validate_json(path.read_text()).chosen.outputs == []
    assert _problems(wiki) == []


def test_fix_record_stores_each_train_answer_from_the_summary(tmp_path):
    plan, family = _plan(tmp_path)
    summary = json.loads((plan / "summary.json").read_text())
    summary["train_answers"] = [{"prompt": FAMILY_ROWS[1]["prompt"], "target": " four",
                                 "before": " legs", "after": " four"}]  # fmt: skip
    (plan / "summary.json").write_text(json.dumps(summary))
    path = write_fix(plan, family, MODEL, tmp_path / "wiki", sign=False)
    record = FixRecord.model_validate_json(path.read_text())
    assert [(e.target, e.before, e.after) for e in record.evidence] == [
        (" four", " legs", " four"),
        (None, None, None),
    ]
    assert record.right_shares == (0.0, 1.0)
    assert _problems(tmp_path / "wiki") == []


def _answers(record, wiki, runner, monkeypatch):
    """Run ``fix answers`` on ``record`` with ``runner`` as the loaded model."""
    monkeypatch.setattr("openinterpretability.cli.runs.cli_fix._load_runner",
                        lambda name, device, dtype: runner)  # fmt: skip
    args = ["fix", "answers", str(record), "--wiki-dir", str(wiki), "--device", "cpu"]
    return CliRunner().invoke(cli, args)


def test_fix_answers_writes_a_new_version_with_the_measured_answers(tmp_path, monkeypatch):
    from openinterpretability import __version__
    from openinterpretability.fix.family import top_tokens
    from openinterpretability.patches.session import patched, resolve
    from tests.test_interference import _runner

    plan, family = _plan(tmp_path, factor=20.0)
    wiki = tmp_path / "wiki"
    monkeypatch.setattr("openinterpretability.fix.record.now",
                        lambda: datetime(2026, 12, 1, tzinfo=UTC))  # fmt: skip
    old = write_fix(plan, family, MODEL, wiki, sign=False)
    _rewrite(old, package_version="0.0.1")
    monkeypatch.setattr("openinterpretability.fix.record.now",
                        lambda: datetime(2026, 12, 2, tzinfo=UTC))  # fmt: skip
    runner = _runner()
    result = _answers(old, wiki, runner, monkeypatch)
    assert result.exit_code == 0, result.output
    new = old.with_name("20261202T000000Z.json")
    assert f"fix record: {new}" in result.output
    before, after = (FixRecord.model_validate_json(p.read_text()) for p in (old, new))
    prompts = [r["prompt"] for r in FAMILY_ROWS[1:3]]

    def tops():
        return [runner.tokenizer.decode([t])
                for t in top_tokens(runner.model, runner.tokenizer, prompts)]  # fmt: skip

    base = tops()
    with patched(runner.model, resolve(before.chosen.patch_id, wiki, MODEL)):
        fixed = tops()
    assert fixed != base
    assert [(e.prompt, e.target, e.before, e.after) for e in after.evidence] == [
        (prompts[0], " four", base[0], fixed[0]),
        (prompts[1], " two", base[1], fixed[1]),
    ]
    assert before.right_shares is None
    assert after.package_version == __version__ != before.package_version
    changed = {"evidence", "written", "package_version"}
    assert after.model_dump(exclude=changed) == before.model_dump(exclude=changed)
    assert _problems(wiki) == []
    signed = []
    monkeypatch.setattr("openinterpretability.checking.signing.auto_sign", signed.append)
    monkeypatch.setattr("openinterpretability.fix.record.now",
                        lambda: datetime(2026, 12, 3, tzinfo=UTC))  # fmt: skip
    assert _answers(old, wiki, runner, monkeypatch).exit_code == 0
    assert signed == [old.with_name("20261203T000000Z.json")]


def test_fix_answers_refuses_a_record_with_no_patch_or_a_changed_family(tmp_path, monkeypatch):
    plan, family = _plan(tmp_path, draft=False)
    wiki = tmp_path / "wiki"
    no_patch = write_fix(plan, family, MODEL, wiki, sign=False)
    result = _answers(no_patch, wiki, None, monkeypatch)
    assert result.exit_code == 1
    assert "has no sealed patch, so its fixed answers can't be measured" in result.output
    _rewrite(no_patch, chosen=None)
    assert "has no sealed patch" in _answers(no_patch, wiki, None, monkeypatch).output

    plan, family = _plan(tmp_path / "patched")
    monkeypatch.setattr("openinterpretability.fix.record.now",
                        lambda: datetime(2026, 12, 3, tzinfo=UTC))  # fmt: skip
    patched = write_fix(plan, family, MODEL, tmp_path / "wiki2", sign=False)
    family.write_text(family.read_text() + "\n")
    result = _answers(patched, tmp_path / "wiki2", None, monkeypatch)
    assert result.exit_code == 1
    assert f"{family} has changed since {patched} was written" in result.output


def _tiny_runner():
    """A tiny GPT-2 with the toy tokenizer, long enough for the means' windows."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests.conftest import VOCAB, FakeTokenizer

    torch.manual_seed(0)
    config = GPT2Config(n_layer=2, n_embd=32, n_head=2, n_positions=256, vocab_size=VOCAB)
    return NeuronHookRunner(GPT2LMHeadModel(config).eval(), FakeTokenizer())


def test_patched_explanations_explain_the_patched_model(tmp_path, monkeypatch):
    from openinterpretability import explain as ex
    from openinterpretability.fix.measures import PATCHED_UNITS, patched_explanations
    from openinterpretability.patches.session import resolve
    from tests.test_explain import PROMPT, TEXTS

    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    store = PatchStore(tmp_path, "m/x@r")
    op = Op(op_id="b0", type="scale", targets=["blocks.0.mlp.W_out"], params={"factor": 20.0})
    scaled, empty = Patch(base="m/x@r", ops=[op]).sealed(), Patch(base="m/x@r").sealed()
    for patch in (scaled, empty):
        store.write(patch, sign=False)
    runner = _tiny_runner()

    def run(patch, prompts):
        target = resolve(patch.id, tmp_path, "m/x")
        return patched_explanations(runner, "m/x", target, prompts, tmp_path, TEXTS, 400)

    base = run(empty, [PROMPT])
    fixed = run(scaled, [PROMPT, "h g f e"])
    assert [f["prompt"] for f in fixed] == [PROMPT, "h g f e"]
    assert all(len(f["patched_units"]) == PATCHED_UNITS for f in base + fixed)
    assert all(0.0 <= f["patched_coverage"] <= 1.0 for f in base + fixed)
    assert fixed[0]["patched_units"] != base[0]["patched_units"]  # the patch is applied
    assert run(empty, [PROMPT]) == base  # and removed after the block
    assert len(list((tmp_path / "means").iterdir())) == 2  # each patch has its own means


def _explain(record, wiki, monkeypatch, *extra, found=None):
    """Run ``fix explain`` on ``record``, with the model and the measure stubbed."""
    seen = {}

    def measure(runner, model, target, prompts, wiki_dir, texts, tokens):
        seen.update(model=model, patch=target.patch.id, prompts=prompts, texts=texts,
                    tokens=tokens, wiki_dir=wiki_dir, runner_arg=runner)  # fmt: skip
        return found(prompts) if found else []

    monkeypatch.setattr("openinterpretability.cli.runs.cli_fix._load_runner",
                        lambda name, device, dtype: seen.setdefault("runner", name))  # fmt: skip
    monkeypatch.setattr("openinterpretability.fix.measures.patched_explanations", measure)
    corpus = wiki.parent / "corpus.jsonl"
    corpus.write_text(json.dumps({"text": "a b c"}) + "\n")
    args = ["fix", "explain", str(record), "--wiki-dir", str(wiki), "--corpus", str(corpus),
            "--mean-tokens", "7", "--device", "cpu", *extra]  # fmt: skip
    return CliRunner().invoke(cli, args), seen


def test_fix_explain_writes_a_new_version_with_both_explanations(tmp_path, monkeypatch):
    from openinterpretability import __version__

    plan, family = _plan(tmp_path)
    wiki = tmp_path / "wiki"
    monkeypatch.setattr("openinterpretability.fix.record.now",
                        lambda: datetime(2026, 12, 1, tzinfo=UTC))  # fmt: skip
    old = write_fix(plan, family, MODEL, wiki, sign=False)
    _rewrite(old, package_version="0.0.1")
    prompts = [r["prompt"] for r in FAMILY_ROWS[1:3]]
    _explanation(wiki, prompts[1], 0.85, datetime(2026, 12, 1, 12, tzinfo=UTC))  # since `old`
    monkeypatch.setattr("openinterpretability.fix.record.now",
                        lambda: datetime(2026, 12, 2, tzinfo=UTC))  # fmt: skip
    monkeypatch.setattr("openinterpretability.fix.record.EXPLAINED_SAMPLE", 1)
    signed = []
    monkeypatch.setattr("openinterpretability.checking.signing.auto_sign", signed.append)

    def found(sample):
        return [{"prompt": p, "patched_coverage": 0.6, "patched_units": ["L0/H1"]}
                for p in sample]  # fmt: skip

    result, seen = _explain(old, wiki, monkeypatch, found=found)
    assert result.exit_code == 0, result.output
    new = old.with_name("20261202T000000Z.json")
    assert f"fix record: {new}" in result.output
    before, after = (FixRecord.model_validate_json(p.read_text()) for p in (old, new))
    assert seen["runner"] == MODEL and seen["model"] == MODEL
    assert seen["patch"] == before.chosen.patch_id
    assert seen["prompts"] == explained_sample(prompts, size=1)
    assert seen["texts"] == ["a b c"] and seen["tokens"] == 7
    assert seen["wiki_dir"] == wiki and signed == [new] and seen["runner_arg"] == MODEL
    rows = {e.prompt: e for e in after.evidence}
    sampled = seen["prompts"][0]
    assert (rows[sampled].patched_coverage, rows[sampled].patched_units) == (0.6, ["L0/H1"])
    other = next(p for p in prompts if p != sampled)
    assert (rows[other].patched_coverage, rows[other].patched_units) == (None, [])
    assert rows[prompts[1]].coverage == 0.85 and rows[prompts[1]].explanation is not None
    assert [e.explanation for e in before.evidence] == [None, None]
    assert after.package_version == __version__ != before.package_version
    changed = {"evidence", "written", "package_version"}
    assert after.model_dump(exclude=changed) == before.model_dump(exclude=changed)
    assert after.explained_shares == ((sampled == prompts[1]) * 1.0, 0.0)
    assert _problems(wiki) == []


def test_fix_explain_prints_the_sample_or_refuses_a_record_with_no_patch(tmp_path, monkeypatch):
    plan, family = _plan(tmp_path, draft=False)
    wiki = tmp_path / "wiki"
    no_patch = write_fix(plan, family, MODEL, wiki, sign=False)
    result, seen = _explain(no_patch, wiki, monkeypatch, "--sample")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [r["prompt"] for r in FAMILY_ROWS[1:3]]
    assert seen == {}  # no model is loaded
    result, seen = _explain(no_patch, wiki, monkeypatch)
    assert result.exit_code == 1
    assert "has no sealed patch, so its patched explanations can't be measured" in result.output
    assert "prompts" not in seen


def test_the_explained_sample_is_the_same_on_every_run():
    """The seed fixes the sample, so a record's sample can be drawn again (#13533)."""
    assert explained_sample(list("abcdefghij"), size=3) == ["b", "c", "e"]
    assert explained_sample(list("abc"), size=5) == ["a", "b", "c"]
