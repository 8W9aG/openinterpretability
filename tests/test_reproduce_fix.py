"""Reproducing a fix record: its reproduction block and the check (#13621)."""

from __future__ import annotations

import itertools
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.builder.archive.wiki import archive_record
from openinterpretability.cli import cli
from openinterpretability.core.records.fix_records import FixRecord
from openinterpretability.fix import reproduction as fr
from openinterpretability.fix.record import add_answers, write_fix
from openinterpretability.patches import tensors
from openinterpretability.patches.schema import Op, Patch
from openinterpretability.reproduction.reproduce_fix import check_path
from tests.test_fix_plan import files, runner, stores  # noqa: F401 - fixtures
from tests.test_fix_records import MODEL, POINTS, _rewrite
from tests.test_interference_keep import _pole

CORPUS_SHA = "c" * 64
TEXTS = ["the quick brown fox jumps over the lazy dog " * 4] * 4


@pytest.fixture(autouse=True)
def _no_signing(monkeypatch):
    monkeypatch.setenv("OPENINTERPRETABILITY_AUTO_SIGN", "0")


@pytest.fixture(autouse=True)
def _clock(monkeypatch):
    """A clock one second on at each call, so each version has its own stamp."""
    ticks = itertools.count()

    def now():
        return datetime(2026, 12, 16, tzinfo=UTC) + timedelta(seconds=next(ticks))

    monkeypatch.setattr("openinterpretability.fix.record.now", now)
    monkeypatch.setattr("openinterpretability.core.records.fix_records.now", now)


def _plan(tmp_path):
    """A plan folder whose chosen draft adds a stored tensor to a column of layer 1."""
    plan = tmp_path / "plan"
    (plan / "drafts").mkdir(parents=True)
    torch.manual_seed(3)
    op = Op(op_id="w", type="sparse_add", targets=["blocks.1.mlp.W_out"],
            params={"axis": "col", "index": [3], "values": tensors.put_tensor(torch.randn(32, 1)),
                    "scale": 4.0})  # fmt: skip
    draft = plan / "drafts" / "B.json"
    draft.write_text(Patch(base=f"{MODEL}@abc123", ops=[op]).model_dump_json(exclude={"id"}))
    summary = {"points": POINTS, "frontier": ["E", "B-r1-mu1"], "knee": "E", "floor": 0.8,
               "chosen": "B-r1-mu1", "chosen_draft": str(draft),
               "chosen_interference": {"flipped": []}}  # fmt: skip
    (plan / "summary.json").write_text(json.dumps(summary))
    return plan


@pytest.fixture
def fixed(tmp_path, files, runner, record):  # noqa: F811 - fixtures
    """A fix record with its answers and its reproduction block, and its inputs."""
    family, wordings = files
    wiki = tmp_path / "wiki"
    for neuron in (3, 5):
        archive_record(_pole(record, neuron, model=MODEL), wiki)
    first = write_fix(_plan(tmp_path), family, MODEL, wiki, sign=False)
    answered = add_answers(first, runner, wiki)
    path = fr.add_reproduction(answered, runner, wiki, wordings, (TEXTS, CORPUS_SHA, None), 64)
    loaded = []
    reproducer = SimpleNamespace(new=set(), scan_corpora={CORPUS_SHA: TEXTS},
                                 model_refusal=lambda model, revision: None,
                                 load=lambda *args: loaded.append(args) or runner,
                                 loaded=loaded)  # fmt: skip
    return SimpleNamespace(path=path, first=first, wiki=wiki, wordings=wordings,
                           family=family, reproducer=reproducer)  # fmt: skip


def _block(path):
    return FixRecord.model_validate_json(path.read_text()).chosen.reproduction


def test_the_block_holds_the_chosen_patch_s_own_measures(fixed):
    block = _block(fixed.path)
    assert block.fold == fr.FIT_FOLD and block.tokens == 64
    assert block.corpus_sha256 == CORPUS_SHA and block.corpus_source is None
    assert block.wordings == fixed.wordings.as_posix()
    assert block.wordings_sha256 == fr.sha256_of(fixed.wordings)
    assert block.heldout > 0 and block.unseen > 0 and block.token_kl > 0
    assert [k.experiment.split("/")[-2] for k in block.keeps] == ["N3-positive", "N5-positive"]
    assert (block.keep_seed, block.keep_size, block.keep_pool) == (fr.KEEP_SEED, fr.KEEP_SIZE, 2)


def test_an_untouched_record_reproduces(fixed):
    assert check_path(fixed.reproducer, fixed.path) == ("REPRODUCED", [], [])
    revision = FixRecord.model_validate_json(fixed.path.read_text()).problem.model_revision
    assert fixed.reproducer.loaded == [(MODEL, revision, "float32", None)]


def test_each_fold_s_failures_are_counted(fixed, runner, monkeypatch):  # noqa: F811
    # Every prompt right: each count is then its failures' number.
    monkeypatch.setattr("openinterpretability.fix.measures.right_count",
                        lambda model, tokenizer, rows: len(rows))  # fmt: skip
    path = fr.add_reproduction(fixed.path, runner, fixed.wiki, fixed.wordings,
                               (TEXTS, CORPUS_SHA, None), 64)  # fmt: skip
    block = _block(path)
    assert (block.heldout_right, block.unseen_right) == (block.heldout, block.unseen)


@pytest.mark.parametrize(("key", "change", "said"), [
    ("chosen.reproduction.heldout_right", lambda v: v + 1, "heldout_right: recorded"),
    ("chosen.reproduction.unseen", lambda v: v + 1, "unseen: recorded"),
    ("chosen.reproduction.token_kl", lambda v: v * 1.02 + 2e-5, "token_kl: recorded"),
    ("chosen.reproduction.keeps", lambda v: [{**v[0], "passes": not v[0]["passes"]}, *v[1:]],
     "keep of"),
    ("chosen.reproduction.keeps", lambda v: v[1:], "less than the 2 of its draw"),
    ("chosen.reproduction.keep_seed", lambda v: v + 1, "keep_seed: recorded"),
    ("evidence", lambda v: [{**v[0], "after": "zz"}, *v[1:]], "after the fix: recorded 'zz'"),
    ("evidence", lambda v: [{**v[0], "before": "zz"}, *v[1:]], "before the fix: recorded 'zz'"),
    ("evidence", lambda v: [{**v[0], "prompt": "no such"}, *v[1:]], "no such train prompt"),
])  # fmt: skip
def test_a_changed_measure_fails(fixed, key, change, said):
    data = json.loads(fixed.path.read_text())
    node = data
    for part in key.split(".")[:-1]:
        node = node[part]
    last = key.split(".")[-1]
    node[last] = change(node[last])
    fixed.path.write_text(json.dumps(data))
    status, problems, _ = check_path(fixed.reproducer, fixed.path)
    assert status == "FAILED" and any(said in p for p in problems), problems


def test_a_kl_inside_the_tolerance_passes(fixed):
    kl = _block(fixed.path).token_kl
    _rewrite(fixed.path, **{"chosen.reproduction.token_kl": kl * 1.005})
    assert check_path(fixed.reproducer, fixed.path)[0] == "REPRODUCED"


def test_a_flipped_pole_outside_the_sample_fails(fixed):
    _rewrite(fixed.path, **{"chosen.interference": {"flipped": ["x/L0/N1-positive"]}})
    status, problems, _ = check_path(fixed.reproducer, fixed.path)
    assert status == "FAILED" and "leaves out x/L0/N1-positive" in problems[0]


def test_a_swapped_tensor_fails(fixed, monkeypatch):
    patch = next((fixed.wiki / "patches").rglob("*.json"))
    sha = tensors.refs_in(json.loads(patch.read_text())["ops"][0]["params"])[0]
    tensors._path(sha, None).write_bytes(b"not the tensor")
    monkeypatch.setattr(tensors, "_remote", lambda sha: None)
    status, problems, _ = check_path(fixed.reproducer, fixed.path)
    assert status == "FAILED" and sha[:12] in problems[0]


def test_a_changed_patch_file_fails(fixed):
    patch = next((fixed.wiki / "patches").rglob("*.json"))
    data = json.loads(patch.read_text())
    data["ops"][0]["params"]["scale"] = 5.0
    patch.write_text(json.dumps(data))
    assert check_path(fixed.reproducer, fixed.path)[0] == "FAILED"


@pytest.mark.parametrize("which", ["family", "wordings"])
def test_a_changed_input_file_fails(fixed, which):
    target = getattr(fixed, which)
    target.write_text(target.read_text() + "\n")
    status, problems, _ = check_path(fixed.reproducer, fixed.path)
    assert status == "FAILED" and "missing or has changed" in problems[0]


def test_a_corpus_that_can_t_be_had_fails(fixed):
    fixed.reproducer.scan_corpora = {}
    status, problems, _ = check_path(fixed.reproducer, fixed.path)
    assert status == "FAILED"
    assert problems[0].startswith(f"its token-KL corpus (SHA-256 {CORPUS_SHA})")
    assert problems[0].endswith("no source")


def test_a_keep_of_a_missing_experiment_fails(fixed):
    keeps = _block(fixed.path).keeps
    ref = keeps[0].experiment.rsplit("/", 1)[0] + "/20000101T000000Z"
    _rewrite(fixed.path, **{"chosen.reproduction.keeps": [{"experiment": ref, "passes": True}]})
    status, problems, _ = check_path(fixed.reproducer, fixed.path)
    assert status == "FAILED" and "not in the registry" in problems[0]


def test_a_record_from_before_the_block(fixed):
    answered = sorted(fixed.path.parent.glob("*.json"))[-2]
    status, problems, notes = check_path(fixed.reproducer, answered)
    assert status.startswith("NOT REPRODUCIBLE") and "#13621" in status
    assert problems == [] and notes == ["its answers are the same"]
    _rewrite(answered, evidence=[{**e, "after": "zz"} for e in json.loads(
        answered.read_text())["evidence"]])  # fmt: skip
    assert check_path(fixed.reproducer, answered)[0] == "FAILED"
    fixed.reproducer.new = {answered.resolve()}
    status, problems, _ = check_path(fixed.reproducer, answered)
    assert status == "FAILED" and "must be reproducible" in problems[0]


def test_a_record_with_no_patch_or_no_valid_schema(fixed):
    _rewrite(fixed.path, **{"chosen.patch_id": None})
    assert check_path(fixed.reproducer, fixed.path)[0] == "NOT REPRODUCIBLE: it has no sealed patch"
    _rewrite(fixed.path, chosen=None)
    assert check_path(fixed.reproducer, fixed.path)[0].startswith("NOT REPRODUCIBLE")
    fixed.reproducer.new = {fixed.path.resolve()}  # a branch adds it, unsigned
    problem = "a new fix record with no sealed patch must be signed"
    assert check_path(fixed.reproducer, fixed.path) == ("FAILED", [problem], [])
    fixed.reproducer.new = set()
    _rewrite(fixed.path, status="nonsense")
    assert check_path(fixed.reproducer, fixed.path) == ("FAILED", ["invalid fix record"], [])


@pytest.mark.parametrize(("revision", "passed"), [("main", None), ("abc123", "abc123")])
def test_the_model_refusal_fails_and_main_is_no_revision(fixed, revision, passed):
    asked = []
    fixed.reproducer.model_refusal = lambda model, rev: asked.append((model, rev)) or "refused"
    _rewrite(fixed.path, **{"problem.model_revision": revision})
    assert check_path(fixed.reproducer, fixed.path) == ("FAILED", ["refused"], [])
    assert asked == [(MODEL, passed)]


def test_the_reproduce_command_checks_a_fix_record(fixed, runner, monkeypatch):  # noqa: F811
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: runner)
    monkeypatch.chdir(fixed.wiki.parent)
    out = CliRunner().invoke(cli, ["reproduce", str(fixed.path)])
    assert out.exit_code == 1 and "no source" in out.output  # the corpus is the test's own
    _rewrite(fixed.path, **{"chosen.patch_id": None})
    out = CliRunner().invoke(cli, ["reproduce", str(fixed.path)])
    assert out.exit_code == 0 and "NOT REPRODUCIBLE: it has no sealed patch" in out.output


def test_the_fix_reproducible_command_writes_the_block(fixed, runner, monkeypatch, tmp_path):  # noqa: F811
    load = "openinterpretability.cli.runs.cli_fix_reproduce._load_runner"
    monkeypatch.setattr(load, lambda *a, **k: runner)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS))
    answered = sorted(fixed.path.parent.glob("*.json"))[-2]
    args = ["fix", "reproducible", str(answered), "--wordings", str(fixed.wordings),
            "--corpus", str(corpus), "--wiki-dir", str(fixed.wiki)]  # fmt: skip
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    path = Path(out.output.split("fix record: ")[1].strip())
    assert _block(path).corpus_sha256 == fr.sha256_of(corpus)
    _rewrite(path, **{"chosen.patch_id": None})
    out = CliRunner().invoke(cli, [*args[:2], str(path), *args[3:]])
    assert out.exit_code == 1 and "so its reproduction can't be measured" in out.output


def test_add_reproduction_refuses_a_changed_family(fixed, runner):  # noqa: F811
    fixed.family.write_text(fixed.family.read_text() + "\n")
    with pytest.raises(ValueError, match="has changed since"):
        fr.add_reproduction(fixed.path, runner, fixed.wiki, fixed.wordings,
                            (TEXTS, CORPUS_SHA, None), 64)  # fmt: skip


def test_a_flipped_pole_is_always_in_the_sample():
    pool = [f"m/L0/N{i}-positive/1" for i in range(100)]
    chosen = fr.keep_sample(pool, ["m/L0/N7-positive", "m/L0/N8-positive"], size=3)
    assert {"m/L0/N7-positive/1", "m/L0/N8-positive/1"} <= set(chosen)
    assert len(chosen) in range(3, 6) and chosen == sorted(chosen)
    assert fr.keep_sample(pool, []) == fr.keep_sample(list(reversed(pool)), [])
    assert len(fr.keep_sample(pool, [])) == fr.KEEP_SIZE
