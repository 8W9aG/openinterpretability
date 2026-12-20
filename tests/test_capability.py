"""Capability scores: the scoring rule, the records, the checks and the command (#15061)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner
from pydantic import ValidationError

from openinterpretability import capability_checks, cli_capability
from openinterpretability.capability import needed, run
from openinterpretability.capability.definitions import BENCHMARKS, LAMBADA
from openinterpretability.capability_checks import check_capability, pin_problem
from openinterpretability.core.capability_records import (
    BASE,
    Scores,
    change,
    from_results,
    load_scores,
    record_path,
    write,
)
from openinterpretability.core.run_environment import RunEnvironment
from openinterpretability.core.stats import paired_difference, wilson
from tests.conftest import VOCAB, FakeTokenizer
from tests.test_builder_fix_pages import MODEL, PATCH, _record

WHEN = datetime(2026, 12, 2, tzinfo=UTC)
PIN = needed.pin(LAMBADA)


def environment(**changes):
    values = {"device": "cuda:0", "dtype": "float32", "model_revision": "a" * 40,
              "openinterp_version": "0.9.1", "torch_version": "2",
              "transformers_version": "5"}  # fmt: skip
    return RunEnvironment(**values | changes)


def score(results="1100", patch=None, when=WHEN, model=MODEL, pin=PIN, **changes):
    return from_results(pin, model, patch, results, environment(**changes), when)


class NextToken:
    """A model whose top prediction after token ``t`` is always ``t + 1``."""

    def __init__(self):
        self.shapes = []

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, input_ids, use_cache, logits_to_keep):
        assert use_cache is False
        self.shapes.append(tuple(input_ids.shape))
        logits = torch.nn.functional.one_hot(input_ids + 1, 50).float()
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])


# The scoring rule


def test_an_item_is_right_only_when_every_token_of_its_target_is_the_top_prediction():
    items = [
        ([9, 2, 3], 1),  # right: 3 follows 2. The wrong context token does not count.
        ([1, 2, 9], 1),  # wrong
        ([5, 6, 7], 2),  # right, both tokens
        ([5, 9, 10], 2),  # its last token is right, its first is wrong
        ([1, 2, 3, 4, 9], 1),  # a longer passage, in its own batch
        ([1, 2], 1),
    ]
    model, seen = NextToken(), []
    assert run.score_items(model, items, lambda tokens, done: seen.append((tokens, done))) == (
        "101001"
    )
    assert model.shapes == [(1, 5), (4, 3), (1, 2)]  # no padding
    assert seen == [(5, 1), (17, 5), (19, 6)]
    assert run.score_items(model, items[:1]) == "1"


def test_scores_agree_with_a_real_model_one_item_at_a_time():
    from tests.test_interference import _runner

    model = _runner().model
    torch.manual_seed(3)
    items = []
    for length in (4, 6, 6, 9):
        ids = torch.randint(1, VOCAB, (1, length))
        ids[0, -1] = model(input_ids=ids[:, :-1]).logits[0, -1].argmax()
        items += [(ids[0].tolist(), 1), ([*ids[0, :-1].tolist(), int(ids[0, -1] + 1) % VOCAB], 1)]
    assert run.score_items(model, items) == "10" * 4


def test_batches_hold_at_most_the_given_number_of_tokens():
    items = [([0] * 3, 1)] * 5
    assert list(run.batches(items, most=6)) == [[0, 1], [2, 3], [4]]
    assert list(run.batches(items, most=2)) == [[0], [1], [2], [3], [4]]
    assert list(run.batches([([0] * 4096, 1)] * 3)) == [[0, 1], [2]]


def test_encode_counts_the_tokens_after_the_context():
    ids, count = run.encode(FakeTokenizer(), "ab", " cd")
    assert len(ids) == 5 and count == 3
    for context, target in (("", "x"), ("ab", "")):
        with pytest.raises(ValueError, match="^no token of its own for the context or for the"):
            run.encode(FakeTokenizer(), context, target)


def test_encode_adds_no_special_token():
    seen = []

    class Tokenizer:
        def encode(self, text, add_special_tokens=True):
            seen.append((text, add_special_tokens))
            return list(text)

    assert run.encode(Tokenizer(), "ab", " c") == (list("ab c"), 2)
    assert seen == [("ab c", False), ("ab", False)]


def _benchmark(tmp_path, monkeypatch, rows, **changes):
    import dataclasses

    import huggingface_hub

    path = tmp_path / "items.jsonl"
    path.write_text("".join(json.dumps({"text": t}) + "\n" for t in rows))
    calls = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda *a, **k: calls.append((a, k)) or str(path))  # fmt: skip
    values = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "items": len(rows)}
    return dataclasses.replace(LAMBADA, **values | changes), calls


def test_read_items_takes_the_pinned_file_only(tmp_path, monkeypatch):
    rows = ["He sat by the fire", "It was\nhers"]
    benchmark, calls = _benchmark(tmp_path, monkeypatch, rows)
    assert run.read_items(benchmark) == [("He sat by the", " fire"), ("It", " was\nhers")]
    assert calls == [((LAMBADA.repo, LAMBADA.file),
                      {"repo_type": "dataset", "revision": LAMBADA.revision})]  # fmt: skip
    other, _ = _benchmark(tmp_path, monkeypatch, rows, sha256="0" * 64)
    with pytest.raises(ValueError, match=f"^{LAMBADA.file} has SHA-256 {benchmark.sha256}, not 0"):
        run.read_items(other)
    short, _ = _benchmark(tmp_path, monkeypatch, rows, items=3)
    with pytest.raises(ValueError, match=f"^{LAMBADA.file} has 2 items, not 3$"):
        run.read_items(short)


def test_progress_is_printed_about_twenty_times():
    lines, times = [], iter([100.0, 101.0, 110.0])
    items = [([0] * 10, 1)] * 40
    show = run.progress_lines(items, lines.append, lambda: next(times))
    show(10, 1)  # less than one step of 20 tokens: no line
    show(20, 2)
    show(30, 3)  # the same step
    show(200, 20)
    assert lines == ["2/40 items, about 19 s left", "20/40 items, about 10 s left"]


# The statistics and the records


def test_the_paired_difference_uses_the_items_that_changed():
    diff, low, high = paired_difference(30, 10, 1000)
    # Bonett and Price (2012): p12 = 31/1002, p21 = 11/1002.
    p, q = 31 / 1002, 11 / 1002
    half = 1.96 * ((p + q - (p - q) ** 2) / 1002) ** 0.5
    assert diff == 0.02
    assert (low, high) == pytest.approx((p - q - half, p - q + half))
    assert paired_difference(10, 30, 1000) == pytest.approx((-diff, -high, -low))


def test_a_record_derives_its_score_and_refuses_another():
    record = score("1101")
    assert (record.items, record.right, record.score) == (4, 3, 0.75)
    assert record.interval == pytest.approx(wilson(3, 4))
    data = record.model_dump()
    for changes, message in (
        ({"right": 2}, "the results give 3 of 4 right, not 2 of 4"),
        ({"items": 5}, "the results give 3 of 4 right, not 3 of 5"),
        ({"score": 0.7}, "the results don't give the score and its interval"),
        ({"interval": (0.1, 0.9)}, "the results don't give the score and its interval"),
        ({"results": "11a1"}, "match pattern"),
    ):
        with pytest.raises(ValidationError, match=message):
            type(record).model_validate(data | changes)


def test_write_puts_a_record_at_its_path_once(tmp_path):
    record = score()
    path = write(tmp_path, record)
    folder = tmp_path / "capability" / "lambada-openai" / "EleutherAI--pythia-70m"
    assert path == folder / BASE / "20261202T000000Z.json"
    assert path.read_text().endswith("}\n")
    assert load_scores(tmp_path).records == [record]
    with pytest.raises(FileExistsError):
        write(tmp_path, record)
    assert record_path(tmp_path, score(patch=PATCH)).parent == folder / PATCH[:12]


def test_load_scores_leaves_out_an_invalid_record(tmp_path, capsys):
    path = write(tmp_path, score())
    bad = path.with_name("20261203T000000Z.json")
    bad.write_text("{}")
    assert len(load_scores(tmp_path).records) == 1
    assert f"warning: skipping an invalid capability score: {bad}" in capsys.readouterr().err


def test_a_change_counts_the_items_gained_and_lost():
    found = change(score("1110" * 100), score("0011" * 100, PATCH))
    assert (found.gained, found.lost, found.difference) == (100, 200, -0.25)
    assert found.low < found.difference < found.high < 0 and found.verdict == "drop"
    assert change(score("0011" * 100), score("1110" * 100, PATCH)).verdict == "gain"
    assert change(score("10"), score("01", PATCH)).verdict == "no clear change"


@pytest.mark.parametrize("other", [{"dtype": "float16"}, {"device": "cpu"},
                                   {"model_revision": "b" * 40},
                                   {"model": "org/other"}])  # fmt: skip
def test_no_change_between_scores_of_other_settings(other):
    assert change(score(**other), score(patch=PATCH)) is None
    assert change(score(device="cuda:1"), score(patch=PATCH)) is not None  # the same kind


def test_scores_give_the_newest_of_the_present_rule():
    old_rule = PIN.model_copy(update={"rule_id": "old"})
    day = timedelta(days=1)
    base, cpu = score(), score("1111", when=WHEN + day, device="cpu")
    patched = score("0100", PATCH)
    late = score("0000", when=WHEN + 2 * day, pin=old_rule)
    scores = Scores([late, cpu, patched, base])
    assert scores.newest(PIN, MODEL) == cpu
    assert scores.newest(PIN, MODEL, PATCH) == patched
    assert scores.newest(PIN, "org/other") is None
    # The base score of the pair is the newest with the patched run's settings.
    found = scores.change(PIN, MODEL, PATCH)
    assert (found.before, found.after) == (base, patched)
    assert scores.change(PIN, MODEL, "b" * 64) is None
    assert Scores([cpu, patched]).change(PIN, MODEL, PATCH) is None


# What must have a score


def _fix(wiki, when, **changes):
    from openinterpretability.core import fix_records

    record = _record(when).model_copy(update=changes)
    path = fix_records.record_path(wiki, record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json())
    return path


def test_the_newest_version_of_a_fix_decides_if_its_patch_needs_a_score(tmp_path):
    draft = _fix(tmp_path, WHEN)
    assert needed.fixed_patches(tmp_path) == []  # a draft needs none
    _fix(tmp_path, WHEN + timedelta(days=1), status="fixed")
    (draft.parent / "20270101T000000Z.json").write_text("{}")  # invalid: check_fixes reports it
    assert needed.fixed_patches(tmp_path) == [(MODEL, PATCH)]
    _fix(tmp_path, WHEN + timedelta(days=2))
    assert needed.fixed_patches(tmp_path) == []


def test_a_folder_with_no_valid_fix_needs_no_score(tmp_path):
    folder = tmp_path / "fixes" / "m" / "f"
    folder.mkdir(parents=True)
    (folder / "20261201T000000Z.json").write_text("{}")
    later = tmp_path / "fixes" / "z"
    path = _fix(tmp_path, WHEN, status="fixed")
    assert path.parent.parent < later
    (tmp_path / "fixes" / "A" / "f").mkdir(parents=True)  # sorts before the valid fix
    (tmp_path / "fixes" / "A" / "f" / "20261201T000000Z.json").write_text("{}")
    assert needed.fixed_patches(tmp_path) == [(MODEL, PATCH)]


def test_missing_lists_models_and_patches_with_no_comparable_score():
    name, patches = LAMBADA.name, [(MODEL, PATCH)]
    both = [(name, MODEL, None), (name, MODEL, PATCH)]
    assert needed.missing(Scores([]), [MODEL], patches) == both
    assert needed.missing(Scores([score()]), [MODEL], patches) == both[1:]
    assert needed.missing(Scores([score(), score(patch=PATCH)]), [MODEL], patches) == []
    # A patched score in another precision has no base score to compare with.
    other = score(patch=PATCH, dtype="float16")
    assert needed.missing(Scores([score(), other]), [MODEL], patches) == both[1:]


def test_the_command_for_a_missing_model_has_no_patch():
    assert needed.command("b", "org/m", None) == (
        "open-interpretability capability run --benchmark b --model org/m"
    )


# The check


class Report:
    def __init__(self):
        self.problems = []

    def add(self, path, problem):
        self.problems.append((path, problem))


@pytest.fixture
def checked(tmp_path, monkeypatch):
    """Run the check on ``tmp_path`` with one configured model, and give its problems."""
    monkeypatch.setattr(capability_checks, "configured_models", lambda: [MODEL])

    def check(scope=None):
        report = Report()
        check_capability(tmp_path, report, scope)
        return report.problems

    return check


def test_the_check_accepts_good_scores_and_a_wiki_without_any(tmp_path, checked):
    assert checked() == []  # no capability folder
    path = write(tmp_path, score())
    path.with_name(f"{path.name}.sig").write_text("signature")
    assert checked() == []


def test_the_check_asks_for_each_missing_score(tmp_path, checked):
    write(tmp_path, score(model="org/other"))
    _fix(tmp_path, WHEN, status="fixed")
    root, line = tmp_path / "capability", "open-interpretability capability run --benchmark"
    expected = [
        (root, f"{MODEL} has no score on lambada-openai: run {line} lambada-openai "
               f"--model {MODEL}"),
        (root, f"{MODEL} with patch {PATCH[:12]} has no score on lambada-openai: run {line} "
               f"lambada-openai --model {MODEL} --patch {PATCH[:12]}"),
    ]  # fmt: skip
    assert checked() == expected
    assert checked(scope=set()) == expected  # the change that needs a score holds none


def test_the_check_reports_each_bad_file(tmp_path, checked):
    good = write(tmp_path, score())
    text = good.read_text()
    moved = good.with_name("20261203T000000Z.json")
    moved.write_text(text)
    bad = good.with_name("a.json")
    bad.write_text(text.replace('"right": 2', '"right": 3'))
    note = good.with_name("notes.md")
    note.write_text("x")
    future = write(tmp_path, score(when=datetime.now(UTC) + timedelta(days=3)))
    half = write(tmp_path, score(when=WHEN - timedelta(days=1), dtype="float16"))
    problems = dict(checked())
    assert problems == {
        moved: f"should be at {good}",
        bad: "not a valid capability score: Value error, the results give 2 of 4 right, "
             "not 3 of 4",
        note: "only scores (.json) and signatures belong in capability/",
        future: f"it is stamped {future.stem}, which is in the future",
        half: "it ran in float16, not in float32",
    }  # fmt: skip
    assert dict(checked(scope={note})) == {note: problems[note]}


def test_the_check_compares_the_pin_with_the_definition():
    def problem(**changes):
        return pin_problem(score(pin=PIN.model_copy(update=changes)))

    assert problem() is None
    assert problem(name="other") == "no capability benchmark is named 'other'"
    assert problem(revision="0" * 40) == (
        "its data or its rule is not what lambada-openai pins for last-word-top1-v1"
    )
    assert problem(rule_id="an-earlier-rule", rule="x") is None  # still valid, but not shown


def test_check_registry_checks_the_scores(tmp_path, monkeypatch):
    from openinterpretability.checks import check_registry

    monkeypatch.setattr(capability_checks, "configured_models", lambda: [MODEL])
    wiki = tmp_path / "wiki"
    write(wiki, score(model="org/other"))
    assert any("has no score on lambada-openai" in str(p) for p in check_registry(wiki).problems)


# The command


@pytest.fixture
def cli_run(tmp_path, monkeypatch):
    """Run ``capability`` commands with a tiny model and three items."""
    from openinterpretability.cli import cli
    from tests.test_interference import _runner

    runner, loads = _runner(), []
    monkeypatch.setattr(cli_capability, "_load_runner",
                        lambda *a: loads.append(a) or runner)  # fmt: skip
    monkeypatch.setattr(run, "read_items", lambda b: [("ab", " c"), ("abc", " d"), ("b", " e")])

    def call(*args):
        wiki = ("--wiki-dir", str(tmp_path / "wiki"))
        return CliRunner().invoke(cli, ["capability", *args, *wiki])

    return SimpleNamespace(call=call, loads=loads, wiki=tmp_path / "wiki")


def test_run_writes_a_record_and_prints_the_score(cli_run):
    result = cli_run.call("run", "--model", "openai-community/gpt2")
    assert result.exit_code == 0, result.output
    assert cli_run.loads == [("openai-community/gpt2", "auto", "float32")]
    (record,) = load_scores(cli_run.wiki).records
    assert (record.benchmark, record.patch_id, record.items) == (PIN, None, 3)
    low, high = record.interval
    assert f"{record.right} of 3 right: {record.score:.4f} (95% interval {low:.4f} to " in (
        result.output
    )
    assert "3/3 items, about 0 s left" in result.output


def test_run_applies_a_stored_patch(cli_run, tmp_path, monkeypatch):
    from openinterpretability.patches import session

    model, events = object(), []
    target = SimpleNamespace(patch=SimpleNamespace(id=PATCH))

    class Patched:
        def __init__(self, base, used):
            events.append(used)

        def __enter__(self):
            return model

        def __exit__(self, *exc):
            events.append("removed")

    monkeypatch.setattr(session, "resolve",
                        lambda *args: events.append(args) or target)  # fmt: skip
    monkeypatch.setattr(session, "patched", Patched)
    monkeypatch.setattr(run, "score_items",
                        lambda m, items, progress: events.append(m) or "101")  # fmt: skip
    result = cli_run.call("run", "--model", MODEL, "--patch", "aaaa")
    assert result.exit_code == 0, result.output
    assert events == [("aaaa", cli_run.wiki, MODEL), target, model, "removed"]
    (record,) = load_scores(cli_run.wiki).records
    assert (record.patch_id, record.results) == (PATCH, "101")


def test_run_refuses_a_draft_and_an_unknown_patch(cli_run, tmp_path):
    draft = tmp_path / "draft.json"
    draft.write_text("{}")
    result = cli_run.call("run", "--model", MODEL, "--patch", str(draft))
    assert result.exit_code == 2
    assert "--patch takes a stored patch, not a draft: the record names its id" in result.output
    unknown = cli_run.call("run", "--model", MODEL, "--patch", "feedbeef")
    assert unknown.exit_code == 2 and "feedbeef" in unknown.output
    assert cli_run.loads == []  # no model loads for a command that can't run


def test_missing_prints_a_command_for_each_missing_score(cli_run, monkeypatch):
    from openinterpretability import planner

    monkeypatch.setattr(planner, "configured_models", lambda: [MODEL, "org/m"])
    write(cli_run.wiki, score())
    _fix(cli_run.wiki, WHEN, status="fixed")
    result = cli_run.call("missing")
    assert result.output.splitlines() == [
        needed.command(LAMBADA.name, "org/m", None),
        needed.command(LAMBADA.name, MODEL, PATCH),
    ]


def test_each_benchmark_is_listed_under_its_own_name():
    assert all(name == benchmark.name for name, benchmark in BENCHMARKS.items())
