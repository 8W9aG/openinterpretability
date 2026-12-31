"""`open-interpretability explain` (cli_explain.py): options and printing."""

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability import explain as ex
from openinterpretability import runner_cache
from openinterpretability.cli import cli
from openinterpretability.cli.runs import cli_explain
from openinterpretability.explain import explain_output
from openinterpretability.explain.explain_plan import CAVEAT, Plan, PlannedExperiment
from tests.test_explain import PROMPT, TEXTS


@pytest.fixture
def toy_runner(toy_runner, monkeypatch):
    """The toy runner, whose decoded text encodes to the same ids, as ``--answer`` needs."""
    monkeypatch.setattr(toy_runner.tokenizer, "decode",
                        lambda ids: "".join(chr(104 + i) for i in ids))  # fmt: skip
    return toy_runner


@pytest.fixture
def explain_args(toy_runner, tmp_path, monkeypatch):
    """The arguments of an `explain` of the toy model, with its corpus and an empty registry."""
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    monkeypatch.setattr(cli_explain, "_load_runner", lambda *a, **k: toy_runner)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS))
    return ["explain", PROMPT, "--model", "toy", "--corpus", str(corpus), "--mean-tokens", "200",
            "--wiki-dir", str(tmp_path / "wiki"), "--edges", "0", "--top", "3"]  # fmt: skip


def _invoke(*args):
    return CliRunner().invoke(cli, [str(a) for a in args])


def test_the_answer_token_must_be_one_token(explain_args, toy_runner):
    (token,) = toy_runner.tokenizer.encode("e")
    result = _invoke(*explain_args, "--token", "e", "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["token_id"] == token
    result = _invoke(*explain_args, "--token", "ef")
    assert result.exit_code != 0 and "'ef' is 2 tokens, not one" in result.output


def test_json_with_evidence_out_also_writes_the_result_there(explain_args, tmp_path):
    out = tmp_path / "fix" / "evidence.json"
    result = _invoke(*explain_args, "--json", "--evidence-out", out)
    assert result.exit_code == 0, result.output
    assert out.read_text() == result.output
    assert json.loads(out.read_text())["coverage"]["coverage"] == 0.0


def test_patch_explains_the_patched_model_and_loads_it_once(
    explain_args, toy_runner, tmp_path, monkeypatch
):
    """``--patch`` measures the runner that it patched, not a second, unpatched one (#13533)."""
    loads, seen, keys = [], [], []
    load = runner_cache.cached(lambda *a, **k: loads.append(a) or toy_runner)  # as cli.py does
    monkeypatch.setattr(cli_explain, "_load_runner", load)
    monkeypatch.setattr(runner_cache, "_runners", None)  # the cache is off, as in one command
    fix = SimpleNamespace(key="+patched:abc")
    monkeypatch.setattr(cli_explain, "patch_target", lambda *a: fix)

    @contextmanager
    def patched(model, target):
        seen.append((model, target))
        yield model

    monkeypatch.setattr(cli_explain, "patched", patched)
    means = ex.unit_means
    monkeypatch.setattr(ex, "unit_means", lambda r, k, *a: keys.append((r, k)) or means(r, k, *a))
    out = tmp_path / "e.json"
    result = _invoke(*explain_args, "--patch", "abc", "--evidence-out", out)
    assert result.exit_code == 0, result.output
    assert len(loads) == 1 and seen == [(toy_runner.model, fix)]
    assert keys == [(toy_runner, "toy+patched:abc")]
    assert json.loads(out.read_text())["token_id"] is not None
    assert runner_cache._runners is None  # the cache is off again after the command


def test_an_explanation_at_the_target_only_gains_the_new_level(explain_args, tmp_path, monkeypatch):
    from openinterpretability.agents.narrator import Narrative, Narrator
    from openinterpretability.core.records.explanation_records import CoverageDetail, load_all
    from tests.test_explain_reuse import INPUTS
    from tests.test_explanation_records import _record, _write

    wiki = tmp_path / "wiki"
    old = _record(datetime(2026, 11, 1, tzinfo=UTC)).model_copy(
        update={
            "model_name": "toy",
            "prompt": PROMPT,
            "prompt_coverage": 0.5,
            "narration": None,
            "coverage_detail": CoverageDetail(),
            "inputs": INPUTS,
        }  # fmt: skip
    )
    _write(wiki, old)
    ran = []
    monkeypatch.setattr(cli_explain, "run_plan", lambda *a, **k: ran.append(a))
    story = Narrative(sections=[{"title": "Step", "text": "Not known."}], paragraph="Not known.")
    monkeypatch.setattr(Narrator, "narrate", lambda self, ev: story)
    result = _invoke(*explain_args, "--target", "0.4", "--run", "--level", "paragraph", "--yes",
                     "--narrator-model", "anthropic/x", "--record", "--no-land")  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "No experiments run; this only adds the paragraph level." in result.output
    assert ran == []  # --run is dropped: the earlier explanation reaches the target
    (records,) = load_all(wiki).values()
    new = records[-1][1]
    assert new.previous == old.id and new.reused and new.run is None
    assert new.narration.paragraph == "Not known."


# -- printing the plan and the coverage ---------------------------------------------------


def _experiment(target, share, gain=None, covered_by=()):
    return PlannedExperiment(
        target=target, entity="pole", share=share, status="unstudied", draw="explore",
        rationale="unstudied", commands=[f"open-interpretability audit {target}"],
        covered_by=list(covered_by), gain=gain,
    )  # fmt: skip


def _plan(experiments, *, explained=0.0, target=1.0, blocked=0.0, blocked_units=()):
    return Plan(target=target, explained=explained, planned_share=sum(e.share for e in experiments),
                blocked=blocked, experiments=experiments, groups=[],
                blocked_units=list(blocked_units))  # fmt: skip


REACH = {"experiments": 2, "target": 1.0, "now": 0.1, "reach": 0.9}


def test_the_plan_names_an_overshoot_and_the_blocked_share(capsys):
    plan = _plan(
        [_experiment("L0/N1+", 0.3, gain=0.05, covered_by=["C4"])],
        blocked=0.2, blocked_units=[{"target": "L1/N2+", "share": 0.2, "reason": "stopped"}],
    )  # fmt: skip
    explain_output._print_plan(plan, 5, REACH | {"overshoot": True})
    out = capsys.readouterr().out
    assert "with every planned unit kept, the answer overshoots the clean model" in out
    assert "Greedy picks" not in out  # no greedy picks were made
    assert "+5.0% coverage" in out and "; in C4" in out
    assert "more unit experiments" not in out  # every experiment is listed
    assert "Blocked: 20.0% of the attribution, on 1 units" in out
    assert out.rstrip().endswith(CAVEAT.rstrip())


def test_the_plan_lists_no_milestones_when_the_experiments_fall_short(capsys):
    plan = _plan([_experiment("L0/N1+", 0.1)], explained=0.0, target=1.0)
    assert explain_output._milestones(plan) == []  # 10% never reaches the 50% mark
    explain_output._print_plan(plan, 5, REACH)
    out = capsys.readouterr().out
    assert "Of the |attribution|" not in out and "gain not measured" in out
    assert "Blocked:" not in out


def test_milestones_count_the_experiments_that_reach_each_mark():
    plan = _plan([_experiment("a", 0.3), _experiment("b", 0.3), _experiment("c", 0.35)])
    assert explain_output._milestones(plan) == [(0.5, 2), (0.8, 3), (0.9, 3)]


def test_coverage_says_when_ablating_every_unit_changes_nothing(capsys):
    explain_output._print_coverage({"coverage": None, "random": None, "units": 0})
    assert capsys.readouterr().out == (
        "Prompt coverage: ablating every unit doesn't change the answer.\n"
    )


def test_coverage_names_an_overshoot_and_its_raw_value(capsys):
    explain_output._print_coverage(
        {"coverage": 1.0, "random": None, "units": 3, "overshoot": True, "raw": 1.25}
    )
    out = capsys.readouterr().out
    assert "keeping only the 3 explained units" in out and "matched random units" not in out
    assert "Overshoot: the raw coverage is 125.0%." in out


def test_the_record_lists_superpositions_and_circuits_after_the_units():
    from openinterpretability.explain.explain_groups import GroupAttribution

    group = GroupAttribution("circuit", "C4", 3, -2.0, "VERIFIED", "a copy circuit")
    result = SimpleNamespace(total=8.0, poles=[], groups=[group])
    (unit,) = cli_explain._explained_units("toy", result)
    assert (unit.unit, unit.kind, unit.share, unit.attribution) == ("C4", "circuit", 0.25, -2.0)
    assert unit.status == "VERIFIED" and unit.explanation == "a copy circuit"


# The default corpus (#5829): built once into the cache, then reused.
def test_explain_without_corpus_uses_the_default(explain_args, monkeypatch, tmp_path):
    from tests.test_explain_corpus import CORPUS

    hub = []

    def rebuild(source, out):
        hub.append(out)
        out.write_text(CORPUS)
        return source

    monkeypatch.setenv("OPENINTERPRETABILITY_REBUILT_CORPORA", str(tmp_path / "cache"))
    monkeypatch.setattr("openinterpretability.corpora.corpus_rebuild.rebuild", rebuild)
    monkeypatch.chdir(tmp_path)  # no corpus.jsonl here
    i = explain_args.index("--corpus")
    args = explain_args[:i] + explain_args[i + 2 :]
    result = CliRunner().invoke(cli, [*args, "--json"])
    assert result.exit_code == 0, result.output
    assert len(hub) == 1
    again = CliRunner().invoke(cli, [*args, "--json"])
    assert again.exit_code == 0 and len(hub) == 1  # the second run reuses the cache


def test_explain_without_a_corpus_or_a_cache_fails_clearly(explain_args, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENINTERPRETABILITY_REBUILT_CORPORA", "off")
    i = explain_args.index("--corpus")
    result = CliRunner().invoke(cli, explain_args[:i] + explain_args[i + 2 :])
    assert result.exit_code == 1
    assert "the corpus cache is off" in result.output


# Asking before spending tokens, and the stage lines (#5830).
def test_a_run_without_yes_refuses_before_any_llm_call(explain_args, monkeypatch):
    def run_loop(*a, **k):
        pytest.fail("the run started")

    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.run_loop", run_loop)
    result = CliRunner().invoke(cli, [*explain_args, "--run", "1", "--proposer", "anthropic/p",
                                      "--reviewer", "anthropic/r"])  # fmt: skip
    assert result.exit_code == 2
    assert "This calls LLMs: up to" in result.output and "Add --yes (-y)" in result.output


def test_a_plain_explain_never_asks_and_says_its_stages(explain_args):
    result = CliRunner().invoke(cli, explain_args)
    assert result.exit_code == 0, result.output
    assert "This calls LLMs" not in result.output
    stages = [line for line in result.output.splitlines() if line.startswith("[")]
    assert stages[:2] == [
        "[1/7] Reading the corpus",
        "[2/7] Measuring each unit's mean on the corpus, the attribution's baseline",
    ]
    assert stages[-2] == "[6/7] Planning the fewest experiments that reach the target"
    # The dependence check is counted when it is skipped too, so no line says [8/7] (#8340)
    assert stages[-1] == (
        "[7/7] Skipping the check that ablating every unit cuts the answer: no minimal set"
    )


def test_writing_the_record_is_the_last_stage(explain_args):
    result = _invoke(*explain_args, "--record", "--no-land")
    assert result.exit_code == 0, result.output
    stages = [line for line in result.output.splitlines() if line.startswith("[")]
    assert stages[-1] == "[8/8] Writing the record"


def test_quiet_drops_the_stage_lines_and_restores_the_setting(explain_args, monkeypatch):
    from labinacan.progress import QUIET_ENV

    monkeypatch.setenv(QUIET_ENV, "0")
    result = CliRunner().invoke(cli, [*explain_args, "--quiet"])
    assert result.exit_code == 0 and "[1/7]" not in result.output
    import os

    assert os.environ[QUIET_ENV] == "0"


def test_answer_tokenises_after_the_prompt_with_the_earlier_tokens_in_context(toy_runner):
    from openinterpretability.cli.runs.cli_explain_helpers import answer_steps

    tok = toy_runner.tokenizer
    steps = answer_steps(tok, "ab", "cd")
    ids = tok.encode("cd", add_special_tokens=False)
    assert [t for _, t in steps] == ids
    assert steps[0][0] == "ab"
    assert steps[1][0] == "ab" + tok.decode(ids[:1])
    # a leading space is part of the first answer token
    (space,) = tok.encode(" ", add_special_tokens=False)[:1]
    assert answer_steps(tok, "ab", " c")[0][1] == space
    with pytest.raises(Exception, match="has no token"):
        answer_steps(tok, "ab", "")


def test_answer_runs_one_explanation_per_token_linked_as_one_group(explain_args, toy_runner):
    result = _invoke(*explain_args, "--answer", "ef", "--json")
    assert result.exit_code == 0, result.output
    tokens = toy_runner.tokenizer.encode("ef", add_special_tokens=False)
    outs, at, dec = [], 0, json.JSONDecoder()
    while at < len(result.output):  # one JSON document per step
        out, at = dec.raw_decode(result.output, at)
        outs.append(out)
        at += len(result.output[at:]) - len(result.output[at:].lstrip())
    assert [o["token_id"] for o in outs] == tokens
    assert outs[1]["prompt"].endswith(toy_runner.tokenizer.decode(tokens[:1]))


def test_answer_refuses_token_and_position(explain_args):
    for extra in (["--token", "e"], ["--position", "1"]):
        result = _invoke(*explain_args, "--answer", "ef", *extra)
        assert result.exit_code != 0 and "--answer can't go with" in result.output


def test_answer_records_each_step_with_its_group(explain_args, tmp_path):
    from openinterpretability.core.records.explanation_records import ExplanationRecord

    result = _invoke(*explain_args, "--answer", "ef", "--record", "--no-land", "--quiet")
    assert result.exit_code == 0, result.output
    records = [ExplanationRecord.model_validate_json(p.read_text())
               for p in sorted((tmp_path / "wiki" / "explanations").rglob("*.json"))]  # fmt: skip
    groups = sorted((r.answer_group.step, r.answer_group.steps, r.answer_group.answer)
                    for r in records)  # fmt: skip
    assert groups == [(1, 2, "ef"), (2, 2, "ef")]


def test_answer_loads_the_model_as_asked_and_prints_steps_to_stderr(explain_args, monkeypatch):
    loads = []
    real = cli_explain._load_runner
    monkeypatch.setattr(cli_explain, "_load_runner", lambda *a: loads.append(a) or real(*a))
    result = CliRunner().invoke(cli, [*map(str, explain_args), "--answer", "ef",
                                                      "--json", "--device", "cpu"])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert loads[0][0] == "toy" and loads[0][1] == "cpu" and len(loads[0]) == 3
    assert "Step" not in result.stderr
    quiet = CliRunner().invoke(cli, [*map(str, explain_args), "--answer", "ef"])
    assert "Step 1 of 2" in quiet.stderr and "Step 1 of 2" not in quiet.stdout


def test_answer_refuses_a_patch_and_prints_each_step(explain_args):
    result = _invoke(*explain_args, "--answer", "ef", "--patch", "x")
    assert result.exit_code != 0 and "--answer can't go with --patch" in result.output
    result = _invoke(*explain_args, "--answer", "ef")
    assert result.exit_code == 0, result.output
    assert "Step 1 of 2" in result.output and "Step 2 of 2" in result.output


def test_a_step_with_no_token_or_two_tokens_names_the_option(toy_runner):
    import click

    from openinterpretability.cli.runs.cli_explain_helpers import _answer, answer_steps

    with pytest.raises(click.BadParameter) as none:
        answer_steps(toy_runner.tokenizer, "ab", "")
    assert none.value.param_hint == "--answer"
    with pytest.raises(click.BadParameter) as two:
        _answer(toy_runner, "ef")
    assert two.value.param_hint == "--token"
    assert _answer(toy_runner, 5) == 5


def test_answer_steps_ask_for_no_special_tokens():
    from openinterpretability.cli.runs.cli_explain_helpers import answer_steps

    class Tok:
        def encode(self, text, add_special_tokens=True):
            return ([0] if add_special_tokens is not False else []) + [ord(c) for c in text]

        def decode(self, ids):
            return "".join(map(chr, ids))

    assert answer_steps(Tok(), "P", "ab") == [("P", 97), ("Pa", 98)]


class _Joins:
    """Reads " H" as one token, and splits "é" into two tokens that decode to "?" alone."""

    vocab = {" H": 1, " ": 2, "H": 3, "a": 4, "é": (5, 6), "?": 7}

    def encode(self, text, add_special_tokens=True):
        ids = [] if add_special_tokens is False else [0]
        while text:
            piece = next(p for p in self.vocab if text.startswith(p))
            token = self.vocab[piece]
            ids += token if isinstance(token, tuple) else [token]
            text = text[len(piece) :]
        return ids

    def decode(self, ids):
        names = {t: p for p, t in self.vocab.items() if isinstance(t, int)}
        return "".join(names.get(i, "?") for i in ids)


@pytest.mark.parametrize(
    ("prompt", "answer", "step"),
    [("a ", "Ha", 2), ("a", "aé", 3)],
    ids=["the text joins across the boundary", "a token holds a part of a character"],
)
def test_an_answer_whose_step_reads_other_tokens_is_refused(prompt, answer, step):
    import click

    from openinterpretability.cli.runs.cli_explain_helpers import answer_steps

    with pytest.raises(click.BadParameter) as error:
        answer_steps(_Joins(), prompt, answer)
    assert error.value.param_hint == "--answer"
    text = {2: "a H", 3: "aa?"}[step]
    assert error.value.message == (
        f"step {step} of {answer!r} can't be written as text: {text!r} gives other tokens than "
        "the prompt and the earlier answer tokens. If the prompt ends in a space, move the "
        "space to the start of the answer"
    )


def test_the_same_answer_with_its_space_gives_its_steps():
    from openinterpretability.cli.runs.cli_explain_helpers import answer_steps

    assert answer_steps(_Joins(), "a", " Ha") == [("a", 1), ("a H", 4)]


def test_the_record_keeps_the_narration_sections_the_target_and_the_group(monkeypatch):
    from openinterpretability.cli.runs import cli_explain_helpers as h
    from openinterpretability.core.records.explanation_records import AnswerGroup

    monkeypatch.setattr(h, "_explained_units", lambda *a: [])
    result = SimpleNamespace(
        prompt="p", position=-1, token="t", verified_share=0.5, poles=[], groups=[]
    )
    planned = SimpleNamespace(blocked=0.0, experiments=[])
    told = {"narrative": {"sections": [{"title": "T", "text": "x"}], "paragraph": "P"},
            "narrator_model": "m", "citations_not_in_evidence": []}  # fmt: skip
    group = AnswerGroup(prompt="p", answer="ab", step=2, steps=2)
    marker = h.answer_group.set(group)
    try:
        record = h._record("toy", result, {}, planned, told, target=0.7)
    finally:
        h.answer_group.reset(marker)
    assert record.narration.sections == [{"title": "T", "text": "x"}]
    assert record.target == 0.7 and record.answer_group == group
    assert h._record("toy", result, {}, planned, {}).answer_group is None
