"""Until-verified draws keep going on one unit, on one PR (until_verified.py, #4485)."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

import pytest

from openinterpretability.core.paths import experiments_dir
from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops.revision import previous_attempt
from openinterpretability.planning import until_verified as uv

SLUG = "toy/model/L0/N1-positive"


def test_the_mode_is_seeded_forced_or_drawn_at_the_share():
    assert uv.decide(7) == uv.decide(7)  # the same seed draws the same mode
    assert uv.decide(7, True) and not uv.decide(7, False)
    share = sum(uv.decide(seed) for seed in range(4000)) / 4000
    assert abs(share - uv.UNTIL_VERIFIED_SHARE) < 0.03


@pytest.mark.parametrize(
    ("kind", "verdict", "turn", "expected"),
    [
        ("explore", "NEEDS_REVISION", 1, True),
        ("explore", "VERIFIED", 1, False),  # success
        ("explore", "STOPPED", 1, False),  # the unit is dead or default-on
        ("explanation", "EXPLAINED", 1, False),  # not a unit experiment
        ("revise", "REJECTED", 3, False),  # the last turn
    ],
)
def test_what_ends_a_sequence(kind, verdict, turn, expected):
    assert uv.keep_going(kind, verdict, turn, max_turns=3) is expected


def _turns(monkeypatch, verdicts, follow_up=True):
    """Run more_turns after a first verdict; later turns take ``verdicts`` in order."""
    later = iter(verdicts[1:])
    calls: list[str] = []
    plan = SimpleNamespace(choice=SimpleNamespace(kind="revise"), seed=0)
    monkeypatch.setattr(el, "next_turn", lambda slug, wiki: plan if follow_up else None)
    monkeypatch.setattr(el, "steps", lambda *a, **k: ["claim", "work", "post"])
    monkeypatch.setattr(el, "say", lambda text: None)

    def run_work(work, kind, key, run=None, ready=True):
        calls.append(kind)
        return next(later)

    monkeypatch.setattr(el, "run_work", run_work)
    options = el.Options("p", "r", until_verified=True, max_turns=3)
    return el.more_turns(options, "explore", SLUG, verdicts[0]), calls


def test_verified_on_the_first_turn_takes_no_more(monkeypatch):
    assert _turns(monkeypatch, ["VERIFIED"]) == ("VERIFIED", [])


def test_verified_on_a_later_turn_stops_there(monkeypatch):
    assert _turns(monkeypatch, ["NEEDS_REVISION", "VERIFIED"]) == ("VERIFIED", ["revise"])


def test_max_turns_without_verified_stops_at_the_last(monkeypatch):
    status, calls = _turns(monkeypatch, ["NEEDS_REVISION", "NEEDS_REVISION", "REJECTED"])
    assert status == "REJECTED" and calls == ["revise", "revise"]  # turns 2 and 3 of 3


def test_a_terminal_verdict_or_no_follow_up_ends_early(monkeypatch):
    assert _turns(monkeypatch, ["NEEDS_REVISION", "STOPPED"]) == ("STOPPED", ["revise"])
    assert _turns(monkeypatch, ["NEEDS_REVISION"], follow_up=False) == ("NEEDS_REVISION", [])


def test_each_turns_proposer_sees_every_earlier_turn(record, tmp_path):
    """Turn 3's brief covers turn 2 (the superseded record) and turn 1, through supersedes."""
    from openinterpretability.builder.archive.wiki import experiment_id

    def attempt(text, shift, supersedes=None):
        sub = record.submission.model_copy(
            update={"natural_language_explanation": text, "supersedes": supersedes}
        )
        verdict = record.verdict.model_copy(
            update={"timestamp": record.verdict.timestamp + timedelta(minutes=shift)}
        )
        return record.model_copy(update={"submission": sub, "verdict": verdict})

    first = attempt("Turn one: fires on dates.", 0)
    second = attempt("Turn two: fires on years.", 1, experiment_id(first))
    folder = experiments_dir(tmp_path) / first.submission.identifier.slug
    folder.mkdir(parents=True)
    for r in (first, second):
        (folder / f"{experiment_id(r)}.json").write_text(r.model_dump_json(), encoding="utf-8")
    brief = previous_attempt(second, tmp_path)
    assert "Turn two" in brief and "Attempt 2 before this one" in brief and "Turn one" in brief
    assert brief.index("Turn two") < brief.index("Turn one")  # newest first
    assert "Turn one" not in previous_attempt(second)  # with no wiki, only the superseded one


def test_next_steps_prints_the_rule_and_records_the_mode(tmp_path, monkeypatch):
    import json

    from click.testing import CliRunner

    from openinterpretability.cli import cli
    from openinterpretability.core.records.ledger import load_ledger

    wiki = tmp_path / "wiki"
    args = ["next", "--wiki-dir", str(wiki), "--seed", "3", "--no-claims", "--model", "gpt2"]
    out = CliRunner().invoke(cli, [*args, "--until-verified", "--max-turns", "2", "--steps"])
    assert out.exit_code == 0, out.output
    assert "Until verified: yes, at most 2 turns" in out.output
    assert "next --continue" in out.output and "turn 2" in out.output
    (entry,) = load_ledger(wiki)
    assert entry.until_verified and entry.max_turns == 2
    plain = CliRunner().invoke(cli, [*args, "--no-until-verified", "--json"])
    assert json.loads(plain.output)["until_verified"] is False


def test_the_next_turn_revises_the_last_record(record, tmp_path):
    from click.testing import CliRunner

    from openinterpretability.builder.archive.wiki import experiment_id
    from openinterpretability.cli import cli

    verdict = record.verdict.model_copy(update={"status": "NEEDS_REVISION"})
    needs = record.model_copy(update={"verdict": verdict})
    slug = needs.submission.identifier.slug
    folder = experiments_dir(tmp_path) / slug
    folder.mkdir(parents=True)
    (folder / f"{experiment_id(needs)}.json").write_text(needs.model_dump_json(), encoding="utf-8")
    plan = uv.next_turn(slug, tmp_path)
    assert plan is not None and plan.choice.kind == "revise"
    out = CliRunner().invoke(cli, ["next", "--wiki-dir", str(tmp_path), "--continue", slug])
    assert out.exit_code == 0, out.output
    assert "Next turn: revise" in out.output and "no claim" in out.output
    assert "Claim" not in out.output.split("Steps", 1)[1]
    by_key = CliRunner().invoke(  # the claim key, with "-" for "/", names the unit too
        cli, ["next", "--wiki-dir", str(tmp_path), "--continue", slug.replace("/", "-")]
    )
    assert by_key.exit_code == 0, by_key.output
    assert f"Next turn: revise on {slug}." in by_key.output
    missing = CliRunner().invoke(
        cli, ["next", "--wiki-dir", str(tmp_path), "--continue", "x/L0/N1"]
    )
    assert missing.exit_code == 1
    assert f"x/L0/N1 has no records in {tmp_path}: check the slug." in missing.output


def test_a_verified_unit_has_no_next_turn(record, tmp_path):
    from openinterpretability.builder.archive.wiki import experiment_id

    assert record.verdict.status == "VERIFIED"
    slug = record.submission.identifier.slug
    folder = experiments_dir(tmp_path) / slug
    folder.mkdir(parents=True)
    (folder / f"{experiment_id(record)}.json").write_text(
        record.model_dump_json(), encoding="utf-8"
    )
    assert uv.next_turn(slug, tmp_path) is None
    assert uv.next_turn("x/L0/N1", tmp_path) is None  # no such unit


def test_an_exhausted_unit_has_no_next_turn_and_says_why(record, tmp_path):
    """After 3 failed experiments in a row, ``next --continue`` ends the draw (#8947)."""
    from datetime import timedelta

    from click.testing import CliRunner

    from openinterpretability.builder.archive.wiki import experiment_id
    from openinterpretability.cli import cli
    from openinterpretability.planning.planner_states import EXHAUST_AFTER, exhaustion

    slug = record.submission.identifier.slug
    folder = experiments_dir(tmp_path) / slug
    folder.mkdir(parents=True)
    for day in range(EXHAUST_AFTER):
        stamp = record.verdict.timestamp + timedelta(days=day)
        verdict = record.verdict.model_copy(update={"status": "NEEDS_REVISION", "timestamp": stamp})
        made = record.model_copy(update={"verdict": verdict})
        path = folder / f"{experiment_id(made)}.json"
        path.write_text(made.model_dump_json(), encoding="utf-8")
    assert uv.next_turn(slug, tmp_path) is None
    out = CliRunner().invoke(cli, ["next", "--wiki-dir", str(tmp_path), "--continue", slug])
    why = exhaustion(["NEEDS_REVISION"] * EXHAUST_AFTER)
    assert out.exit_code == 0  # the draw's normal end, not a failed call (#9216)
    assert out.output.endswith(
        f"\n{slug} has no superseding follow-up ({why}): the draw ends here.\n"
    )


NOTE = "A later turn of this until-verified draw failed, so it ends here: "


def _iteration(monkeypatch, verdicts, until_verified=True, log=None):
    """Run one iteration whose turns take ``verdicts``; an exception in it is raised.

    Returns the result and ``log``: every ``gh`` command and step that the iteration ran.
    """
    turns = iter(verdicts)
    log = [] if log is None else log
    plan = SimpleNamespace(choice=SimpleNamespace(kind="explore", model="m/a"), seed=0)
    claim = SimpleNamespace(commands=[])
    monkeypatch.setattr(el, "reset", lambda: None)
    monkeypatch.setattr(el, "draw", lambda o, p, c, lock=None: plan)
    monkeypatch.setattr(el, "draw_slug", lambda c: SLUG)
    monkeypatch.setattr(el, "steps", lambda *a, **k: [claim, "work", "post"])
    monkeypatch.setattr(el, "pr_url", lambda: "https://pr/1")
    monkeypatch.setattr(
        el, "say", lambda text: log.append(("say", text)) if "failed" in text else None
    )
    monkeypatch.setattr(el, "next_turn", lambda slug, wiki: plan)
    monkeypatch.setattr(el, "delete_branch", lambda: log.append("delete branch"))
    monkeypatch.setattr(el, "sh", lambda args, check=True: log.append((args, check)) or "")
    monkeypatch.setattr(el, "land", lambda url: log.append("land") or True)

    def run_work(work, kind, key, run=None, ready=True):
        verdict = next(turns)
        if isinstance(verdict, Exception):
            raise verdict
        log.append(("posted", verdict, ready))
        return verdict

    monkeypatch.setattr(el, "run_work", run_work)
    options = el.Options("p", "r", until_verified=until_verified, max_turns=3)
    monkeypatch.setattr(options.pending, "keep", lambda: None)
    return el.iteration(options, None, None), log


def test_a_draw_of_two_turns_is_marked_ready_once_after_the_last(monkeypatch):
    result, log = _iteration(monkeypatch, ["NEEDS_REVISION", "VERIFIED"])
    assert result.verdict == "VERIFIED" and result.merged
    assert log == [("posted", "NEEDS_REVISION", False), ("posted", "VERIFIED", False), "land"]


def test_a_draw_of_one_turn_is_marked_ready_when_it_posts(monkeypatch):
    result, log = _iteration(monkeypatch, ["NEEDS_REVISION"], until_verified=False)
    assert result.verdict == "NEEDS_REVISION"
    assert log == [("posted", "NEEDS_REVISION", True), "land"]


def test_a_later_turn_that_fails_lands_the_turns_that_posted(monkeypatch):
    verdicts = ["NEEDS_REVISION", "REJECTED", RuntimeError("no record")]
    result, log = _iteration(monkeypatch, verdicts)
    assert result.verdict == "REJECTED" and result.merged
    assert log == [
        ("posted", "NEEDS_REVISION", False),
        ("posted", "REJECTED", False),
        (["gh", "pr", "comment", "https://pr/1", "--body", NOTE + "no record"], False),
        ("say", "a later turn failed, so the turns that posted land: no record"),
        "land",
    ]


def test_a_first_turn_that_fails_closes_the_draw(monkeypatch, _no_unit_rest):
    log: list = []
    with pytest.raises(RuntimeError, match="no record"):
        _iteration(monkeypatch, [RuntimeError("no record")], log=log)
    [(_, error)] = _no_unit_rest  # the unit rests, so the next draws take others (#12273)
    assert str(error) == "no record"
    note = "Abandoned by `open-interpretability loop`: no record"
    assert log == [
        (["gh", "pr", "close", "https://pr/1", "--comment", note], False),
        "delete branch",
    ]
