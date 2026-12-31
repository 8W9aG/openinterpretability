"""What a revision's proposer sees of the earlier attempts on its unit (revision.py)."""

from datetime import timedelta
from types import SimpleNamespace

from openinterpretability.builder.archive.wiki import experiment_id
from openinterpretability.core.paths import experiments_dir
from openinterpretability.loops import revision
from openinterpretability.loops.revision import (
    FULL_ATTEMPTS,
    SUMMARY_CHARS,
    previous_attempt,
    unit_history,
)


def _attempt(record, text, minutes, status="REJECTED"):
    sub = record.submission.model_copy(update={"natural_language_explanation": text})
    verdict = record.verdict.model_copy(
        update={
            "status": status,
            "timestamp": record.verdict.timestamp + timedelta(minutes=minutes),
        }
    )
    return record.model_copy(update={"submission": sub, "verdict": verdict})


def _wiki(tmp_path, records):
    folder = experiments_dir(tmp_path) / records[0].submission.identifier.slug
    folder.mkdir(parents=True)
    for r in records:
        (folder / f"{experiment_id(r)}.json").write_text(r.model_dump_json(), encoding="utf-8")
    return tmp_path


def _seven(record):
    return [_attempt(record, f"Idea {i}: fires on thing {i}.", i) for i in range(7)]


def test_a_superseded_record_missing_from_the_wiki_ends_the_chain(record, tmp_path):
    sub = record.submission.model_copy(
        update={"natural_language_explanation": "Turn two.", "supersedes": "20260101T000000Z"}
    )
    second = record.model_copy(update={"submission": sub})
    brief = previous_attempt(second, tmp_path)  # the wiki has no record of the earlier turn
    assert "Turn two." in brief
    assert "before this one" not in brief
    assert brief == previous_attempt(second)  # the same brief as with no wiki


def test_a_revision_sees_the_newest_attempts_in_full_and_the_rest_as_lines(record, tmp_path):
    """#8912: every attempt on the unit, not only the supersedes chain."""
    attempts = _seven(record)
    wiki = _wiki(tmp_path, attempts)
    brief = previous_attempt(attempts[-1], wiki)  # supersedes the newest, idea 6
    assert brief.count("revises an earlier one") == 1
    assert brief.count("Earlier hypothesis:") == FULL_ATTEMPTS  # ideas 6, 5 and 4
    assert "Attempt 2 before this one" in brief and "Attempt 3 before this one" in brief
    assert "Attempt 4 before this one" not in brief
    assert "Older attempts, newest first (4 of 4;" in brief
    lines = [line for line in brief.splitlines() if line.startswith("- 20")]
    assert [line.split("; ")[-1] for line in lines] == [
        f"Idea {i}: fires on thing {i}." for i in (3, 2, 1, 0)
    ]
    assert lines[0] == (
        f"- {experiment_id(attempts[3])} REJECTED; failed gates: "
        f"{', '.join(revision._failed(attempts[3])) or 'none'}; Idea 3: fires on thing 3."
    )
    assert brief.index("Idea 6") < brief.index("Idea 5") < brief.index("Idea 4")


def test_a_long_explanation_is_cut_in_its_summary_line(record, tmp_path):
    long = "word " * SUMMARY_CHARS
    attempts = [_attempt(record, long, 0), *_seven(record)[1:]]
    brief = unit_history(attempts[0].submission.identifier.slug, _wiki(tmp_path, attempts))
    line = [x for x in brief.splitlines() if x.startswith(f"- {experiment_id(attempts[0])}")][0]
    assert line.endswith("; " + " ".join(long.split())[:SUMMARY_CHARS] + "…")


def test_the_budget_drops_the_oldest_summary_lines_first(record, tmp_path, monkeypatch):
    attempts = _seven(record)
    wiki = _wiki(tmp_path, attempts)
    whole = unit_history(attempts[0].submission.identifier.slug, wiki)
    line = len(f"- {experiment_id(attempts[0])} REJECTED; failed gates: ")
    # Room for the full attempts, the heading and about two of the four summary lines.
    budget = whole.index("\nOlder attempts") + 3 * line
    monkeypatch.setattr(revision, "HISTORY_BUDGET_CHARS", budget)
    brief = unit_history(attempts[0].submission.identifier.slug, wiki)
    assert len(brief) < len(whole)
    assert "Idea 3" in brief and "Idea 0" not in brief  # the oldest went first
    kept = sum(1 for x in brief.splitlines() if x.startswith("- 20"))
    assert 0 < kept < 4 and f"({kept} of 4;" in brief
    monkeypatch.setattr(revision, "HISTORY_BUDGET_CHARS", 1)  # only the full attempts stay
    brief = unit_history(attempts[0].submission.identifier.slug, wiki)
    assert "Older attempts" not in brief and brief.count("Earlier hypothesis:") == FULL_ATTEMPTS


def test_a_studied_unit_gets_its_history_and_a_new_one_none(record, tmp_path):
    attempts = _seven(record)
    slug = attempts[0].submission.identifier.slug
    assert unit_history(slug, tmp_path) == ""  # no records
    brief = unit_history(slug, _wiki(tmp_path, attempts))
    assert brief.startswith("This unit was studied before.")
    assert "Attempt 1 (the newest):" in brief and brief.index("Idea 6") < brief.index("Idea 0")
    assert "revises an earlier one" not in brief
    assert brief.count("Earlier hypothesis:") == FULL_ATTEMPTS
    assert "Older attempts, newest first (4 of 4;" in brief


def test_the_proposer_prompt_of_a_studied_unit_holds_its_history(record, tmp_path):
    """#8912: an audit that supersedes no record still gets the unit's earlier attempts."""
    import openinterpretability.cli  # noqa: F401  (cli_evidence is loaded through it)
    from openinterpretability.cli.auditing.cli_evidence import proposer_context, write_evidence
    from openinterpretability.core.schemas import ScanEvidence

    attempts = _seven(record)
    wiki = _wiki(tmp_path / "wiki", attempts)
    evidence = ScanEvidence(
        identifier=record.submission.identifier, top_examples=record.submission.top_examples
    )
    context = proposer_context(evidence, wiki, sisters=False)
    assert context.endswith(unit_history(record.submission.identifier.slug, wiki))
    assert "This unit was studied before." in context
    superseding = proposer_context(evidence, wiki, sisters=False, superseded=attempts[-1])
    assert "revises an earlier one" in superseding and "studied before" not in superseding
    write_evidence(evidence, tmp_path / "ev.json", related=context)
    prompt = (tmp_path / "ev.prompt.md").read_text()
    assert "Idea 6: fires on thing 6." in prompt and "Idea 0: fires on thing 0." in prompt
    assert "This unit was studied before." not in proposer_context(
        evidence, tmp_path / "empty", sisters=False
    )


def test_a_long_probe_is_cut_in_its_line():
    long = "a probe text " * 100
    result = SimpleNamespace(
        kind="hard_negative", expected_active=False, activation=0.5, prompt=long
    )
    line = revision._probe_line(result)
    assert line.endswith(repr(" ".join(long.split())[: revision.PROBE_CHARS] + "…"))
    short = SimpleNamespace(
        kind="hard_negative", expected_active=False, activation=0.5, prompt="hi"
    )
    assert revision._probe_line(short).endswith(": 'hi'")


def test_the_proposer_context_joins_partners_sisters_and_history(record, tmp_path, monkeypatch):
    import openinterpretability.cli  # noqa: F401  (cli_evidence is loaded through it)
    from openinterpretability.cli.auditing import cli_review
    from openinterpretability.cli.auditing.cli_evidence import proposer_context

    seen = []
    monkeypatch.setattr(
        cli_review, "partners_text", lambda evidence, wiki: seen.append(wiki) or "[partners]"
    )
    monkeypatch.setattr(cli_review, "sisters_text", lambda unit, wiki, role: f"[{role} sisters]")
    attempts = _seven(record)
    wiki = _wiki(tmp_path, attempts)
    evidence = SimpleNamespace(identifier=record.submission.identifier)
    history = unit_history(record.submission.identifier.slug, wiki)
    assert proposer_context(evidence, wiki, sisters=False) == "[partners]" + history
    assert proposer_context(evidence, wiki, sisters=True) == (
        "[partners][proposer sisters]" + history
    )
    assert seen == [wiki, wiki]


def test_the_brief_of_a_unit_with_four_attempts_in_full(record, tmp_path):
    attempts = _seven(record)[:4]
    brief = unit_history(attempts[0].submission.identifier.slug, _wiki(tmp_path, attempts))
    a = revision._attempt
    assert brief == (
        revision._STUDIED
        + "Attempt 1 (the newest):\n"
        + a(attempts[3])
        + "\nAttempt 2 before this one:\n"
        + a(attempts[2])
        + "\nAttempt 3 before this one:\n"
        + a(attempts[1])
        + "\nOlder attempts, newest first (1 of 1; "
        + "time, verdict, failed gates and the start of the hypothesis):\n"
        + revision.fence(revision._summary(attempts[0]))
        + "\n"
    )


def test_the_budget_counts_each_summary_line_and_its_newline(record, tmp_path, monkeypatch):
    attempts = _seven(record)
    slug = attempts[0].submission.identifier.slug
    wiki = _wiki(tmp_path, attempts)
    whole = unit_history(slug, wiki)
    lines = [x for x in whole.splitlines() if x.startswith("- 20")]
    size = whole.index("\nOlder attempts") + sum(len(x) + 1 for x in lines)
    monkeypatch.setattr(revision, "HISTORY_BUDGET_CHARS", size)
    assert "(4 of 4;" in unit_history(slug, wiki)  # exactly at the budget: all lines stay
    monkeypatch.setattr(revision, "HISTORY_BUDGET_CHARS", size - 1)
    assert "(3 of 4;" in unit_history(slug, wiki)


def test_a_text_as_long_as_the_cut_is_kept_whole():
    assert revision._cut("abcd", 4) == "abcd"
    assert revision._cut("abcde", 4) == "abcd…"
    assert revision._cut(" a \n b ", 4) == "a b"
