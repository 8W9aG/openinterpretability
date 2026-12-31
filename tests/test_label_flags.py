"""Jev's flags on the reviewer's probe labels in the token check (issue #9222)."""

from __future__ import annotations

import json

from click.testing import CliRunner

from openinterpretability.agents import jev, label_flags
from openinterpretability.agents.reviewer import AdversarialProbe, ProbeSet, ReviewerAgent
from openinterpretability.agents.token_check import (
    COMPACT_RULE,
    OTHER_HEADING,
    SHORT_RULE,
    SPLIT_HEADING,
    flag_line,
    short_line,
)
from openinterpretability.core import costs
from openinterpretability.core.exceptions import AgentError
from openinterpretability.core.fence import fence
from tests.test_token_check import BRACKET_TOKENS, BRACKETS, MAYDAY, MAYDAY_TOKENS, Pieces

PLAIN = "The ship is sinking."
OTHER = "A calm sea."
SPLITS = {PLAIN: ["The", " ship", " is", " sinking", "."], OTHER: ["A", " calm", " sea", "."],
          BRACKETS: BRACKET_TOKENS, MAYDAY: MAYDAY_TOKENS}  # fmt: skip


def _probe(text: str, active: bool) -> AdversarialProbe:
    return AdversarialProbe(text=text, expected_active=active, rationale="")


def _reply(*probs, usage=None):
    """A fake transport that answers each question in order, and keeps what it was sent."""
    sent = []

    def send(payload, key):
        sent.append((payload, key))
        answers = {f"t{i}": {"type": "noul", "noul": p} for i, p in enumerate(probs, 1)}
        return {"answers": answers, **({"usage": usage} if usage else {})}

    return send, sent


def test_predict_labels_asks_one_question_per_text_and_counts_its_cost(monkeypatch):
    monkeypatch.setenv(jev.API_KEY_ENV, "k")
    send, sent = _reply(0.9, 0.1, usage={"input_tokens": 1_000_000, "output_tokens": 2})
    costs.reset()
    probs = jev.predict_labels("fires on ships", ["a ship", "a cat"], noun="head", transport=send)
    assert probs == [0.9, 0.1]
    payload, key = sent[0]
    assert key == "k" and payload["model"] == "jev-latest"
    from openinterpretability.core.fence import FENCE_RULE, fence

    fenced_texts = fence("1. 'a ship'\n2. 'a cat'")
    assert payload["state"] == (
        f"{FENCE_RULE}\n\n"
        f"Hypothesis about a head:\n{fence('fires on ships')}\n\n"
        f"Numbered texts, each shown as a quoted string:\n{fenced_texts}"
    )
    assert payload["questions"]["t2"] == {
        "type": "noul",
        "instructions": (
            "Apply the hypothesis literally, as written. Do not count a related topic if "
            "the hypothesis's condition is not met. Does the hypothesis predict that the "
            "head fires on at least one token in text 2?"
        ),
    }
    (call,) = costs.measured().llm_calls
    assert (call.agent, call.model, call.prompt_tokens) == ("reviewer", jev.MODEL, 1_000_000)
    assert call.cost_usd == 0.042
    assert [s.stage for s in costs.measured().stages] == ["reviewer"]
    assert jev.predict_labels("x", [], noun="neuron", transport=send) == [] and len(sent) == 1


def test_a_flag_is_a_disagreement_at_the_threshold():
    probes = [_probe("a", True), _probe("b", True), _probe("c", False), _probe("d", False)]
    t = jev.LABEL_THRESHOLD
    assert label_flags.disagree(probes, [t, t - 0.01, t, t - 0.01], t) == [
        False, True, True, False,
    ]  # fmt: skip


def test_flags_are_stored_and_each_round_is_counted_once(tmp_path, monkeypatch):
    monkeypatch.setenv(jev.API_KEY_ENV, "k")
    probes_file = tmp_path / "review.probes.json"
    first = [_probe(PLAIN, False), _probe(OTHER, False), _probe(MAYDAY, True)]
    send, sent = _reply(0.912345, 0.0, 0.05)
    flags = label_flags.flag_probes(probes_file, "fires on ships", first, "neuron", send)
    assert flags == [True, False, True]
    from openinterpretability.core.fence import fence

    assert f"Hypothesis about a neuron:\n{fence('fires on ships')}\n" in sent[0][0]["state"]
    record = json.loads((tmp_path / "review.flags.json").read_text())
    assert (record["model"], record["threshold"], record["rounds"]) == (
        jev.MODEL, jev.LABEL_THRESHOLD, []
    )  # fmt: skip
    assert record["pending"][0] == {
        "text": PLAIN, "expected_active": False, "p": 0.9123, "flagged": True,
    }  # fmt: skip
    # The reviewer relabels the first flagged probe and rewrites the unflagged one.
    second = [_probe(PLAIN, True), _probe("A calm lake.", False), _probe(MAYDAY, True)]
    send, _ = _reply(0.9, 0.0, 0.9)
    assert label_flags.flag_probes(probes_file, "x", second, "neuron", send) == [False] * 3
    record = json.loads((tmp_path / "review.flags.json").read_text())
    assert record["rounds"] == [{"probes": 3, "flagged": 2, "changed": 2, "flagged_changed": 1}]
    # The review closes the last round; a second close finds nothing pending.
    assert label_flags.close_round(probes_file, second) == {
        "probes": 3, "flagged": 0, "changed": 0, "flagged_changed": 0,
    }  # fmt: skip
    assert label_flags.close_round(probes_file, second) is None
    assert len(json.loads((tmp_path / "review.flags.json").read_text())["rounds"]) == 2


def test_no_key_or_a_failed_call_flags_nothing_and_closes_the_round(tmp_path, monkeypatch):
    probes_file = tmp_path / "review.probes.json"
    probes = [_probe(PLAIN, False)]
    assert label_flags.close_round(probes_file, probes) is None  # no flags file yet
    monkeypatch.delenv(jev.API_KEY_ENV, raising=False)
    assert label_flags.flag_probes(probes_file, "x", probes, "neuron", _reply(0.9)[0]) is None
    assert not (tmp_path / "review.flags.json").exists()
    monkeypatch.setenv(jev.API_KEY_ENV, "k")
    label_flags.flag_probes(probes_file, "x", probes, "neuron", _reply(0.9)[0])

    def fail(payload, key):
        raise AgentError("down")

    assert label_flags.flag_probes(probes_file, "x", probes, "neuron", fail) is None
    record = json.loads((tmp_path / "review.flags.json").read_text())
    assert record["pending"] is None and record["rounds"][0]["flagged"] == 1
    # A flags file with no rounds yet starts the list.
    pending = [{"text": PLAIN, "expected_active": False, "flagged": False}]
    (tmp_path / "review.flags.json").write_text(json.dumps({"pending": pending}))
    label_flags.close_round(probes_file, probes)
    assert json.loads((tmp_path / "review.flags.json").read_text())["rounds"] == [
        {"probes": 1, "flagged": 0, "changed": 0, "flagged_changed": 0}
    ]


def test_with_flags_only_flagged_and_split_probes_are_in_full(submission):
    """#3592: the planted bracket and Mayday probes stay in full, though Jev flags neither."""
    sub = submission.model_copy(update={"activating_tokens": ["]", " May"]})
    probes = [_probe(PLAIN, False), _probe(BRACKETS, False), _probe(MAYDAY, False),
              _probe(OTHER, True)]  # fmt: skip
    prompt = ReviewerAgent.token_check_prompt(
        sub, probes, Pieces(SPLITS), [False, False, False, True]
    )
    full = (
        "1. expected inactive: 'Set x = arr|[|0|], y = arr|[|1|], and z = arr|[|2|] before "
        "the loop|.'\n   check the split of: ']'\n"
        "2. expected inactive: 'May|day|, may|day|, the ship is sinking|.'\n"
        "   check the split of: ' May'\n"
        "3. expected active: 'A calm sea|.'\n" + flag_line(True)
    )
    assert prompt.endswith(
        COMPACT_RULE + SHORT_RULE + SPLIT_HEADING + fence(full) + OTHER_HEADING
        + fence(short_line(0, False, PLAIN))
    )  # fmt: skip
    assert "predicts inactive: check this label" in prompt


def test_with_every_probe_in_full_there_is_no_short_form_rule(submission):
    probes = [_probe(PLAIN, False)]
    prompt = ReviewerAgent.token_check_prompt(submission, probes, Pieces(SPLITS), [True])
    assert SHORT_RULE not in prompt and "(short form)" not in prompt
    assert prompt.endswith(
        fence("0. expected inactive: 'The ship is sinking|.'\n" + flag_line(False))
    )
    assert "predicts active: check this label" in prompt
    unflagged = ReviewerAgent.token_check_prompt(submission, probes, Pieces(SPLITS))
    assert SHORT_RULE not in unflagged and unflagged.endswith(
        "\n" + fence("0. expected inactive: 'The ship is sinking|.'")
    )


def test_short_form_cuts_a_long_text():
    assert short_line(0, False, "a") == "0. expected inactive: 'a' (short form)"
    assert flag_line(True) == (
        "   a second reading of the hypothesis alone predicts inactive: check this label"
    )
    assert short_line(2, True, "x" * 40) == f"2. expected active: {'x' * 40!r} (short form)"
    assert short_line(2, True, "x" * 41) == f"2. expected active: {'x' * 40 + '…'!r} (short form)"


def test_the_check_command_flags_labels_and_the_review_reports_the_changes(
    tmp_path, monkeypatch, submission, capsys
):
    from openinterpretability.cli import cli
    from openinterpretability.cli.auditing import cli_review

    monkeypatch.setenv(jev.API_KEY_ENV, "k")
    probes_file = tmp_path / "review.probes.json"
    probes = [_probe(PLAIN, False)] * 10
    probes_file.write_text(ProbeSet(probes=probes).model_dump_json())
    send, sent = _reply(*[0.9] + [0.0] * 9)
    monkeypatch.setattr(jev, "_post_systemone", send)
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: Pieces(SPLITS)
    )
    out = CliRunner().invoke(
        cli,
        [
            "review",
            "--audit-file",
            str(_write(tmp_path, submission)),
            "--check-probes",
            str(probes_file),
        ],  # fmt: skip
    )
    assert out.exit_code == 0, out.output
    assert "Jev flags 1 of 10 labels for a full check" in out.stderr
    assert "Jev flags" not in out.stdout
    from openinterpretability.core.fence import fence

    noun, explanation = submission.identifier.noun, submission.natural_language_explanation
    assert f"Hypothesis about a {noun}:\n{fence(explanation)}\n" in sent[0][0]["state"]
    prompt = (tmp_path / "review.check.prompt.md").read_text()
    assert prompt.count("check this label") == 1 and prompt.count("' (short form)") == 9
    # The reviewer relabels every probe; the review counts the changes.
    probes_file.write_text(ProbeSet(probes=[_probe(PLAIN, True)] * 10).model_dump_json())
    reviewer = type("R", (), {"model": "external/r"})()
    monkeypatch.setattr(costs, "add_external", lambda *a: None)
    capsys.readouterr()
    assert len(cli_review.review_probes(reviewer, submission, probes_file, 10, False)) == 10
    assert "the reviewer changed 10 probes, 1 of the 1 that Jev flagged" in capsys.readouterr().err
    cli_review.review_probes(reviewer, submission, probes_file, 10, False)
    assert "Jev flagged" not in capsys.readouterr().err  # the round is counted once


def _write(tmp_path, submission):
    path = tmp_path / "sub.json"
    path.write_text(submission.model_dump_json())
    return path
