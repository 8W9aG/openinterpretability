"""The token check is skipped when nothing in it asks for a change (issue #9225)."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from openinterpretability.agents import jev, label_flags, token_check
from openinterpretability.agents.reviewer import ProbeSet
from openinterpretability.agents.token_check import prompt_path, skip_reason
from tests.test_label_flags import OTHER, PLAIN, SPLITS, _probe, _reply, _write
from tests.test_token_check import BRACKETS, MAYDAY, Pieces

SKIP = "Jev flags none of the 10 labels, and no label can depend on a token split"
EVEN = "A very calm sea."
EVEN_SPLITS = {**SPLITS, EVEN: ["A", " very", " calm", " sea", "."]}


def _probes():
    """Five active and five inactive probes of equal length, with no claimed token."""
    return [_probe(PLAIN, True)] * 5 + [_probe(EVEN, False)] * 5


def test_the_check_is_skipped_when_no_label_is_flagged_or_split(submission):
    tokenizer = Pieces(EVEN_SPLITS)
    assert skip_reason(submission, _probes(), tokenizer, [False] * 10) == SKIP


@pytest.mark.parametrize("flags", [None, [True] + [False] * 9])
def test_the_check_runs_without_jev_or_with_a_flag(submission, flags):
    assert skip_reason(submission, _probes(), Pieces(EVEN_SPLITS), flags) is None


def test_the_planted_split_probes_keep_the_check_with_no_flag(submission):
    """#3592: Jev can agree with a wrong label, but a split probe still gets the check."""
    sub = submission.model_copy(update={"activating_tokens": ["]", " May"]})
    for text in (BRACKETS, MAYDAY):
        probes = [_probe(text, False)] + _probes()[1:]
        assert skip_reason(sub, probes, Pieces(EVEN_SPLITS), [False] * 10) is None


def test_a_trigger_with_no_split_risk_still_skips(submission):
    """#9270: separate punctuation, another case, or one longer word token does not block a skip."""
    sub = submission.model_copy(update={"activating_tokens": [" May"]})
    clean = "In May. Maybe in may."
    splits = {**EVEN_SPLITS, clean: ["In", " May", ".", " Maybe", " in", " may", "."]}
    probes = [_probe(clean, True)] + _probes()[1:]
    assert skip_reason(sub, probes, Pieces(splits), [False] * 10) == SKIP


def test_a_head_a_tagged_unit_and_unequal_lengths_keep_the_check(submission, monkeypatch):
    tokenizer, flags = Pieces(EVEN_SPLITS), [False] * 10
    head = submission.identifier.model_copy(update={"kind": "attn_head"})
    assert skip_reason(
        submission.model_copy(update={"identifier": head}), _probes(), tokenizer, flags
    ) is None  # fmt: skip
    long = [_probe(BRACKETS, True)] * 5 + [_probe(OTHER, False)] * 5  # 24 against 4 tokens
    assert skip_reason(submission, long, tokenizer, flags) is None
    monkeypatch.setattr(token_check, "has_pos_labels", lambda sub: True)
    assert skip_reason(submission, _probes(), tokenizer, flags) is None


def test_the_check_command_skips_removes_a_stale_prompt_and_records_why(
    tmp_path, monkeypatch, submission
):
    from openinterpretability.cli import cli

    monkeypatch.setenv(jev.API_KEY_ENV, "k")
    probes_file = tmp_path / "review.probes.json"
    probes_file.write_text(ProbeSet(probes=_probes()).model_dump_json())
    prompt_path(probes_file).write_text("an earlier round's prompt")
    send, _ = _reply(*[0.9] * 5 + [0.0] * 5)  # Jev agrees with every label
    monkeypatch.setattr(jev, "_post_systemone", send)
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *a, **k: Pieces(EVEN_SPLITS)
    )
    args = ["review", "--audit-file", str(_write(tmp_path, submission)),
            "--check-probes", str(probes_file)]  # fmt: skip
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    assert out.stdout == f"Token check skipped: {SKIP}. Send the reviewer nothing.\n"
    assert not prompt_path(probes_file).exists()
    record = json.loads((tmp_path / "review.flags.json").read_text())
    assert record["pending"] is None
    assert record["rounds"] == [{"probes": 10, "flagged": 0, "skipped": SKIP}]
    again = CliRunner().invoke(cli, args)  # no stale prompt to remove this time
    assert again.exit_code == 0, again.output
    assert len(json.loads((tmp_path / "review.flags.json").read_text())["rounds"]) == 2


def test_a_first_token_floor_counts_in_the_length_check(submission):
    """4 against 6 tokens is a ratio of 1.5; without the first token, 3 against 5 is above."""
    short, long = "a b c d", "a b c d e f"
    tokenizer = Pieces({short: list(short.replace(" ", "")), long: list(long.replace(" ", ""))})
    probes = [_probe(short, True)] * 5 + [_probe(long, False)] * 5
    assert skip_reason(submission, probes, tokenizer, [False] * 10) is not None
    floored = submission.model_copy(update={"first_token_floor": 0.5})
    assert skip_reason(floored, probes, tokenizer, [False] * 10) is None


def test_length_separation_below_ratio_keeps_the_check(submission):
    """Ratio 1.25× (<= 1.5×) still keeps the token check when length separates the groups."""
    short, long = "a b c d", "e f g h i"
    tokenizer = Pieces({short: list(short.replace(" ", "")), long: list(long.replace(" ", ""))})
    probes = [_probe(long, True)] * 5 + [_probe(short, False)] * 5
    assert skip_reason(submission, probes, tokenizer, [False] * 10) is None


def test_a_skip_keeps_the_earlier_rounds_in_the_flags_file(tmp_path):
    probes_file = tmp_path / "review.probes.json"
    earlier = {"probes": 2, "flagged": 1, "changed": 1, "flagged_changed": 1}
    pending = [{"text": "a", "expected_active": True, "flagged": False}]
    flags = tmp_path / "review.flags.json"
    flags.write_text(json.dumps({"rounds": [earlier], "pending": pending}))
    label_flags.record_skip(probes_file, "why")
    record = {"rounds": [earlier, {"probes": 1, "flagged": 0, "skipped": "why"}], "pending": None}
    assert flags.read_text() == json.dumps(record, indent=1) + "\n"
