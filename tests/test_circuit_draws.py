"""Circuit draws of ``explain --run``: targets, and the agents' task and probes (#4488)."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability import cli as cli_module
from openinterpretability.agents.circuit_writer import (
    ProbesDraft,
    ProbeWriter,
    TaskDraft,
    TaskWriter,
)
from openinterpretability.circuit_draws import targets as ct
from openinterpretability.circuit_draws import write
from openinterpretability.cli import cli
from openinterpretability.core.records import circuit_records as cr
from openinterpretability.experiment_loop import Finished
from openinterpretability.explanation_targets import Target, TargetedDraws
from tests.test_explanation_targets import B, registry  # noqa: F401 (a fixture)

SLUG = "toy--m/circuits/C4"
C = Target(SLUG, "toy/m", -1, "", "C4", gain=0.2, prompt="the a")


class Model:
    """A runner that repeats the last character in upper case: "x a" → "A". One char, one token."""

    device = "cpu"
    tokenizer = SimpleNamespace(
        encode=lambda text: [ord(c) for c in text], decode=lambda ids: "".join(map(chr, ids))
    )

    def forward(self, encoded):
        import torch

        ids = encoded["input_ids"]
        out = torch.zeros(1, ids.shape[1], 256)
        out[0, -1, ord(chr(int(ids[0, -1])).upper())] = 1.0
        return out


def pair(clean, corrupted):
    return cr.PromptPair(clean=clean, corrupted=corrupted, good=clean[-1].upper(),
                         bad=corrupted[-1].upper())  # fmt: skip


def pairs(prefix, count, start=0):
    return [pair(f"{prefix}{chr(97 + start + k)}", f"{prefix}z") for k in range(count)]


class Client:
    """An instructor client that gives the drafts in order and keeps each prompt."""

    def __init__(self, *drafts):
        self.drafts, self.prompts = list(drafts), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, *, messages, **_):
        self.prompts.append(messages[-1]["content"])
        return self.drafts.pop(0)


def task_draft(corrupted="the b", bad="B", more=(), name="t"):
    return TaskDraft(name=name, description=f"d-{name}", explanation=f"e-{name}",
                     corrupted=corrupted, bad=bad, pairs=list(more))  # fmt: skip


def hypothesis():
    task = cr.CircuitTask(name="t", description="d", pairs=[pair("the a", "the b")])
    return cr.CircuitHypothesis(model_name="toy/m", circuit_id="C4", task=task, members=["L0/N1"],
                                explanation="copies", submitting_agent_model="a/p")  # fmt: skip


def negative(name, count=write.MIN_TASK_PAIRS, prefix="no "):
    return cr.CircuitTask(name=name, description="d", pairs=pairs(prefix, max(count, 1)))


# --- the task


def test_a_sound_draft_gives_the_task_with_the_explained_prompt_first():
    client = Client(task_draft(more=pairs("one ", 5)))
    said = []
    task, words = write.write_task(
        Model(), TaskWriter("a/p", client=client), "the a", "L0/N1 (VERIFIED): x", said.append
    )
    assert task.pairs == [pair("the a", "the b"), *pairs("one ", 5)]
    assert (task.name, task.description, words) == ("t", "d-t", "e-t")
    assert said == ["draft 1/5: 6 sound pairs, 0 faults"]
    (prompt,) = client.prompts
    assert '"clean": "the a"' in prompt and '"good": "A"' in prompt and '"tokens": 5' in prompt
    assert '"pairs": 16' in prompt and "L0/N1 (VERIFIED): x" in prompt
    assert "These checks failed" not in prompt


def test_faults_go_back_and_the_first_sound_twins_words_stay():
    wrong = pair("two q", "two r").model_copy(update={"bad": "x"})
    client = Client(
        task_draft(corrupted="the bb", more=pairs("one ", 5), name="lost"),
        task_draft(name="kept", more=[*pairs("one ", 2), wrong, pair("long a", "long b")]),
        # The twin of a later draft is not read, and a pair that is there is not added twice.
        task_draft(corrupted="bad twin", name="late", more=pairs("one ", 5)),
    )
    task, words = write.write_task(
        Model(), TaskWriter("a/p", client=client), "the a", "", lambda line: None
    )
    assert (task.name, words) == ("kept", "e-kept")
    assert task.pairs == [pair("the a", "the b"), *pairs("one ", 5)]
    _, second, third = client.prompts
    assert "the corrupted twin: the prompts have 5 and 6 tokens" in second
    assert '"twin"' not in second and '"twin": "the b"' in third
    assert "pair 'two q': the model predicts 'R' after the corrupted prompt, not 'x'" in third
    assert "pair 'long a': the prompts have 6 tokens, and every pair must have 5" in third
    assert "corrupted twin:" not in third


def test_a_task_with_too_few_sound_pairs_is_an_error_that_says_why():
    client = Client(*[task_draft(corrupted="the bb") for _ in range(write.ROUNDS)])
    with pytest.raises(write.NoSoundTask) as err:
        write.write_task(Model(), TaskWriter("a/p", client=client), "the a", "", lambda s: None)
    assert str(err.value) == (
        "0 sound pairs after 5 drafts, and a task needs 6: the corrupted twin: the prompts have "
        "5 and 6 tokens, and must have the same count"
    )


# --- the probes


def test_probes_keep_sound_pairs_of_one_length_and_name_the_reviewer():
    odd = pair("longer a", "longer b")
    client = Client(ProbesDraft(holdouts=[odd, *pairs("one ", 6)],
                                negative_tasks=[negative(f"n{k}") for k in range(5)]))  # fmt: skip
    said = []
    writer = ProbeWriter("b/r", client=client)
    probes = write.write_probes(Model(), writer, hypothesis(), said.append)
    assert probes.holdouts == pairs("one ", 6) and probes.reviewer_agent_model == "b/r"
    assert [t.name for t in probes.negative_tasks] == ["n0", "n1", "n2", "n3", "n4"]
    assert all(t.pairs == pairs("no ", 4) for t in probes.negative_tasks)
    assert said == ["draft 1/5: 6 sound holdouts, 5 negative tasks, 0 faults"]
    (prompt,) = client.prompts
    assert '{"holdouts": 16, "negative_tasks": 8, "pairs_per_negative_task": 8}' in prompt
    assert '"clean": "the a"' in prompt and '"explanation": "copies"' in prompt


def test_probes_need_the_right_preference_and_not_the_top_token():
    class Hedges(Model):
        """The top token is always "~", over the token that :class:`Model` prefers."""

        def forward(self, encoded):
            out = super().forward(encoded)
            out[0, -1, ord("~")] = 2.0
            return out

    draft = ProbesDraft(holdouts=pairs("one ", 6),
                        negative_tasks=[negative(f"n{k}") for k in range(5)])  # fmt: skip
    writer = ProbeWriter("b/r", client=Client(draft))
    probes = write.write_probes(Hedges(), writer, hypothesis(), lambda s: None)
    assert probes.holdouts == pairs("one ", 6) and len(probes.negative_tasks) == 5


def test_the_faults_follow_the_task_as_a_fenced_part():
    from openinterpretability.agents.circuit_writer import _faults
    from openinterpretability.core.fence import fence

    assert _faults(["a", "b"]) == (
        "\n\nThe sound pairs of your earlier drafts are kept. These checks failed. Write new "
        "pairs in their place:\n\n" + fence("a\nb")
    )


def test_the_reviewer_is_told_what_is_done_and_what_is_missing():
    done, some, none = negative("done"), negative("some", 2), negative("none")
    tasks = {t.name: t for t in (done, some, none.model_copy(update={"pairs": []}))}
    assert write._missing(Model(), pairs("one ", 3), [done], tasks) == [
        'finished negative tasks, which you must not write again: ["done"]. Sound pairs in the '
        'others: {"some": 2, "none": 0}. Add pairs under the same name to a task that has some. '
        "Replace each task that has 0 with another, easier behaviour under a new name",
        "so far 3 holdouts of one token count (at least 6 needed), and 1 negative tasks with 4 "
        "pairs of one token count (at least 5 needed)",
    ]


def test_probes_add_up_over_drafts_without_the_proposers_prompts_or_task():
    bad = pair("no q", "no r").model_copy(update={"good": "x"})
    broken = cr.CircuitTask(name="n4", description="d", pairs=[*pairs("no ", 3), bad])
    client = Client(
        ProbesDraft(holdouts=[pair("the a", "the b"), *pairs("one ", 3)],
                    negative_tasks=[negative("t"), *(negative(f"n{k}") for k in range(4)), broken]),
        ProbesDraft(holdouts=pairs("one ", 3, start=3),
                    negative_tasks=[cr.CircuitTask(name="n4", description="other",
                                                   pairs=pairs("no ", 1, start=5))]),
    )  # fmt: skip
    writer = ProbeWriter("b/r", client=client)
    probes = write.write_probes(Model(), writer, hypothesis(), lambda s: None)
    assert probes.holdouts == pairs("one ", 6)
    last = probes.negative_tasks[-1]
    assert (last.name, last.description) == ("n4", "d")
    assert last.pairs == [*pairs("no ", 3), *pairs("no ", 1, start=5)]
    assert [t.name for t in probes.negative_tasks] == ["n0", "n1", "n2", "n3", "n4"]
    second = client.prompts[1]
    assert "holdout 'the a' is one of the proposer's prompts" in second
    assert "negative task 't' is the claimed task" in second
    assert "n4: pair 'no q': the model does not prefer 'x' to 'R' after the clean" in second
    assert "after the corrupted prompt" not in second
    assert 'must not write again: ["n0", "n1", "n2", "n3"]' in second
    assert 'Sound pairs in the others: {"n4": 3}' in second
    assert '{"holdouts": 16, "negative_tasks": 8' in second  # 3 holdouts are too few
    assert "so far 3 holdouts of one token count (at least 6 needed), and 4 negative" in second


def test_too_few_probes_are_an_error():
    drafts = [ProbesDraft(holdouts=pairs("one ", 6), negative_tasks=[]) for _ in range(5)]
    client = Client(*drafts)
    writer = ProbeWriter("b/r", client=client)
    with pytest.raises(write.NoSoundTask, match="after 5 drafts, so far 6 holdouts .* 0 negative"):
        write.write_probes(Model(), writer, hypothesis(), lambda s: None)
    assert '{"holdouts": 0, "negative_tasks": 8' in client.prompts[1]  # the holdouts are done


def test_only_the_first_faults_go_back_and_the_counts_always_do(monkeypatch):
    monkeypatch.setattr(write, "MAX_FAULTS", 1)
    wrong = [pair(f"no {c}", "no z").model_copy(update={"corrupted": "x"}) for c in "ab"]
    full = [negative(f"n{k}") for k in range(5)]
    client = Client(ProbesDraft(holdouts=wrong, negative_tasks=full),
                    ProbesDraft(holdouts=pairs("one ", 6), negative_tasks=[]))  # fmt: skip
    write.write_probes(Model(), ProbeWriter("b/r", client=client), hypothesis(), lambda s: None)
    assert "pair 'no a'" in client.prompts[1] and "pair 'no b'" not in client.prompts[1]
    assert "so far 0 holdouts" in client.prompts[1]


def test_no_pairs_have_no_common_length():
    assert write.one_length(Model(), []) == []


def test_member_notes_name_each_studied_pole_and_say_when_there_is_none():
    labels = {"m/L1/N2-negative": ("REJECTED", "dates", 1.0), "m/L2/H4": ("stopped", None, None)}
    assert write.member_notes(["L2/H4", "L1/N2"], labels, "m") == (
        "L1/N2 negative (REJECTED): dates"
    )
    assert write.member_notes(["L2/H4"], labels, "m") == "None of them has an explanation."


# --- the commands


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_module, "_load_runner", lambda *a: Model())
    row = {"date": "2026-12-24", "event": "new", "id": "C4", "members": ["L0/N1"]}
    (tmp_path / "toy--m.jsonl").write_text(json.dumps(row) + "\n")
    return tmp_path


def _agent(monkeypatch, *drafts):
    from openinterpretability.agents.base import LLMAgent

    monkeypatch.setattr(LLMAgent, "client", Client(*drafts))


def _write_task(tmp, circuit="C4"):
    args = ["circuits", "write-task", "--model", "toy/m", "--circuit", circuit, "--prompt=the a",
            "--agent-model", "a/p", "--circuits-dir", str(tmp), "--wiki-dir", str(tmp / "wiki"),
            "--explanation-out", str(tmp / "x" / "words.txt"),
            "--out", str(tmp / "x" / "task.json")]  # fmt: skip
    return CliRunner().invoke(cli, args)


def test_write_task_writes_the_task_and_the_explanation(toy, monkeypatch):
    _agent(monkeypatch, task_draft(more=pairs("one ", 5)))
    result = _write_task(toy)
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == f"6 pairs → {toy / 'x' / 'task.json'}"
    task = cr.CircuitTask.model_validate_json((toy / "x" / "task.json").read_text())
    assert task.pairs[0] == pair("the a", "the b")
    assert (toy / "x" / "words.txt").read_text() == "e-t\n"


def test_write_task_fails_on_an_unknown_circuit_or_no_sound_task(toy, monkeypatch):
    result = _write_task(toy, "C9")
    assert result.exit_code == 2 and "C9 is not a current circuit of toy/m" in result.output
    _agent(monkeypatch, *[task_draft(corrupted="x") for _ in range(5)])
    result = _write_task(toy)
    assert result.exit_code == 1 and "0 sound pairs after 5 drafts" in result.output
    assert not (toy / "x").exists()


def _write_probes(tmp):
    (tmp / "h.json").write_text(hypothesis().model_dump_json())
    args = ["circuits", "write-probes", "--hypothesis", str(tmp / "h.json"),
            "--agent-model", "b/r", "--out", str(tmp / "x" / "probes.json")]  # fmt: skip
    return CliRunner().invoke(cli, args)


def test_write_probes_writes_the_probes_or_says_why_not(toy, monkeypatch):
    draft = ProbesDraft(holdouts=pairs("one ", 6), negative_tasks=[])
    _agent(monkeypatch, *[draft] * 5)
    result = _write_probes(toy)
    assert result.exit_code == 1 and "after 5 drafts" in result.output
    assert not (toy / "x").exists()
    full = draft.model_copy(update={"negative_tasks": [negative(f"n{k}") for k in range(5)]})
    _agent(monkeypatch, full)
    result = _write_probes(toy)
    assert result.exit_code == 0, result.output
    assert f"6 holdouts and 5 negative tasks → {toy / 'x' / 'probes.json'}" in result.output
    probes = cr.CircuitProbes.model_validate_json((toy / "x" / "probes.json").read_text())
    assert probes.reviewer_agent_model == "b/r"


def test_propose_reads_the_explanation_from_a_file_and_needs_exactly_one(toy, monkeypatch):
    from openinterpretability import circuit_review

    seen = {}

    def propose(runner, base, task, cluster, size):
        seen.update(base)
        return hypothesis()

    monkeypatch.setattr(circuit_review, "propose", propose)
    (toy / "task.json").write_text(hypothesis().task.model_dump_json())
    (toy / "words.txt").write_text("copies the é\n", encoding="utf-8")
    args = ["circuits", "propose", "--model", "toy/m", "--circuit", "C4", "--task",
            str(toy / "task.json"), "--agent-model", "a/p", "--circuits-dir", str(toy),
            "--out", str(toy / "h.json")]  # fmt: skip
    from_file = ["--explanation-file", str(toy / "words.txt")]
    assert CliRunner().invoke(cli, [*args, *from_file]).exit_code == 0
    assert seen["explanation"] == "copies the é"
    for extra in ([], [*from_file, "--explanation", "x"]):
        result = CliRunner().invoke(cli, [*args, *extra])
        assert result.exit_code == 2
        assert "give one of --explanation and --explanation-file" in result.output


# --- the targets


def _record(wiki, status, name):
    h = hypothesis()
    measures = cr.CircuitMeasures(holdout_faithfulness=1, holdout_necessity=1,
                                  null_necessities=[], negative_necessities={})  # fmt: skip
    probes = cr.CircuitProbes(holdouts=h.task.pairs, negative_tasks=[h.task],
                              reviewer_agent_model="b/r")  # fmt: skip
    verdict = cr.CircuitVerdict(status=status, gates={}, policy=cr.CircuitPolicy(),
                                measures=measures, reviewer_agent_model="b/r",
                                timestamp=datetime(2026, 12, 24, tzinfo=UTC))  # fmt: skip
    path = wiki / "circuits" / "toy--m" / "C4" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = cr.CircuitRecord(hypothesis=h, probes=probes, verdict=verdict)
    path.write_text(record.model_dump_json())
    return path


def test_a_circuit_is_drawn_until_a_record_verifies_it(registry, tmp_path):  # noqa: F811
    draws = TargetedDraws([C], reviewer="b/r")
    choice = draws(tmp_path, claims=[]).choice
    assert (choice.kind, choice.model, choice.slug, choice.prompt, choice.record) == (
        "circuit", "toy/m", SLUG, "the a", None)  # fmt: skip
    assert "circuits propose --model toy/m --circuit C4" in choice.commands[0]
    assert "exchange/toy--m-circuits-C4/" in choice.commands[0]
    first = _record(tmp_path, "REJECTED", "20261224T000000Z")
    assert draws(tmp_path, claims=[]).choice.record == first.as_posix()
    _record(tmp_path, "VERIFIED", "20261224T010000Z")
    with pytest.raises(Finished, match="C4 VERIFIED"):
        draws(tmp_path, claims=[])
    # Still VERIFIED at a later draw: it doesn't become a target again (#7773).
    with pytest.raises(Finished, match="C4 VERIFIED"):
        draws(tmp_path, claims=[])
    assert draws.attempts == {SLUG: 2}


def test_a_circuit_whose_attempt_left_no_record_gives_way_to_the_next_target(registry, tmp_path):  # noqa: F811
    draws = TargetedDraws([C, B], reviewer="b/r")
    assert draws(tmp_path, claims=[]).choice.slug == SLUG
    assert draws(tmp_path, claims=[]).choice.slug == B.slug
    assert draws.done == {SLUG: "no record from an attempt"}


def test_states_read_only_the_circuits_oldest_record_first(tmp_path):
    _record(tmp_path, "REJECTED", "20261224T000000Z")
    newest = _record(tmp_path, "NEEDS_REVISION", "20261224T010000Z")
    found = ct.states([B, C], tmp_path)
    assert found == {
        SLUG: ct.CircuitState(
            ("NEEDS_REVISION", "copies"),
            [("REJECTED", None), ("NEEDS_REVISION", None)],
            newest.as_posix(),
        )
    }


@pytest.mark.parametrize(
    ("position", "text"), [(-1, "abcd"), (0, "a"), (2, "abc"), (-2, "abc"), (-4, "a"), (-5, None)]
)
def test_the_clean_prompt_ends_at_the_position(position, text):
    tok = SimpleNamespace(encode=list, decode=lambda ids, **_: "".join(ids))
    assert ct.clean_prompt(tok, "abcd", position) == text


def test_a_cut_that_does_not_encode_back_has_no_clean_prompt():
    tok = SimpleNamespace(encode=list, decode=lambda ids, **_: "other")
    assert ct.clean_prompt(tok, "abcd", 1) is None


def test_a_circuit_without_a_prompt_is_left_out_of_the_prompts():
    circuit = SimpleNamespace(entity="circuit", target="C4")
    assert ct.circuit_prompts([circuit], None) == {}
