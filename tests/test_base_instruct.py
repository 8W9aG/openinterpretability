"""Helpers of the base ↔ instruct comparison (scripts/base_instruct.py, issue #3375)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import base_instruct as bi  # noqa: E402


def test_pole_max_reads_each_pole_as_a_magnitude():
    acts = torch.tensor([-3.0, 1.0, 2.0])
    assert bi.pole_max(acts, "positive") == 2.0
    assert bi.pole_max(acts, "negative") == 3.0


def test_pearson_and_a_constant_vector():
    a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert bi.pearson(a, 2 * a + 1) == pytest.approx(1.0)
    assert bi.pearson(a, -a) == pytest.approx(-1.0)
    assert bi.pearson(a, torch.ones(4)) is None


def test_wilson_interval_brackets_the_share():
    lo, hi = bi.wilson(30, 40)
    assert 0 <= lo < 0.75 < hi <= 1
    assert bi.wilson(0, 0) == [0.0, 1.0]


class _CharTokenizer:
    """One token per character, with a chat template around the user's text."""

    def apply_chat_template(self, turns, tokenize, add_generation_prompt):
        return "<sys>hi</sys><user>" + turns[-1]["content"] + "</user>"

    def __call__(self, text, return_offsets_mapping):
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


class _Runner:
    tokenizer = _CharTokenizer()


class _Unit:
    """Fires 9 on every template character and 1 + its index within the user's text."""

    def strengths(self, runner, chat):
        start = chat.index("<user>") + len("<user>")
        end = chat.index("</user>")
        return torch.tensor(
            [[float(1 + i - start) if start <= i < end else 9.0 for i in range(len(chat))]]
        )


def test_chat_strength_reads_only_the_probes_tokens():
    # The template's tokens fire at 9, but only the probe's own tokens count.
    assert bi.chat_strength(_Runner(), _Unit(), "abc") == 3.0


def _render(template: str, messages, add_generation_prompt=False) -> str:
    """Render ``template`` as transformers' chat renderer does: blocks are trimmed."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return env.from_string(template).render(
        messages=messages, add_generation_prompt=add_generation_prompt
    )


def test_the_alpaca_template_renders_the_model_cards_prompt():
    user = {"role": "user", "content": "Give three tips."}
    assert _render(bi.ALPACA_TEMPLATE, [user]) == (
        bi.ALPACA_PREAMBLE + "\n\n### Instruction:\nGive three tips."
    )
    assert _render(bi.ALPACA_TEMPLATE, [user], add_generation_prompt=True).endswith(
        "### Instruction:\nGive three tips.\n\n### Response:\n"
    )


def test_the_alpaca_template_takes_a_system_prompt_and_earlier_turns():
    probe = {"role": "user", "content": "P"}
    system = _render(bi.ALPACA_TEMPLATE, [*bi.CONTEXTS["system"], probe])
    assert system == bi.CONTEXTS["system"][0]["content"] + "\n\n### Instruction:\nP"
    turns = _render(bi.ALPACA_TEMPLATE, [*bi.CONTEXTS["turns"], probe])
    assert turns == (
        bi.ALPACA_PREAMBLE
        + "\n\n### Instruction:\nWhat is the capital of France?"
        + "\n\n### Response:\nThe capital of France is Paris.\n### End"
        + "\n\n### Instruction:\nName one primary colour."
        + "\n\n### Response:\nRed is a primary colour.\n### End"
        + "\n\n### Instruction:\nP"
    )


def test_ensure_template_fills_only_a_missing_template():
    from types import SimpleNamespace

    bare = SimpleNamespace(chat_template=None)
    assert bi.ensure_template(bare) is True and bare.chat_template == bi.ALPACA_TEMPLATE
    own = SimpleNamespace(chat_template="{{ x }}")
    assert bi.ensure_template(own) is False and own.chat_template == "{{ x }}"
    assert bi.ensure_template(SimpleNamespace()) is True  # no attribute at all


def _main(monkeypatch, tmp_path, *args):
    """Run main with fake models. Returns the summary, the pole rows and the calls."""
    import json
    from types import SimpleNamespace

    from click.testing import CliRunner

    from openinterpretability import cli

    calls = {"loaded": [], "readings": []}
    ident = SimpleNamespace(slug="s", layer=2, pole="positive")
    record = SimpleNamespace(
        submission=SimpleNamespace(identifier=ident, natural_language_explanation="e"),
        verdict=SimpleNamespace(metrics=SimpleNamespace(specificity=0.9, sensitivity=0.7)),
    )

    def load(name, device, dtype, revision):
        calls["loaded"].append((name, device, dtype))
        return SimpleNamespace(name=name, tokenizer=SimpleNamespace(chat_template=None),
                               n_layers=5)  # fmt: skip

    def readings(runner, rec, factor=1.0, chat=False, context=()):
        calls["readings"].append((runner.name, factor, chat, context))
        return {"passes": True, "specificity": 1.0, "sensitivity": 1.0}

    monkeypatch.setattr(cli, "_load_runner", load)
    monkeypatch.setattr(bi, "verified_records", lambda wiki, model: [record])
    monkeypatch.setattr(bi, "sample_windows", lambda tokenizer: [])
    stats = {"s": {"ratio": 0.5, "pearson": 0.9}}
    monkeypatch.setattr(bi, "sample_stats", lambda b, i, batches, recs: stats)
    monkeypatch.setattr(bi, "readings", readings)
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(bi.main, ["--out", str(out), *args])
    if result.exit_code:
        return result, None, calls
    summary, *rows = [json.loads(line) for line in out.read_text().splitlines()]
    return summary, rows, calls


def test_main_reads_another_makers_instruct_model_in_a_variant(monkeypatch, tmp_path):
    summary, (row,), calls = _main(monkeypatch, tmp_path, "--base", "b", "--instruct", "i",
                                   "--chat", "--context", "turns")  # fmt: skip
    assert [n for n, *_ in calls["loaded"]] == ["b", "i"]
    assert calls["readings"] == [("b", 1.0, False, ()), ("i", 0.5, True, bi.CONTEXTS["turns"])]
    assert summary["instruct"] == "i" and summary["context"] == "turns"
    assert summary["alpaca_template"] is True
    assert summary["keeps"] == 1 and row["keeps"] is True


def test_main_defaults_to_the_makers_instruct_model_and_no_context(monkeypatch, tmp_path):
    summary, _, calls = _main(monkeypatch, tmp_path, "--base", "b")
    assert [n for n, *_ in calls["loaded"]] == ["b", "b-Instruct"]
    assert calls["readings"][1] == ("b-Instruct", 0.5, False, ())
    assert summary["context"] is None and summary["chat"] is False


def test_main_refuses_a_context_without_chat(monkeypatch, tmp_path):
    result, _, calls = _main(monkeypatch, tmp_path, "--context", "system")
    assert result.exit_code == 2 and "--context needs --chat" in result.output
    assert calls["loaded"] == []


def test_settle_floors_matches_per_record_first_token_floor(record):
    from openinterpretability.agents.review_measurements import settle_first_token_floor
    from openinterpretability.core.schemas import NeuronIdentifier, ReviewPolicy
    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests.conftest import FakeTokenizer, ToyModel

    torch.manual_seed(0)
    runner = NeuronHookRunner(ToyModel().eval(), FakeTokenizer())

    def _rec(neuron, pole, max_act, floor):
        ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=neuron, pole=pole)
        sub = record.submission.model_copy(
            update={"identifier": ident, "max_activation": max_act, "first_token_floor": floor}
        )
        return record.model_copy(update={"submission": sub})

    # Low max_act triggers a floor on the active pole, high stays below, False stays untouched.
    records = [
        _rec(0, "positive", 1e-6, None),
        _rec(0, "negative", 1e-6, None),
        _rec(1, "negative", 1e6, None),
        _rec(2, "positive", 1e-6, False),
    ]
    settled = bi.settle_floors(runner, records)
    expected = [
        settle_first_token_floor(r.submission, runner, r.verdict.policy or ReviewPolicy())[
            0
        ].first_token_floor
        for r in records
    ]
    assert [r.submission.first_token_floor for r in settled] == expected
    assert any(r.submission.first_token_floor for r in settled[:2])
    assert settled[2].submission.first_token_floor is False
    assert settled[3].submission.first_token_floor is False
