"""TokenChange evidence for the proposer (#7334)."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from openinterpretability import cli  # cli first: an import cycle
from openinterpretability.agents.proposer import ProposerAgent
from openinterpretability.cli.auditing import cli_evidence  # cli first: an import cycle
from openinterpretability.core.analysis.examples import ActivatingExample
from openinterpretability.core.analysis.token_change import TokenChange
from openinterpretability.core.schemas import HeadIdentifier, NeuronIdentifier, ScanEvidence
from openinterpretability.harness import token_change as tc
from openinterpretability.harness.kl_steering import (
    TOLERANCE,
    _next_log_probs,
    offset_interventions,
)
from openinterpretability.harness.token_change import (
    TOKEN_CHANGE_KL,
    TOKEN_CHANGE_PROMPTS,
    TOKEN_CHANGE_TOKENS,
    TOKEN_CHANGE_TOP,
    change_prompts,
    mean_logit_change,
    token_change,
)
from openinterpretability.harness.units import HeadUnit, NeuronUnit
from openinterpretability.scans import near_misses  # cli first: an import cycle
from openinterpretability.scans.evidence import ScanRequest
from openinterpretability.scans.evidence_lenses import with_token_change
from tests.conftest import N_LAYERS

TEXTS = ["short", "abcdefghij", "klmnopqrstuv", "xyz", "the quick brown"]


def pole(sign="positive", layer=N_LAYERS - 1, idx=4):
    return NeuronIdentifier(model_name="toy", layer=layer, neuron_idx=idx, pole=sign)


def test_defaults_follow_the_paper_and_the_issue():
    assert (TOKEN_CHANGE_PROMPTS, TOKEN_CHANGE_TOKENS) == (32, 32)
    assert (TOKEN_CHANGE_KL, TOKEN_CHANGE_TOP) == (0.5, 20)


def test_prompts_skip_short_texts_cut_long_ones_and_stop_at_n(toy_runner):
    enc = toy_runner.tokenizer.encode
    assert change_prompts(toy_runner, TEXTS, n=2, length=8) == [
        enc("abcdefgh"),
        enc("klmnopqr"),
    ]
    assert change_prompts(toy_runner, TEXTS, n=5, length=8) == [
        enc("abcdefgh"),
        enc("klmnopqr"),
        enc("the quic"),
    ]
    assert change_prompts(toy_runner, TEXTS, n=5, length=5) == [
        enc(t[:5]) for t in ("short", "abcdefghij", "klmnopqrstuv", "the quick brown")
    ]


def test_the_mean_change_is_zero_at_offset_zero_and_matches_a_hand_count(toy_runner):
    unit = NeuronUnit(pole())
    prompts = change_prompts(toy_runner, TEXTS, length=6)
    # Two rows of one batch can differ in the last bits on some CPUs, so not exactly 0.
    zero = mean_logit_change(toy_runner, unit, prompts, 0.0)
    torch.testing.assert_close(zero, torch.zeros_like(zero))
    got = mean_logit_change(toy_runner, unit, prompts, 3.0)
    want = torch.zeros_like(got)
    for ids in prompts:
        batch = torch.tensor([ids, ids])
        iv = offset_interventions(toy_runner, unit, torch.tensor([0.0, 3.0]))
        with toy_runner.hooks(**iv):
            logits = toy_runner.forward(
                {"input_ids": batch, "attention_mask": torch.ones_like(batch)}
            )
        want += (logits[1] - logits[0]).float().sum(0)
    torch.testing.assert_close(got, want / (len(prompts) * 6))
    assert got.abs().max() > 0


def test_a_head_has_no_direction_to_steer(toy_runner):
    head = HeadUnit(HeadIdentifier(model_name="toy", layer=0, head_idx=0), torch.zeros(4))
    for call in (
        lambda: mean_logit_change(toy_runner, head, [[1, 2]], 1.0),
        lambda: token_change(toy_runner, head, 1.0, TEXTS),
    ):
        with pytest.raises(ValueError) as exc:
            call()
        assert str(exc.value) == "HeadUnit has no direction to steer along"


def test_it_needs_a_tokenizer(toy_runner):
    toy_runner.tokenizer = None
    with pytest.raises(ValueError, match="^TokenChange needs a tokenizer$"):
        token_change(toy_runner, NeuronUnit(pole()), 1.0, TEXTS)


def test_no_long_text_gives_none(toy_runner):
    assert token_change(toy_runner, NeuronUnit(pole()), 1.0, ["ab", "cd"]) is None


@pytest.mark.parametrize("sign", ["positive", "negative"])
def test_the_tokens_are_the_top_and_bottom_of_the_change_at_the_target_kl(
    toy_runner, monkeypatch, sign
):
    monkeypatch.setattr(tc, "TOKEN_CHANGE_TOKENS", 6)
    monkeypatch.setattr(
        tc, "change_prompts", lambda r, texts: change_prompts(r, texts, n=3, length=6)
    )
    unit = NeuronUnit(pole(sign))
    found = token_change(toy_runner, unit, 1.0, TEXTS, target_kl=0.05, k=4)
    prompts = change_prompts(toy_runner, TEXTS, n=3, length=6)
    assert (found.prompts, found.prompt_tokens, found.target_kl) == (3, 6, 0.05)
    # The KL is the mean next-token KL at the offset, and it is near the target.
    kl = 0.0
    for ids in prompts:
        base = _next_log_probs(toy_runner, ids, torch.zeros(1), unit)
        steered = _next_log_probs(toy_runner, ids, torch.tensor([found.offset]), unit)
        kl += float((base.exp() * (base - steered)).sum()) / len(prompts)
    assert found.kl == pytest.approx(kl, rel=1e-4)
    assert abs(found.kl / 0.05 - 1) <= TOLERANCE
    change = mean_logit_change(toy_runner, unit, prompts, found.offset)
    order = change.argsort(descending=True).tolist()
    decode = toy_runner.tokenizer.decode
    assert found.promoted == [decode([i]) for i in order[:4]]
    assert found.suppressed == [decode([i]) for i in order[::-1][:4]]
    assert found.promoted_change == [round(float(change[i]), 4) for i in order[:4]]
    assert found.suppressed_change == [round(float(change[i]), 4) for i in order[::-1][:4]]
    assert found.promoted_change[0] > 0 > found.suppressed_change[0]


def _evidence(ident=None):
    ex = ActivatingExample(
        text="ab", tokens=["a", "b"], activations=[0.5, 2.5], max_activation=2.5, max_token_index=1
    )
    return ScanEvidence(identifier=ident or pole(), top_examples=[ex])


CHANGE = TokenChange(
    target_kl=0.5,
    offset=3.0,
    kl=0.48,
    prompts=32,
    prompt_tokens=32,
    promoted=[" cat", " dog"],
    promoted_change=[1.5, 0.25],
    suppressed=[" the"],
    suppressed_change=[-0.75],
)


def test_the_evidence_gets_its_token_change_in_a_timed_stage(monkeypatch, capsys):
    from openinterpretability.core import costs
    from openinterpretability.harness.units import submission_unit

    stages, calls = [], []
    monkeypatch.setattr(costs, "stage", lambda name: stages.append(name) or nullcontext())
    monkeypatch.setattr(near_misses, "scanned_texts", lambda runner, request: ["t", runner])
    monkeypatch.setattr(tc, "token_change", lambda *args: calls.append(args) or CHANGE)
    evidence = _evidence()
    request = ScanRequest(model_name="toy", token_change=True)
    given = with_token_change("runner", request, evidence)
    assert given == evidence.model_copy(update={"token_change": CHANGE})
    assert calls == [("runner", submission_unit(evidence), 2.5, ["t", "runner"])]
    assert stages == ["token_change"]
    assert capsys.readouterr() == (
        "",
        "Steering the unit to read the tokens whose logits change most…\n",
    )


def test_without_the_flag_or_for_a_head_or_with_no_long_text_there_is_none(monkeypatch):
    monkeypatch.setattr(near_misses, "scanned_texts", lambda runner, request: [])
    evidence = _evidence()
    off = ScanRequest(model_name="toy")
    monkeypatch.setattr(tc, "token_change", lambda *args: pytest.fail("measured"))
    assert with_token_change("runner", off, evidence) is evidence
    head = ScanRequest(model_name="toy", unit="head", token_change=True)
    assert with_token_change("runner", head, evidence) is evidence
    monkeypatch.setattr(tc, "token_change", lambda *args: None)
    on = ScanRequest(model_name="toy", token_change=True)
    assert with_token_change("runner", on, evidence) is evidence


def test_the_proposer_prompt_shows_the_tokens_after_the_lens():
    evidence = _evidence()
    without = ProposerAgent.proposal_prompt(evidence.identifier, evidence.top_examples)
    assert "TokenChange" not in without
    prompt = ProposerAgent.proposal_prompt(
        evidence.identifier, evidence.top_examples, token_change=CHANGE
    )
    assert (
        "Tokens whose mean logit changes most when this pole is steered up (TokenChange: an "
        "offset toward the pole at every position of 32 corpus prompts of 32 tokens, set to "
        "a next-token KL of 0.48 nats, target 0.5). Rise: ' cat' (+1.50), ' dog' (+0.25). "
        "Fall: ' the' (-0.75).\n"
    ) in prompt


def test_each_token_needs_its_change():
    from openinterpretability.agents.proposer_line import format_token_change

    short = SimpleNamespace(**{**CHANGE.model_dump(), "promoted_change": [1.5]})
    with pytest.raises(ValueError, match="zip"):
        format_token_change(short, pole())


def test_whole_snippets_have_no_window_note():
    evidence = _evidence()
    note = "tokens before it"
    assert note in ProposerAgent.proposal_prompt(evidence.identifier, evidence.top_examples)
    whole = ProposerAgent.proposal_prompt(
        evidence.identifier, evidence.top_examples, full_snippets=True
    )
    assert "Top-activating snippets (peak token in [[ ]]):\n" in whole and note not in whole


def test_a_feature_is_named_by_its_noun():
    from openinterpretability.agents.proposer_line import format_token_change

    ident = SimpleNamespace(pole=None, noun="feature")
    assert format_token_change(CHANGE, ident).startswith(
        "Tokens whose mean logit changes most when this feature is steered up (TokenChange: "
        "an offset toward the feature at"
    )


def test_write_evidence_and_ask_proposer_pass_it_on(tmp_path, monkeypatch, capsys):
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.answers.inverse_claims import inverse_preamble

    update = {"token_change": CHANGE, "first_token_floor": True}
    evidence = _evidence().model_copy(update=update)
    path = tmp_path / "new" / "dir" / "ev.json"
    cli_evidence.write_evidence(evidence, path)
    text = path.read_text()
    assert text.startswith('{\n  "identifier": {\n    "')
    stored = ScanEvidence.model_validate_json(text)
    assert stored.token_change == CHANGE
    task = inverse_preamble(stored) + ProposerAgent.proposal_prompt(
        evidence.identifier,
        evidence.top_examples,
        first_token_floor=True,
        token_change=CHANGE,
    )
    answer = path.with_suffix(".hypothesis.json")
    prompt = ProposerAgent.render_prompt(HypothesisDraft, task, answer)
    assert path.with_suffix(".prompt.md").read_text() == prompt
    assert f"Wrote {path}\n" in capsys.readouterr().out

    seen = {}

    def propose(self, *args, **kwargs):
        seen.update(kwargs)
        return "draft"

    monkeypatch.setattr(ProposerAgent, "propose", propose)
    agent, draft = cli_evidence.ask_proposer("external/x", evidence, False)
    assert draft == "draft" and seen["token_change"] == CHANGE


def test_the_audit_flag_reaches_the_scan_request_and_is_off_by_default(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from openinterpretability.cli import cli

    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"text": "hello world"}\n', encoding="utf-8")
    seen = []

    def fake_scan_or_record(request, *_args, **_kwargs):
        seen.append(request)
        raise SystemExit(0)

    monkeypatch.setattr(cli_evidence, "scan_or_record", fake_scan_or_record)
    args = ["audit", "--model", "m", "--layer", "0", "--neuron", "1", "--corpus", str(corpus)]
    args += ["--evidence-out", str(tmp_path / "ev.json")]
    for extra in ([], ["--token-change"]):
        res = CliRunner().invoke(cli, args + extra)
        assert res.exit_code == 0, res.output
    assert [r.token_change for r in seen] == [False, True]


def test_scan_or_record_adds_it_after_the_near_misses(tmp_path, monkeypatch):
    from openinterpretability.scans import evidence_lenses, scan_reuse

    calls = []
    monkeypatch.setattr(cli, "_load_runner", lambda *a: "runner")
    monkeypatch.setattr(cli_evidence, "open_scan_cache", lambda enabled: None)
    monkeypatch.setattr(cli_evidence, "scan_evidence", lambda *_a: "scanned")
    monkeypatch.setattr(near_misses, "with_near_misses", lambda r, q, ev: ev + "+near")
    monkeypatch.setattr(
        evidence_lenses, "with_token_change", lambda r, q, ev: calls.append(q) or ev + "+tc"
    )
    req = ScanRequest(model_name="m", token_change=True)
    assert cli_evidence.scan_or_record(req, False, tmp_path, "cpu") == (
        "runner",
        "scanned+near+tc",
    )
    monkeypatch.setattr(scan_reuse, "reuse_scan", lambda *a: "reused")
    assert cli_evidence.scan_or_record(req, False, tmp_path, "cpu", tmp_path / "r.json") == (
        "runner",
        "reused+near+tc",
    )
    assert calls == [req, req]
