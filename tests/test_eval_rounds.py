"""Regression checks for whole options and cumulative rounds (#16261)."""

import json

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from openinterpretability.capability.definitions import Question
from openinterpretability.capability.run import encode, read_targets
from openinterpretability.fix import eval_run, evaluation
from openinterpretability.fix.benchmark import eval_rounds
from openinterpretability.fix.family import Item, last_logits
from openinterpretability.fix.measures import text_change
from openinterpretability.patches.apply import applied
from openinterpretability.patches.history import replay
from openinterpretability.patches.store import PatchStore
from scripts import arc_easy_eval_study as study
from tests.conftest import VOCAB, FakeTokenizer
from tests.test_fix_evaluation import _prompt_tokens, _steer_patch
from tests.test_interference import _runner


def test_score_all_options_and_train_on_suffix():
    runner = _runner()
    model, tok = runner.model, runner.tokenizer
    prompt = "abc"
    options = ("cd", "cde", "c")
    row = dict(prompt=prompt, answer="cd", wrong="cde", options=options)
    item = evaluation._parse_item({**row, "proxies": [row, dict(prompt="b", answer="cd")]}, 0)
    assert item.options == item.proxies[0].options == item.proxies[1].options == options
    readings = read_targets(model, [encode(tok, prompt, opt) for opt in options])
    margin = readings[0].log_prob - readings[2].log_prob
    score = evaluation.score_item(model, tok, item, "logprob")
    assert score == evaluation.ItemScore("item-0", False, False, round(margin, 4), "c")
    assert evaluation.score_item(
        model, tok, evaluation._parse_item(row | {"options": options[:2]}, 0), "logprob"
    ).right
    examples = [Item(prompt, opt, "c") for opt in options]
    loss = eval_rounds.answer_loss(model, tok, examples, None, 0)
    assert loss.item() == pytest.approx(-sum(r.log_prob for r in readings) / 3)
    uniform = torch.zeros_like(last_logits(model, tok, [prompt])).log_softmax(-1)
    reg = eval_rounds.answer_loss(model, tok, examples, ([prompt], uniform), 2)
    fixed = last_logits(model, tok, [prompt]).log_softmax(-1)
    expected = 2 * (uniform - fixed).mean()
    torch.testing.assert_close(reg, loss + expected, atol=1e-6, rtol=0)


def test_arc_routes_use_the_margin_after_the_shared_token():
    torch.manual_seed(0)
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=40,
            num_attention_heads=4,
            vocab_size=VOCAB,
        )
    ).eval()
    tok = FakeTokenizer()
    q = Question("abc", ("ca", "cde", "c"), 0)
    assert study._pick_wrong_option(model, tok, q) == "c"
    rows = study._build_eval_rows(model, tok, [q, Question("ab", ("c", "cc"), 0)], [0, 1], None)
    assert rows[1]["options"] == q.options
    assert len(rows[1]["route"]) == study.TOP_UNITS
    assert len(rows[1]["proxies"]) == 2
    assert "route" not in rows[2]


def test_round_two_sees_and_replays_round_one(tmp_path):
    runner = _runner()
    model, tok = runner.model, runner.tokenizer
    prompt, top, wrong = _prompt_tokens(runner)
    data = tmp_path / "q.jsonl"
    data.write_text(
        "".join(
            json.dumps(dict(id=i, prompt=prompt, answer=a)) + "\n"
            for i, a in [("ok", top), ("fail", wrong)]
        )
    )
    windows = torch.tensor([[2, 3, 4]])
    seen = []

    def fitter(r, base, fam, retain, rank, steps):
        seen.append(last_logits(model, tok, [prompt]).detach())
        return _steer_patch(base, fam.family_id, 0.0001, model.config.hidden_size)

    result = eval_run.run_evaluation_fix(
        runner, "tiny", data, tmp_path, max_rounds=2, fit_fn=fitter, windows=windows
    )
    a, b = result["rounds"]
    store = PatchStore(tmp_path / "branches", "tiny@main")
    assert not torch.equal(seen[0], seen[2])
    torch.testing.assert_close(seen[0], last_logits(model, tok, [prompt]))
    for key in ["merged_patch", "joint_patch"]:
        first = replay(a["merged_patch"], store.get)
        both = replay(b[key], store.get)
        assert len(first) == 1 and len(both) == 2
        assert first == both[:1]
        assert both[1][1].params == first[0][1].params
        with applied(model, first):
            torch.testing.assert_close(seen[2], last_logits(model, tok, [prompt]))
        assert b["corpus_kl"] == text_change(model, windows, both)
    assert a["retained"] == ["ok"] and b["broken"] == []
    assert result["merged_patch"] == min([a, b], key=lambda r: r["corpus_kl"])["merged_patch"]


def test_best_accuracy_before_kl(tmp_path):
    from types import SimpleNamespace

    store = PatchStore(tmp_path, "tiny@main")
    states = []
    for i, (errors, kl) in enumerate([(2, 0), (1, 0.3), (1, 0.4), (3, 0.1)]):
        patch = _steer_patch("tiny@main", str(i), 1)
        store.write(patch, sign=False)
        store.move("merged", patch.id, create=i == 0)
        store.move("joint", patch.id, create=i == 0)
        states.append(
            SimpleNamespace(
                remaining=range(errors),
                row={"corpus_kl": kl},
                merged_id=patch.id,
                joint_id=patch.id,
            )
        )
    assert eval_rounds.select_best(states, store) is states[1]
    assert store.branches()["merged"] == store.branches()["joint"] == states[1].merged_id


def test_newline_lets_a_longer_option_win_and_contributes_to_loss():
    from types import SimpleNamespace

    from openinterpretability.capability.definitions import ARC_EASY, ARC_EASY_STOP
    from openinterpretability.capability.run import score_items

    row = {
        "question": "Gas?",
        "choices": {"text": ["CO", "CO2"], "label": ["A", "B"]},
        "answerKey": "B",
    }
    assert ARC_EASY_STOP.rule_id == "choice-sum-logprob-newline-v1"
    assert ARC_EASY.rule_id == "choice-sum-logprob-v1"
    tok = FakeTokenizer()
    model = torch.nn.Linear(1, 1)

    def predict(input_ids, use_cache=False, logits_to_keep=0):
        logits = torch.zeros((*input_ids.shape, VOCAB))
        for source, target in [("O", "2"), ("2", "\n")]:
            logits[:, :, tok.encode(target)[0]] = 10 * (input_ids == tok.encode(source)[0])
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])

    model.forward = predict
    base, stop = ARC_EASY.question(row), ARC_EASY_STOP.question(row)
    assert base.options == (" CO", " CO2")
    assert stop.options == (" CO\n", " CO2\n")
    assert score_items(model, tok, ARC_EASY, [base]) == "0"
    assert score_items(model, tok, ARC_EASY_STOP, [stop]) == "1"
    short = Item(stop.context, stop.options[0], stop.options[1])
    full = eval_rounds.answer_loss(model, tok, [short], None, 0)
    prefix = eval_rounds.answer_loss(model, tok, [Item(base.context, base.options[0], "")], None, 0)
    assert full.item() > prefix.item() + 9
