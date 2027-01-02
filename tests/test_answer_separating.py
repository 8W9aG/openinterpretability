"""Corrupted prompts that separate a claim's route from a named rival (#15122)."""

from types import SimpleNamespace

import pytest

from openinterpretability.answers import answer_review, answer_separating
from openinterpretability.answers.answer_prompts import reviewer_prompt
from openinterpretability.core.records import answer_records as ar
from tests.test_answer_records import _claim, _probes, gpt2, means  # noqa: F401

CHARS = SimpleNamespace(encode=lambda text, add_special_tokens=True: list(text))


def _separating(**kw) -> ar.AnswerProbes:
    entry = {"prompt": "aycd", "rival": "copies a", "claim_answer": "f", "rival_answer": "g"}
    return _probes().model_copy(update={"separating": [ar.SeparatingPrompt(**(entry | kw))]})


def test_a_well_formed_entry_and_no_entry_have_no_problem():
    assert answer_separating.check(CHARS, _claim(), _separating()) == []
    bare = _probes().model_copy(update={"separating": []})
    assert answer_separating.check(CHARS, _claim(), bare) == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"prompt": "aqcd"}, "the separating prompt 'aqcd' is not in `corrupted`"),
        ({"claim_answer": "ff"}, "the predicted answer 'ff' is 2 tokens, not one"),
        ({"rival_answer": "ggg"}, "the predicted answer 'ggg' is 3 tokens, not one"),
        ({"rival_answer": "f"}, "the claim and the rival predict the same answer 'f' on 'aycd'"),
        ({"claim_answer": "e"}, "the claim predicts the original answer 'e' on 'aycd', "
                                "so the prompt is not a corrupted one"),
    ],
)  # fmt: skip
def test_each_badly_formed_entry_gives_its_one_message(change, problem):
    assert answer_separating.check(CHARS, _claim(), _separating(**change)) == [problem]


def test_the_predicted_answers_are_counted_without_special_tokens():
    bos = SimpleNamespace(
        encode=lambda text, add_special_tokens=True: ["<s>"] * add_special_tokens + list(text)
    )
    assert answer_separating.check(bos, _claim(), _separating()) == []


def test_the_review_refuses_a_bad_entry_before_it_measures(gpt2, means):  # noqa: F811
    with pytest.raises(ValueError, match="not in `corrupted`"):
        answer_review.review(gpt2, means, _claim(), _separating(prompt="aqcd"))


def test_the_review_records_both_answers_on_each_run(gpt2, means):  # noqa: F811
    claim = _claim(position=-2)  # not the last position, so a dropped position shows
    token = {a: answer_review.answer_token(gpt2, a) for a in "fg"}
    top = gpt2.forward(gpt2.encode("aycd"))[0, -2].argmax()
    probes = _separating()
    policy = ar.AnswerPolicy(null_sets=2)
    record = answer_review.review(gpt2, means, claim, probes, policy, seed=3)
    got = record.verdict.measures.separating
    assert set(got) == {"aycd"}
    reading = got["aycd"]
    hooks = answer_review.patch_hooks(gpt2, "aycd", [ar.parse_unit(u) for u in claim.route])
    for answer, runs in (("f", reading.claim_answer), ("g", reading.rival_answer)):
        want = {
            "clean": answer_review._log_prob(gpt2, "abcd", token[answer], -2),
            "patched": answer_review._log_prob(gpt2, "abcd", token[answer], -2, hooks),
            "corrupted": answer_review._log_prob(gpt2, "aycd", token[answer], -2),
        }
        assert runs == pytest.approx(want, abs=1e-5)
        assert want["patched"] != pytest.approx(want["clean"], abs=1e-7)  # the patch acts
    assert reading.top == gpt2.tokenizer.decode([int(top)])
    assert reading.given == (int(top) == token["f"])
    neurons, heads = hooks
    with gpt2.hooks(neurons, None, heads):
        patched = gpt2.forward(gpt2.encode("abcd"))[0, -2].argmax()
    assert reading.patched_top == gpt2.tokenizer.decode([int(patched)])
    assert ar.AnswerRecord.model_validate_json(record.model_dump_json()) == record


def test_given_compares_the_models_top_token_with_the_claims_answer(gpt2, monkeypatch):  # noqa: F811
    top = int(gpt2.forward(gpt2.encode("aycd"))[0, -1].argmax())
    # The toy tokenizer does not encode a decoded token back to its id, so set the ids here.
    for ours, given in ((top, True), (top + 1, False)):
        ids = {"f": ours, "g": top + 2}
        monkeypatch.setattr(answer_review, "answer_token", lambda _, answer, ids=ids: ids[answer])
        assert answer_separating.read(gpt2, _claim(), _separating())["aycd"].given is given


def test_the_readings_change_no_verdict_before_rule_1_3(gpt2, means):  # noqa: F811
    policy = ar.AnswerPolicy(null_sets=2, protocol_version="1.2")
    bare = _probes().model_copy(update={"separating": []})
    plain = answer_review.review(gpt2, means, _claim(), bare, policy, seed=3).verdict
    marked = answer_review.review(gpt2, means, _claim(), _separating(), policy, seed=3).verdict
    assert plain.measures.separating == {} and marked.measures.separating
    assert (plain.status, plain.gates) == (marked.status, marked.gates)


def test_the_reviewer_is_asked_for_a_rival_and_both_answers():
    text = reviewer_prompt("p.json", _claim())
    assert "strongest rival route" in text
    for key in ar.SeparatingPrompt.model_fields:
        assert f'"{key}"' in text
