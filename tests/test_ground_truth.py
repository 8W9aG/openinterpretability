"""The label rules, screen and gate behind docs/analyses/ground-truth-calibration.md."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from ground_truth import STUDIES, plan_of  # noqa: E402
from ground_truth_gate import (  # noqa: E402
    choose_layers,
    context_specs,
    gate_scores,
    gate_stable,
    line_fit,
    passes,
)
from ground_truth_rules import (  # noqa: E402
    CONTEXT_RULES,
    byte_decoder,
    label,
    token_bytes,
    token_texts,
    word_ids,
)


class Pieces:
    """A tokenizer whose ids are indices into a fixed list of token strings."""

    def __init__(self, pieces):
        self.pieces = list(pieces)

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)

    def encode(self, text):
        return [self.pieces.index(text)] if text in self.pieces else [0, 0]


def ids_of(tok, *pieces):
    return [tok.pieces.index(p) for p in pieces]


def test_word_ids_take_single_tokens_in_each_form():
    tok = Pieces(["?", "May", " May", " may", " June"])
    assert word_ids(tok, "May") == {1, 2, 3}
    assert word_ids(tok, "July") == set()


def test_token_set_rules():
    tok = Pieces(["?", " In", " May", " the", " cat", " sat", " tea"])
    ids = ids_of(tok, " In", " May", " the", " cat", " sat", " tea")
    assert label("months", tok, ids) == [False, True, False, False, False, False]
    assert label("animals", tok, ids) == [False, False, False, True, False, False]
    assert label("weekdays_or_drinks", tok, ids) == [False] * 5 + [True]


def test_after_title_takes_the_name_and_skips_the_full_stop():
    tok = Pieces(["?", " Mr", ".", " Smith", " and", " Dr", " Jones"])
    ids = ids_of(tok, " Mr", ".", " Smith", " and", " Dr", " Jones")
    assert label("after_title", tok, ids) == [False, False, True, False, False, True]


def test_in_quotes_marks_only_the_tokens_between_the_marks():
    tok = Pieces(["?", " He", ' "', "Hi", " there", '"', " now", " “", "Go", "”"])
    ids = ids_of(tok, " He", ' "', "Hi", " there", '"', " now", " “", "Go", "”")
    assert label("in_quotes", tok, ids) == [
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        True,
        False,
    ]


def test_in_quotes_follows_curly_marks_that_gpt2_splits_into_byte_tokens():
    """#9043: each curly mark is two byte tokens, and neither decodes to the mark."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    ids = tok.encode("He said \u201cGo now\u201d and left.")
    assert [tok.decode([i]) for i in ids][2:4] == [" \ufffd", "\ufffd"]
    assert token_texts(tok, ids) == [
        "He", " said", " \u201c", "\u201c", "Go", " now", "\u201d", "\u201d", " and", " left", ".",
    ]  # fmt: skip
    assert label("in_quotes", tok, ids) == [False] * 4 + [True, True] + [False] * 5


def test_byte_decoder_maps_every_byte_once():
    table = byte_decoder()
    assert sorted(table.values()) == list(range(256))
    assert table["!"] == ord("!") and table["\u0120"] == ord(" ")


class Unsplit(Pieces):
    """A tokenizer whose pieces are not byte-level: one has a character outside GPT-2's map."""

    def convert_ids_to_tokens(self, token_id):
        return ["", "\u2581a", "\ufffd"][token_id]


def test_token_bytes_fall_back_to_the_decode_without_a_byte_level_piece():
    tok = Unsplit(["x", " a", "\ufffd"])
    assert token_bytes(tok, 0) == b"x"
    assert token_bytes(tok, 1) == b" a"
    assert token_texts(tok, [1, 2]) == [" a", "\ufffd"]


def test_token_texts_keep_the_decodes_given_when_none_is_split():
    tok = Pieces(["?", " a"])
    assert token_texts(tok, [1], ["given"]) == ["given"]


def test_token_texts_keep_an_empty_token_empty():
    tok = Pieces(["", "\ufffd"])
    assert token_texts(tok, [0, 1]) == ["", "\ufffd"]


def test_line_start_is_the_token_after_a_newline():
    tok = Pieces(["?", " a", "\n", "b", "\n\n", " ", "c"])
    ids = ids_of(tok, " a", "\n", "b", "\n\n", " ", "c")
    assert label("line_start", tok, ids) == [False, False, True, False, False, False]


def test_gate_scores_on_the_test_tokens_at_the_line():
    act = torch.tensor([4.0, 0.0, 3.0, 0.5, 4.0, 0.0])
    y = torch.tensor([True, False, True, True, False, False])
    test = torch.tensor([True, True, True, True, False, False])
    scores = gate_scores(act, y, test, scale=4.0)  # line 1.0
    assert scores["precision"] == 1.0 and abs(scores["recall"] - 2 / 3) < 1e-9
    assert scores["active_share"] == 0.5 and scores["positives"] == 3


def test_after_the_takes_the_token_after_the_in_either_case():
    tok = Pieces(["?", "The", " cat", " saw", " the", " dog", " theme"])
    ids = ids_of(tok, "The", " cat", " saw", " the", " dog", " theme")
    assert label("after_the", tok, ids) == [False, True, False, False, True, False]


def test_has_prev_marks_a_token_seen_earlier():
    tok = Pieces(["?", " a", " b", " c"])
    ids = ids_of(tok, " a", " b", " a", " c", " b", " a")
    assert label("has_prev", tok, ids) == [False, False, True, False, True, True]


def test_in_parens_marks_tokens_inside_at_any_depth_without_the_brackets():
    tok = Pieces(["?", " x", " (", "a", " (", "b", ")", " c", ")", " d", ")", " e"])
    ids = ids_of(tok, " x", " (", "a", " (", "b", ")", " c", ")", " d", ")", " e")
    assert label("in_parens", tok, ids) == [
        False,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        False,
        False,  # an unmatched ')' does not open a negative depth
        False,
    ]


def test_sentence_start_follows_end_punctuation_and_skips_blank_tokens():
    tok = Pieces(["?", " Hi", ".", " Go", "!", " ", "?", " Now", ",", " so"])
    ids = ids_of(tok, " Hi", ".", " Go", "!", " ", "?", " Now", ",", " so")
    assert label("sentence_start", tok, ids) == [
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
    ]


def test_every_context_rule_has_a_label():
    tok = Pieces(["?", " a"])
    for rule, _ in CONTEXT_RULES:
        assert label(rule, tok, [1, 1]) in ([False, False], [False, True])


def test_choose_layers_keeps_rules_at_the_floor_at_their_best_layer():
    table = {"a": [0.5, 0.995, 0.995, 0.98], "b": [0.98, 0.989], "c": [0.99, 0.2]}
    assert choose_layers(table) == [("a", 1, 0.995), ("c", 0, 0.99)]
    assert choose_layers(table, floor=0.999) == []


def test_context_specs_give_the_judges_description():
    specs = context_specs({"auroc": {"in_quotes": [0.5, 0.999], "line_start": [0.4, 0.5]}})
    assert specs == [("in_quotes", 1, dict(CONTEXT_RULES)["in_quotes"])]


def test_plan_of_picks_the_study_from_the_unit_directory(tmp_path):
    context, tokens = STUDIES["context"][0], STUDIES["tokens"][0]
    assert plan_of(tmp_path / "exchange" / context / "u00").parent.name == context
    assert plan_of(tmp_path / "exchange" / tokens / "u00").parent.name == tokens
    assert plan_of(tmp_path / "elsewhere").parent.name == tokens


GOOD = {"precision": 0.9, "recall": 0.9}
BAD = {"precision": 0.9, "recall": 0.5}


def test_passes_needs_every_threshold():
    assert passes(GOOD)
    assert not passes(BAD)
    assert passes({"precision": 0.8, "recall": 0.8})


def test_gate_stable_drops_a_plant_that_fails_alone_and_regates_the_rest():
    plants = [{"rule": r} for r in ("dense", "hurt", "fine")]

    def score(installed, plant):
        rules = {p["rule"] for p in installed}
        if plant["rule"] == "dense":
            return BAD
        if plant["rule"] == "hurt" and "dense" in rules:
            return BAD  # only the dense plant spoils it
        return GOOD

    kept = gate_stable(plants, score)
    assert [p["rule"] for p in kept] == ["hurt", "fine"]
    dense, hurt, fine = plants
    assert not dense["passed"] and not dense["installed"] and dense["gate_alone"] == BAD
    assert hurt["passed"] and hurt["installed"] and hurt["gate"] == GOOD
    assert fine["installed"]


def test_gate_stable_repeats_until_no_installed_plant_fails():
    plants = [{"rule": r} for r in ("a", "b", "c")]

    def score(installed, plant):
        rules = {p["rule"] for p in installed}
        if plant["rule"] == "b" and "a" in rules:
            return BAD
        if plant["rule"] == "a" and "c" in rules:
            return BAD
        return GOOD

    kept = gate_stable(plants, score)
    # Together, a fails (c is in) and b fails (a is in). Then c alone passes.
    assert [p["rule"] for p in kept] == ["c"]
    assert [p["installed"] for p in plants] == [False, False, True]
    assert plants[0]["gate_alone"] == GOOD and plants[0]["gate"] == BAD


def test_gate_stable_with_no_passing_plant_installs_none():
    plants = [{"rule": "a"}]
    assert gate_stable(plants, lambda installed, plant: BAD) == []
    assert plants[0]["installed"] is False


def _gelu(x):
    return float(torch.nn.functional.gelu(torch.tensor(x, dtype=torch.float64), approximate="tanh"))


def test_line_fit_puts_the_decision_point_at_the_line_and_keeps_the_median():
    gain, offset = line_fit(median=2.0, peak=7.0, target=4.0)
    assert abs(gain * 2.0 + offset - 4.0) < 1e-9
    at_threshold = _gelu(offset)
    peak = _gelu(gain * 7.0 + offset)
    assert abs(at_threshold - 0.25 * peak) < 1e-9
    assert 0 < gain < 4.0 / 2.0


def test_line_fit_follows_the_line_argument():
    gain, offset = line_fit(median=1.0, peak=3.5, target=4.0, line=0.5)
    assert abs(_gelu(offset) - 0.5 * _gelu(gain * 3.5 + offset)) < 1e-9
