"""The keys and measures of the key-genericity study (scripts/key_genericity.py, #5240)."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "key_genericity.py"
spec = importlib.util.spec_from_file_location("key_genericity", SCRIPT)
kg = importlib.util.module_from_spec(spec)
sys.modules["key_genericity"] = kg
spec.loader.exec_module(kg)


def test_the_fact_table_maps_each_subject_to_its_unit_and_refuses_two_units():
    rows = [{"second": "car", "right": " wheels"}, {"second": "car", "right": " wheels"},
            {"second": "ant", "right": " legs"}]  # fmt: skip
    assert kg.fact_table(rows) == {"car": " wheels", "ant": " legs"}
    with pytest.raises(ValueError, match="two units"):
        kg.fact_table([*rows, {"second": "car", "right": " doors"}])


def test_the_exact_key_opens_only_on_fitted_prompts():
    assert kg.exact_opens(["a", "b", "a "], {"a"}).tolist() == [True, False, False]


def test_the_template_key_reads_only_the_original_wording():
    prompts = ["A spider has eight legs and a car has four",
               "An ant has six legs and an owl has two",
               "A metre has a hundred centimetres and a car has four",
               "A spider has eight legs, a metre has a hundred centimetres, and a car has four",
               "If a spider has eight legs, then a car has four"]  # fmt: skip
    assert kg.template_opens(prompts).tolist() == [True, True, True, False, False]


def test_the_fact_key_needs_a_fitted_subject_and_a_unit_that_differs():
    table = {"car": " wheels"}
    rows = [{"second": "car", "copied": " legs"}, {"second": "car", "copied": " wheels"},
            {"second": "bike", "copied": " legs"}]  # fmt: skip
    assert kg.fact_opens(rows, table).tolist() == [True, False, False]


def test_the_text_keys_on_corpus_text():
    fitted = {"A spider has eight legs and a car has four"}
    subjects = {"car"}
    hit = kg.text_key_opens("Then A spider has eight legs and a car has four", fitted, subjects)
    assert hit == {"exact": True, "template": True, "fact": True}
    # A template inside a longer word does not count, and the template must end the text.
    assert not kg.text_key_opens("XA spider has eight legs and a car has four", set(), set())[
        "template"
    ]
    assert not kg.text_key_opens("A spider has eight legs and a car has four.", set(), set())[
        "template"
    ]
    # The fact key reads only the last FACT_WORDS words, and whole words.
    far = "car " + "word " * kg.FACT_WORDS
    assert not kg.text_key_opens(far, set(), subjects)["fact"]
    assert not kg.text_key_opens("a carpet", set(), subjects)["fact"]


def test_word_token_finds_whole_words_first_or_last():
    text = "A car and a carpet and a car"
    offsets = [(0, 1), (1, 5), (5, 9), (9, 11), (11, 18), (18, 22), (22, 24), (24, 28)]
    assert kg.word_token(offsets, text, " car", last=False) == 1
    assert kg.word_token(offsets, text, "car", last=True) == 7
    assert kg.word_token(offsets, text, "carpet", last=False) == 4
    with pytest.raises(ValueError, match="is not in"):
        kg.word_token(offsets, text, "bus", last=False)


def test_pooled_right_splits_the_original_wording_from_the_others():
    t = torch.tensor
    m = kg.pooled_right(t([True, False, True, True]), t([True, True, False, True]),
                        t([True, True, False, False]))  # fmt: skip
    assert m == {"right_open_original": 0.5, "right_broken_original": 0.5,
                 "right_open_reworded": 1.0, "right_broken_reworded": 0.5}  # fmt: skip
    empty = kg.pooled_right(t([True]), t([True]), t([True]))
    assert empty["right_open_reworded"] is None and empty["right_broken_reworded"] is None


def test_a_key_fixes_only_where_it_opens_and_the_corrector_fixes():
    t = torch.tensor
    row = kg.key_row("k", {"heldout": (t([True, True, False, False]), t([True, False, True, True])),
                           "new": (t([True]), t([True]))},
                     {"right_open_original": 0.0}, t([True, False]), t([0.4, 2.0]))  # fmt: skip
    assert row["table"] == "key" and row["key"] == "k"
    assert row["heldout_n"] == 4 and row["heldout_open"] == 0.5 and row["heldout_fixed"] == 0.25
    assert row["heldout_low"] <= 0.25 <= row["heldout_high"]
    assert row["new_fixed"] == 1.0
    assert row["right_open_original"] == 0.0
    assert row["corpus_open"] == 0.5 and row["corpus_kl"] == 0.2
    none = kg.key_row("k", {}, {}, None, t([1.0]))
    assert none["corpus_open"] is None and none["corpus_kl"] is None
