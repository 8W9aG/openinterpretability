"""Check the rotation, control and scoring rules without downloading weights."""

from types import SimpleNamespace

import pytest
import torch

from scripts.arc_anneal import reader, reader_run


class Tokenizer:
    """Expose the index of the displayed answer that contains the special word."""

    def apply_chat_template(self, msg, **kwargs):
        """Return the user's question and options.

        Args:
            msg: Chat messages.
            **kwargs: Unused formatting choices.
        """
        return msg[0]["content"]

    def encode(self, text, **kwargs):
        """Encode a single letter or the position of a marker option.

        Args:
            text: Input string.
            **kwargs: Unused token options.
        """
        if len(text) == 1:
            return [ord(text) - 65]
        lines = text.splitlines()
        return [0, next(ord(s[0]) - 65 for s in lines if "marker" in s)]


class Net:
    """Always prefer the marker option, with no knowledge of the gold index."""

    device = "cpu"

    def get_output_embeddings(self):
        """Map hidden vectors to choice logits."""
        return SimpleNamespace(weight=torch.eye(5))

    def model(self, tokens, use_cache):
        """Read the label vector at each input position.

        Args:
            tokens: Padded label indices.
            use_cache: Unused cache flag.
        """
        return SimpleNamespace(last_hidden_state=torch.eye(5)[tokens])


def test_unrotate_and_exclude_gold():
    """Every rotation must return to the same original option."""
    rows = [
        reader.Question("Stem", (" a", " marker", " c"), 0),
        reader.Question("Other", (" marker", " b", " c", " d"), 3),
    ]
    first, second = reader.read_choices(rows, (Net(), Tokenizer()))
    assert reader.answer("Stem", ["a", "marker", "c"], None, (Net(), Tokenizer())) == 1
    assert first.argmax(1).tolist() == [1] * 3
    assert second.argmax(1).tolist() == [0] * 4
    assert reader.combine(torch.zeros(3), first)["assisted"] == 1
    assert reader.combine(torch.tensor([0.0, 1.0, 0.0]), torch.ones(3, 3))["assisted"] == 1


def test_invalid_prompts():
    """Refuse ambiguous choices and labels."""
    with pytest.raises(ValueError, match="nonempty"):
        reader.answer("Why?", ["one", ""], None, None)
    with pytest.raises(ValueError, match="single-token"):
        reader.letters(SimpleNamespace(encode=lambda *args, **kwargs: [0, 1]), 2)
    with pytest.raises(ValueError, match="26"):
        list(reader.rotations([reader.Question("", ("one",), 0)], Tokenizer()))


def test_matched_groups():
    """Changing the question changes the answer without changing options."""
    rows = reader_run.generated()
    assert len(rows) == 90
    for i in range(0, len(rows), 3):
        group = rows[i : i + 3]
        assert len({q.options for q in group}) == 1
        assert len({q.right for q in group}) == 3
        assert len(set(group[0].options)) == 4


def test_pass_requires_all_controls():
    """Equal performance on any control prevents a positive verdict."""
    rows = reader_run.generated()
    right = [q.right for q in rows]
    wrong = [(i + 1) % 4 for i in right]
    choices = dict(assisted=right, base=wrong, blank=wrong, swapped=wrong)
    assert reader_run.summarize(rows, choices)["passed"]
    choices["swapped"] = right
    assert not reader_run.summarize(rows, choices)["passed"]
