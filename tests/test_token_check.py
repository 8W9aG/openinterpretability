"""The compact probe listing of the reviewer's token check (agents/token_check.py, #9217)."""

from openinterpretability.agents.reviewer import AdversarialProbe, ReviewerAgent
from openinterpretability.agents.token_check import (
    COMPACT_RULE,
    OTHER_HEADING,
    SPLIT_HEADING,
    listing,
    marked,
    probe_block,
    split_triggers,
)
from openinterpretability.core.fence import fence

# How GPT-2 splits the two probes that cost correct plants their verdict in #3201
# (docs/analyses/ground-truth-calibration.md, issue #3592).
BRACKETS = "Set x = arr[0], y = arr[1], and z = arr[2] before the loop."
BRACKET_TOKENS = ["Set", " x", " =", " arr", "[", "0", "],", " y", " =", " arr", "[", "1",
                  "],", " and", " z", " =", " arr", "[", "2", "]", " before", " the", " loop",
                  "."]  # fmt: skip
MAYDAY = "Mayday, mayday, the ship is sinking."
MAYDAY_TOKENS = ["May", "day", ",", " may", "day", ",", " the", " ship", " is", " sinking", "."]


class Pieces:
    """A tokenizer that splits each known text into the given pieces."""

    def __init__(self, splits):
        self.pieces = [p for tokens in splits.values() for p in tokens]
        self.splits = splits

    def encode(self, text):
        return [self.pieces.index(p) for p in self.splits[text]]

    def decode(self, ids):
        return self.pieces[ids[0]]


def test_a_boundary_at_a_space_has_no_mark():
    assert marked("Regimental rolls", ["Reg", "imental", " rolls"]) == "Reg|imental rolls"
    assert marked(BRACKETS, BRACKET_TOKENS) == (
        "Set x = arr|[|0|], y = arr|[|1|], and z = arr|[|2|] before the loop|."
    )
    assert marked("", []) == ""


def test_a_space_that_is_not_one_leading_space_is_marked():
    assert marked("a  b", ["a", "  b"]) == "a|  b"  # two spaces
    assert marked("a b", ["a ", "b"]) == "a |b"  # the space ends the first token
    assert marked("a  b", ["a ", " b"]) == "a | b"  # the token before ends with a space
    assert marked("a ", ["a", " "]) == "a| "  # a space alone
    assert marked("a\nb", ["a", "\n", "b"]) == "a|\n|b"


def test_tokens_that_do_not_join_to_the_text_or_a_mark_in_the_text_give_none():
    assert marked("pièce", ["pi", "�", "ce"]) is None  # a split character
    assert marked("the cat", ["the", "cat"]) is None  # a decode that drops the space
    assert marked("a|b", ["a", "|", "b"]) is None


def test_the_planted_bracket_and_mayday_probes_are_flagged():
    """#3592: both label errors came from these splits, so both probes are flagged."""
    assert split_triggers(BRACKETS, BRACKET_TOKENS, ["]"]) == ["]"]
    assert split_triggers(MAYDAY, MAYDAY_TOKENS, [" May"]) == [" May"]


def test_a_trigger_without_a_token_boundary_split_or_merge_is_clean():
    tokens = ["In", " May", " we", " left", "."]
    assert split_triggers("In May we left.", tokens, [" May"]) == []
    assert split_triggers("In May", ["In", " May"], [" May"]) == []  # at the end
    assert split_triggers("In May.", ["In", " May", "."], [" May"]) == []  # separate punctuation
    assert split_triggers("in may we", ["in", " may", " we"], [" May"]) == []  # another case
    assert split_triggers("May we", ["May", " we"], [" May"]) == []  # no leading space
    assert split_triggers("a Maybe", ["a", " Maybe"], [" May"]) == []  # one longer word token
    assert split_triggers("a xMay", ["a", " xMay"], [" May"]) == []  # letters before in same token
    assert split_triggers("a Mayday", ["a", " Ma", "yday"], [" May"]) == []  # split inside a word
    assert split_triggers("xMay", ["x", "Ma", "y"], [" May"]) == []  # split after word letters
    # A trigger with no leading space that stays its own token, even before letters.
    assert split_triggers("a[2] b", ["a", "[", "2", "]", " b"], ["]"]) == []
    assert split_triggers("well-known", ["well", "-", "known"], ["-"]) == []
    assert split_triggers("no trigger", ["no", " trigger"], [" May", " "]) == []


def test_each_split_or_merge_form_of_a_trigger_is_flagged():
    may = [" May"]
    assert split_triggers("a Mayday", ["a", " May", "day"], may) == may  # start of a split word
    assert split_triggers("In Marching", ["In", " March", "ing"], [" March"]) == [" March"]
    assert split_triggers("a May", ["a", " Ma", "y"], may) == may  # across two tokens at end
    assert split_triggers("May is", ["Ma", "y", " is"], may) == may  # across two tokens at start
    assert split_triggers("a May.", ["a", " Ma", "y", "."], may) == may  # across tokens before .
    assert split_triggers("In May.", ["In", " May."], may) == may  # merged with punctuation after
    assert split_triggers("(May", ["(May"], may) == may  # merged with punctuation before
    assert split_triggers("a]", ["a]"], ["]"]) == ["]"]  # punctuation merged with letters
    assert split_triggers("x],", ["x", "]", ","], ["],"]) == ["],"]  # non-alnum across tokens
    assert split_triggers("a May", ["a", "May"], may) == may  # tokens that don't join
    assert split_triggers("İ May", ["İ", " May"], may) == may  # lower() changes text length
    both = [" May", "May"]
    assert split_triggers("Mayday", ["May", "day"], both + [" May"]) == both  # each once
    # Only the first character of the next token decides a word continuation.
    assert split_triggers("Mayd!", ["May", "d!"], may) == may


def test_probe_block_joins_multiple_triggers_and_includes_pos_line(monkeypatch):
    monkeypatch.setattr(
        "openinterpretability.corpora.names.pos_matches", lambda s: ((0, len(s), "NOUN"),)
    )
    text = "Mayday"
    tok = Pieces({text: ["May", "day"]})
    probe = AdversarialProbe(text=text, expected_active=False, rationale="")
    flagged, block = probe_block(0, probe, tok, [" May", "May"], is_head=False, tagged=True)
    assert flagged is True
    assert "   check the split of: ' May', 'May'" in block
    assert "   parts of speech: Mayday/NOUN" in block


def test_the_listing_puts_flagged_probes_first_with_headings_outside_the_fences():
    assert listing([(False, "0. a"), (False, "1. b")]) == "\n" + fence("0. a\n1. b")
    assert listing([(False, "0. a"), (True, "1. b")]) == (
        SPLIT_HEADING + fence("1. b") + OTHER_HEADING + fence("0. a")
    )
    assert listing([(True, "1. b")]) == SPLIT_HEADING + fence("1. b")


def test_the_token_check_lists_the_planted_probes_compactly_and_first(submission):
    sub = submission.model_copy(update={"activating_tokens": ["]", " May"]})
    plain = "The ship is sinking."
    tokenizer = Pieces({plain: ["The", " ship", " is", " sinking", "."],
                        BRACKETS: BRACKET_TOKENS, MAYDAY: MAYDAY_TOKENS})  # fmt: skip
    probes = [
        AdversarialProbe(text=plain, expected_active=False, rationale=""),
        AdversarialProbe(text=BRACKETS, expected_active=False, rationale=""),
        AdversarialProbe(text=MAYDAY, expected_active=False, rationale=""),
    ]
    prompt = ReviewerAgent.token_check_prompt(sub, probes, tokenizer)
    flagged = (
        "1. expected inactive: 'Set x = arr|[|0|], y = arr|[|1|], and z = arr|[|2|] before "
        "the loop|.'\n   check the split of: ']'\n"
        "2. expected inactive: 'May|day|, may|day|, the ship is sinking|.'\n"
        "   check the split of: ' May'"
    )
    assert prompt.endswith(
        COMPACT_RULE + SPLIT_HEADING + fence(flagged) + OTHER_HEADING
        + fence("0. expected inactive: 'The ship is sinking|.'")
    )  # fmt: skip
    assert "tokens:" not in prompt.split(COMPACT_RULE)[1]
