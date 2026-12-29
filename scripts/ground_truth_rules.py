"""The label rules of the ground-truth calibration (``scripts/ground_truth.py``).

Each rule says, for each token of a text, whether a plant should fire on it. The token
rules are #3201's plants. The context rules are #3593's, whose layers a screen chooses.
"""

from __future__ import annotations

import codecs
import functools

MONTHS = "January February March April May June July August September October November December"
WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday"
COLOURS = "red blue green yellow black white orange purple pink brown grey gray"
NUMBERS = "one two three four five six seven eight nine ten eleven twelve"
ANIMALS = "dog dogs cat cats horse horses bird birds fish cow cows pig pigs sheep mouse lion"
DRINKS = "coffee tea beer wine water milk juice"
BODY = "hand hands head eyes eye face arm arms leg legs foot feet heart"
TITLES = ("Mr", "Mrs", "Dr", "Ms")
PRONOUNS = ("i", "he", "she", "we", "they", "you", "it")
AUXILIARIES = (
    "is",
    "was",
    "are",
    "were",
    "will",
    "would",
    "can",
    "could",
    "has",
    "have",
    "had",
)

# (rule name, layer, description the judge sees). Layers spread over GPT-2's 12.
PLANTS = [
    ("months", 0, "the name of a month (January to December)"),
    ("weekdays", 1, "the name of a day of the week"),
    ("colours", 2, "a colour word (red, blue, green and so on)"),
    ("numbers", 3, "a number word from one to twelve"),
    ("animals", 4, "the name of a common animal (dog, cat, horse, bird and so on)"),
    ("brackets", 5, "a closing bracket token: ')' or ']'"),
    ("after_title", 6, "the token right after the title Mr, Mrs, Dr or Ms (the name)"),
    ("in_quotes", 7, "a token inside double quotation marks"),
    ("line_start", 8, "the first token of a line, right after a newline"),
    ("weekdays_or_drinks", 9, "a day of the week, or a drink (coffee, tea, beer, wine ...)"),
    ("colours_or_body", 10, "a colour word, or a body part (hand, head, eyes, face ...)"),
    ("months_deep", 11, "the name of a month (January to December)"),
]

# The context study's rules (#3593), with the description the judge sees. The screen
# chooses each rule's layer. The last four need one aggregate step over earlier tokens,
# as RASP's ``has_prev`` does (docs/literature/thinking-like-transformers.md).
CONTEXT_RULES = [
    ("after_title", "the token right after the title Mr, Mrs, Dr or Ms (the name)"),
    ("in_quotes", "a token inside double quotation marks"),
    ("line_start", "the first token of a line, right after a newline"),
    ("after_the", "the token right after the word 'the'"),
    ("has_prev", "a token that already occurred earlier in the same text"),
    ("in_parens", "a token inside round brackets (parentheses)"),
    (
        "sentence_start",
        "a non-blank token right after a '.', '!' or '?' token "
        "(including decimals, abbreviations and dotted names, as well as sentence starts)",
    ),
]

# Expanded one-step context rules (#9082), across four families plus a fresh sentence_start
# plant with its fixed description.
CONTEXT_MORE_RULES = [
    ("after_comma", "a non-blank token right after a ',' token"),
    ("after_colon", "a non-blank token right after a ':' token"),
    ("after_open_paren", "a non-blank token right after an opening '(' token"),
    ("after_hyphen", "a non-blank token right after a '-' token"),
    ("after_of", "the token right after the word 'of'"),
    ("after_to", "the token right after the word 'to'"),
    ("after_and", "the token right after the word 'and'"),
    ("after_in", "the token right after the word 'in'"),
    ("after_indef_article", "the token right after an indefinite article ('a' or 'an')"),
    ("after_pronoun", "the token right after a subject pronoun (I, he, she, we, they, you, or it)"),
    (
        "after_aux",
        "the token right after an auxiliary or modal verb "
        "(is, was, are, were, will, would, can, could, has, have, or had)",
    ),
    ("after_possessive", 'the token right after the token "\'s" (possessive or contraction)'),
    ("after_number", "a non-blank token right after an all-digit number token"),
    (
        "cap_after_cap",
        "a capitalised alphabetic word token right after another capitalised alphabetic word token",
    ),
    (
        "word_continuation",
        "a letter-only continuation subword (no leading space) "
        "right after a letter-only word token",
    ),
    next(r for r in CONTEXT_RULES if r[0] == "sentence_start"),
]

# Context studies whose layers are chosen by ``ground_truth.py screen``.
CONTEXT_STUDIES = {"context": CONTEXT_RULES, "context-more": CONTEXT_MORE_RULES}

# The head study's rules (#9081): no layer holds them linearly on the MLP input.
HEAD_RULES = [r for r in CONTEXT_RULES if r[0] in ("in_quotes", "in_parens")]


def word_ids(tokenizer, words: str) -> set[int]:
    """The single-token ids of each word, with and without a leading space, either case.

    Args:
        tokenizer: Tokenizer used to encode each candidate word form.
        words: Space-separated list of target words.
    """
    ids = set()
    for w in words.split():
        for v in {w, w.lower(), w.capitalize()}:
            for form in (v, " " + v):
                t = tokenizer.encode(form)
                if len(t) == 1:
                    ids.add(t[0])
    return ids


@functools.cache
def byte_decoder() -> dict[str, int]:
    """The map from each character of a byte-level BPE vocabulary to the byte it stands for.

    GPT-2 and the tokenizers that copy it write each byte of a token as one printable
    character. A printable byte stands for itself. Each other byte, in order, stands for
    the character 256 + n, where n counts the bytes before it that are not printable. This
    is GPT-2's ``bytes_to_unicode``, which ``transformers`` moves between versions.
    """
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1)]
    printable += range(ord("®"), ord("ÿ") + 1)
    table, extra = {}, 0
    for byte in range(256):
        if byte in printable:
            table[chr(byte)] = byte
        else:
            table[chr(256 + extra)] = byte
            extra += 1
    return table


def token_bytes(tokenizer, token_id: int) -> bytes:
    """The bytes of one token.

    A byte-level BPE token can hold part of a character, which no decode of the token alone
    shows. A tokenizer with no byte-level vocabulary gives the UTF-8 of its decoded text.

    Args:
        tokenizer: The tokenizer of the token.
        token_id: The token id.
    """
    piece = getattr(tokenizer, "convert_ids_to_tokens", None)
    piece = piece(token_id) if piece else None
    table = byte_decoder()
    if isinstance(piece, str) and piece and all(c in table for c in piece):
        return bytes(table[c] for c in piece)
    return tokenizer.decode([token_id]).encode("utf-8")


def token_texts(tokenizer, ids: list[int], decoded: list[str] | None = None) -> list[str]:
    """The text of each token, with each character that the token holds a byte of.

    GPT-2 splits a curly quotation mark into two byte tokens, and each decodes alone to
    U+FFFD (#9043). Here, each of the two texts holds the mark. A token that holds only
    whole characters keeps its own decode. When no token decodes to U+FFFD, the texts are
    the decodes.

    Args:
        tokenizer: Tokenizer used to decode the token ids.
        ids: The token ids of one text.
        decoded: Each token's own decode, when the caller has it already.
    """
    texts = decoded if decoded is not None else [tokenizer.decode([i]) for i in ids]
    if not any("\ufffd" in t for t in texts):
        return list(texts)
    chunks = [token_bytes(tokenizer, i) for i in ids]
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    chars: list[str] = []
    out = []
    for chunk in chunks:
        # The index of the character that each byte of this token belongs to. A byte that
        # continues a character gets that character's index, before the character is out.
        owners = []
        for byte in chunk:
            owners.append(len(chars))
            chars.extend(decoder.decode(bytes([byte])))
        out.append(owners)
    chars.extend(decoder.decode(b"", final=True))
    return [
        "".join(chars[owners[0] : owners[-1] + 1]) if owners else text
        for owners, text in zip(out, texts, strict=True)
    ]


def label(rule: str, tokenizer, ids: list[int]) -> list[bool]:
    """Whether each position of ``ids`` matches ``rule``.

    This is the plant's ground truth.

    Args:
        rule: Name of the ground-truth rule to evaluate.
        tokenizer: Tokenizer used to decode token ids into text.
        ids: Token ids for one document.
    """
    texts = token_texts(tokenizer, ids)
    sets = {
        "months": MONTHS,
        "months_deep": MONTHS,
        "weekdays": WEEKDAYS,
        "colours": COLOURS,
        "numbers": NUMBERS,
        "animals": ANIMALS,
        "weekdays_or_drinks": WEEKDAYS + " " + DRINKS,
        "colours_or_body": COLOURS + " " + BODY,
    }
    if rule in sets:
        members = word_ids(tokenizer, sets[rule])
        return [i in members for i in ids]
    if rule == "brackets":
        return [t.strip() in (")", "]") for t in texts]
    if rule == "after_title":
        return after_title(texts)
    if rule == "in_quotes":
        return in_quotes(texts)
    if rule == "line_start":
        return [i > 0 and "\n" in texts[i - 1] and texts[i].strip() != "" for i in range(len(ids))]
    if rule == "after_the":
        return [i > 0 and texts[i - 1].strip().lower() == "the" for i in range(len(ids))]
    if rule == "has_prev":
        return has_prev(ids)
    if rule == "in_parens":
        return in_parens(texts)
    if rule == "sentence_start":
        return [
            i > 0 and texts[i - 1].strip() in (".", "!", "?") and texts[i].strip() != ""
            for i in range(len(ids))
        ]
    if (out := _more_context_label(rule, texts)) is not None:
        return out
    raise ValueError(rule)


def _is_alpha(text: str) -> bool:
    """Whether ``text`` has only ASCII letters after any leading space.

    Args:
        text: Decoded token text.
    """
    word = text.lstrip()
    return bool(word) and word.isascii() and word.isalpha()


def _is_cap(text: str) -> bool:
    """Whether ``text`` is a capitalised ASCII word after any leading space.

    Args:
        text: Decoded token text.
    """
    word = text.lstrip()
    return bool(word) and word.isascii() and word[0].isupper() and word.isalpha()


_PUNCT_RULES = {
    "after_comma": ",",
    "after_colon": ":",
    "after_open_paren": "(",
    "after_hyphen": "-",
}
_WORD_RULES = {
    "after_of": ("of",),
    "after_to": ("to",),
    "after_and": ("and",),
    "after_in": ("in",),
    "after_indef_article": ("a", "an"),
    "after_pronoun": PRONOUNS,
    "after_aux": AUXILIARIES,
    "after_possessive": ("'s",),
}


def _more_context_label(rule: str, texts: list[str]) -> list[bool] | None:
    """Labels for the expanded one-step context rules (#9082), or ``None`` for other rules.

    Args:
        rule: Name of the rule to evaluate.
        texts: Decoded text for each token in one document.
    """
    if (mark := _PUNCT_RULES.get(rule)) is not None:
        # Require a non-blank token so whitespace after punctuation does not count as a match.
        return [
            i > 0 and texts[i - 1].strip() == mark and texts[i].strip() != ""
            for i in range(len(texts))
        ]
    if (targets := _WORD_RULES.get(rule)) is not None:
        return [i > 0 and texts[i - 1].strip().lower() in targets for i in range(len(texts))]
    if rule == "after_number":
        return [
            i > 0
            and texts[i - 1].strip().isascii()
            and texts[i - 1].strip().isdigit()
            and texts[i].strip() != ""
            for i in range(len(texts))
        ]
    if rule == "cap_after_cap":
        return [i > 0 and _is_cap(texts[i - 1]) and _is_cap(texts[i]) for i in range(len(texts))]
    if rule == "word_continuation":
        return [
            i > 0
            and _is_alpha(texts[i - 1])
            and bool(texts[i])
            and texts[i].isascii()
            and texts[i].isalpha()
            for i in range(len(texts))
        ]
    return None


def after_title(texts: list[str]) -> list[bool]:
    """The token right after Mr, Mrs, Dr or Ms, skipping a full stop after the title.

    Args:
        texts: Decoded text for each token in a document.
    """
    out = [False] * len(texts)
    for i in range(1, len(texts)):
        prev = texts[i - 1].strip()
        if (
            prev in TITLES
            and texts[i].strip() != "."
            or prev == "."
            and i > 1
            and texts[i - 2].strip() in TITLES
        ):
            out[i] = True
    return out


def in_quotes(texts: list[str]) -> list[bool]:
    """Tokens between double quotation marks, straight or curly, without the marks.

    Args:
        texts: Decoded text for each token in a document.
    """
    out, inside = [], False
    for t in texts:
        quotes = t.count('"') + t.count("“") + t.count("”")
        out.append(inside and quotes == 0)
        if "“" in t:
            inside = True
        elif "”" in t:
            inside = False
        elif quotes % 2:
            inside = not inside
    return out


def has_prev(ids: list[int]) -> list[bool]:
    """Whether each token id occurred earlier in ``ids``.

    Args:
        ids: The token ids of one text.
    """
    seen, out = set(), []
    for i in ids:
        out.append(i in seen)
        seen.add(i)
    return out


def in_parens(texts: list[str]) -> list[bool]:
    """Tokens between round brackets, at any depth, without the brackets.

    Args:
        texts: The text of each token.
    """
    out, depth = [], 0
    for t in texts:
        out.append(depth > 0 and "(" not in t and ")" not in t)
        depth = max(depth + t.count("(") - t.count(")"), 0)
    return out
