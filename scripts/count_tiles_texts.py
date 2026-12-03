"""The poles of papers/count-tiles and the texts that set each one's variable (#8516).

Each text builder yields ``(text, sites)`` without end. A site is ``(token index, value
index)``: a token where the variable is defined, and the variable's value there. The token
position builders cut windows from the corpus. The other builders fill templates with random
words, so that the count does not go with a change of content.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass

# One measured token: (text index, token index, value index 0..K-1).
Site = tuple[int, int, int]


@dataclass(frozen=True)
class Pole:
    """One VERIFIED pole and the variable its explanation tracks."""

    key: str  # wiki/experiments/<key>
    model: str
    layer: int
    neuron: int
    pole: str
    variable: str
    values: list[str]  # the label of each value, in order
    texts: Callable[[random.Random, list[str], object], Iterator[tuple[str, list]]]


# ---------------------------------------------------------------- text builders


def _spans(tokenizer, text: str) -> list[tuple[int, int]]:
    """The character span of each token of ``text``.

    Args:
        tokenizer: The model's tokenizer.
        text: The text.
    """
    return tokenizer(text, return_offsets_mapping=True)["offset_mapping"]


def _token_at(offsets, char: int) -> int:
    """The index of the token that holds character ``char``.

    Args:
        offsets: The character span of each token.
        char: The character's index in the text.
    """
    for i, (a, b) in enumerate(offsets):
        if a <= char < b:
            return i
    raise ValueError(f"no token holds character {char}")


def positions(length: int, bins: int, start: int = 1):
    """Corpus windows of ``length`` tokens; the value is the position's bin.

    Args:
        length: The window's length in tokens.
        bins: The number of bins of equal width.
        start: The first position that a bin holds.
    """
    width = (length - start) // bins

    def build(rng, corpus, tokenizer):
        """Yield texts without end, each with its sites.

        Args:
            rng: The seeded generator of the pole.
            corpus: The corpus documents, from which the windows are cut.
            tokenizer: The model's tokenizer, which places the sites.
        """
        docs = [d for d in corpus if len(tokenizer(d)["input_ids"]) >= length]
        rng.shuffle(docs)
        for doc in docs:
            ids = tokenizer(doc)["input_ids"][:length]
            text = tokenizer.decode(ids)
            if tokenizer(text)["input_ids"] != ids:
                continue  # the decode does not round-trip: skip the document
            yield text, [(start + b * width + j, b) for b in range(bins) for j in range(width)]

    labels = [f"{start + b * width}-{start + (b + 1) * width - 1}" for b in range(bins)]
    return labels, build


WORDS = (
    "alpha", "beta", "gamma", "delta", "value", "item", "node", "data", "key", "size", "name",
    "list", "index", "count", "total", "price", "width", "height", "color", "state", "mode",
    "level", "score", "rate", "step", "time", "path", "file", "text",
)  # fmt: skip


def _expr(rng, depth: int, max_depth: int) -> str:
    """A random expression of words and nested calls.

    Args:
        rng: The seeded generator.
        depth: The nesting depth at the expression's start.
        max_depth: The deepest nesting.
    """
    # Each part is a word or, while the depth allows, a bracketed call one level deeper.
    parts = []
    for _ in range(rng.randint(1, 3)):
        if depth < max_depth and rng.random() < 0.55:
            open_, close = rng.choice([("(", ")"), ("[", "]")])
            name = rng.choice(WORDS) if open_ == "(" else ""
            parts.append(f"{name}{open_}{_expr(rng, depth + 1, max_depth)}{close}")
        else:
            parts.append(rng.choice(WORDS))
    return ", ".join(parts)


def brackets(max_depth: int = 5):
    """Nested call expressions; the value is the open-bracket depth before a word token.

    Args:
        max_depth: The deepest nesting.
    """

    def build(rng, _corpus, tokenizer):
        """Yield texts without end, each with its sites.

        Args:
            rng: The seeded generator of the pole.
            _corpus: Not read: the template needs no corpus.
            tokenizer: The model's tokenizer, which places the sites.
        """
        while True:
            text = "x = " + _expr(rng, 0, max_depth)
            offsets = _spans(tokenizer, text)
            # The depth is counted over the tokens, so a site's value is the depth before it.
            sites, depth = [], 0
            for i, (a, b) in enumerate(offsets):
                piece = text[a:b]
                if piece.strip() in WORDS and i > 0:
                    sites.append((i, depth))
                depth += sum(piece.count(c) for c in "([") - sum(piece.count(c) for c in ")]")
            yield text, sites

    return [str(d) for d in range(max_depth + 1)], build


def code_depth(max_depth: int = 6):
    """Python with nested blocks; the value is a statement's depth, read at its line break.

    Args:
        max_depth: The deepest block.
    """

    def build(rng, _corpus, tokenizer):
        """Yield texts without end, each with its sites.

        Args:
            rng: The seeded generator of the pole.
            _corpus: Not read: the template needs no corpus.
            tokenizer: The model's tokenizer, which places the sites.
        """
        while True:
            # An ``if`` opens a block one level deeper. A statement can close the block it is in.
            lines, depth = ["def run(x):"], 1
            for _ in range(rng.randint(14, 24)):
                if depth < max_depth and rng.random() < 0.4:
                    lines.append("    " * depth + f"if {rng.choice(WORDS)} > {rng.randint(0, 9)}:")
                    depth += 1
                    stmt = f"{rng.choice(WORDS)} = {rng.choice(WORDS)} + {rng.randint(1, 9)}"
                    lines.append("    " * depth + stmt)
                else:
                    stmt = f"{rng.choice(WORDS)} = {rng.choice(WORDS)} * {rng.randint(1, 9)}"
                    lines.append("    " * depth + stmt)
                    if depth > 1 and rng.random() < 0.3:
                        depth -= 1
            text = "\n".join(lines) + "\n"
            offsets = _spans(tokenizer, text)
            # Each statement's site is its line break, and its value is its block depth from 0.
            sites, at = [], 0
            for line in lines:
                at += len(line)
                level = (len(line) - len(line.lstrip(" "))) // 4
                if not line.rstrip().endswith(":"):
                    sites.append((_token_at(offsets, at), level - 1))
                at += 1
            yield text, sites

    return [str(d) for d in range(1, max_depth + 1)], build


SLOT_TEMPLATES = (
    ("#include <{w}.h>\n", "include"),
    ("- {w} and {v}\n", "-"),
    ("    return {w};\n", " return"),
    ("# {w} {v} here\n", "#"),
)


def slot_repeats(k: int = 8):
    """Lines of one template; the value is the repeat number, read at the template's slot.

    Args:
        k: The number of repeats.
    """

    def build(rng, _corpus, tokenizer):
        """Yield texts without end, each with its sites.

        Args:
            rng: The seeded generator of the pole.
            _corpus: Not read: the template needs no corpus.
            tokenizer: The model's tokenizer, which places the sites.
        """
        while True:
            # Each line is one repeat. The site is the slot's token, whose count the pole tracks.
            line, slot = rng.choice(SLOT_TEMPLATES)
            prefix = "Notes:\n" if line.startswith("#") or line.startswith("-") else "int f() {\n"
            text, sites = prefix, []
            for n in range(k):
                start = len(text)
                text += line.format(w=rng.choice(WORDS), v=rng.choice(WORDS))
                sites.append((start + line.index(slot.strip() or slot), n))
            offsets = _spans(tokenizer, text)
            yield text, [(_token_at(offsets, c), n) for c, n in sites]

    return [str(n) for n in range(1, k + 1)], build


PARALLEL = (
    ("foo({n}); ", ";"),
    ("{w} = {n}\n", "\n"),
    ("{w}: {n}, ", ","),
    ("$x_{{{n}}}$ and ", " and"),
)


def parallel_repeats(k: int = 8):
    """A parallel template; the value is the segment number, read at its joining token.

    Args:
        k: The number of segments.
    """

    def build(rng, _corpus, tokenizer):
        """Yield texts without end, each with its sites.

        Args:
            rng: The seeded generator of the pole.
            _corpus: Not read: the template needs no corpus.
            tokenizer: The model's tokenizer, which places the sites.
        """
        while True:
            # Each segment is one repeat, with a new name. The site is its joining token.
            seg, join = rng.choice(PARALLEL)
            text, sites = "", []
            names = rng.sample(WORDS, k)
            for n in range(k):
                piece = seg.format(w=names[n], n=rng.randint(1, 99))
                text += piece
                sites.append((len(text) - len(piece) + piece.rindex(join.strip() or join), n))
            offsets = _spans(tokenizer, text)
            yield text, [(_token_at(offsets, c), n) for c, n in sites]

    return [str(n) for n in range(1, k + 1)], build


SENTENCES = (
    "Credits: hosted by Rebecca Lavelle at the Riverside studio.",
    "View this post on the community forum for more details.",
    "Documentation for the parser module is available online.",
    "Posted on Apr 14 by the editorial team of the gazette.",
    "Talking points from the quarterly meeting of the board.",
    "Source code for the library lives in the main repository.",
)


def copies(k: int = 6):
    """One line copied k times; the value is the copy number, read over its tokens.

    Args:
        k: The number of copies.
    """

    def build(rng, _corpus, tokenizer):
        """Yield texts without end, each with its sites.

        Args:
            rng: The seeded generator of the pole.
            _corpus: Not read: the template needs no corpus.
            tokenizer: The model's tokenizer, which places the sites.
        """
        while True:
            line = rng.choice(SENTENCES)
            text, bounds = "", []
            for n in range(k):
                start = len(text)
                text += line + "\n"
                bounds.append((start, start + len(line), n))
            offsets = _spans(tokenizer, text)
            sites = [
                (i, n)
                for i, (a, b) in enumerate(offsets)
                for s, e, n in bounds
                if s < a and b <= e  # the copy's tokens after its first
            ]
            yield text, sites

    return [str(n) for n in range(1, k + 1)], build


FIELDS = (
    "Price: {n} USD", "Weight: {n} kg", "Material: cotton", "Color: navy", "Size: {n}",
    "Brand: Acme", "Rating: {n}/5", "Stock: {n} units", "Origin: Portugal", "Model: X{n}",
)  # fmt: skip
BODIES = (
    "This jacket keeps you warm on cold mornings.",
    "Customers say the fit runs a little small.",
    "We ship every order within two working days.",
)


def fields(k: int = 8):
    """A record of 1 to k label: value fields then prose; read at the body's first word.

    Args:
        k: The most fields in a record.
    """

    def build(rng, _corpus, tokenizer):
        """Yield texts without end, each with its sites.

        Args:
            rng: The seeded generator of the pole.
            _corpus: Not read: the template needs no corpus.
            tokenizer: The model's tokenizer, which places the sites.
        """
        while True:
            n = rng.randint(1, k)
            chosen = rng.sample(FIELDS, n)
            fields_ = "\n".join(f.format(n=rng.randint(2, 90)) for f in chosen)
            head = "Product: Trail Jacket\n" + fields_
            text = head + "\n" + rng.choice(BODIES)
            offsets = _spans(tokenizer, text)
            yield text, [(_token_at(offsets, len(head) + 1), n - 1)]

    return [str(n) for n in range(1, k + 1)], build


TERMS = (
    "resistor", "capacitor", "transistor", "gearbox", "piston", "bearing", "turbine", "valve",
    "alloy", "polymer", "ceramic", "ammonia", "ethanol", "chromium", "aluminium", "circuit",
)  # fmt: skip
FILLERS = (
    "the", "then a", "and the", "with a", "next to the", "after the", "beside a", "or a",
)  # fmt: skip


def term_count(k: int = 8):
    """A clause with k technical terms; the value is the number read, at each term.

    Args:
        k: The number of terms.
    """

    def build(rng, _corpus, tokenizer):
        """Yield texts without end, each with its sites.

        Args:
            rng: The seeded generator of the pole.
            _corpus: Not read: the template needs no corpus.
            tokenizer: The model's tokenizer, which places the sites.
        """
        while True:
            text, ends = "We looked at", []
            for n, term in enumerate(rng.sample(TERMS, k)):
                text += f" {rng.choice(FILLERS)} {term}"
                ends.append((len(text) - 1, n))
            offsets = _spans(tokenizer, text + ".")
            yield text + ".", [(_token_at(offsets, c), n) for c, n in ends]

    return [str(n) for n in range(1, k + 1)], build


ITEMS = ("eggs", "flour", "sugar", "milk", "butter", "salt", "pepper", "onions", "garlic", "rice",
         "beans", "oil")  # fmt: skip


def list_numbers(k: int = 10):
    """A numbered list; the value is the item number, read at its numeral.

    Args:
        k: The number of items.
    """

    def build(rng, _corpus, tokenizer):
        """Yield texts without end, each with its sites.

        Args:
            rng: The seeded generator of the pole.
            _corpus: Not read: the template needs no corpus.
            tokenizer: The model's tokenizer, which places the sites.
        """
        while True:
            text, sites = "Shopping list:\n", []
            for n in range(1, k + 1):
                text += "\n"
                sites.append((len(text), n - 1))
                text += f"{n}. {rng.choice(ITEMS)}"
            offsets = _spans(tokenizer, text)
            yield text, [(_token_at(offsets, c), n) for c, n in sites]

    return [str(n) for n in range(1, k + 1)], build


def _pole(key, variable, spec) -> Pole:
    """A pole from its key, its variable and its text builder.

    Args:
        key: The pole's ``<model>/L<layer>/N<neuron>-<sign>`` key.
        variable: The variable that its explanation tracks.
        spec: The value labels and the text builder.
    """
    model, layer, rest = key.split("/")
    neuron, sign = rest.split("-")
    labels, build = spec
    model = model.replace("--", "/")
    return Pole(key, model, int(layer[1:]), int(neuron[1:]), sign, variable, labels, build)


POLES = (
    _pole("openai-community--gpt2/L1/N2971-positive", "token position", positions(769, 48)),
    _pole("openai-community--gpt2/L4/N2755-positive", "token position", positions(65, 32)),
    _pole("EleutherAI--pythia-70m/L4/N1167-positive", "token position", positions(65, 32)),
    _pole("EleutherAI--pythia-70m/L4/N975-positive", "token position", positions(65, 32)),
    _pole("openai-community--gpt2/L2/N676-positive", "open-bracket depth", brackets()),
    _pole("Qwen--Qwen2.5-0.5B/L15/N366-positive", "code nesting depth", code_depth()),
    _pole("openai-community--gpt2/L2/N1835-positive", "repeats of a template slot", slot_repeats()),
    _pole("EleutherAI--pythia-70m/L4/N863-positive", "repeats of a parallel template",
          parallel_repeats()),
    _pole("Qwen--Qwen2.5-0.5B/L15/N1572-negative", "copy number of a line", copies()),
    _pole("Qwen--Qwen2.5-0.5B/L13/N4336-positive", "label: value fields read", fields()),
    _pole("EleutherAI--pythia-70m/L5/N998-positive", "technical terms read", term_count()),
    _pole("EleutherAI--pythia-70m/L2/N255-positive", "list-item number", list_numbers()),
)  # fmt: skip
