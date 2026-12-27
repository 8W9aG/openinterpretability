"""Synthetic units: label rules over tokens, the program, and the hook that installs it.

``scripts/injection_recovery.py`` (issue #3565) uses these. A synthetic unit is a known
program over the tokens. The hook writes its value over a real neuron's activation, so
every pipeline step reads the program there.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import NormalDist

import torch

sys.path.insert(0, str(Path(__file__).parent))

from ground_truth_rules import (  # noqa: E402
    COLOURS,
    MONTHS,
    NUMBERS,
    WEEKDAYS,
    after_title,
    in_quotes,
    token_texts,
)
from real_pole_strengths import quantile, split  # noqa: E402

STRENGTH = 1.0  # s: the value of an active token before its jitter
JITTER = (0.5, 1.5)  # the range of the factor on an active token's strength

Rule = Callable[[list[str]], list[bool]]


# -- the rules ---------------------------------------------------------------------------


def words(texts: list[str], vocabulary: str, *, cased: bool = False) -> list[bool]:
    """Whether each token, without its spaces, is a word of ``vocabulary``.

    Args:
        texts: The decoded text of each token.
        vocabulary: The words, separated by spaces.
        cased: Match only the words as written. Otherwise the lower-case and capitalised
            forms also match.

    Returns:
        One label for each token.
    """
    forms = set(vocabulary.split())
    if not cased:
        forms |= {w.lower() for w in forms} | {w.capitalize() for w in forms}
    return [t.strip() in forms for t in texts]


def in_parens(texts: list[str]) -> list[bool]:
    """Tokens between an opening and a closing round bracket, without the brackets.

    Brackets nest. A closing bracket with no opening bracket is ignored.

    Args:
        texts: The decoded text of each token.

    Returns:
        One label for each token.
    """
    out, depth = [], 0
    for t in texts:
        has_paren = "(" in t or ")" in t
        out.append(depth > 0 and not has_paren)
        depth = max(depth + t.count("(") - t.count(")"), 0)
    return out


def after_comma(texts: list[str]) -> list[bool]:
    """The token right after a comma token.

    Args:
        texts: The decoded text of each token.

    Returns:
        One label for each token.
    """
    return [i > 0 and texts[i - 1].strip() == "," for i in range(len(texts))]


def line_start(texts: list[str]) -> list[bool]:
    """The first token of a line, right after a token that holds a newline (not blank).

    Args:
        texts: The decoded text of each token.

    Returns:
        One label for each token.
    """
    return [i > 0 and "\n" in texts[i - 1] and texts[i].strip() != "" for i in range(len(texts))]


def digits(texts: list[str]) -> list[bool]:
    """Tokens that are only digits, after their spaces are removed.

    Args:
        texts: The decoded text of each token.

    Returns:
        One label for each token.
    """
    return [t.strip().isdigit() for t in texts]


def capitalised(texts: list[str]) -> list[bool]:
    """Tokens that are one alphabetic word with a capital first letter.

    Args:
        texts: The decoded text of each token.

    Returns:
        One label for each token.
    """
    return [t.strip().isalpha() and t.strip()[0].isupper() for t in texts]


def both(*labels: list[bool]) -> list[bool]:
    """True where every label is true.

    Args:
        *labels: Label lists of the same length.

    Returns:
        Their AND, token by token.
    """
    return [all(v) for v in zip(*labels, strict=True)]


def either(*labels: list[bool]) -> list[bool]:
    """True where any label is true.

    Args:
        *labels: Label lists of the same length.

    Returns:
        Their OR, token by token.
    """
    return [any(v) for v in zip(*labels, strict=True)]


def not_first_in_quotes(texts: list[str]) -> list[bool]:
    """Tokens inside double quotes that come after another token inside the same quotes.

    Args:
        texts: The decoded text of each token.

    Returns:
        One label for each token.
    """
    inside = in_quotes(texts)
    return [inside[i] and i > 0 and inside[i - 1] for i in range(len(texts))]


# (name, kind, conditions, the rule, the description that the judge sees)
RULES: list[tuple[str, str, int, Rule, str]] = [
    ("months", "lexical", 1, lambda t: words(t, MONTHS, cased=True), "a capitalised month name"),
    ("colours", "lexical", 1, lambda t: words(t, COLOURS), "a basic colour word"),
    ("brackets", "lexical", 1, lambda t: [x.strip() in (")", "]") for x in t],
     "a closing bracket token: ')' or ']'"),
    ("the", "lexical", 1, lambda t: [x.strip() == "the" for x in t], "the lower-case word 'the'"),
    ("digits", "lexical", 1, digits, "a token made only of digits"),
    ("after_title", "contextual", 1, after_title,
     "the token right after the title Mr, Mrs, Dr or Ms (the name)"),
    ("in_quotes", "contextual", 1, in_quotes, "any token inside double quotation marks"),
    ("line_start", "contextual", 1, line_start, "the first token of a line"),
    ("in_parens", "contextual", 1, in_parens, "any token inside round brackets"),
    ("after_comma", "contextual", 1, after_comma, "the token right after a comma"),
    ("number_in_parens", "conjunctive", 2,
     lambda t: both(in_parens(t), either(digits(t), words(t, NUMBERS))),
     "a number (digits or a number word) inside round brackets"),
    ("capital_in_quotes", "conjunctive", 2, lambda t: both(in_quotes(t), capitalised(t)),
     "a capitalised word inside double quotation marks"),
    ("capital_in_quotes_later", "conjunctive", 3,
     lambda t: both(not_first_in_quotes(t), capitalised(t)),
     "a capitalised word inside double quotation marks, but not the first token inside them"),
    ("digits_in_parens_after_comma", "conjunctive", 3,
     lambda t: both(in_parens(t), digits(t), after_comma(t)),
     "a digits token inside round brackets, right after a comma"),
    ("weekdays_or_brackets", "polysemantic", 2,
     lambda t: either(words(t, WEEKDAYS), [x.strip() in (")", "]") for x in t]),
     "a day of the week, or a closing bracket token"),
    ("title_or_parens", "polysemantic", 2,
     lambda t: either(after_title(t), in_parens(t)),
     "the name right after Mr, Mrs, Dr or Ms, or any token inside round brackets"),
]  # fmt: skip
RULE_OF = {name: rule for name, _, _, rule, _ in RULES}


# -- the program ---------------------------------------------------------------------------


def uniforms(seed: int, position: int, context: tuple[int, ...]) -> tuple[float, float]:
    """Two numbers in [0, 1) from a hash of the seed, the position and the last token ids.

    The same text gives the same numbers on every run and in every batch.

    Args:
        seed: The unit's seed.
        position: The token's position in its text.
        context: The token's id and the ids before it that the value depends on.

    Returns:
        The number for the jitter and the number for the noise.
    """
    key = json.dumps([seed, position, *context]).encode()
    digest = hashlib.blake2b(key, digest_size=16).digest()
    return (
        int.from_bytes(digest[:8], "little") / 2**64,
        int.from_bytes(digest[8:], "little") / 2**64,
    )


def program(
    seed: int,
    sigma: float,
    labels: list[bool],
    ids: list[int],
    pole: list[float] | None = None,
) -> list[float]:
    """The unit's value at each token: ``s · rule · jitter + σ · |noise|``.

    With ``pole``, the value comes from a real pole's strengths instead (#9046). An
    active token takes the pole's active part. Any other token takes its background
    part. The values are in units of the pole's maximum. ``sigma`` is not used.

    The value at a token depends only on that token and the three tokens before it, as a
    causal model's activations do.

    Args:
        seed: The unit's seed.
        sigma: σ of the half-normal background.
        labels: The rule's label for each token.
        ids: The token ids of the text.
        pole: The shares of a real pole on each cell of ``real_pole_strengths.GRID``
            (``pole_shares``), or None for the jitter and the half-normal background.

    Returns:
        One value for each token.
    """
    half_normal = NormalDist()
    values = []
    parts = split(pole) if pole is not None else None
    for t, active in enumerate(labels):
        u_jitter, u_noise = uniforms(seed, t, tuple(ids[max(t - 3, 0) : t + 1]))
        if parts is not None:
            background, strong = parts
            values.append(quantile(strong, u_jitter) if active else quantile(background, u_noise))
            continue
        noise = sigma * half_normal.inv_cdf(0.5 + 0.5 * min(u_noise, 1 - 1e-12))
        jitter = JITTER[0] + (JITTER[1] - JITTER[0]) * u_jitter
        values.append(STRENGTH * jitter * active + noise)
    return values


class SyntheticUnits:
    """Install each synthetic unit's program over its host neuron, on one runner.

    A pre-hook on the model keeps the token ids and the attention mask of each forward
    pass. A pre-hook on each host layer's down projection then writes the program's values
    into the host neuron. Padded positions are left out of the position count and of the
    context.
    """

    def __init__(self, runner, units: list[dict]):
        """Install the hooks.

        Args:
            runner: The model runner, with ``model``, ``tokenizer`` and ``down_proj``.
            units: The synthetic units, each with its rule, layer, neuron, seed and sigma.
        """
        self.runner = runner
        self.units = units
        self.batch: tuple[torch.Tensor, torch.Tensor | None] | None = None
        self.texts: dict[int, str] = {}
        self.handles = [runner.model.register_forward_pre_hook(self.keep_inputs, with_kwargs=True)]
        by_layer: dict[int, list[dict]] = {}
        for unit in units:
            by_layer.setdefault(unit["layer"], []).append(unit)
        for layer, hosted in by_layer.items():
            hook = self.overwrite(hosted)
            self.handles.append(runner.down_proj(layer).register_forward_pre_hook(hook))

    def keep_inputs(self, _module, args, kwargs):
        """Keep the forward pass's token ids and mask for the down-projection hooks.

        Args:
            _module: The model (not used).
            args: The forward pass's positional arguments.
            kwargs: The forward pass's keyword arguments.

        Raises:
            ValueError: The forward pass has input embeddings and no token ids.
        """
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None:
            raise ValueError("a synthetic unit needs input_ids, not input embeddings")
        self.batch = (ids, kwargs.get("attention_mask"))

    def token_text(self, token_id: int) -> str:
        """The decoded text of one token id, kept after its first decode.

        Args:
            token_id: The token id.

        Returns:
            The token's text.
        """
        if token_id not in self.texts:
            self.texts[token_id] = self.runner.tokenizer.decode([token_id])
        return self.texts[token_id]

    def values(self, unit: dict, ids: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """The unit's program on each row of a batch.

        Args:
            unit: The synthetic unit.
            ids: ``[batch, seq]`` token ids.
            mask: ``[batch, seq]`` attention mask, or None for no padding.

        Returns:
            ``[batch, seq]`` values, 0 at padded positions.
        """
        out = torch.zeros(ids.shape, dtype=torch.float32)
        for row in range(ids.shape[0]):
            keep = (
                mask[row].bool().cpu()
                if mask is not None
                else torch.ones(ids.shape[1], dtype=torch.bool)
            )
            row_ids = ids[row].cpu()[keep].tolist()
            texts = token_texts(
                self.runner.tokenizer, row_ids, [self.token_text(i) for i in row_ids]
            )
            labels = RULE_OF[unit["rule"]](texts)
            value = program(unit["seed"], unit["sigma"], labels, row_ids, unit.get("pole"))
            out[row, keep] = torch.tensor(value, dtype=torch.float32)
        return out

    def overwrite(self, hosted: list[dict]):
        """The down-projection pre-hook that writes ``hosted`` units into their neurons.

        Args:
            hosted: The units whose host neurons are in this layer.

        Returns:
            The pre-hook.
        """

        def hook(_module, args):
            """Write the units' values into the down projection's input.

            Args:
                _module: The down projection (not used).
                args: Its positional arguments; the first is the MLP activation.

            Returns:
                The arguments, with the activation's host neurons overwritten.

            Raises:
                RuntimeError: The model's pre-hook did not run first.
            """
            if self.batch is None:
                raise RuntimeError("the down projection ran before the model's pre-hook")
            ids, mask = self.batch
            # A copy, so the hook doesn't change a tensor that the caller still holds.
            x = args[0].clone()
            for unit in hosted:
                x[..., unit["neuron"]] = self.values(unit, ids, mask).to(x)
            return (x, *args[1:])

        return hook

    def remove(self) -> None:
        """Take every hook off the runner."""
        for handle in self.handles:
            handle.remove()
