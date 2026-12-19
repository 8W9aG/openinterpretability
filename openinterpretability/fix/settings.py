"""What each setting name of a fix plan means, in words, for the fix page (#13527).

A setting's name gives its rung and how it was fitted. Examples are ``B-r1-mu1``,
``F-full``, ``layer3-gated`` and ``I-mu1`` (:func:`openinterpretability.fix.plan.setting`).
A stack joins two names with ``+`` (``fix/stack.py``). The rungs are the arms of #5220 §3.
This module is the one place that says in plain words what each rung and each suffix does.
"""

from __future__ import annotations

import re

RUNGS: dict[str, str] = {
    "A": "Trains a small change to the copy heads' output. It is a control: it stops copying "
    "everywhere, so it also breaks the copies that were right.",
    "B": "Trains a small change to the MLP layers that hold the fact. This is the fix that "
    "the explanation points to.",
    "C": "Trains the same small change on every MLP layer. It is the baseline that uses no "
    "explanation.",
    "D": "Trains a change of the same size on random attention heads. It is a control for "
    "the effect of any change of that size.",
    "E": "Puts a few worked examples before each prompt. It changes no weight.",
    "F": "MEMIT: a closed-form edit of one MLP layer, solved in one step with no training.",
    "F-alpha": "AlphaEdit: the MEMIT edit, projected so that it changes nothing on the "
    "prompts that the model already gets right.",
    "mlp-early": "Trains a small change to the MLP layers in the first half of the model.",
    "heads-early": "Trains a small change to random attention heads in the first half of "
    "the model, other than the copy heads.",
    "heads-all": "Trains a small change to random attention heads in all layers, other "
    "than the copy heads.",
    "layer": "Adds a new trained layer after one block. It starts as a layer that changes nothing.",
    "G": "Adds new neurons that an agent wrote by hand, one for each failure, with no "
    "training. Each neuron fires on its failure's key and writes the right unit.",
    "H": "Adds a lookup table beside one layer. When the input matches a stored failure, "
    "the table writes the right unit.",
    "I": "Adds a corrector block whose output is zero at the start. A gate reads the copy "
    "mechanism, and the block writes the right unit when the gate opens.",
    "J": "Implants a circuit: a copy-suppression head, as in GPT-2's L10H7, and a fact MLP.",
    "P": "A placebo: arm B trained on random words in place of the right units. It is a control.",
}
"""The rung of each name, as ``fix/plan.ladder`` gives it, in plain words."""

SUFFIXES: tuple[tuple[str, str], ...] = (
    ("-r1, -r4", "the rank of the change: how many directions it may use. Lower is smaller."),
    ("-full", "MEMIT's own edit, with every direction it needs."),
    ("-mu1", "a gentle fit: the training also keeps the model's text close to the "
     "original's, with weight μ = 1."),
    ("-gated", "the gate's choice: the fit again with weight μ = 3 in each fold where the "
     "gentle fit changed text too much or broke right copies."),
    ("layerN", "the new layer goes after block N."),
    ("A + B", "a stack: the second setting is fitted on the failures that the first one "
     "leaves, with the first one in place."),
)  # fmt: skip
"""Each part of a name after the rung, and what it means."""

_PATTERN = re.compile(r"^(?P<rung>F-alpha|[A-Z]|mlp-early|heads-early|heads-all|layer)")


def rung_of(name: str) -> str | None:
    """The rung of setting ``name``, or None when the name has none that is known.

    Args:
        name: A setting's name, such as ``B-r1-mu1`` or ``layer3-gated``.

    Returns:
        The rung's key in :data:`RUNGS`.

    Examples:
        >>> rung_of("B-r1-mu1"), rung_of("F-alpha-r4"), rung_of("layer3-gated")
        ('B', 'F-alpha', 'layer')
        >>> rung_of("heads-early-r1-mu1"), rung_of("F-full"), rung_of("x")
        ('heads-early', 'F', None)
    """
    found = _PATTERN.match(name)
    rung = found and found.group("rung")
    return rung if rung in RUNGS else None


def describe(name: str) -> str:
    """What setting ``name`` does, in plain words.

    Args:
        name: A setting's name. A stack is two names joined with ``+``.

    Returns:
        One or two sentences.

    Examples:
        >>> describe("E")
        'Puts a few worked examples before each prompt. It changes no weight.'
        >>> describe("F-full+H").startswith("A stack. First: MEMIT")
        True
        >>> describe("unknown")
        'A setting that this page does not describe.'
    """
    if "+" in name:
        first, _, second = name.partition("+")
        return f"A stack. First: {describe(first)} Then, on what that leaves: {describe(second)}"
    rung = rung_of(name)
    return RUNGS[rung] if rung else "A setting that this page does not describe."


def rungs_in(names: list[str]) -> list[tuple[str, str]]:
    """Each rung that ``names`` use, in the order of :data:`RUNGS`, with its words.

    Args:
        names: Setting names, some of them stacks.

    Returns:
        ``(rung, description)`` pairs.

    Examples:
        >>> [r for r, _ in rungs_in(["B-r1-mu1", "F-full+H", "E"])]
        ['B', 'E', 'F', 'H']
    """
    used = {rung_of(part) for name in names for part in name.split("+")}
    return [(rung, text) for rung, text in RUNGS.items() if rung in used]
