"""The data of a fix plan: a family's prompts in each wording, its splits and its folds.

The family file (``docs/analyses/copy-family.jsonl``) gives the train and retain splits by fact
pair. The wordings file (``docs/analyses/copy-family-wordings.jsonl``, #13180) gives the same
facts in the original wording and in 13 others.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch

from openinterpretability.fix.family import Family, Item

FOLD_SEED = 11  # the split of the wordings into folds (the #7007 pilot's seed)
TRAIN_WINDOW, TRAIN_DOC_TOKENS = 128, 2048  # the gentle term's windows, and tokens per document


@dataclass
class Wordings:
    """The family's prompts in each wording, and the family's splits by fact pair.

    Attributes:
        wrong: The wrong copies of each wording, in the order of the pairs.
        right: The right copies of each wording.
        train_pairs: The ``(first, second)`` subjects of the family's train prompts.
        retain_pairs: Those of its retain prompts.
        train: The family's train prompts, in its file's order.
    """

    wrong: dict[str, list[dict]]
    right: dict[str, list[dict]]
    train_pairs: set[tuple[str, str]]
    retain_pairs: set[tuple[str, str]]
    train: list[Item] = field(default_factory=list)


def pair(row: dict) -> tuple[str, str]:
    """The fact pair of a row: its two subjects.

    Args:
        row: A family or wordings row.

    Returns:
        ``(first, second)``.

    Examples:
        >>> pair({"first": "ant", "second": "year"})
        ('ant', 'year')
    """
    return row["first"], row["second"]


def item(row: dict) -> Item:
    """A row as an :class:`Item`.

    Args:
        row: A family or wordings row.

    Returns:
        The prompt with its right and copied units.

    Examples:
        >>> item({"prompt": "p", "right": " a", "copied": " b"})
        Item(prompt='p', right=' a', copied=' b')
    """
    return Item(row["prompt"], row["right"], row["copied"])


def read_wordings(family: Path, wordings: Path) -> Wordings:
    """The wordings file's prompts, with the family file's splits.

    Args:
        family: The family file, whose splits say which pairs are fitted and kept.
        wordings: The wordings file. It must hold the ``original`` wording.

    Returns:
        The prompts and splits.

    Raises:
        ValueError: The wordings file has no ``original`` wording.
    """
    rows = [json.loads(line) for line in family.read_text(encoding="utf-8").splitlines()]
    prompts = [r for r in rows if r.get("table") == "prompt"]
    out = Wordings({}, {}, {pair(r) for r in prompts if r["split"] == "train"},
                   {pair(r) for r in prompts if r["split"] == "retain"},
                   [item(r) for r in prompts if r["split"] == "train"])  # fmt: skip
    for line in wordings.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("table") != "wording":
            continue
        kind = out.wrong if row["kind"] == "wrong_copy" else out.right
        kind.setdefault(row["wording"], []).append(row)
    if "original" not in out.wrong:
        raise ValueError(f"{wordings} has no 'original' wording")
    for name in out.wrong.keys() - out.right.keys():
        out.right[name] = []
    return out


def folds(names: list[str], seed: int = FOLD_SEED) -> list[list[str]]:
    """The wordings other than ``original``, shuffled and split into two folds.

    Args:
        names: Every wording, in the file's order.
        seed: The seed of the shuffle.

    Returns:
        Two folds. The first has the extra wording when the count is odd.

    Examples:
        >>> folds(["original", "a", "b", "c"], seed=0)
        [['a', 'c'], ['b']]
    """
    other = [n for n in names if n != "original"]
    random.Random(seed).shuffle(other)
    half = (len(other) + 1) // 2
    return [other[:half], other[half:]]


def fit_family(w: Wordings, fold: list[str]) -> Family:
    """The family that one fold's fit trains on.

    The train prompts are the fold's wrong copies of the family's train pairs, then the
    family's own train prompts. The retain prompts are the right copies of the retain pairs,
    in the original wording and the fold.

    Args:
        w: The wordings.
        fold: The wordings of the fold.

    Returns:
        The family, with no held-out prompts.

    Examples:
        >>> row = {"first": "a", "second": "b", "prompt": "p", "right": " r", "copied": " c"}
        >>> right = {"original": [{**row, "prompt": "q"}], "x": []}
        >>> w = Wordings({"x": [row]}, right, {("a", "b")}, {("a", "b")},
        ...              [item({**row, "prompt": "t"})])
        >>> fam = fit_family(w, ["x"])
        >>> [i.prompt for i in fam.train], [i.prompt for i in fam.retain]
        (['p', 't'], ['q'])
    """
    train = [item(r) for n in fold for r in w.wrong[n] if pair(r) in w.train_pairs]
    seen = {i.prompt for i in train}
    train += [i for i in w.train if i.prompt not in seen]
    retain = [item(r) for n in ["original", *fold] for r in w.right[n]
              if pair(r) in w.retain_pairs]  # fmt: skip
    return Family(train, [], retain, [])


def unseen(w: Wordings, names: list[str]) -> tuple[list[dict], list[dict]]:
    """The wrong and right copies of ``names`` that no fit used.

    Args:
        w: The wordings.
        names: The wordings to read.

    Returns:
        The wrong copies off the train pairs, and the right copies off the retain pairs.

    Examples:
        >>> fit, new = {"first": "a", "second": "b"}, {"first": "c", "second": "d"}
        >>> w = Wordings({"x": [fit, new]}, {"x": [fit, new]}, {("a", "b")}, set())
        >>> wrong, right = unseen(w, ["x"])
        >>> [r["first"] for r in wrong], [r["first"] for r in right]
        (['c'], ['a', 'c'])
    """
    wrong = [r for n in names for r in w.wrong[n] if pair(r) not in w.train_pairs]
    right = [r for n in names for r in w.right[n] if pair(r) not in w.retain_pairs]
    return wrong, right


def train_windows(tokenizer, corpus: Path, device) -> torch.Tensor:
    """The gentle term's corpus windows: the second half of the corpus's documents.

    Each document gives windows of :data:`TRAIN_WINDOW` tokens from its first
    :data:`TRAIN_DOC_TOKENS` tokens. The first half of the documents is left for the text
    change's windows, as in the #7007 pilot.

    Args:
        tokenizer: The tokenizer.
        corpus: The JSONL corpus, one ``text`` field on each line.
        device: Where the windows go.

    Returns:
        The windows, ``[n, TRAIN_WINDOW]``.
    """
    docs = [json.loads(line)["text"] for line in corpus.read_text(encoding="utf-8").splitlines()]
    rows = []
    for text in docs[len(docs) // 2 :]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        end = min(len(ids), TRAIN_DOC_TOKENS) - TRAIN_WINDOW + 1
        rows += [ids[i : i + TRAIN_WINDOW] for i in range(0, end, TRAIN_WINDOW)]
    return torch.tensor(rows, device=device)
