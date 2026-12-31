"""Statistics for ``explanation_transfer_roles.py``: token strings, correlations, summaries.

These functions need no model. They compare two poles' per-token vectors over the token
strings that both vocabularies have, and summarise the matched poles against their controls.
"""

from __future__ import annotations

import statistics

from openinterpretability.scans.baseline import sign_test

TOP = 5  # token strings per pole in each row, for the paper's examples


def vocab_strings(decode, size: int) -> list[str | None]:
    """The decoded string of each token id, or ``None`` where it cannot be compared.

    A token cannot be compared in three cases. Its string is empty. Its string holds the
    replacement character, which shows a part of a multi-byte character. Or an earlier id
    has the same string.

    Args:
        decode: Function from a list of token ids to text, such as ``tokenizer.decode``.
        size: The number of token ids.

    Examples:
        >>> table = {0: "a", 1: "", 2: "\\ufffd", 3: "a", 4: " b"}
        >>> vocab_strings(lambda ids: table[ids[0]], 5)
        ['a', None, None, None, ' b']
    """
    seen, strings = set(), []
    for i in range(size):
        text = decode([i])
        if not text or "�" in text or text in seen:
            strings.append(None)
        else:
            seen.add(text)
            strings.append(text)
    return strings


def shared_index(first: list[str | None], second: list[str | None]) -> tuple[list[int], list[int]]:
    """The token ids of the strings that both vocabularies have, in the same order.

    Args:
        first: Strings of the first vocabulary, from :func:`vocab_strings`.
        second: Strings of the second vocabulary.

    Examples:
        >>> shared_index(["a", None, " b", "c"], [" b", "a", "d"])
        ([0, 2], [1, 0])
    """
    where = {text: i for i, text in enumerate(second) if text is not None}
    ids = [(i, where[text]) for i, text in enumerate(first) if text in where]
    return [i for i, _ in ids], [j for _, j in ids]


def pearson(x, y) -> float:
    """Pearson's r of two 1-D tensors, or 0.0 when either is constant.

    Args:
        x: First tensor.
        y: Second tensor of the same length.

    Examples:
        >>> import torch
        >>> pearson(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([2.0, 4.0, 7.0]))
        0.9934
        >>> pearson(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 3.0]))
        0.0
    """
    x, y = x.double() - x.double().mean(), y.double() - y.double().mean()
    norm = float(x.norm() * y.norm())
    return round(float(x @ y) / norm, 4) if norm > 0 else 0.0


def spearman(x, y) -> float:
    """Spearman's rho of two 1-D tensors: Pearson's r of their ranks.

    Args:
        x: First tensor.
        y: Second tensor of the same length.

    Examples:
        >>> import torch
        >>> spearman(torch.tensor([1.0, 5.0, 3.0]), torch.tensor([10.0, 30.0, 20.0]))
        1.0
    """
    return pearson(x.argsort().argsort(), y.argsort().argsort())


def percentile(value: float, control: list[float]) -> float | None:
    """The share of ``control`` values below ``value``, or ``None`` with no control.

    Args:
        value: The matched pole's measure.
        control: The same measure for the random poles.

    Examples:
        >>> percentile(0.5, [0.1, 0.2, 0.6, 0.9])
        0.5
        >>> percentile(0.5, []) is None
        True
    """
    return round(sum(c < value for c in control) / len(control), 4) if control else None


def top_strings(scores, strings: list[str | None], k: int = TOP) -> list[str]:
    """The ``k`` comparable token strings with the highest scores.

    Args:
        scores: One score per token id.
        strings: Strings of the vocabulary, from :func:`vocab_strings`.
        k: The number of strings.

    Examples:
        >>> import torch
        >>> top_strings(torch.tensor([0.1, 0.9, 0.5, 0.7]), ["a", None, "c", "d"], k=2)
        ['d', 'c']
    """
    found = []
    for i in scores[: len(strings)].argsort(descending=True).tolist():
        if strings[i] is not None:
            found.append(strings[i])
            if len(found) == k:
                break
    return found


def summary(rows: list[dict], measure: str) -> dict:
    """The matched poles against their controls, for one measure, over ``rows``.

    Args:
        rows: Output rows of pairs, each with ``<measure>``, ``<measure>_control_median``
            and ``<measure>_percentile``.
        measure: ``direct`` or ``ablation``.
    """
    used = [r for r in rows if r[f"{measure}_percentile"] is not None]
    gaps = [r[measure] - r[f"{measure}_control_median"] for r in used]
    return {
        "measure": measure, "pairs": len(used),
        "median_matched": round(statistics.median(r[measure] for r in used), 4),
        "median_control": round(statistics.median(r[f"{measure}_control_median"] for r in used), 4),
        "above_control_median": sum(g > 0 for g in gaps),
        "above_95th_percentile": sum(r[f"{measure}_percentile"] >= 0.95 for r in used),
        "sign_test_p": sign_test(gaps),
    }  # fmt: skip


def summary_rows(rows: list[dict]) -> list[dict]:
    """One summary row per measure and tokenizer group (``all``, ``same``, ``cross``).

    Args:
        rows: Output rows of pairs.
    """
    out = []
    for measure in ("direct", "ablation"):
        for group in ("all", "same", "cross"):
            part = [r for r in rows if group in ("all", r["tokenizer"])]
            if any(r[f"{measure}_percentile"] is not None for r in part):
                out.append({"kind": "summary", "tokenizer": group, **summary(part, measure)})
    return out
