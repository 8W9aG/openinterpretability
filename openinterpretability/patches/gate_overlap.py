"""The gate conflict check: gates of two parents that open together (issue #5298).

A gated op is silent where its gate is shut. So two gated branches seldom disturb each other,
unless their gates open at the same positions. This check runs a merge on sample texts and
finds such pairs. As a footprint conflict does, a pair goes in the merge's message and does
not block the merge: the merge's own evidence decides.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import torch
from torch import nn

from openinterpretability.patches.apply import applied
from openinterpretability.patches.history import Lookup, ancestors, replay
from openinterpretability.patches.schema import Patch

OVERLAP = 0.1  # the share of the rarer gate's open positions above which a pair is reported
OPEN = 0.5  # a gate's output above which a position counts as open


def _gates(tip: str, common: set[str], lookup: Lookup) -> set[str]:
    """The gates that the ops of ``tip`` use, for its ops outside the common history.

    Args:
        tip: The patch to replay.
        common: The ids of the patches that both sides hold.
        lookup: Callback that loads a patch record by id.
    """
    found = set()
    for r, op in replay(tip, lookup):
        owner = r.partition(":")[0]  # pragma: no mutate, equivalent: one colon in a ref
        if op.gate is not None and owner not in common:
            found.add(op.gate)
    return found


def gate_pairs(parents: Sequence[str], lookup: Lookup) -> list[tuple[str, str]]:
    """Each pair of gates that ops on two different sides of a merge use.

    One gate that both sides use makes a pair with itself.

    Args:
        parents: The merge's parent patch ids.
        lookup: Callback that loads a patch record by id.

    Returns:
        Sorted pairs of full gate refs, each pair once.

    Examples:
        >>> a = Patch(base="m@r").sealed()
        >>> gate_pairs([a.id, a.id], {a.id: a}.__getitem__)
        []
    """
    pairs = set()
    for left, right in combinations(parents, 2):
        common = ({p.id for p in ancestors(left, lookup)}
                  & {p.id for p in ancestors(right, lookup)})  # fmt: skip
        a, b = _gates(left, common, lookup), _gates(right, common, lookup)
        pairs |= {(min(x, y), max(x, y)) for x in a for y in b}
    return sorted(pairs)


@torch.no_grad()
def gate_overlaps(model: nn.Module, merged: Patch, lookup: Lookup, texts: Sequence[torch.Tensor],
                  threshold: float = OVERLAP, root: Path | None = None) -> list[dict]:  # fmt: skip
    """The pairs of gates, from two parents of ``merged``, that open together.

    Args:
        model: The base model.
        merged: The merge patch. Its ops run, so each gate sees the merged model's states.
        lookup: Callback that loads the merge's ancestors by id.
        texts: The token ids of each sample text, ``[positions]``.
        threshold: The share of the rarer gate's open positions above which a pair is
            reported.
        root: Tensor store directory, or None for the default store.

    Returns:
        One dict for each reported pair: ``gates`` (the two refs), ``open`` (the open
        positions of each), ``together`` (the positions where both open) and ``positions``
        (all the positions that ran).

    Examples:
        >>> a, b = (Patch(base="m@r", message={"n": n}).sealed() for n in (1, 2))
        >>> merged = Patch(base="m@r", parents=[a.id, b.id]).sealed()
        >>> gate_overlaps(nn.Identity(), merged, {a.id: a, b.id: b}.__getitem__, [])  # no gates
        []
    """
    pairs = gate_pairs(merged.parents, lookup)
    if not pairs:
        return []
    ops = replay(merged.id, lambda i: merged if i == merged.id else lookup(i))
    names = sorted({name for pair in pairs for name in pair})
    found: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    for ids in texts:
        seen: list[dict[str, torch.Tensor]] = []
        with applied(model, ops, root=root, observe=seen):
            model(input_ids=ids[None].to(model.device))
        for name in names:
            # A gate whose ops the merge drops has no output, so it is shut everywhere.
            value = seen[-1].get(name, torch.tensor(0.0))
            found[name].append((value > OPEN).expand(1, len(ids)).flatten())
    opened = {name: torch.cat(parts) for name, parts in found.items()}
    out = []
    for a, b in pairs:
        counts = [int(opened[a].sum()), int(opened[b].sum())]
        together = int((opened[a] & opened[b]).sum())
        if together > threshold * min(counts):
            out.append({"gates": [a, b], "open": counts, "together": together,
                        "positions": len(opened[a])})  # fmt: skip
    return out
