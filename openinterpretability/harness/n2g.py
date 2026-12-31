"""Build a unit's N2G patterns from its top examples, with the model.

For each top example, as in Foote et al. (2023), without the BERT augmentation step:

1. **Measure.** Run the example's text on its own and find its peak token.
2. **Prune.** Keep the shortest context that ends at the peak token and holds at least
   :data:`~openinterpretability.scans.n2g.PRUNE_KEEP` of the peak activation. A context has at
   most :data:`~openinterpretability.scans.n2g.MAX_CONTEXT` tokens. When none of them holds that
   share, the longest one is kept.
3. **Saliency.** Replace each earlier token of the pruned context with the pad token, one
   at a time. A token's importance is the share of the activation that this removes.
4. **Pattern.** :func:`~openinterpretability.scans.n2g.pattern_from`.

Only the top examples are read, never the held-out windows that the patterns are scored on.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.units import Unit
from openinterpretability.scans.n2g import MAX_CONTEXT, PRUNE_KEEP, Graph, Pattern, pattern_from


def examples_sha256(texts: Sequence[str]) -> str:
    """The hash that names a graph's top examples, so a cached graph matches its record.

    Args:
        texts: The top examples' texts, in the record's order.

    Returns:
        The SHA-256 hex digest of the texts as a JSON list.

    >>> examples_sha256(["a"])[:12]
    '0eb5b8d6f81b'
    """
    return hashlib.sha256(json.dumps(list(texts)).encode()).hexdigest()


def _pad_id(runner: NeuronHookRunner) -> int:
    """The token that masks a token: the pad token, else the end-of-text token, else 0.

    Args:
        runner: The model runner, whose tokenizer names the tokens.

    Returns:
        The token id.
    """
    tok = runner.tokenizer
    for name in ("pad_token_id", "eos_token_id"):
        value = getattr(tok, name, None)
        if isinstance(value, int):
            return value
    return 0


@torch.no_grad()
def _last_strengths(runner: NeuronHookRunner, unit: Unit, rows: Sequence[list[int]],
                    batch_size: int = 32) -> list[float]:  # fmt: skip
    """The unit's strength at the last token of each row of token ids.

    The rows are right-padded, so the padding cannot change a real token's strength.

    Args:
        runner: The model runner.
        unit: The unit to measure.
        rows: Token ids, one list per text.
        batch_size: How many rows go through the model at once.

    Returns:
        One strength per row.
    """
    out = []
    for first in range(0, len(rows), batch_size):
        batch = rows[first : first + batch_size]
        width = max(map(len, batch))
        ids = torch.tensor([r + [0] * (width - len(r)) for r in batch])
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in batch])
        inputs = runner.encode({"input_ids": ids, "attention_mask": mask})
        strengths = unit.strengths(runner, inputs).float().cpu()
        out += [float(strengths[n, len(r) - 1]) for n, r in enumerate(batch)]
    return out


@torch.no_grad()
def example_pattern(runner: NeuronHookRunner, unit: Unit, text: str) -> Pattern | None:
    """The pattern of one top example.

    Args:
        runner: The model runner.
        unit: The unit to measure.
        text: The top example's text, run on its own.

    Returns:
        The pattern, or ``None`` when the text has no measured token or the unit is not
        active on it.
    """
    ids = runner.tokenizer.encode(text, add_special_tokens=False)
    start = int(unit.skip_first)
    if len(ids) <= start:
        return None
    full = unit.strengths(runner, runner.encode(torch.tensor([ids])))[0].float().cpu()
    peak = start + int(full[start:].argmax())
    top = float(full[peak])
    if top <= 0:
        return None
    # Prune: each suffix that ends at the peak, shortest first. A unit with a first-token
    # floor is not measured at a text's first token, so its shortest context has 2 tokens.
    first = max(0, peak + 1 - MAX_CONTEXT)
    suffixes = [ids[s : peak + 1] for s in range(peak - start, first - 1, -1)]
    kept = _last_strengths(runner, unit, suffixes)
    n = next((i for i, a in enumerate(kept) if a >= PRUNE_KEEP * top), len(suffixes) - 1)
    context, value = suffixes[n], kept[n]
    # Saliency: mask each token before the peak token, one at a time.
    pad = _pad_id(runner)
    masked = [context[:k] + [pad] + context[k + 1 :] for k in range(len(context) - 1)]
    drops = _last_strengths(runner, unit, masked) if masked else []
    importance = [max(0.0, (value - a) / value) if value > 0 else 0.0 for a in drops] + [1.0]
    tokens = [runner.tokenizer.decode([i]) for i in context]
    return pattern_from(tokens, importance, value)


def build_graph(runner: NeuronHookRunner, unit: Unit, slug: str, texts: Sequence[str]) -> Graph:
    """The unit's graph from its top examples' texts.

    An identical pattern from two examples is kept once, with the higher activation.

    Args:
        runner: The model runner.
        unit: The unit to measure.
        slug: The unit's slug, stored in the graph.
        texts: The top examples' texts.

    Returns:
        The graph.
    """
    best: dict[tuple, Pattern] = {}
    for text in texts:
        pattern = example_pattern(runner, unit, text)
        if pattern is None:
            continue
        key = tuple(pattern.tokens)
        # A tie keeps the first pattern. ">=" would keep an equal one, so its mutant is equivalent.
        if key not in best or pattern.activation > best[key].activation:  # pragma: no mutate
            best[key] = pattern
    return Graph(slug=slug, examples_sha256=examples_sha256(texts), patterns=list(best.values()))
