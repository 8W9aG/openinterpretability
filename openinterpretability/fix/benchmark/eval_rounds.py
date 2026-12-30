"""Whole-answer training and cumulative evaluation rounds."""

from __future__ import annotations

import torch

from openinterpretability.capability.run import encode
from openinterpretability.fix.family import last_logits
from openinterpretability.fix.measures import text_change
from openinterpretability.patches.apply import applied
from openinterpretability.patches.history import replay
from openinterpretability.patches.schema import Patch


def answer_loss(model, tokenizer, items, retain, lam):
    """Fit the total negative log likelihood of each complete answer.

    Args:
        model: Model with the current adapters.
        tokenizer: Matching tokenizer.
        items: Training examples.
        retain: Prompts and their reference log probabilities, or None.
        lam: Weight for retaining the original predictions.

    Returns:
        Mean answer loss plus the retention penalty.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.fix.family import Item
        >>> model = torch.nn.Linear(1, 1)
        >>> model.forward = lambda ids: SimpleNamespace(logits=torch.zeros(1, 3, 2))
        >>> tok = SimpleNamespace(encode=lambda text, add_special_tokens: [0] * len(text))
        >>> round(answer_loss(model, tok, [Item("a", "b\\n", "")], None, 0).item(), 4)
        1.3863
    """
    losses = []
    for item in items:
        tokens, count = encode(tokenizer, item.prompt, item.right)
        ids = torch.tensor([tokens], device=next(model.parameters()).device)
        scores = model(ids).logits[0, -count - 1 : -1].float()
        losses.append(torch.nn.functional.cross_entropy(scores, ids[0, -count:], reduction="sum"))
    loss = torch.stack(losses).mean()
    if retain is not None:
        prompts, base = retain
        fixed = last_logits(model, tokenizer, prompts).log_softmax(-1)
        loss = loss + lam * (base.exp() * (base - fixed)).sum(-1).mean()
    return loss


def _stack(store, parent, tip):
    """Append the entire round, including repeated identical edits, to its parent.

    Args:
        store: Local patch records.
        parent: Previous cumulative tip.
        tip: Independent delta for this round.
    """
    ops = [
        op.model_copy(update={"op_id": str(i)}) for i, (_, op) in enumerate(replay(tip, store.get))
    ]
    patch = Patch(base=store.get(tip).base, parents=[parent], ops=ops).sealed()
    store.write(patch, sign=False)
    return patch.id


def advance(states, windows, run, index, runner, base, store, items, wrong, retain, *args):
    """Fit and score deltas on the previous merged model, then measure from the base.

    Args:
        states: Earlier rounds in order.
        windows: Corpus tokens for KL or None for the default prose.
        run: Fit and score one round.
        index: Round number.
        runner: Model and tokenizer.
        base: Base revision.
        store: Patch records.
        items: All questions.
        wrong: Remaining failures.
        retain: Initially correct questions.
        *args: Scorer and fitting parameters.

    Returns:
        Round state with cumulative patch IDs and measurements.

    Examples:
        >>> from types import SimpleNamespace as NS
        >>> from unittest.mock import patch
        >>> state = NS(matrix={"merged": {"a": True}}, row={}, merged_id="m", joint_id="j")
        >>> runner = NS(model=None)
        >>> with patch(__name__ + ".applied"), patch(__name__ + ".replay", return_value=None):
        ...     saved = advance([], [], lambda *args: state, 0, runner, "b", NS(get=None),
        ...                     [], [], [NS(item_id="a")])
        >>> saved.row["retained"]
        ['a']
    """
    model = runner.model
    # Install the parent only during fitting and scoring. KL compares full replay with base.
    parent = states[-1].merged_id if states else None
    with applied(model, replay(parent, store.get) if parent else []):
        state = run(index, runner, base, store, items, wrong, retain, *args)
    if parent:
        state.merged_id = _stack(store, parent, state.merged_id)
        state.joint_id = _stack(store, parent, state.joint_id)
    if windows is None:
        prose = "The rain stopped before noon. We walked home."
        ids = runner.tokenizer.encode(prose, add_special_tokens=False)
        windows = torch.tensor([ids], device=next(model.parameters()).device)
    kept = state.matrix["merged"]
    state.row.update(
        merged_patch=state.merged_id,
        joint_patch=state.joint_id,
        retained=[i.item_id for i in retain if kept[i.item_id]],
        broken=[i.item_id for i in retain if not kept[i.item_id]],
        corpus_kl=text_change(model, windows, replay(state.merged_id, store.get)),
    )
    return state


def select_best(states, store):
    """Keep the most correct answers, breaking ties by lower corpus KL.

    Args:
        states: Completed rounds.
        store: Branches to point at the selected patches.

    Returns:
        Best round, or None when no round ran.

    Examples:
        >>> select_best([], None) is None
        True
    """
    if not states:
        return None
    best = min(states, key=lambda s: (len(s.remaining), s.row["corpus_kl"]))
    store.move("merged", best.merged_id)
    store.move("joint", best.joint_id)
    return best
