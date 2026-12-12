"""The measures of one fix: its generality on unseen failures, and its interference.

Generality pools the original wording's held-out failures and the unseen fold's failures.
Interference is the token KL(base ‖ fixed) on corpus windows. E changes no weight, so its
interference is the KL between each window read with and without its prefix.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from openinterpretability.fix.family import Family, token
from openinterpretability.fix.wordings import unseen

if TYPE_CHECKING:
    from openinterpretability.fix.plan import Context

KL_BATCH = 4  # corpus windows in each forward pass of the text change


@torch.no_grad()
def text_change(model, windows: torch.Tensor, ops, batch: int = KL_BATCH) -> float:
    """The mean token KL(base ‖ patched) on ``windows``, with the patch ``ops``.

    Args:
        model: The base model.
        windows: The corpus windows, ``[n, length]``.
        ops: The patch's replayed ops, or None for no patch.
        batch: Windows in each forward pass.

    Returns:
        The KL. 0 when ``ops`` is None.
    """
    from openinterpretability.patches.apply import applied

    if ops is None:
        return 0.0
    total = 0.0
    for i in range(0, len(windows), batch):
        x = windows[i : i + batch]
        base = torch.log_softmax(model(x).logits.float(), -1)
        with applied(model, ops):
            logp = torch.log_softmax(model(x).logits.float(), -1)
        total += float((base.exp() * (base - logp)).sum(-1).mean()) * len(x)
    return total / len(windows)


def share_right(model, tokenizer, rows: list[dict], prefix: str = "") -> float:
    """The share of ``rows`` whose top token is the right unit.

    Args:
        model: The model, with any patch applied.
        tokenizer: Its tokenizer.
        rows: The prompts.
        prefix: Text put before each prompt, for E.

    Returns:
        The share, or 0.0 for no rows.

    Examples:
        >>> share_right(None, None, [])
        0.0
    """
    from openinterpretability.fix.family import top_tokens

    if not rows:
        return 0.0
    got = top_tokens(model, tokenizer, [prefix + r["prompt"] for r in rows])
    return sum(t == token(tokenizer, r["right"]) for t, r in zip(got, rows, strict=True)) / len(
        rows
    )


@torch.no_grad()
def prefix_change(model, tokenizer, windows: torch.Tensor, prefix: str,
                  batch: int = KL_BATCH) -> float:  # fmt: skip
    """E's text change: the mean token KL(no prefix ‖ prefix) on the windows' own positions.

    E changes no weight. Its cost on ordinary text is that every input starts with the
    prefix, so this reads each window with and without it.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        windows: The corpus windows, ``[n, length]``.
        prefix: E's prefix.
        batch: Windows in each forward pass.

    Returns:
        The KL.
    """
    ids = torch.tensor(tokenizer.encode(prefix, add_special_tokens=False), device=windows.device)
    total = 0.0
    for i in range(0, len(windows), batch):
        x = windows[i : i + batch]
        base = torch.log_softmax(model(x).logits.float(), -1)
        with_prefix = torch.cat([ids.expand(len(x), -1), x], 1)
        logp = torch.log_softmax(model(with_prefix).logits.float()[:, len(ids) :], -1)
        total += float((base.exp() * (base - logp)).sum(-1).mean()) * len(x)
    return total / len(windows)


def measure(ctx: Context, fam: Family, fold: int, ops, prefix: str) -> dict:
    """The measures of one fit: generality, interference, and their parts.

    Args:
        ctx: The plan.
        fam: The family that the fit trained on.
        fold: The fold that it trained on. The other fold is unseen.
        ops: The fit's patch, or None for E.
        prefix: E's prefix, or empty.

    Returns:
        The measures, as part of the fit's row.
    """
    from openinterpretability.fix.family import top_tokens
    from openinterpretability.patches.apply import applied

    model, tokenizer, w = ctx.runner.model, ctx.runner.tokenizer, ctx.wordings
    wrong_h, right_h = unseen(w, ["original"])
    wrong_u, right_u = unseen(w, ctx.folds[1 - fold])
    # E reads every prompt with its prefix. The others read it with the patch applied.
    with applied(model, ops or []):
        heldout = share_right(model, tokenizer, wrong_h, prefix)
        kept = share_right(model, tokenizer, right_h, prefix)
        wordings = share_right(model, tokenizer, wrong_u, prefix)
        kept_u = share_right(model, tokenizer, right_u, prefix)
        got = top_tokens(model, tokenizer, [prefix + i.prompt for i in fam.train])
        fitted = sum(t == token(tokenizer, i.right) for t, i in zip(got, fam.train, strict=True))
    change = (prefix_change(model, tokenizer, ctx.test, prefix) if ops is None
              else text_change(model, ctx.test, ops))  # fmt: skip
    return {"generality": pooled(heldout, len(wrong_h), wordings, len(wrong_u)),
            "interference": change, "heldout": heldout, "heldout_right_kept": kept,
            "unseen_wordings": wordings, "unseen_right_kept": kept_u,
            "fitted": fitted / len(fam.train), "n_fit": len(fam.train),
            "n_retain": len(fam.retain), "n_heldout": len(wrong_h),
            "n_unseen": len(wrong_u)}  # fmt: skip


def pooled(heldout: float, n_heldout: int, wordings: float, n_wordings: int) -> float:
    """The share of all unseen failures fixed, from the two parts' shares and counts.

    Args:
        heldout: The share of the original wording's held-out failures fixed.
        n_heldout: Their count.
        wordings: The share of the unseen fold's failures fixed.
        n_wordings: Their count.

    Returns:
        The pooled share.

    Examples:
        >>> pooled(1.0, 100, 0.5, 300)
        0.625
    """
    return (heldout * n_heldout + wordings * n_wordings) / (n_heldout + n_wordings)
