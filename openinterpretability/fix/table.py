"""Arm H: a written side table after one block, with no gradients (#13278, #5220 §3).

The table is GRACE's codebook (``docs/literature/aging-with-grace.md``). It has one key and one
value for each fit prompt:

- the key is the residual stream after block ``layer`` at the prompt's last position;
- the value is the change of that block's MLP output that makes the prompt answer right. It is
  the target that MEMIT's step finds (``closed_form.target_deltas``).

A position whose state has a cosine above the radius with a key gets that key's value. The
radius is the smallest one that keeps hits on keys rare. At most
:data:`~openinterpretability.fix.gated.FALSE_OPEN` of the right copies hit a key, and the
same share of the corpus tokens. #5233 found no gate inside the
network, so the radius is the only gate. The maintainer chose on 2026-12-14 to build the arm
anyway. The fit is one ``table`` op of the patch format.
"""

from __future__ import annotations

import torch

from openinterpretability.fix.family import Family, Fit, Layout


def best_cosine(states: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Each state's highest cosine with any key.

    Args:
        states: ``[n, d]``.
        keys: ``[k, d]``.

    Returns:
        ``[n]``.

    Examples:
        >>> best_cosine(torch.tensor([[1.0, 0.0], [1.0, 1.0]]), torch.tensor([[2.0, 0.0]]))
        tensor([1.0000, 0.7071])
    """
    a = torch.nn.functional.normalize(states.float(), dim=-1)
    b = torch.nn.functional.normalize(keys.float().to(a.device), dim=-1)
    return (a @ b.t()).max(dim=-1).values


def radius_for(keys: torch.Tensor, right: torch.Tensor, corpus: torch.Tensor) -> float:
    """The radius that lets at most the gate's share of right copies and corpus tokens hit.

    Args:
        keys: The table's keys.
        right: Right-copy states.
        corpus: Corpus token states.

    Returns:
        The higher of the two groups' cuts on their best cosines.

    Examples:
        >>> keys = torch.tensor([[1.0, 0.0]])
        >>> right = torch.tensor([[1.0, 0.1], [0.0, 1.0]])
        >>> corpus = torch.tensor([[0.0, 1.0]] * 3)
        >>> round(radius_for(keys, right, corpus), 4)
        0.995
    """
    from openinterpretability.fix.gated import cut

    return max(cut(best_cosine(right, keys)), cut(best_cosine(corpus, keys)))


def fit_table(runner, family: Family, layout: Layout, windows: torch.Tensor) -> Fit:
    """Fit arm H at B's middle layer: the fit prompts' keys and values, and the radius.

    Args:
        runner: The base model's runner.
        family: The family. Its train prompts give the entries, and its retain prompts are
            the right copies that set the radius.
        layout: Where the arms act. The table follows the middle fact layer, as F does.
        windows: Corpus windows. Their first tokens are the corpus negatives.

    Returns:
        The fit, with one ``(target, keys, values, radius)`` op and ``kind="table"``.
    """
    from openinterpretability.fix.closed_form import target_deltas
    from openinterpretability.fix.gated import CORPUS_NEGATIVES, last_states, window_states

    model, tokenizer = runner.model, runner.tokenizer
    layer = layout.fact_layers[len(layout.fact_layers) // 2]
    hook = f"blocks.{layer}.hook_resid_post"
    keys = last_states(model, tokenizer, [i.prompt for i in family.train], hook)
    values = target_deltas(model, tokenizer, family.train, layer).t().float()
    right = last_states(model, tokenizer, [i.prompt for i in family.retain], hook)
    radius = radius_for(keys, right, window_states(model, windows, hook, CORPUS_NEGATIVES))
    return Fit("H", {"layer": layer, "radius": round(radius, 6), "entries": len(keys)},
               [(hook, keys.cpu(), values.cpu(), radius)], kind="table")  # fmt: skip
