"""Behaviour: what a change does to the model's predictions (#5230).

Damage in the parts the registry doesn't explain shows here. Two measures, each on both
sides of a comparison:

- :func:`token_kl`: the mean, over every token of a corpus sample, of KL(first ‖ second)
  between the two sides' next-token distributions.
- :func:`answer_probabilities`: the probability of each explained prompt's answer, from the
  explanation records in ``wiki/explanations/``.
"""

from __future__ import annotations

from pathlib import Path

import torch


@torch.no_grad()
def _log_probs(side, batch: torch.Tensor) -> torch.Tensor:
    """Next-token log-probabilities for ``batch`` on ``side``, on the CPU.

    Args:
        side: The model state (:mod:`.floors`) to run the batch through.
        batch: Token ids of shape ``[batch, tokens]`` to score.
    """
    with side.entered() as runner:
        logits = runner.model(input_ids=batch.to(runner.device)).logits
    return torch.log_softmax(logits.float(), dim=-1).cpu()


def token_kl(first, second, batches: list[torch.Tensor]) -> float:
    """The mean token-level KL(first ‖ second), in nats, first tokens left out.

    Args:
        first: The reference model state (:mod:`.floors`) that gives the ``p`` distribution.
        second: The compared model state (:mod:`.floors`) that gives the ``q`` distribution.
        batches: Token-id tensors of shape ``[batch, tokens]`` from the corpus sample.

    Returns:
        Mean per-token KL divergence in nats across all scored positions.
    """
    total, count = 0.0, 0
    for batch in batches:
        p, q = _log_probs(first, batch)[:, 1:], _log_probs(second, batch)[:, 1:]
        total += float((p.exp() * (p - q)).sum(-1).sum())
        count += p.shape[0] * p.shape[1]
    return total / max(count, 1)


def _open_mask(value: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Where a gate's output is above one half, as a mask of ``shape``, first tokens left out.

    Args:
        value: A gate's scalar or per-token output tensor from one forward pass.
        shape: The target ``[batch, tokens - 1]`` boolean mask shape.
    """
    if value.dim() == 0:
        return torch.full(shape, bool(value > 0.5))
    return (value.expand(shape[0], -1)[:, 1:] > 0.5).expand(shape)


@torch.no_grad()
def gated_kl(base, changed, batches: list[torch.Tensor]) -> dict[str, dict]:
    """Local scope: for each gate, the KL on tokens where it opens and where it stays shut.

    A gate is open on a token when its output is above one half there.

    Args:
        base: The unchanged reference side (:mod:`.floors`).
        changed: The gated side (:mod:`.floors`) whose gate outputs are observed.
        batches: Token-id tensors of shape ``[batch, tokens]`` from the corpus sample.

    Returns:
        Mapping from gate reference to open KL, shut KL and open token share.
    """
    sums: dict[str, list[float]] = {}  # open KL, shut KL, open tokens, shut tokens
    for batch in batches:
        p = _log_probs(base, batch)[:, 1:]
        seen: list = []
        with changed.entered(observe=seen) as runner:
            logits = runner.model(input_ids=batch.to(runner.device)).logits
        q = torch.log_softmax(logits.float(), dim=-1).cpu()[:, 1:]
        kl = (p.exp() * (p - q)).sum(-1)
        for ref, value in (seen[-1] if seen else {}).items():
            mask = _open_mask(value, kl.shape)
            s = sums.setdefault(ref, [0.0, 0.0, 0, 0])
            s[0] += float(kl[mask].sum())
            s[1] += float(kl[~mask].sum())
            s[2] += int(mask.sum())
            s[3] += int((~mask).sum())
    return {ref: {"open_kl": s[0] / max(s[2], 1), "shut_kl": s[1] / max(s[3], 1),
                  "open_share": s[2] / max(s[2] + s[3], 1)} for ref, s in sums.items()}  # fmt: skip


def explained_prompts(wiki_dir: Path, model: str) -> list[dict]:
    """Each explained prompt of ``model``: its prompt, position and answer token id.

    Args:
        wiki_dir: The registry wiki root that holds ``explanations/``.
        model: The model name to filter explanation records by.

    Returns:
        Unique prompt dicts for ``model``, each with prompt, position, answer and token id.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     explained_prompts(Path(d), "openai-community/gpt2")
        []
    """
    from openinterpretability.core.records.explanation_records import load_all

    out, seen = [], set()
    for records in load_all(Path(wiki_dir)).values():
        for _, record in records:
            key = (record.prompt, record.position)
            if record.model_name != model or key in seen:
                continue
            seen.add(key)
            token = record.inputs.token_id if record.inputs else None
            out.append({"prompt": record.prompt, "position": record.position,
                        "answer": record.answer, "token_id": token})  # fmt: skip
    return out


@torch.no_grad()
def answer_probabilities(side, prompts: list[dict]) -> list[float | None]:
    """The probability of each prompt's answer token on ``side``; None when it has no id.

    Args:
        side: The model state (:mod:`.floors`) to evaluate each prompt on.
        prompts: Prompt dicts from :func:`explained_prompts`, each with text, position and id.

    Returns:
        Answer token probability per prompt rounded to six decimal places, or ``None``.
    """
    out: list[float | None] = []
    with side.entered() as runner:
        for p in prompts:
            if p["token_id"] is None:
                out.append(None)
                continue
            ids = torch.tensor([runner.tokenizer.encode(p["prompt"])], device=runner.device)
            logits = runner.model(input_ids=ids).logits[0, p["position"]].float()
            out.append(round(float(torch.softmax(logits, -1)[p["token_id"]]), 6))
    return out
