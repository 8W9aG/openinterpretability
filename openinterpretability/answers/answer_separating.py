"""Corrupted prompts that separate an answer claim's route from a named rival (#15122).

A corrupted prompt can leave a rival route alive: the claim and the rival can predict the
same new answer on it. So the reviewer names the strongest rival. It marks at least one
corrupted prompt on which the two predict different answers
(:class:`~openinterpretability.core.records.answer_records.SeparatingPrompt`). It is the third
criterion for a prompt pair in lecture 9 of CS 221M
(``docs/literature/cs221m-mechanistic-interpretability.md``).

:func:`check` finds a badly formed entry before any measure. :func:`read` patches the route
from each marked prompt, and records how far both predicted answers move. The reviewer can't
run the model, so :func:`read` also records if the model gives the claim's answer on the
prompt itself. Answer rule 1.3 gates these numbers
(:func:`~openinterpretability.core.analysis.answer_rules.separation`, #15476).
"""

from __future__ import annotations

import torch

from openinterpretability.core.records.answer_records import (
    AnswerClaim,
    AnswerProbes,
    SeparatingReading,
    parse_unit,
)


def check(tokenizer, claim: AnswerClaim, probes: AnswerProbes) -> list[str]:
    """What is wrong with the reviewer's separating prompts, before any measure.

    Args:
        tokenizer: Model tokenizer used to check that each predicted answer is one token.
        claim: Proposer's answer claim, with the original answer.
        probes: Reviewer's probe set, with ``corrupted`` and ``separating``.

    Returns:
        One message for each problem.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> tokenizer = N(encode=lambda text, add_special_tokens: text.split())
        >>> entry = N(prompt="6 + 1 =", claim_answer="7", rival_answer="7")
        >>> probes = N(corrupted=["6 + 1 ="], separating=[entry])
        >>> check(tokenizer, N(answer="5"), probes)
        ["the claim and the rival predict the same answer '7' on '6 + 1 ='"]
    """
    problems = []
    for s in probes.separating:
        if s.prompt not in probes.corrupted:
            problems.append(f"the separating prompt {s.prompt!r} is not in `corrupted`")
        for answer in (s.claim_answer, s.rival_answer):
            count = len(tokenizer.encode(answer, add_special_tokens=False))
            if count != 1:
                problems.append(f"the predicted answer {answer!r} is {count} tokens, not one")
        if s.claim_answer == s.rival_answer:
            problems.append(f"the claim and the rival predict the same answer "
                            f"{s.claim_answer!r} on {s.prompt!r}")  # fmt: skip
        if s.claim_answer == claim.answer:
            problems.append(f"the claim predicts the original answer {claim.answer!r} on "
                            f"{s.prompt!r}, so the prompt is not a corrupted one")  # fmt: skip
    return problems


@torch.no_grad()
def _log_probs(runner, prompt: str, position: int, hooks=None) -> torch.Tensor:
    """Every token's log-probability at ``position`` of ``prompt`` under ``hooks``.

    Args:
        runner: Model runner used for the forward pass.
        prompt: Prompt text to run.
        position: Token position where the answer is predicted.
        hooks: Optional ``(neuron_hooks, head_hooks)`` pair.
    """
    neurons, heads = hooks or ({}, {})
    with runner.hooks(neurons, None, heads):
        logits = runner.forward(runner.encode(prompt))[0, position].float()
    return torch.log_softmax(logits, -1)


def read(runner, claim: AnswerClaim, probes: AnswerProbes) -> dict[str, SeparatingReading]:
    """Patch the route from each separating prompt, and follow both predicted answers.

    Args:
        runner: Model runner used for the clean, corrupted and patched passes.
        claim: Proposer's answer claim supplying the prompt and the route.
        probes: Reviewer's probe set, checked by :func:`check`.

    Returns:
        Each separating prompt, and its reading.

    Examples:
        A probe set with no separating prompt needs no run of the model:

        >>> from types import SimpleNamespace
        >>> read(None, None, SimpleNamespace(separating=[]))
        {}
    """
    from openinterpretability.answers.answer_review import answer_token, patch_hooks

    if not probes.separating:
        return {}
    route = [parse_unit(u) for u in claim.route]
    clean = _log_probs(runner, claim.prompt, claim.position)
    out = {}
    for s in probes.separating:
        runs = {
            "clean": clean,
            "patched": _log_probs(runner, claim.prompt, claim.position,
                                  patch_hooks(runner, s.prompt, route)),
            "corrupted": _log_probs(runner, s.prompt, claim.position),
        }  # fmt: skip
        ours, theirs = (answer_token(runner, a) for a in (s.claim_answer, s.rival_answer))
        top = int(runs["corrupted"].argmax())
        out[s.prompt] = SeparatingReading(
            top=runner.tokenizer.decode([top]),
            given=top == ours,
            patched_top=runner.tokenizer.decode([int(runs["patched"].argmax())]),
            claim_answer={name: float(lp[ours]) for name, lp in runs.items()},
            rival_answer={name: float(lp[theirs]) for name, lp in runs.items()},
        )
    return out
