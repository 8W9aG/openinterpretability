"""Propose and review a circuit's task hypothesis (docs/circuits-and-hubs.md, issue #4284).

* :func:`propose` grows a circuit's wiring cluster by attribution on the task's pairs
  (:func:`~openinterpretability.harness.patching.circuit_measures.grow`). The hypothesis then names
  the
  members that carry the task.
* :func:`review` measures the hypothesis on the reviewer's holdouts and other tasks. It
  compares it with random member sets, and judges it with
  :func:`~openinterpretability.core.records.circuit_records.decide`.
* :func:`check_task` tells an agent, before a draw runs, which pairs of a task the model
  does not answer as the task says (#4488).
"""

from __future__ import annotations

from datetime import UTC, datetime

from openinterpretability.core.records.circuit_records import (
    CircuitHypothesis,
    CircuitMeasures,
    CircuitPolicy,
    CircuitProbes,
    CircuitRecord,
    CircuitTask,
    CircuitVerdict,
    PromptPair,
    decide,
)
from openinterpretability.harness.patching import circuit_measures as cm

MAX_MEMBERS_MEASURED = 50  # beyond this, each member's own necessity is not measured


def pair_task(runner, pairs: list[PromptPair]) -> cm.PairTask:
    """The pairs as token ids. Each target is its text's first token.

    Args:
        runner: Model runner whose tokenizer encodes prompts and targets.
        pairs: Clean and corrupted prompt pairs with target tokens.

    Returns:
        Tokenized :class:`~openinterpretability.harness.patching.circuit_measures.PairTask`.

    Raises:
        ValueError: When clean and corrupted prompts do not share one token count.

    Examples:
        >>> from types import SimpleNamespace
        >>> tok = SimpleNamespace(encode=lambda s: [ord(c) for c in s.split()])
        >>> task = pair_task(
        ...     SimpleNamespace(tokenizer=tok),
        ...     [PromptPair(clean="a b", corrupted="c d", good="x", bad="y")],
        ... )
        >>> task.clean.tolist(), task.good.tolist()
        ([[97, 98]], [120])
    """
    tok = runner.tokenizer
    clean = [tok.encode(p.clean) for p in pairs]
    corrupted = [tok.encode(p.corrupted) for p in pairs]
    lengths = {len(ids) for ids in clean + corrupted}
    if len(lengths) != 1:
        raise ValueError(f"every prompt must have the same token count; got {sorted(lengths)}")
    good = [tok.encode(p.good)[0] for p in pairs]
    bad = [tok.encode(p.bad)[0] for p in pairs]
    return cm.PairTask(clean, corrupted, good, bad)


def top_token(runner, prompt: str) -> str:
    """The model's top next token after ``prompt``, as text.

    Args:
        runner: Model runner with a tokenizer and ``forward``.
        prompt: The prompt.

    Returns:
        The token's text.

    Examples:
        >>> import torch
        >>> from types import SimpleNamespace as N
        >>> tok = N(encode=lambda s: [ord(c) for c in s], decode=lambda ids: "".join(map(chr, ids)))
        >>> def forward(enc):  # it repeats the last character in upper case
        ...     ids = enc["input_ids"]
        ...     return torch.eye(200)[None, [ord(chr(int(ids[0, -1])).upper())]]
        >>> runner = N(tokenizer=tok, forward=forward, device="cpu")
        >>> top_token(runner, "the a")
        'A'
    """
    return runner.tokenizer.decode([int(_logits(runner, runner.tokenizer.encode(prompt)).argmax())])


def _logits(runner, ids: list[int]):
    """The model's next-token logits after ``ids``.

    Args:
        runner: Model runner with ``forward``.
        ids: The prompt's token ids.
    """
    import torch

    with torch.no_grad():
        return runner.forward({"input_ids": torch.tensor([ids]).to(runner.device)})[0, -1]


def pair_faults(
    runner, pair: PromptPair, length: int | None = None, contrast: bool = False
) -> list[str]:
    """What is wrong with one pair on this model (:func:`check_task`).

    With ``contrast``, the check compares only the two targets. The model must prefer the
    right one after each prompt. The metric ``logit(good) - logit(bad)`` reads the same
    preference. After "The capital of France is", GPT-2's top token is " the", and it prefers
    " Paris" to " Lima".

    Args:
        runner: Model runner with a tokenizer and ``forward``.
        pair: The pair to check.
        length: The token count that both prompts must have, or None for any.
        contrast: Compare the two targets only, not every token.

    Returns:
        The faults. An empty list means that the pair is sound.

    Examples:
        >>> import torch
        >>> from types import SimpleNamespace as N
        >>> tok = N(encode=lambda s: [ord(c) for c in s], decode=lambda ids: "".join(map(chr, ids)))
        >>> def forward(enc):  # it repeats the last character in upper case
        ...     ids = enc["input_ids"]
        ...     return torch.eye(200)[None, [ord(chr(int(ids[0, -1])).upper())]]
        >>> runner = N(tokenizer=tok, forward=forward, device="cpu")
        >>> pair_faults(runner, PromptPair(clean="a", corrupted="b", good="A", bad="B"))
        []
        >>> pair_faults(runner, PromptPair(clean="a", corrupted="bc", good="A", bad="C"))
        ['the prompts have 1 and 2 tokens, and must have the same count']
    """
    tok = runner.tokenizer
    clean, corrupted = tok.encode(pair.clean), tok.encode(pair.corrupted)
    if len(clean) != len(corrupted):
        return [f"the prompts have {len(clean)} and {len(corrupted)} tokens, and must have the "
                "same count"]  # fmt: skip
    if length is not None and len(clean) != length:
        return [f"the prompts have {len(clean)} tokens, and every pair must have {length}"]
    if tok.encode(pair.good)[0] == tok.encode(pair.bad)[0]:
        return [f"{pair.good!r} and {pair.bad!r} start with the same token"]
    faults = []
    for ids, text, other, label in ((clean, pair.good, pair.bad, "clean"),
                                    (corrupted, pair.bad, pair.good, "corrupted")):  # fmt: skip
        logits = _logits(runner, ids)
        wanted, top = tok.encode(text)[0], int(logits.argmax())
        if contrast:
            if logits[wanted] <= logits[tok.encode(other)[0]]:
                faults.append(f"the model does not prefer {text!r} to {other!r} after the "
                              f"{label} prompt")  # fmt: skip
        elif top != wanted:
            faults.append(f"the model predicts {tok.decode([top])!r} after the {label} prompt, "
                          f"not {text!r}")  # fmt: skip
    return faults


def check_task(runner, task: CircuitTask) -> list[str]:
    """What is wrong with ``task`` on this model, one line for each fault (#4488).

    Every prompt must have the token count of the first one, because the measures stack the
    pairs. The two targets must differ. The model's top token after the clean prompt must be
    ``good``. After the corrupted prompt it must be ``bad``. The metric is
    ``logit(good) - logit(bad)``. A pair that the model answers in another way does not
    measure the behaviour that the task names.

    Args:
        runner: Model runner with a tokenizer and ``forward``.
        task: The task to check.

    Returns:
        The faults, in pair order. An empty list means the task is sound.

    Examples:
        >>> import torch
        >>> from types import SimpleNamespace
        >>> tok = SimpleNamespace(encode=lambda s: [ord(c) for c in s],
        ...                       decode=lambda ids: "".join(map(chr, ids)))
        >>> def forward(enc):
        ...     out = torch.zeros(1, enc["input_ids"].shape[1], 200)
        ...     out[0, -1, ord("e")] = 1.0
        ...     return out
        >>> runner = SimpleNamespace(tokenizer=tok, forward=forward, device="cpu")
        >>> pair = PromptPair(clean="ab", corrupted="cd", good="e", bad="f")
        >>> check_task(runner, CircuitTask(name="t", description="d", pairs=[pair]))
        ["pair 1: the model predicts 'e' after the corrupted prompt, not 'f'"]
    """
    length = len(runner.tokenizer.encode(task.pairs[0].clean))
    return [f"pair {number}: {fault}" for number, pair in enumerate(task.pairs, 1)
            for fault in pair_faults(runner, pair, length)]  # fmt: skip


def propose(
    runner, base: dict, task: CircuitTask, cluster: list[str], size: int
) -> CircuitHypothesis:
    """A hypothesis whose members are ``cluster`` grown by attribution on ``task`` to ``size``.

    ``base`` holds the other fields: model_name, circuit_id, explanation, roles,
    submitting_agent_model and, optionally, model_revision and supersedes.

    Args:
        runner: Model runner that scores member attribution on ``task``.
        base: Extra hypothesis fields beyond ``task``, ``members``, and ``cluster_members``.
        task: Circuit task whose prompt pairs drive attribution growth.
        cluster: Initial wiring cluster member identifiers.
        size: Target member count after attribution growth.

    Returns:
        :class:`CircuitHypothesis` with grown ``members`` and sorted ``cluster_members``.
    """
    pairs = pair_task(runner, task.pairs)
    seed = [cm.Member.parse(m) for m in cluster if cm.MEMBER.search(m)]
    members = cm.grow(seed, cm.attribution(runner, pairs), size)
    return CircuitHypothesis(task=task, members=[str(m) for m in members],
                             cluster_members=sorted(cluster), **base)  # fmt: skip


def review(
    runner,
    hypothesis: CircuitHypothesis,
    probes: CircuitProbes,
    policy: CircuitPolicy,
    seed: int = 0,
) -> CircuitRecord:
    """Measure ``hypothesis`` on ``probes`` and decide it.

    Args:
        runner: Model runner that measures faithfulness and necessity.
        hypothesis: Circuit hypothesis to evaluate.
        probes: Reviewer holdouts and negative tasks.
        policy: Decision thresholds and null-set count.
        seed: Random seed for sampling null member sets.

    Returns:
        Complete :class:`CircuitRecord` with measured verdict and gate outcomes.
    """
    members = [cm.Member.parse(m) for m in hypothesis.members]
    holdouts = pair_task(runner, probes.holdouts)
    means = cm.task_means(runner, holdouts)
    found = cm.measures(runner, holdouts, means, members)
    nulls = cm.null_necessity(runner, holdouts, means, members, policy.null_sets, seed)
    negatives = {}
    for task in probes.negative_tasks:
        other = pair_task(runner, task.pairs)
        negatives[task.name] = cm.measures(runner, other, cm.task_means(runner, other), members)[
            "necessity"
        ]
    each = {}
    if len(members) <= MAX_MEMBERS_MEASURED:
        each = {str(m): cm.measures(runner, holdouts, means, [m])["necessity"] for m in members}
    measured = CircuitMeasures(
        holdout_faithfulness=found["faithfulness"], holdout_necessity=found["necessity"],
        null_necessities=nulls, negative_necessities=negatives, member_necessities=each,
    )  # fmt: skip
    status, gates = decide(measured, policy)
    verdict = CircuitVerdict(status=status, gates=gates, policy=policy, measures=measured,
                             reviewer_agent_model=probes.reviewer_agent_model,
                             timestamp=datetime.now(UTC))  # fmt: skip
    return CircuitRecord(hypothesis=hypothesis, probes=probes, verdict=verdict)
