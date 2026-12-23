"""Propose and review a circuit's task hypothesis (docs/circuits-and-hubs.md, issue #4284).

* :func:`propose` grows a circuit's wiring cluster by attribution on the task's pairs
  (:func:`~openinterpretability.harness.circuit_measures.grow`). The hypothesis then names the
  members that carry the task.
* :func:`review` measures the hypothesis on the reviewer's holdouts and other tasks. It
  compares it with random member sets, and judges it with
  :func:`~openinterpretability.core.circuit_records.decide`.
* :func:`check_task` tells an agent, before a draw runs, which pairs of a task the model
  does not answer as the task says (#4488).
"""

from __future__ import annotations

from datetime import UTC, datetime

from openinterpretability.core.circuit_records import (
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
from openinterpretability.harness import circuit_measures as cm

MAX_MEMBERS_MEASURED = 50  # beyond this, each member's own necessity is not measured


def pair_task(runner, pairs: list[PromptPair]) -> cm.PairTask:
    """The pairs as token ids. Each target is its text's first token.

    Args:
        runner: Model runner whose tokenizer encodes prompts and targets.
        pairs: Clean and corrupted prompt pairs with target tokens.

    Returns:
        Tokenized :class:`~openinterpretability.harness.circuit_measures.PairTask`.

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


def check_task(runner, task: CircuitTask) -> list[str]:
    """What is wrong with ``task`` on this model, one line for each fault (#4488).

    A pair is right when both prompts have the same token count. The model's top token after
    the clean prompt must be ``good``. After the corrupted prompt it must be ``bad``. The
    metric is ``logit(good) - logit(bad)``. A pair that the model answers in another way does
    not measure the behaviour that the task names.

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
    import torch

    tok = runner.tokenizer
    faults = []
    for number, pair in enumerate(task.pairs, 1):
        clean, corrupted = tok.encode(pair.clean), tok.encode(pair.corrupted)
        if len(clean) != len(corrupted):
            faults.append(f"pair {number}: the prompts have {len(clean)} and {len(corrupted)} "
                          "tokens, and must have the same count")  # fmt: skip
            continue
        for ids, text, label in ((clean, pair.good, "clean"), (corrupted, pair.bad, "corrupted")):
            with torch.no_grad():
                logits = runner.forward({"input_ids": torch.tensor([ids]).to(runner.device)})
            top = int(logits[0, -1].argmax())
            if top != tok.encode(text)[0]:
                faults.append(f"pair {number}: the model predicts {tok.decode([top])!r} after "
                              f"the {label} prompt, not {text!r}")  # fmt: skip
    return faults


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
