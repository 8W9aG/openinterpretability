"""Write a circuit's task and probes with API agents, checked on the model (issue #4488).

An LLM can't count tokens or know the model's answers. So each draft is checked on the model
(:func:`~openinterpretability.circuit_review.pair_faults`). The proposer's pairs follow the
rules of ``circuits check-task``: each target is the model's top token. The reviewer's pairs
need only the right preference between the two targets, which is what the metric reads.
The sound pairs are kept, and the faults go into the next prompt, for :data:`ROUNDS` drafts
at most. The checks run the intact model only. So the reviewer never sees a measure of the
circuit before its probes are final.
"""

from __future__ import annotations

import json

from openinterpretability.circuit_review import pair_faults, top_token
from openinterpretability.core.records.circuit_records import (
    CircuitHypothesis,
    CircuitProbes,
    CircuitTask,
    PromptPair,
)

ROUNDS = 5  # drafts before the draw gives up
ASKED_PAIRS = 16  # pairs asked of the proposer, and holdouts of the reviewer
MIN_PAIRS = 6  # sound pairs that a task or the holdouts need
ASKED_TASKS = 8  # negative tasks asked of the reviewer
MIN_TASKS = 5  # with 5, one that fails still leaves the 0.80 that the specificity gate needs
ASKED_TASK_PAIRS = 8
MIN_TASK_PAIRS = 4
MAX_FAULTS = 40  # faults in one prompt: more would bury the rest


class NoSoundTask(ValueError):
    """The agent's drafts left too few pairs that the model answers as they say."""


def write_task(runner, writer, prompt: str, members: str, say=print) -> tuple[CircuitTask, str]:
    """The task whose first pair has ``prompt`` as its clean prompt, and its explanation.

    The task's words come from the first draft whose corrupted twin is sound. Later drafts
    only add pairs.

    Args:
        runner: The model's runner.
        writer: A :class:`~openinterpretability.agents.circuit_writer.TaskWriter`.
        prompt: The explained prompt.
        members: What the registry says of the circuit's members.
        say: Prints one progress line.

    Returns:
        ``(task, explanation)``.

    Raises:
        NoSoundTask: No draft gave a sound twin and :data:`MIN_PAIRS` pairs.

    Examples:
        >>> import torch
        >>> from types import SimpleNamespace as N
        >>> tok = N(encode=lambda s: [ord(c) for c in s], decode=lambda ids: "".join(map(chr, ids)))
        >>> def forward(enc):  # it repeats the last character in upper case
        ...     ids = enc["input_ids"]
        ...     return torch.eye(200)[None, [ord(chr(int(ids[0, -1])).upper())]]
        >>> runner = N(tokenizer=tok, forward=forward, device="cpu")
        >>> pairs = [PromptPair(clean=c, corrupted="z", good=c.upper(), bad="Z") for c in "bcdef"]
        >>> draft = N(name="t", description="d", explanation="e", corrupted="z", bad="Z",
        ...           pairs=pairs)
        >>> task, words = write_task(runner, N(draft=lambda *a: draft), "a", "")
        draft 1/5: 6 sound pairs, 0 faults
        >>> task.pairs[0].good, words
        ('A', 'e')
    """
    length = len(runner.tokenizer.encode(prompt))
    good = top_token(runner, prompt)
    given = {"clean": prompt, "good": good, "tokens": length, "pairs": ASKED_PAIRS}
    first, pairs, faults = None, [], []
    for number in range(1, ROUNDS + 1):
        draft = writer.draft(given, members, faults)
        faults = []
        if first is None:
            twin = PromptPair(clean=prompt, corrupted=draft.corrupted, good=good, bad=draft.bad)
            faults = [f"the corrupted twin: {f}" for f in pair_faults(runner, twin)]
            if not faults:
                first, pairs = draft, [twin]
                given["task"] = {"name": draft.name, "description": draft.description,
                                 "twin": draft.corrupted}  # fmt: skip
        if first is not None:
            faults += _add(runner, pairs, draft.pairs, length)
        say(f"draft {number}/{ROUNDS}: {len(pairs)} sound pairs, {len(faults)} faults")
        if len(pairs) >= MIN_PAIRS:
            task = CircuitTask(name=first.name, description=first.description, pairs=pairs)
            return task, first.explanation
    raise NoSoundTask(
        f"{len(pairs)} sound pairs after {ROUNDS} drafts, and a task needs {MIN_PAIRS}: "
        + "; ".join(faults[:3])
    )


def write_probes(runner, writer, hypothesis: CircuitHypothesis, say=print) -> CircuitProbes:
    """The reviewer's holdouts and negative tasks for ``hypothesis``.

    Args:
        runner: The model's runner.
        writer: A :class:`~openinterpretability.agents.circuit_writer.ProbeWriter`.
        hypothesis: The claim under review.
        say: Prints one progress line.

    Returns:
        The probes, with the writer's model as the reviewer.

    Raises:
        NoSoundTask: The drafts left too few holdouts or negative tasks.

    Examples:
        >>> import torch
        >>> from types import SimpleNamespace as N
        >>> tok = N(encode=lambda s: [ord(c) for c in s], decode=lambda ids: "".join(map(chr, ids)))
        >>> def forward(enc):  # it repeats the last character in upper case
        ...     ids = enc["input_ids"]
        ...     return torch.eye(200)[None, [ord(chr(int(ids[0, -1])).upper())]]
        >>> runner = N(tokenizer=tok, forward=forward, device="cpu")
        >>> pairs = [PromptPair(clean=c, corrupted="z", good=c.upper(), bad="Z") for c in "bcdefg"]
        >>> tasks = [CircuitTask(name=f"n{k}", description="d", pairs=pairs) for k in range(5)]
        >>> writer = N(model="b/r", draft=lambda *a: N(holdouts=pairs, negative_tasks=tasks))
        >>> claim = N(task=N(name="t", pairs=[]))
        >>> write_probes(runner, writer, claim).reviewer_agent_model
        draft 1/5: 6 sound holdouts, 5 negative tasks, 0 faults
        'b/r'
    """
    wanted = {"holdouts": ASKED_PAIRS, "negative_tasks": ASKED_TASKS,
              "pairs_per_negative_task": ASKED_TASK_PAIRS}  # fmt: skip
    seen = {p.clean for p in hypothesis.task.pairs}
    holdouts: list[PromptPair] = []
    tasks: dict[str, CircuitTask] = {}
    faults: list[str] = []
    for number in range(1, ROUNDS + 1):
        draft = writer.draft(hypothesis, wanted, faults)
        copied = [p for p in draft.holdouts if p.clean in seen]
        faults = [f"holdout {p.clean!r} is one of the proposer's prompts" for p in copied]
        new = [p for p in draft.holdouts if p.clean not in seen]
        faults += _add(runner, holdouts, new, contrast=True)
        for task in draft.negative_tasks:
            # The proposer's task under the same name is not another behaviour.
            if task.name == hypothesis.task.name:
                faults.append(f"negative task {task.name!r} is the claimed task")
                continue
            kept = tasks.setdefault(task.name, task.model_copy(update={"pairs": []}))
            found = _add(runner, kept.pairs, task.pairs, contrast=True)
            faults += [f"{task.name}: {f}" for f in found]
        held = one_length(runner, holdouts)
        negatives = [t.model_copy(update={"pairs": p}) for t in tasks.values()
                     if len(p := one_length(runner, t.pairs)) >= MIN_TASK_PAIRS]  # fmt: skip
        say(f"draft {number}/{ROUNDS}: {len(held)} sound holdouts, {len(negatives)} negative "
            f"tasks, {len(faults)} faults")  # fmt: skip
        if len(held) >= MIN_PAIRS and len(negatives) >= MIN_TASKS:
            return CircuitProbes(
                holdouts=held, negative_tasks=negatives, reviewer_agent_model=writer.model
            )
        # Ask only for what is missing, so that a draft is not spent on what is done.
        wanted["holdouts"] = 0 if len(held) >= MIN_PAIRS else ASKED_PAIRS
        faults = [*faults[:MAX_FAULTS], *_missing(runner, held, negatives, tasks)]
    raise NoSoundTask(f"after {ROUNDS} drafts, {faults[-1]}")


def _missing(runner, held: list[PromptPair], negatives, tasks: dict) -> list[str]:
    """What the drafts so far have, and what the next one must add.

    Args:
        runner: The model's runner.
        held: The sound holdouts of one token count.
        negatives: The negative tasks with enough sound pairs.
        tasks: Every negative task so far, by name, with its sound pairs.

    Returns:
        Two lines for the reviewer. The last one gives the counts.
    """
    done = [t.name for t in negatives]
    counts = {t.name: len(one_length(runner, t.pairs)) for t in tasks.values()
              if t.name not in done}  # fmt: skip
    return [
        f"finished negative tasks, which you must not write again: {json.dumps(done)}. Sound "
        f"pairs in the others: {json.dumps(counts)}. Add pairs under the same name to a task "
        "that has some. Replace each task that has 0 with another, easier behaviour under a "
        "new name",
        f"so far {len(held)} holdouts of one token count (at least {MIN_PAIRS} needed), and "
        f"{len(negatives)} negative tasks with {MIN_TASK_PAIRS} pairs of one token count (at "
        f"least {MIN_TASKS} needed)",
    ]


def _add(
    runner, kept: list[PromptPair], new, length: int | None = None, contrast: bool = False
) -> list[str]:
    """Add each sound pair of ``new`` to ``kept``, and return the faults of the others.

    Args:
        runner: The model's runner.
        kept: The sound pairs so far. This changes it.
        new: The draft's pairs.
        length: The token count that each prompt must have, or None for any.
        contrast: Check only the preference between a pair's two targets.

    Returns:
        One line for each fault, which names its pair.
    """
    faults = []
    for pair in new:
        if any(pair.clean == k.clean for k in kept):
            continue
        found = pair_faults(runner, pair, length, contrast)
        if not found:
            kept.append(pair)
        faults += [f"pair {pair.clean!r}: {f}" for f in found]
    return faults


def one_length(runner, pairs: list[PromptPair]) -> list[PromptPair]:
    """The pairs of the most common token count, since a measure needs one count.

    Args:
        runner: The model's runner.
        pairs: Sound pairs.

    Returns:
        The pairs, in order. In a tie, the count that comes first wins.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(tokenizer=SimpleNamespace(encode=list))
        >>> pairs = [PromptPair(clean=c, corrupted=c, good="x", bad="y") for c in ("a", "bc", "de")]
        >>> [p.clean for p in one_length(runner, pairs)]
        ['bc', 'de']
    """
    groups: dict[int, list[PromptPair]] = {}
    for pair in pairs:
        groups.setdefault(len(runner.tokenizer.encode(pair.clean)), []).append(pair)
    return max(groups.values(), key=len, default=[])


def member_notes(members, labels: dict, model: str) -> str:
    """What the registry says of a circuit's members, for the proposer.

    Args:
        members: The members' labels or page links.
        labels: ``explain.registry_labels`` of the model.
        model: The model's name.

    Returns:
        One line for each studied pole or head.

    Examples:
        >>> member_notes(["L2/H4", "L2/H5"], {"m/L2/H4": ("VERIFIED", "copies", None)}, "m")
        'L2/H4 (VERIFIED): copies'
    """
    from openinterpretability.explain import _slug
    from openinterpretability.explain_groups import HEAD
    from openinterpretability.harness.circuit_measures import Member

    lines = []
    for m in (Member.parse(h) for h in sorted(members)):
        for pole in (HEAD,) if m.kind == "H" else ("positive", "negative"):
            status, text, *_ = labels.get(_slug(model, (m.layer, m.index, pole)), ("", None))
            if text:
                name = str(m) if pole == HEAD else f"{m} {pole}"
                lines.append(f"{name} ({status}): {text}")
    return "\n".join(lines) or "None of them has an explanation."
