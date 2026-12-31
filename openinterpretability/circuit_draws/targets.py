"""A planned circuit as a target of ``explain --run`` (issue #4488).

A circuit has no planner state, because its records are not unit records. :func:`states`
reads its records and gives a state with the two fields that the run uses. The clean prompt
of its task is the explained prompt, up to the explained position (:func:`clean_prompt`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CircuitState:
    """What the registry says of one circuit, in the form of a planner state."""

    standing: tuple[str, object]  # (the newest record's status, its explanation)
    history: list[tuple[str, None]]  # (status, no balanced accuracy) of each record
    record: str  # the newest record's path


def slug_of(model: str, circuit_id: str) -> str:
    """The circuit's slug, as the planner's circuit draws give it.

    Args:
        model: The model's name.
        circuit_id: The circuit's id.

    Returns:
        The slug.

    Examples:
        >>> slug_of("toy/m", "C4")
        'toy--m/circuits/C4'
    """
    from openinterpretability.core.identifiers import model_slug

    return f"{model_slug(model)}/circuits/{circuit_id}"


def clean_prompt(tokenizer, prompt: str, position: int) -> str | None:
    """The prompt up to ``position``, whose next token is the explained answer.

    Args:
        tokenizer: The model's tokenizer, or None when no model is loaded.
        prompt: The explained prompt.
        position: The explained position. A negative one counts from the end.

    Returns:
        The text, or None when no text gives those tokens.

    Examples:
        >>> from types import SimpleNamespace
        >>> tok = SimpleNamespace(encode=list, decode=lambda ids, **_: "".join(ids))
        >>> clean_prompt(None, "abcd", -1), clean_prompt(tok, "abcd", 1)
        ('abcd', 'ab')
        >>> clean_prompt(None, "abcd", 1) is None
        True
    """
    if position == -1:
        return prompt
    if tokenizer is None:
        return None
    ids = list(tokenizer.encode(prompt))
    kept = ids[: position + 1] if position >= 0 else ids[: len(ids) + position + 1]
    text = tokenizer.decode(kept, skip_special_tokens=True)
    return text if text and list(tokenizer.encode(text)) == kept else None


def circuit_prompts(planned, prompt: str | None) -> dict[str, str]:
    """The clean prompt of each planned circuit's task.

    Args:
        planned: Planned experiments of one prompt.
        prompt: That prompt's :func:`clean_prompt`.

    Returns:
        ``{circuit id: clean prompt}``, empty when there is no clean prompt.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> circuit_prompts([N(entity="circuit", target="C4"), N(entity="head", target="x")], "a")
        {'C4': 'a'}
    """
    return {e.target: prompt for e in planned if e.entity == "circuit" and prompt is not None}


def family_prompts(tokenizer, plans, asks) -> dict[str, str]:
    """The clean prompt of each circuit's task, from the first prompt that the circuit carries.

    Args:
        tokenizer: The model's tokenizer, or None when no model is loaded.
        plans: Each prompt's plan.
        asks: Each prompt's question, in the same order.

    Returns:
        ``{circuit id: clean prompt}``.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> plan = N(groups=[N(entity="circuit", target="C4")])
        >>> family_prompts(None, [plan, plan], [N(prompt=p, position=-1) for p in ("a", "b")])
        {'C4': 'a'}
    """
    out: dict[str, str] = {}
    for plan, ask in zip(plans, asks, strict=True):
        prompt = clean_prompt(tokenizer, ask.prompt, ask.position)
        out = circuit_prompts(plan.groups, prompt) | out
    return out


def states(targets, wiki_dir: Path) -> dict[str, CircuitState]:
    """The state of each circuit in ``targets`` that has a record.

    Args:
        targets: The run's targets, of every kind.
        wiki_dir: The registry.

    Returns:
        The states, by slug.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> states([N(prompt="a", slug="toy--m/circuits/C4")], getfixture("tmp_path"))
        {}
    """
    from openinterpretability.core.records.circuit_records import CIRCUITS_WIKI, CircuitRecord

    out = {}
    for t in targets:
        if t.prompt is None:
            continue
        model, _, circuit_id = t.slug.split("/")
        # Files are named by UTC time, so the last one is the newest.
        paths = sorted((wiki_dir / CIRCUITS_WIKI / model / circuit_id).glob("*.json"))
        records = [CircuitRecord.model_validate_json(p.read_bytes()) for p in paths]
        if records:
            standing = (records[-1].verdict.status, records[-1].hypothesis.explanation)
            history = [(r.verdict.status, None) for r in records]
            out[t.slug] = CircuitState(standing, history, paths[-1].as_posix())
    return out


def no_record(attempts: int, state) -> bool:
    """Whether an attempt on a circuit ended with no record, so another would fail too.

    Three failures in a row stop the whole run. A circuit whose task the agent can't write
    must not use them up.

    Args:
        attempts: The run's attempts on the circuit.
        state: Its :class:`CircuitState`, or None.

    Returns:
        True when the run made more attempts than the circuit has records.

    Examples:
        >>> no_record(0, None), no_record(1, None)
        (False, True)
    """
    return attempts > (len(state.history) if state is not None else 0)


def candidate(t, state):
    """The circuit draw for target ``t``, whose task starts from its prompt.

    Args:
        t: The target.
        state: Its :class:`CircuitState`, or None for a circuit with no record.

    Returns:
        The planner's ``Candidate``.

    Examples:
        >>> from openinterpretability.planning.explanation_targets import Target
        >>> t = Target("toy--m/circuits/C4", "toy/m", -1, "", "C4", prompt="a b")
        >>> c = candidate(t, None)
        >>> c.kind, c.prompt, c.record
        ('circuit', 'a b', None)
    """
    from openinterpretability.planning.planner import SKILLS, Candidate, claim_key
    from openinterpretability.planning.planner_circuits import commands

    return Candidate(
        kind="circuit",
        model=t.model,
        weight=0.0,
        rationale="a circuit that carries the answer: its task starts from the prompt",
        commands=commands(t.model, t.label, claim_key(t.slug)),
        slug=t.slug,
        skills=SKILLS["circuit"],
        record=state.record if state is not None else None,
        prompt=t.prompt,
    )
