"""The steps of one drawn experiment as exact commands: claim, read the history, run, post.

``open-interpretability next --steps`` prints them. A driving agent then runs them in order. It
does not work them out again from the skills and ``docs/PROTOCOL.md`` on every
experiment. The skills stay the reference for *why*. This is only the *what*, filled in
for the draw.
"""

from __future__ import annotations

import random
import re
from datetime import UTC, datetime

from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR
from openinterpretability.loops.draw_review import (  # noqa: F401 (re-exported for callers)
    _INDEPENDENT,
    ASKED_PROPOSER,
    NO_OTHERS,
    Others,
    Step,
    _review,
)
from openinterpretability.loops.draw_steps_helpers import (  # noqa: F401
    _NO_REBUILD,
    _SLOW,
    _STOPPED,
    _STOPPED_CHOSEN,
    _agent,
    _api,
    _ask,
    _circuit,
    _claim,
    _corpus,
    _definition,
    _explain,
    _history,
    _mock_review,
    _post,
    _run,
    _scan,
)
from openinterpretability.planning.planner import Candidate, Plan, claim_key
from openinterpretability.planning.planner_models import model_dims, model_heads

SCAN_KINDS = (
    "explore",
    "opposite_pole",
    "revise",
    "new_hypothesis",
    "rescan",
    "sister",
    "superposition",
    "explanation",  # its attribution reads the corpus too
)
NEW_UNIT_KINDS = ("explore", "opposite_pole", "superposition", "explanation", "circuit")
SUPERSEDING_KINDS = ("revise", "new_hypothesis", "rescan")
REUSE_KINDS = ("revise", "new_hypothesis")  # same unit and corpus; a rescan changes the corpus
REVIEW_KINDS = ("independent_review", "replicate", "resolve", "challenge", "confirm")


def random_neuron(model: str, seed: int, dims: tuple[int, int], pole: str | None = None) -> str:
    """The slug ``open-interpretability audit --model M --random --seed S`` scans, without a scan.

    Mirrors :func:`openinterpretability.scans.evidence.pick_unit`'s draws (layer, neuron, pole),
    assuming every layer has the same MLP width.

    Args:
        model: Model name for the generated identifier.
        seed: Random seed matching ``--random --seed``.
        dims: Pair ``(n_layers, mlp_width)`` for the model.
        pole: Optional fixed pole (``"positive"`` or ``"negative"``), or ``None`` to draw one.

    Returns:
        The neuron pole slug drawn for ``seed``.

    Examples:
        >>> random_neuron("m", 7, (4, 16), pole="positive")
        'm/L2/N4-positive'
    """
    from openinterpretability.core.identifiers import NeuronIdentifier

    rng = random.Random(seed)
    layer = rng.randrange(dims[0])
    neuron = rng.randrange(dims[1])
    pole = pole or rng.choice(["positive", "negative"])
    return NeuronIdentifier(model_name=model, layer=layer, neuron_idx=neuron, pole=pole).slug


def random_head(model: str, seed: int, dims: tuple[int, int]) -> str:
    """The slug ``open-interpretability audit --model M --random --unit head --seed S`` scans.

    Mirrors :func:`openinterpretability.scans.evidence.pick_unit` for heads: the layer, then the
    head.

    Args:
        model: Model name for the generated identifier.
        seed: Random seed matching ``--random --seed``.
        dims: Pair ``(n_layers, n_heads)`` for the model.

    Returns:
        The attention head slug drawn for ``seed``.

    Examples:
        >>> random_head("m", 7, (4, 8))
        'm/L2/H2'
    """
    from openinterpretability.core.identifiers import HeadIdentifier

    rng = random.Random(seed)
    layer = rng.randrange(dims[0])
    head = rng.randrange(dims[1])
    return HeadIdentifier(model_name=model, layer=layer, head_idx=head).slug


def draw_slug(choice: Candidate) -> str | None:
    """Return the unit that the draw studies.

    For a random pick (an explore draw, or a sister study of a random pole), it is worked
    out from the draw's seed.

    Args:
        choice: Planner candidate describing the drawn unit or random seed.

    Returns:
        The target unit slug, or ``None`` when the slug cannot be worked out offline.

    Examples:
        >>> draw_slug(Candidate("explore", "m", 1.0, "test", (), slug="m/L0/N1-positive"))
        'm/L0/N1-positive'
    """
    options = choice.audit.split() if choice.audit else []
    if choice.slug or "--random" not in options:
        return choice.slug
    if "--seed" not in options:
        return None
    seed = int(options[options.index("--seed") + 1])
    if "--unit" in options and options[options.index("--unit") + 1] == "head":
        heads = model_heads(choice.model)
        return random_head(choice.model, seed, heads) if heads else None
    if (dims := model_dims(choice.model)) is None:
        return None
    pole = options[options.index("--pole") + 1] if "--pole" in options else None
    return random_neuron(choice.model, seed, dims, pole)


def steps(
    plan: Plan,
    corpus: str = "corpus.jsonl",
    proposer: str | None = None,
    reviewer: str | None = None,
    fresh_corpus: bool = False,
    ledger: str | None = None,
    weekly_corpus: bool = False,
    week: str | None = None,
    judge: str | None = None,
    reviewer_provider: str | None = None,
    proposer_provider: str | None = None,
) -> list[Step]:
    """Return every step of ``plan``'s draw.

    A ``proposer`` or ``reviewer`` of None, or one named ``external/…``, means that a
    Claude Code subagent answers a prompt that the CLI writes. A new scan reads ``corpus``.
    With ``weekly_corpus``, it uses the model's shared weekly corpus. With ``fresh_corpus``,
    it builds one from the draw's seed. A review of a record reads the corpus that the
    record scanned, whichever these say. ``ledger`` is the draw's ledger entry
    (:mod:`openinterpretability.core.records.ledger`), which the claim commits. ``judge``, a model
    such as Jev, scores the explanation in one command (#8425). With an API ``reviewer``
    it is ``verify --judge-model``. Else it replaces the judge subagents. With a
    ``reviewer_provider``, a Claude Code session under that provider answers the review
    prompt (``open-interpretability ask``), so the reviewer differs from the driver. With a
    ``proposer_provider``, an ``ask`` session under that provider answers the proposer prompt
    too, so the steps need no driving session (#9215).

    Args:
        plan: Planner output holding the chosen candidate and seed.
        corpus: Default corpus path for scans when ``fresh_corpus`` and ``weekly_corpus`` are False.
        proposer: Proposer model name, or ``None`` or ``external/...`` for a subagent.
        reviewer: Reviewer model name, or ``None`` or ``external/...`` for a subagent.
        fresh_corpus: When True, add a step to build a fresh seeded scan corpus.
        ledger: Optional ledger entry path for the claim step to commit.
        weekly_corpus: When True, add a step to build or reuse the model's weekly corpus.
        week: Optional ISO week string overriding the current week for ``weekly_corpus``.
        judge: Optional judge model name for scoring or verification.
        reviewer_provider: Optional provider profile for running the reviewer with ``ask``.
        proposer_provider: Optional provider profile for running the proposer with ``ask``.

    Returns:
        Ordered :class:`Step` objects from claiming the branch to posting the record.

    Examples:
        >>> c = Candidate("explore", "m", 1.0, "test", (), slug="m/L0/N1-positive", audit="--m")
        >>> s = steps(Plan(seed=1, choice=c, explored=True, candidates=[c]))
        >>> (s[0].title, s[-1].title)
        ('Claim it before any other work', 'Post the result, whatever it is')
    """
    c = plan.choice
    slug = draw_slug(c)
    key = claim_key(slug) if slug else "<KEY>"
    out = f"{DEFAULT_EXCHANGE_DIR}/{key}"
    corpus, build = _corpus(c, out, corpus, plan.seed, fresh_corpus, weekly_corpus, week)
    others = Others(_api(judge), reviewer_provider, proposer_provider)
    run = _run(c, key, out, corpus, _api(proposer), _api(reviewer), others)
    return [
        _claim(c, key, plan.seed, known=slug is not None, ledger=ledger),
        *([] if c.kind in NEW_UNIT_KINDS else [_history(c)]),
        *build,
        *run,
        _post(key, c.kind),
    ]


def claim_branch(kind: str, key: str, now: datetime | None = None) -> str:
    """The branch that a draw claims: ``experiment/<key>-<time>``, or ``-<kind>-<time>``.

    A closed or merged PR can leave its remote branch behind. The draw's UTC time keeps a
    later claim's branch name free (#6066, #15348). An unknown slug keeps the time too, so
    the branch keeps it when the agent puts the slug in place of ``<KEY>`` (#5206).

    Args:
        kind: The draw's kind.
        key: The unit's key.
        now: The draw's time, by default the clock's.

    Returns:
        The branch name.

    Examples:
        >>> t = datetime(2026, 11, 24, 1, 2, 3, tzinfo=UTC)
        >>> claim_branch("revise", "m-L1-N2", t), claim_branch("explore", "m-L1-N2", t)
        ('experiment/m-L1-N2-revise-1124010203', 'experiment/m-L1-N2-1124010203')
    """
    stamp = f"{(now or datetime.now(UTC)):{CLAIM_TIME}}"
    if kind in NEW_UNIT_KINDS:
        return f"experiment/{key}-{stamp}"
    return f"experiment/{key}-{kind}-{stamp}"


CLAIM_TIME = "%m%d%H%M%S"  # the draw's UTC time in a claim branch: 10 digits


def claim_branch_pattern(kind: str, key: str) -> re.Pattern[str]:
    """The pattern of each branch that :func:`claim_branch` can give for ``kind`` and ``key``.

    The pattern matches the full name (#6691). A unit whose key starts with ``key`` doesn't
    match, and nor does another kind on the same unit. Any draw time matches.

    Args:
        kind: The draw's kind.
        key: The unit's key.

    Returns:
        The pattern, for ``fullmatch``.

    Examples:
        >>> t = datetime(2026, 11, 24, 1, 2, 3, tzinfo=UTC)
        >>> bool(claim_branch_pattern("revise", "k").fullmatch(claim_branch("revise", "k", t)))
        True
        >>> pat = claim_branch_pattern("explore", "m-L1-N2")
        >>> [bool(pat.fullmatch(b)) for b in (
        ...     "experiment/m-L1-N2", "experiment/m-L1-N2-1124010203", "experiment/m-L1-N20"
        ... )]
        [True, True, False]
    """
    head = re.escape(f"experiment/{key}")
    digits = len(f"{datetime(2000, 1, 1):{CLAIM_TIME}}")
    if kind in NEW_UNIT_KINDS:
        return re.compile(rf"{head}(?:-\d{{{digits}}})?")
    return re.compile(rf"{head}-{re.escape(kind)}-\d{{{digits}}}")


VERBS = {
    "explore": "Explore",
    "reevaluate": "Reevaluate",
    "independent_review": "Independent review of",
    "revise": "Revise",
    "new_hypothesis": "New hypothesis for",
    "rescan": "Rescan",
    "replicate": "Replicate",
    "resolve": "Resolve",
    "challenge": "Challenge",
    "confirm": "Confirmation review of",
    "opposite_pole": "Explore",
    "sister": "Sister study of",
    "superposition": "Explore",
    "explanation": "Explain",
    "circuit": "Circuit study of",
}


def render(steps_: list[Step]) -> str:
    """The steps as a numbered list, with each command after a ``$``.

    Args:
        steps_: Ordered steps to format as numbered instructions.

    Returns:
        A multi-line numbered instruction block for ``steps_``.

    Examples:
        >>> print(render([Step("Claim", ("git status",), "Check tree.")]))
        1. Claim
           $ git status
           Check tree.
    """
    lines = []
    for n, step in enumerate(steps_, 1):
        lines.append(f"{n}. {step.title}")
        lines += [f"   $ {command}" for command in step.commands]
        if step.note:
            lines.append(f"   {step.note}")
    return "\n".join(lines)
