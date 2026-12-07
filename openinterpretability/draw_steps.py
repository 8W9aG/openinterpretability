"""The steps of one drawn experiment as exact commands: claim, read the history, run, post.

``open-interpretability next --steps`` prints them. A driving agent then runs them in order. It
does not work them out again from the skills and ``docs/PROTOCOL.md`` on every
experiment. The skills stay the reference for *why*. This is only the *what*, filled in
for the draw.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime

from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR
from openinterpretability.draw_review import (  # noqa: F401 (re-exported for callers)
    _INDEPENDENT,
    ASKED_PROPOSER,
    NO_OTHERS,
    Others,
    Step,
    _review,
)
from openinterpretability.mock_review import (
    MAX_MOCK_REVIEW_ROUNDS,
    MOCK_REVIEWER_MODEL,
    MOCK_SUBDIR,
)
from openinterpretability.planner import Candidate, Plan, claim_key
from openinterpretability.planner_models import model_dims, model_heads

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
REVIEW_KINDS = ("independent_review", "replicate", "resolve", "challenge")


def random_neuron(model: str, seed: int, dims: tuple[int, int], pole: str | None = None) -> str:
    """The slug ``open-interpretability audit --model M --random --seed S`` scans, without a scan.

    Mirrors :func:`openinterpretability.evidence.pick_unit`'s draws (layer, neuron, pole), assuming
    every layer has the same MLP width.
    """
    from openinterpretability.core.identifiers import NeuronIdentifier

    rng = random.Random(seed)
    layer = rng.randrange(dims[0])
    neuron = rng.randrange(dims[1])
    pole = pole or rng.choice(["positive", "negative"])
    return NeuronIdentifier(model_name=model, layer=layer, neuron_idx=neuron, pole=pole).slug


def random_head(model: str, seed: int, dims: tuple[int, int]) -> str:
    """The slug ``open-interpretability audit --model M --random --unit head --seed S`` scans.

    Mirrors :func:`openinterpretability.evidence.pick_unit` for heads: the layer, then the head.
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
    (:mod:`openinterpretability.core.ledger`), which the claim commits. ``judge``, a model
    such as Jev, scores the explanation in one command (#8425). With an API ``reviewer``
    it is ``verify --judge-model``. Else it replaces the judge subagents. With a
    ``reviewer_provider``, a Claude Code session under that provider answers the review
    prompt (``open-interpretability ask``), so the reviewer differs from the driver. With a
    ``proposer_provider``, an ``ask`` session under that provider answers the proposer prompt
    too, so the steps need no driving session (#9215).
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


def _corpus(
    c, out, corpus, seed, fresh: bool, weekly: bool = False, week: str | None = None
) -> tuple[str, list[Step]]:
    """Return the corpus that the draw reads, and the steps that build it, if any."""
    if c.kind in REVIEW_KINDS:
        scanned = f"{out}/scan-corpus.jsonl"
        command = f"uv run open-interpretability corpus --same-as {c.record} --out {scanned}"
        return scanned, [Step("Rebuild the corpus the record scanned", [command], _NO_REBUILD)]
    if fresh and c.kind in SCAN_KINDS:
        # Not under `out`: an explore draw's key can be unknown until its scan starts.
        built = f"{DEFAULT_EXCHANGE_DIR}/fresh/corpus-{seed}.jsonl"
        command = f"uv run open-interpretability corpus --seed {seed} --out {built}"
        return built, [Step("Build a fresh scan corpus (about a minute)", [command])]
    if weekly and c.kind in SCAN_KINDS:
        from openinterpretability.weekly_corpus import iso_week, validate_week, weekly_path

        wk = iso_week() if week is None else validate_week(week)
        built = str(weekly_path(c.model, wk))
        command = (
            f"uv run open-interpretability corpus --weekly {c.model} --week {wk} --out {built}"
        )
        return built, [Step("Build or reuse this week's scan corpus", [command])]
    return corpus, []


def _api(model: str | None) -> str | None:
    return None if model is None or model.startswith("external/") else model


def claim_branch(kind: str, key: str, now: datetime | None = None) -> str:
    """The branch that a draw claims: ``experiment/<key>``, or for a follow-up ``-<kind>-<time>``.

    A follow-up can repeat a kind on one unit, and the first draw's PR may have merged and kept
    its branch. The draw's UTC time keeps the second name free (#6066). A draw on a new unit
    can't repeat, so it keeps the plain name.

    Args:
        kind: The draw's kind.
        key: The unit's key.
        now: The draw's time, by default the clock's.

    Returns:
        The branch name.

    Examples:
        >>> t = datetime(2026, 11, 24, 1, 2, 3, tzinfo=UTC)
        >>> claim_branch("revise", "m-L1-N2", t), claim_branch("explore", "m-L1-N2", t)
        ('experiment/m-L1-N2-revise-1124010203', 'experiment/m-L1-N2')
    """
    if kind in NEW_UNIT_KINDS:
        return f"experiment/{key}"
    return f"experiment/{key}-{kind}-{(now or datetime.now(UTC)):%m%d%H%M%S}"


def _claim(c: Candidate, key: str, seed: int, known: bool, ledger: str | None = None) -> Step:
    branch = claim_branch(c.kind, key)
    # The claim commits the draw's ledger entry, so the draw reaches main whatever the run does.
    commit = (
        [f"git add {ledger}", f'git commit -m "Claim {key}"']
        if ledger
        else [f'git commit --allow-empty -m "Claim {key}"']
    )
    commands = [
        f"git switch -c {branch}",
        *commit,
        "git push -u origin HEAD",
        f'gh pr create --draft --title "experiment: {key} ({c.kind})" '
        f'--body "open-interpretability next seed: {seed}"',
        *([f"uv run open-interpretability priorities unlock {key}"] if c.locked else []),
    ]
    note = (
        ""
        if known
        else (
            "The unit isn't known until the scan starts (the model's config isn't cached): start "
            "the scan (a later step), then claim with the slug its `Unit:` line names, '/' → '-'."
        )
    )
    return Step("Claim it before any other work", commands, note)


def _history(c: Candidate) -> Step:
    unit_dir = c.record.rsplit("/", 1)[0] if c.record else f"wiki/experiments/{c.slug}"
    title = (
        "Read the VERIFIED pole's history (its explanation is the hypothesis under test)"
        if c.kind == "sister"
        else "Read the history (revisions must address the failed gates and probes it lists)"
    )
    return Step(title, [f"uv run open-interpretability show {unit_dir}"])


def _run(c, key, out, corpus, proposer, reviewer, others: Others = NO_OTHERS) -> list[Step]:
    if c.kind == "explanation":
        return [_explain(c, corpus, proposer)]
    if c.kind == "circuit":
        return _circuit(c, out)
    if c.kind == "reevaluate":
        command = f"uv run open-interpretability reevaluate --record {c.record}"
        return [Step("Re-evaluate (no LLM calls)", [command])]
    if c.kind in REVIEW_KINDS:
        return _review(c.record, out, corpus, reviewer, independent=True, others=others)
    submission = f"submissions/{key}.json"
    scan = _scan(c, out, corpus, proposer, submission, others.proposer_provider)
    review = _review(submission, out, corpus, reviewer, independent=False, others=others)
    return [*_definition(c), *scan, *review]


def _explain(c, corpus: str, proposer: str | None) -> Step:
    """An explanation draw: explain the answer, narrate it and record it (issue #3744)."""
    narrator = proposer or "external/<your model ID>"
    options = f"--corpus {corpus} --level long --narrator-model {narrator} --record --yes"
    head, sep, prompt = c.commands[0].partition(" -- ")  # options go before the prompt
    command = f"uv run {head} {options}{sep}{prompt}"
    note = (
        ""
        if proposer
        else "The narrator is a Claude Code subagent: when the command waits, give "
        "exchange/Narrator.prompt.md to the explanation-narrator agent."
    )
    return Step("Explain the answer, narrate it and record it", [command], note)


def _circuit(c, out: str) -> list[Step]:
    """A circuit draw: write the task, propose the hypothesis, then review it (#4286)."""
    propose, review = c.commands
    task = Step(
        "Write the circuit's task",
        [f"uv run open-interpretability show {c.record.rsplit('/', 1)[0]}"] if c.record else [],
        f"Write {out}/task.json, a CircuitTask (core/circuit_records.py): the behaviour the "
        "members carry, read from their records, and clean and corrupted prompt pairs of "
        "equal token length. A stale circuit's history is above: its members changed since.",
    )
    probes = (
        f"A reviewer of another model writes {out}/probes.json, a CircuitProbes: holdout "
        "pairs of the same task, and negative tasks the circuit should not carry."
    )
    return [task, Step("Propose the task hypothesis", [f"uv run {propose}"]),
            Step("Review it on the reviewer's probes", [f"uv run {review}"], probes)]  # fmt: skip


def _definition(c) -> list[Step]:
    """A superposition draw first writes its definition, which the scan reads."""
    from openinterpretability.planner_superpositions import SHOW_COMMAND

    shows = [command for command in c.commands if command.startswith(SHOW_COMMAND)]
    return [Step("Write the superposition's definition", [f"uv run {shows[0]}"])] if shows else []


def _scan(c, out, corpus, proposer, submission, provider: str | None = None) -> list[Step]:
    supersedes = f" --supersedes {c.record}" if c.kind in SUPERSEDING_KINDS else ""
    if c.kind == "sister":  # the scan's options carry it; the submit step needs it too
        supersedes = f" --sister-of {c.record}"
    stopped = _STOPPED if c.audit and "--random" in c.audit.split() else _STOPPED_CHOSEN
    reuse = f" --reuse-scan {c.record}" if c.kind in REUSE_KINDS else ""
    audit = f"uv run open-interpretability audit {c.audit} --corpus {corpus}{reuse}"
    if proposer:
        once = "" if c.kind == "sister" else supersedes  # already in c.audit
        command = f"{audit} --agent-model {proposer}{once} --out {submission}"
        return [Step(f"Scan and propose ({_SLOW})", [command], stopped)]
    who = ASKED_PROPOSER if provider else "external/<proposer model ID>"
    submit = (
        f"uv run open-interpretability audit --evidence {out}/ev.json "
        f"--hypothesis {out}/ev.hypothesis.json "
        f"--agent-model {who}{supersedes} --out {submission}"
    )
    prompt = f"{out}/ev.prompt.md"
    propose = (
        _ask("neuron-proposer", prompt, provider)
        if provider
        else _agent("neuron-proposer", prompt, f"{out}/ev.hypothesis.json")
    )
    mock = [] if provider or c.kind == "sister" else [_mock_review(out)]
    submit_note = (
        "If the mock reviewer ran, add --mock-probes <path> (repeat per round) and "
        "--mock-reviewer-model external/<mock reviewer model ID> so provenance.costs records it."
        if mock
        else ""
    )
    return [
        Step(f"Scan ({_SLOW})", [f"{audit} --evidence-out {out}/ev.json"], stopped),
        propose,
        *mock,
        Step("Submit the hypothesis", [submit], submit_note),
    ]


_SLOW = (
    "about 15 min on CPU for a model below 1B parameters, hours above that: run it in the "
    "background, and it prints progress once a minute"
)
_STOPPED_CHOSEN = (
    "If the scan stops because the unit never fires or is default-on, that is a result: "
    "commit the stop record and page it writes under wiki/stops/, run "
    "`uv run open-interpretability priorities prune`, note the unit in the PR, "
    "then mark it ready and land it like any other result (it must be merged, not closed "
    "or left as a draft) before drawing again."
)
_STOPPED = (
    "If the scan stops because the unit never fires or is default-on, that is a result: "
    "commit the draw record it writes under wiki/draws/, note the unit and seed in the PR, "
    "then mark it ready and land it like any other result (it must be merged, not left as "
    "a draft) before drawing again."
)
_NO_REBUILD = (
    "If this stops because the record's corpus can't be rebuilt, the draw is infeasible: close "
    "the claim's PR with that reason and draw again. Don't review on another corpus."
)


def _ask(agent: str, prompt: str, provider: str) -> Step:
    """``agent`` answers ``prompt`` in its own Claude Code session under ``provider`` (#9215).

    Args:
        agent: The agent in ``.claude/agents/``.
        prompt: The prompt file.
        provider: The provider profile.

    Returns:
        One step. Its command prints the model to record and writes the answer's usage.
    """
    command = f"uv run open-interpretability ask --provider {provider} --agent {agent} {prompt}"
    return Step(
        f"Have {provider} answer as `{agent}`: its own Claude Code session answers {prompt}",
        [command],
        "It prints `model: external/<id>`. Record that model as the proposer.",
    )


def _mock_review(out: str) -> Step:
    """Return the pre-submission mock-reviewer step for a driving session (#9212).

    Args:
        out: Exchange directory holding ``ev.json`` and ``ev.hypothesis.json``.

    Returns:
        One step that emits the mock prompt, runs Haiku ``neuron-reviewer``, records its
        usage and measures its probes for up to :data:`MAX_MOCK_REVIEW_ROUNDS` rounds.
    """
    mock_prompt = f"{out}/{MOCK_SUBDIR}/round-1.prompt.md"
    mock_probes = f"{out}/{MOCK_SUBDIR}/round-1.probes.json"
    # Keep mock files in a subfolder so they stay separate from the real review's probes.
    emit = (
        f"uv run open-interpretability review --evidence {out}/ev.json "
        f"--hypothesis {out}/ev.hypothesis.json --emit-prompt {mock_prompt}"
    )
    usage = f"uv run open-interpretability usage <mock reviewer agent ID> --answer {mock_probes}"
    measure = f"uv run open-interpretability measure {out}/ev.json --probes {mock_probes}"
    note = (
        f"Start `neuron-reviewer` with `model: {MOCK_REVIEWER_MODEL}` on {mock_prompt} only "
        "(it sees no activations). Measure its probes above. If specificity or sensitivity "
        "misses its gate, send the failed probes to `neuron-proposer` with SendMessage to "
        f"revise {out}/ev.hypothesis.json, then run round 2 (at most {MAX_MOCK_REVIEW_ROUNDS} "
        "rounds). Never give the mock probes to the real reviewer."
    )
    return Step(
        f"Mock-review the draft before submitting (at most {MAX_MOCK_REVIEW_ROUNDS} rounds)",
        [emit, usage, measure],
        note,
    )


def _agent(agent: str, prompt: str, answer: str) -> Step:
    return Step(
        f"Ask `{agent}` to answer {prompt}, then record its cost",
        [f"uv run open-interpretability usage <agent ID> --answer {answer}"],
        "Give it only that path. Note the model ID it reports.",
    )


def _post(key: str, kind: str) -> Step:
    return Step(
        "Post the result, whatever it is",
        [
            "uv run open-interpretability wiki",
            "uv run open-interpretability priorities prune",  # the unit's file, once done (#8491)
            "make check",
            f'git add wiki && git commit -m "{VERBS[kind]} {key} (<VERDICT>, <balanced accuracy>)"',
            "uv run open-interpretability evidence push",
            "gh pr ready",  # before the push: its CI run is then a full one (#6179)
            "git push",
        ],
        "Run `make lint test` too only if the branch changes a file outside wiki/: CI skips "
        "them for a wiki-only branch (#7390). "
        "Commit the record's .sig if verify printed 'Signed as …'. `evidence push` sends the "
        "record's evidence blobs to their own branch, for CI to upload (issue #3254). Never "
        "abandon a claim silently: if you stop, say why in the PR and land it with only its "
        "ledger entry (wiki/ledger/), so the draw still counts. Don't close it.",
    )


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
    "opposite_pole": "Explore",
    "sister": "Sister study of",
    "superposition": "Explore",
    "explanation": "Explain",
    "circuit": "Circuit study of",
}


def render(steps_: list[Step]) -> str:
    """The steps as a numbered list, with each command after a ``$``."""
    lines = []
    for n, step in enumerate(steps_, 1):
        lines.append(f"{n}. {step.title}")
        lines += [f"   $ {command}" for command in step.commands]
        if step.note:
            lines.append(f"   {step.note}")
    return "\n".join(lines)
