"""The steps of one drawn experiment as exact commands: claim, read the history, run, post.

``open-interpretability next --steps`` prints them. A driving agent then runs them in order. It
does not work them out again from the skills and ``docs/PROTOCOL.md`` on every
experiment. The skills stay the reference for *why*. This is only the *what*, filled in
for the draw.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import UTC, datetime

from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR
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


@dataclass(frozen=True)
class Step:
    """One step of a draw: a title, the commands to run and a note."""

    title: str
    commands: list[str] = field(default_factory=list)
    note: str = ""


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
) -> list[Step]:
    """Return every step of ``plan``'s draw.

    A ``proposer`` or ``reviewer`` of None, or one named ``external/…``, means that a
    Claude Code subagent answers a prompt that the CLI writes. A new scan reads ``corpus``.
    With ``weekly_corpus``, it uses the model's shared weekly corpus. With ``fresh_corpus``,
    it builds one from the draw's seed. A review of a record reads the corpus that the
    record scanned, whichever these say. ``ledger`` is the draw's ledger entry
    (:mod:`openinterpretability.core.ledger`), which the claim commits. ``judge``, when
    given with an API ``reviewer``, passes ``--judge-model`` to ``verify``.
    """
    c = plan.choice
    slug = draw_slug(c)
    key = claim_key(slug) if slug else "<KEY>"
    out = f"{DEFAULT_EXCHANGE_DIR}/{key}"
    corpus, build = _corpus(c, out, corpus, plan.seed, fresh_corpus, weekly_corpus, week)
    run = _run(c, key, out, corpus, _api(proposer), _api(reviewer), _api(judge))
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


def _run(c, key, out, corpus, proposer, reviewer, judge: str | None = None) -> list[Step]:
    if c.kind == "explanation":
        return [_explain(c, corpus, proposer)]
    if c.kind == "circuit":
        return _circuit(c, out)
    if c.kind == "reevaluate":
        command = f"uv run open-interpretability reevaluate --record {c.record}"
        return [Step("Re-evaluate (no LLM calls)", [command])]
    extra = {"judge": judge} if judge else {}
    if c.kind in REVIEW_KINDS:
        return _review(c.record, out, corpus, reviewer, independent=True, **extra)
    submission = f"submissions/{key}.json"
    scan = _scan(c, out, corpus, proposer, submission)
    review = _review(submission, out, corpus, reviewer, independent=False, **extra)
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


def _scan(c, out, corpus, proposer, submission) -> list[Step]:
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
    submit = (
        f"uv run open-interpretability audit --evidence {out}/ev.json "
        f"--hypothesis {out}/ev.hypothesis.json "
        f"--agent-model external/<proposer model ID>{supersedes} --out {submission}"
    )
    return [
        Step(f"Scan ({_SLOW})", [f"{audit} --evidence-out {out}/ev.json"], stopped),
        _agent("neuron-proposer", f"{out}/ev.prompt.md", f"{out}/ev.hypothesis.json"),
        Step("Submit the hypothesis", [submit]),
    ]


_SLOW = (
    "about 15 min on CPU for a model below 1B parameters, hours above that: run it in the "
    "background, and it prints progress once a minute"
)
_STOPPED_CHOSEN = (
    "If the scan stops because the unit never fires or is default-on, that is a result: "
    "commit the stop record and page it writes under wiki/stops/, note the unit in the PR, "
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
_INDEPENDENT = (
    "The reviewer's model must differ from the record's proposer; if it doesn't, "
    "say so in the PR instead of claiming independence."
)


def _agent(agent: str, prompt: str, answer: str) -> Step:
    return Step(
        f"Ask `{agent}` to answer {prompt}, then record its cost",
        [f"uv run open-interpretability usage <agent ID> --answer {answer}"],
        "Give it only that path. Note the model ID it reports.",
    )


def _review(
    audit_file, out, corpus, reviewer, independent: bool, judge: str | None = None
) -> list[Step]:
    note = _INDEPENDENT if independent else ""
    if reviewer:
        # API reviewers verify in one command, optionally with a faster judge backend (#8212).
        judge_opt = f" --judge-model {judge}" if judge else ""
        command = (
            f"uv run open-interpretability verify --audit-file {audit_file} --corpus {corpus} "
            f"--agent-model {reviewer}{judge_opt}"
        )
        return [Step("Review", [command], note)]
    review = (
        f"uv run open-interpretability review --audit-file {audit_file} "
        f"--probes {out}/review.probes.json --agent-model external/<reviewer model ID> "
        f"--explanation-scores {out}/score.scores.json"
    )
    return [
        *_review_prompts(audit_file, out, corpus),
        _parallel_review_and_judges(out),
        _token_check(audit_file, out),
        _score_step(out),
        Step("Review", [review], note),
    ]


def _review_prompts(audit_file, out, corpus) -> list[Step]:
    """Emit the reviewer prompt and held-out judge task before starting the subagents (#8211).

    Args:
        audit_file: Submission or record path under review.
        out: Exchange directory for prompt and task files.
        corpus: Scan corpus path for held-out windows.

    Returns:
        Two steps that write the reviewer prompt and the judge task.
    """
    emit_review = (
        f"uv run open-interpretability review --audit-file {audit_file} "
        f"--emit-prompt {out}/review.prompt.md"
    )
    emit_score = (
        f"uv run open-interpretability score --audit-file {audit_file} --corpus {corpus} "
        f"--emit-task {out}/score.task.json"
    )
    return [
        Step("Write the reviewer prompt", [emit_review]),
        Step("Draw held-out windows for the judges", [emit_score]),
    ]


def _parallel_review_and_judges(out) -> Step:
    """Start the reviewer and both judges in parallel, keeping each prompt isolated (#8211).

    Args:
        out: Exchange directory containing the prompt files and answers.

    Returns:
        One step that runs all three subagents in parallel and records their usage.
    """
    return Step(
        f"Ask `neuron-reviewer` to answer {out}/review.prompt.md, one `explanation-judge` to "
        f"answer {out}/score.detection.prompt.md, and a second to answer "
        f"{out}/score.fuzzing.prompt.md (if written) in parallel, then record costs",
        [
            f"uv run open-interpretability usage <reviewer agent ID> "
            f"--answer {out}/review.probes.json",
            f"uv run open-interpretability usage <first judge agent ID> "
            f"--answer {out}/score.detection.json",
            f"uv run open-interpretability usage <second judge agent ID> "
            f"--answer {out}/score.fuzzing.json",
        ],
        "Start all three subagents in parallel in one turn: the judges need only the submission, "
        "not the probes. Give each only its own path so the reviewer stays isolated. "
        "Note the model IDs they report.",
    )


def _token_check(audit_file, out) -> Step:
    """Show the reviewer its probes as tokens so it can fix split guesses.

    Args:
        audit_file: Submission or record path under review.
        out: Exchange directory containing ``review.probes.json``.

    Returns:
        The token-check step for the reviewer subagent.
    """
    check = (
        f"uv run open-interpretability review --audit-file {audit_file} "
        f"--check-probes {out}/review.probes.json"
    )
    return Step(
        "Show the reviewer its probes as tokens (every review)",
        [check],
        f"Send the same reviewer {out}/review.check.prompt.md with SendMessage; "
        "it rewrites the probes. Don't skip it: reviewers label by words, and a wrong "
        "guess about a token split fails correct hypotheses (issue #3592). If it changed "
        "any probe, run the check again, so new probes are checked too, until it "
        "changes none (at most 3 rounds).",
    )


def _score_step(out) -> Step:
    """Compute explanation scores from the two judges' answers.

    Args:
        out: Exchange directory containing ``score.task.json``.

    Returns:
        The scoring step that reads both judge answer files.
    """
    score = (
        f"uv run open-interpretability score --task {out}/score.task.json "
        "--judge-model external/<judge model ID>"
    )
    return Step("Score", [score])


def _post(key: str, kind: str) -> Step:
    return Step(
        "Post the result, whatever it is",
        [
            "uv run open-interpretability wiki",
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
