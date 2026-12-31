"""Private step-building helpers and prompt constants for :mod:`.draw_steps`."""

from __future__ import annotations

import json
import shlex

from openinterpretability.loops.draw_review import ASKED_PROPOSER, NO_OTHERS, Others, Step
from openinterpretability.planning.planner import Candidate
from openinterpretability.sessions.ask_mock_review import mock_step
from openinterpretability.sessions.mock_review import (
    MAX_MOCK_REVIEW_ROUNDS,
    MOCK_REVIEWER_MODEL,
    MOCK_SUBDIR,
)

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


def _corpus(
    c, out, corpus, seed, fresh: bool, weekly: bool = False, week: str | None = None
) -> tuple[str, list[Step]]:
    """Return the corpus that the draw reads, and the steps that build it, if any.

    Args:
        c: Planner candidate for the draw.
        out: Exchange directory path for the draw's artifacts.
        corpus: Fallback corpus path when no build step applies.
        seed: Draw seed for naming a fresh corpus file.
        fresh: When True, emit a step that builds a fresh seeded corpus.
        weekly: When True, emit a step that builds or reuses the weekly corpus.
        week: Optional ISO week string overriding the current week.
    """
    from openinterpretability.loops import draw_steps

    if c.kind in draw_steps.REVIEW_KINDS:
        scanned = f"{out}/scan-corpus.jsonl"
        command = f"uv run open-interpretability corpus --same-as {c.record} --out {scanned}"
        return scanned, [Step("Rebuild the corpus the record scanned", [command], _NO_REBUILD)]
    if fresh and c.kind in draw_steps.SCAN_KINDS:
        # Not under `out`: an explore draw's key can be unknown until its scan starts.
        built = f"{draw_steps.DEFAULT_EXCHANGE_DIR}/fresh/corpus-{seed}.jsonl"
        command = f"uv run open-interpretability corpus --seed {seed} --out {built}"
        return built, [Step("Build a fresh scan corpus (about a minute)", [command])]
    if weekly and c.kind in draw_steps.SCAN_KINDS:
        from openinterpretability.corpora.weekly_corpus import iso_week, validate_week, weekly_path

        wk = iso_week() if week is None else validate_week(week)
        built = str(weekly_path(c.model, wk))
        command = (
            f"uv run open-interpretability corpus --weekly {c.model} --week {wk} --out {built}"
        )
        return built, [Step("Build or reuse this week's scan corpus", [command])]
    return corpus, []


def _api(model: str | None) -> str | None:
    """Return ``model`` when it names an API model, or ``None`` for external or unset models.

    Args:
        model: Model identifier string or ``None``.
    """
    return None if model is None or model.startswith("external/") else model


def _claim(c: Candidate, key: str, seed: int, known: bool, ledger: str | None = None) -> Step:
    """Return the step that creates the claim branch and draft PR.

    Args:
        c: Planner candidate for the draw.
        key: Claim key for the branch name and commit message.
        seed: Draw seed written in the PR body.
        known: True when the planner knows the unit slug before scanning.
        ledger: Optional ledger file path to commit with the claim.
    """
    from openinterpretability.loops import draw_steps

    branch = draw_steps.claim_branch(c.kind, key)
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
            "the scan (a later step), then claim with the slug its `Unit:` line names, '/' → '-', "
            "in place of `<KEY>`. Keep the time at the end of the branch name (#5206)."
        )
    )
    return Step("Claim it before any other work", commands, note)


def _history(c: Candidate) -> Step:
    """Return the step that displays the unit's prior history.

    Args:
        c: Planner candidate naming the record or unit slug.
    """
    unit_dir = c.record.rsplit("/", 1)[0] if c.record else f"wiki/experiments/{c.slug}"
    title = (
        "Read the VERIFIED pole's history (its explanation is the hypothesis under test)"
        if c.kind == "sister"
        else "Read the history (revisions must address the failed gates and probes it lists)"
    )
    return Step(title, [f"uv run open-interpretability show {unit_dir}"])


def _run(c, key, out, corpus, proposer, reviewer, others: Others = NO_OTHERS) -> list[Step]:
    """Return the execution steps for the candidate's draw kind.

    Args:
        c: Planner candidate for the draw.
        key: Claim key naming the output submission file.
        out: Exchange directory path for intermediate artifacts.
        corpus: Corpus path for scan or explanation commands.
        proposer: API proposer model name, or ``None`` for an external agent.
        reviewer: API reviewer model name, or ``None`` for an external agent.
        others: Provider and judge overrides for the review and proposal steps.
    """
    from openinterpretability.loops import draw_steps

    if c.kind == "explanation":
        return [_explain(c, corpus, proposer)]
    if c.kind == "circuit":
        return _circuit(c, out, proposer, reviewer)
    if c.kind == "reevaluate":
        command = f"uv run open-interpretability reevaluate --record {c.record}"
        return [Step("Re-evaluate (no LLM calls)", [command])]
    if c.kind in draw_steps.REVIEW_KINDS:
        return draw_steps._review(c.record, out, corpus, reviewer, independent=True, others=others)
    submission = f"submissions/{key}.json"
    scan = _scan(c, out, corpus, proposer, submission, others.proposer_provider)
    review = draw_steps._review(submission, out, corpus, reviewer, independent=False, others=others)
    return [*_definition(c), *scan, *review]


def _explain(c, corpus: str, proposer: str | None) -> Step:
    """An explanation draw: explain the answer, narrate it and record it (issue #3744).

    Args:
        c: Planner candidate carrying the base explain command.
        corpus: Corpus path for the explain command.
        proposer: API narrator model name, or ``None`` for a subagent narrator.
    """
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


def _circuit(c, out: str, proposer=None, reviewer=None) -> list[Step]:
    """A circuit draw: write the task, propose the hypothesis, then review it (#4286).

    Args:
        c: Planner candidate holding circuit propose and review commands.
        out: Exchange directory path where task and probe JSON files go.
        proposer: API proposer model name, or ``None`` for an external agent.
        reviewer: API reviewer model name, or ``None`` for an external agent.
    """
    if c.prompt is not None and proposer and reviewer:
        return _api_circuit(c, out, proposer, reviewer)
    propose, review = c.commands
    first = (
        ""
        if c.prompt is None
        else "The first pair's clean prompt is this text, exactly, as a JSON string: "
        f"{json.dumps(c.prompt, ensure_ascii=False)}. Its `good` is the model's top token. "
    )
    task = Step(
        "Write the circuit's task",
        [f"uv run open-interpretability show {c.record.rsplit('/', 1)[0]}"] if c.record else [],
        f"Write {out}/task.json, a CircuitTask (core/records/circuit_records.py): the behaviour "
        "the members carry, read from their records, and clean and corrupted prompt pairs of "
        "equal token length. A stale circuit's history is above: its members changed since. "
        f"{first}"
        f"Then run `uv run open-interpretability circuits check-task --model {c.model} "
        f"--task {out}/task.json`, and fix each pair that it names (#4488).",
    )
    probes = (
        f"A reviewer of another model writes {out}/probes.json, a CircuitProbes: holdout "
        "pairs of the same task, and negative tasks the circuit should not carry."
    )
    return [task, Step("Propose the task hypothesis", [f"uv run {propose}"]),
            Step("Review it on the reviewer's probes", [f"uv run {review}"], probes)]  # fmt: skip


def _api_circuit(c, out: str, proposer: str, reviewer: str) -> list[Step]:
    """A circuit draw whose task and probes are written by API models (#4488).

    Args:
        c: Planner candidate with the circuit's slug and the task's clean prompt.
        out: Exchange directory path for the draw's files.
        proposer: API model that writes the task.
        reviewer: API model that writes the probes.
    """
    run = "uv run open-interpretability circuits"
    unit = f"--model {c.model} --circuit {c.slug.rsplit('/', 1)[1]}"
    task, words = f"{out}/task.json", f"{out}/explanation.txt"
    hypothesis, probes = f"{out}/hypothesis.json", f"{out}/probes.json"
    prompt = shlex.quote(f"--prompt={c.prompt}")  # "=" keeps a prompt that starts with "-"
    return [
        Step(
            "Write the circuit's task",
            [f"{run} write-task {unit} {prompt} --agent-model {proposer} "
             f"--explanation-out {words} --out {task}"],
        ),
        Step(
            "Propose the task hypothesis",
            [f"{run} propose {unit} --task {task} --explanation-file {words} "
             f"--agent-model {proposer} --out {hypothesis}"],
        ),
        Step(
            "Write the reviewer's probes",
            [f"{run} write-probes --hypothesis {hypothesis} --agent-model {reviewer} "
             f"--out {probes}"],
        ),
        Step(
            "Review it on the reviewer's probes",
            [f"{run} review --hypothesis {hypothesis} --probes {probes}"],
        ),
    ]  # fmt: skip


def _definition(c) -> list[Step]:
    """A superposition draw first writes its definition, which the scan reads.

    Args:
        c: Planner candidate whose commands may start with a superposition show command.
    """
    from openinterpretability.planning.planner_superpositions import SHOW_COMMAND

    shows = [command for command in c.commands if command.startswith(SHOW_COMMAND)]
    return [Step("Write the superposition's definition", [f"uv run {shows[0]}"])] if shows else []


def _is_random_audit(audit: str | None) -> bool:
    """Return whether ``audit`` options select a unit at random.

    Args:
        audit: CLI option string for ``open-interpretability audit``, or ``None``.

    Returns:
        True when ``--random`` or ``--selection random`` appears in ``audit``.
    """
    return audit is not None and ("--random" in audit.split() or "--selection random" in audit)


def _with_window(model: str, audit: str | None) -> str | None:
    """Return ``audit`` with the model's configured scan window when it names no window.

    A follow-up copies the window of the record it follows. A record from before #8279 has no
    window. Its follow-up scan then stops on a long corpus document (#4324). This function adds
    the window from ``[tool.openinterpretability.window_tokens]``.

    Args:
        model: Model name of the draw.
        audit: CLI option string for ``open-interpretability audit``, or ``None``.

    Returns:
        ``audit``, with ``--window-tokens <n>`` added when it has none and ``model`` has one.

    Examples:
        >>> _with_window("no/such-model", "--model no/such-model")
        '--model no/such-model'
        >>> _with_window("EleutherAI/pythia-70m", "--model x --window-tokens 64")
        '--model x --window-tokens 64'
    """
    from openinterpretability.planning import planner

    if audit is None or "--window-tokens" in audit.split():
        return audit
    window = planner.configured_windows().get(model)
    return f"{audit} --window-tokens {window}" if window else audit


def _scan(c, out, corpus, proposer, submission, provider: str | None = None) -> list[Step]:
    """Return the scan, proposal, mock-review, and submission steps for a scan draw.

    Args:
        c: Planner candidate for the draw.
        out: Exchange directory path for evidence, hypothesis, and mock-review files.
        corpus: Corpus path for the audit scan.
        proposer: API proposer model name, or ``None`` for an external agent.
        submission: Output path for the final submission JSON file.
        provider: Optional provider profile that runs ``neuron-proposer`` in its own session.
    """
    from openinterpretability.loops import draw_steps

    supersedes = f" --supersedes {c.record}" if c.kind in draw_steps.SUPERSEDING_KINDS else ""
    if c.kind == "sister":  # the scan's options carry it; the submit step needs it too
        supersedes = f" --sister-of {c.record}"
    stopped = _STOPPED if _is_random_audit(c.audit) else _STOPPED_CHOSEN
    audit = f"uv run open-interpretability audit {_with_window(c.model, c.audit)} --corpus {corpus}"
    audit += f" --reuse-scan {c.record}" if c.kind in draw_steps.REUSE_KINDS else ""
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
    mock = []
    if c.kind != "sister":
        mock = [mock_step(out, provider) if provider else _mock_review(out)]
    submit_note = (
        "If the mock reviewer ran, add --mock-probes <path> (repeat per round) and "
        "--mock-reviewer-model external/<mock reviewer model ID> so provenance.costs records it."
        if mock and not provider  # the runner of `ask` steps adds them (#9514)
        else ""
    )
    return [
        Step(f"Scan ({_SLOW})", [f"{audit} --evidence-out {out}/ev.json"], stopped),
        propose,
        *mock,
        Step("Submit the hypothesis", [submit], submit_note),
    ]


def _ask(agent: str, prompt: str, provider: str) -> Step:
    """``agent`` answers ``prompt`` under ``provider``, with plain API calls or a session (#9215).

    Args:
        agent: The agent in ``.claude/agents/``.
        prompt: The prompt file.
        provider: The provider profile.

    Returns:
        One step. Its command prints the model to record and writes the answer's usage.
    """
    command = f"uv run open-interpretability ask --provider {provider} --agent {agent} {prompt}"
    return Step(
        f"Have {provider} answer as `{agent}`: `ask` answers {prompt}, with plain API calls or "
        "a Claude Code session",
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
    """Return the step that asks a subagent to answer ``prompt`` and logs usage.

    Args:
        agent: Subagent name to invoke.
        prompt: Prompt file path for the subagent.
        answer: Expected output file path for usage accounting.
    """
    return Step(
        f"Ask `{agent}` to answer {prompt}, then record its cost",
        [f"uv run open-interpretability usage <agent ID> --answer {answer}"],
        "Give it only that path. Note the model ID it reports.",
    )


def _post(key: str, kind: str) -> Step:
    """Return the final step that builds the wiki, checks records, and pushes the PR.

    Args:
        key: Claim key for the commit message.
        kind: Draw kind selecting the commit message verb.
    """
    from openinterpretability.loops import draw_steps

    return Step(
        "Post the result, whatever it is",
        [
            "uv run open-interpretability wiki",
            "uv run open-interpretability priorities prune",  # the unit's file, once done (#8491)
            "make check",
            f'git add wiki && git commit -m "{draw_steps.VERBS[kind]} {key} '
            '(<VERDICT>, <balanced accuracy>)"',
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
