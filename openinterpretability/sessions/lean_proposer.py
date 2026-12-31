"""Propose a hypothesis with a few plain API calls, with no Claude Code session (#10093).

A session measured its drafts with commands, and read its whole conversation again at each
step. Here this process does the measuring. The model first gives several readings and test
texts. It gets their measured strengths and writes texts that could break its best reading.
Then it writes the claim. A revision after a mock review (:mod:`.ask_mock_review`) is one call.

The proposer may measure (``docs/PROTOCOL.md`` §2). The reviewer never sees these texts.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.sessions import ask_direct

if TYPE_CHECKING:
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.core.schemas import ScanEvidence
    from openinterpretability.sessions.providers import Provider

FIRST, SECOND = (30, 45), (22, 36)  # the fewest and the most texts of each batch
EVIDENCE = "ev.json"  # the scan's evidence, next to its prompt
FIRST_PROMPT = "ev.prompt.md"  # any other prompt asks for a revision
READ = """# Work in steps

You will write the final object later. A text is ACTIVE when any of its tokens reaches {line} of
the recorded maximum. First find out what the unit does on texts that you choose. Reply now with
{{"readings": [4 different readings, one sentence each], "texts": [40 short texts, 5 to 25 words
each]}}. Choose texts that separate the readings: the trigger in new contexts, near misses that
share its words or topic, plain everyday prose, other languages, code, lists. Don't copy the top
examples."""
BREAK = """Measured (strength as a share of the maximum, and the token where it peaks):
{table}

Compare the readings with these numbers. Reply with {{"reading": your best reading now, in one or
two sentences that let a stranger label any text, "texts": [30 new texts]}}. Make 20 that the
reading says are quiet but that could break it, and 10 that it says are active in contexts you have
not tried. Make 8 of the 20 long: 40 to 70 words of plain running prose, as a reviewer's hard
negatives often are. One weak token anywhere makes a long text ACTIVE."""
WRITE = """Measured:
{table}

Now write the final object in the response schema. The explanation must predict every measured
text: name what fires, including weak and surprising classes, and name what stays quiet. If long
plain prose crossed the line, say which tokens fire weakly there, so the rule labels long texts.
State a general rule first, and don't list single words unless the unit is a word list. Put 20 to
30 measured texts in self_checks, labelled by your explanation. Give 5 to 8 counterfactual pairs
built from measured texts."""
DISAGREE = """Jev read your claim on mined near misses and your self_checks, and the unit was
measured on each (#12292):
{report}

Where the unit fires and the claim says inactive, the claim is too narrow, and the reviewer's hard
negatives will fail specificity: widen the claim to cover the text, or name its exception class.
Where the unit is quiet and the claim says active, narrow the claim to what fires. Jev can misread
a claim: if yours predicts what the unit did, make its wording plainer. Reply with the revised
final object in the response schema."""


def texts_of(text: str, limits: tuple[int, int]) -> list[str]:
    """The test texts in an answer.

    Args:
        text: The answer's JSON text.
        limits: The fewest and the most texts.

    Returns:
        The texts, without the blank ones.

    Raises:
        ValueError: The answer is not an object, or has too few or too many texts.

    Examples:
        >>> texts_of('{"texts": ["a", " "]}', (1, 2))
        ['a']
        >>> texts_of('{"texts": []}', (1, 2))
        Traceback (most recent call last):
        ...
        ValueError: give 1 to 2 texts, not 0
    """
    found = json.loads(text)
    items = found.get("texts") if isinstance(found, dict) else None
    kept = [str(t).strip() for t in items or [] if str(t).strip()]
    if not limits[0] <= len(kept) <= limits[1]:
        raise ValueError(f"give {limits[0]} to {limits[1]} texts, not {len(kept)}")
    return kept


def table(texts: list[str], measure: Callable[[str], tuple[float, str] | None], line: float) -> str:
    """One row for each text, with its measured strength.

    Args:
        texts: The texts.
        measure: Gives a text's peak as a share of the maximum, and its peak token, or None.
        line: The share from which a text is active.

    Returns:
        The rows.

    Examples:
        >>> print(table(["a", "b"], {"a": (0.5, " x")}.get, 0.25))
        - 0.50 ACTIVE peak ' x' | a
        - unmeasured | b
    """
    rows = []
    for text in texts:
        found = measure(text)
        if found is None:
            rows.append(f"- unmeasured | {text}")
            continue
        state = "ACTIVE" if found[0] >= line else "quiet"
        rows.append(f"- {found[0]:.2f} {state} peak {found[1]!r} | {text}")
    return "\n".join(rows)


def measurer(evidence_file: Path) -> Callable[[str], tuple[float, str] | None]:
    """A function that measures a text on the unit of ``evidence_file``.

    Args:
        evidence_file: The scan's evidence.

    Returns:
        A function from a text to its peak as a share of the maximum, and its peak token.

    Raises:
        ask_direct.DirectError: The evidence has no positive maximum.
    """
    from openinterpretability.agents.proposer_refine import peak_reading
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import ScanEvidence
    from openinterpretability.harness.units import submission_unit

    evidence = ScanEvidence.model_validate_json(evidence_file.read_text())
    scale = max((e.max_activation for e in evidence.top_examples), default=0.0)
    if scale <= 0.0:
        raise ask_direct.DirectError("the evidence has no positive maximum")
    # The CPU and float32, as `measure` uses, so that a text reads the same in both. The loop
    # keeps a loaded model, so this loads it once.
    runner = _load_runner(evidence.identifier.model_name, "cpu", "float32")
    unit = submission_unit(evidence)

    def measure(text: str) -> tuple[float, str] | None:
        """Measure one text.

        Args:
            text: The text.
        """
        found = peak_reading(runner, unit, text)
        return None if found is None else (found[0] / scale, found[1])

    return measure


def refiner(evidence_file: Path) -> Callable[[HypothesisDraft], tuple[str, int]]:
    """A function that measures a draft on the unit of ``evidence_file`` (#10244).

    Args:
        evidence_file: The scan's evidence.

    Returns:
        A function from a draft to the feedback and the failure count of
        :func:`.proposer_refine.measure_round`: its pairs, ordinary prose, its boundary probes
        and its mechanism, measured on the loaded model.
    """
    from openinterpretability.agents.proposer_refine import measure_round
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import ScanEvidence

    evidence = ScanEvidence.model_validate_json(evidence_file.read_text())
    runner = _load_runner(evidence.identifier.model_name, "cpu", "float32")  # the measurer's

    def refine(claim: HypothesisDraft) -> tuple[str, int]:
        """Measure one draft.

        Args:
            claim: The draft.
        """
        return measure_round(
            runner, evidence.identifier, evidence.top_examples, claim,
            head_profile=evidence.head_profile, dictionary_profile=evidence.dictionary_profile,
            first_token_floor=bool(evidence.first_token_floor),
            superposition_profile=evidence.superposition_profile,
        )  # fmt: skip

    return refine


def _disagreements(evidence: ScanEvidence, claim: HypothesisDraft) -> str | None:
    """List where ``claim`` and the unit of ``evidence`` disagree, with Jev (#9221, #12292).

    Args:
        evidence: The scan's evidence, for a detector claim.
        claim: The draft.

    Returns:
        The report of :func:`.measure_disagreements.format_disagreements`, or None when it
        lists no disagreement or Jev fails. The check only advises.
    """
    import click

    from openinterpretability.cli import _load_runner
    from openinterpretability.core.exceptions import AgentError
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.loops import experiment_loop as el
    from openinterpretability.scans.measure_disagreements import (
        disagreements_report,
        format_disagreements,
    )

    runner = _load_runner(evidence.identifier.model_name, "cpu", "float32")  # the measurer's
    try:
        report = disagreements_report(runner, evidence, claim, ReviewPolicy())
    except (AgentError, click.ClickException) as exc:
        el.say(f"the disagreements check was skipped: {exc}")
        return None
    if not report["too_narrow_total"] and not report["too_broad_total"]:
        return None
    return format_disagreements(report)


def _checker(evidence_file: Path) -> Callable[[HypothesisDraft], str | None]:
    """A function that lists where a draft's claim and the unit disagree (#12292).

    Args:
        evidence_file: The scan's evidence.

    Returns:
        :func:`_disagreements` on the scan, or a function that gives None when there is no
        TypeSafe key or the claim is inverse: the check reads detector claims only.
    """
    from functools import partial

    from openinterpretability.agents import jev
    from openinterpretability.core.exceptions import AgentError
    from openinterpretability.core.schemas import ScanEvidence

    try:
        jev.api_key()
    except AgentError:
        return lambda _claim: None
    evidence = ScanEvidence.model_validate_json(evidence_file.read_text())
    if evidence.claim == "inverse":
        return lambda _claim: None
    return partial(_disagreements, evidence)


def clipped(found: object) -> object:
    """An answer with only its first ``MAX_SELF_CHECKS`` self_checks.

    A model that lists one self_check too many would otherwise lose a whole answer (#12783).

    Args:
        found: The answer's parsed JSON.

    Returns:
        The same answer, with its self_checks cut to the limit.

    Examples:
        >>> checks = [{"text": f"t{i}", "predicted_active": True} for i in range(31)]
        >>> len(clipped({"self_checks": checks})["self_checks"])
        30
        >>> clipped(["not", "an", "object"])
        ['not', 'an', 'object']
    """
    from openinterpretability.core.runtime.self_check import MAX_SELF_CHECKS

    if isinstance(found, dict) and isinstance(found.get("self_checks"), list):
        found["self_checks"] = found["self_checks"][:MAX_SELF_CHECKS]
    return found


def _read_draft(text: str) -> HypothesisDraft:
    """Read a draft from an answer's JSON text, after :func:`clipped`.

    Args:
        text: The answer's JSON text.
    """
    from openinterpretability.agents.proposer import HypothesisDraft

    return HypothesisDraft.model_validate(clipped(json.loads(text)))


def _first_claim(
    ask: Callable[[str, Callable[[str], object]], object],
    task: str,
    prompt: Path,
    measure: Callable[[str], tuple[float, str] | None] | None,
    refine: Callable[[HypothesisDraft], tuple[str, int]] | None,
    check: Callable[[HypothesisDraft], str | None] | None,
) -> HypothesisDraft:
    """Write the first claim in one conversation, with measured texts between its steps.

    Args:
        ask: Sends one user message and returns its checked answer.
        task: The prompt's task.
        prompt: ``ev.prompt.md``, next to the scan's evidence.
        measure: Measures a text, or None for :func:`measurer`.
        refine: Measures a draft, or None for :func:`refiner`.
        check: Lists a draft's disagreements, or None for :func:`_checker`.

    Returns:
        The claim, after one revision for the disagreements and the refine rounds.
    """
    from openinterpretability.agents.proposer_refine import REFINE_ROUNDS
    from openinterpretability.core.schemas import ReviewPolicy

    draft = _read_draft
    evidence = prompt.with_name(EVIDENCE)
    line = ReviewPolicy().activation_threshold
    measure = measure or measurer(evidence)
    first = ask(f"{task}\n\n{READ.format(line=line)}", lambda t: texts_of(t, FIRST))
    second = ask(BREAK.format(table=table(first, measure, line)), lambda t: texts_of(t, SECOND))
    claim = ask(WRITE.format(table=table(second, measure, line)), draft)
    if report := (check or _checker(evidence))(claim):  # the reviewer's hard negatives, first
        claim = ask(DISAGREE.format(report=report), draft)
    refine = refine or refiner(evidence)
    for _ in range(REFINE_ROUNDS):  # unmeasured pairs failed the counterfactual gate (#10244)
        feedback, failures = refine(claim)
        if not failures:
            break
        claim = ask(feedback, draft)
    return claim


def propose(
    provider: Provider,
    prompt: Path,
    send: Callable[[Provider, dict], dict] | None = None,
    measure: Callable[[str], tuple[float, str] | None] | None = None,
    refine: Callable[[HypothesisDraft], tuple[str, int]] | None = None,
    check: Callable[[HypothesisDraft], str | None] | None = None,
) -> Path:
    """Have ``provider`` answer a proposer prompt, and write the hypothesis and its usage.

    A ``DirectError`` comes from :func:`.ask_direct.valid` when no answer is valid.

    Args:
        provider: The provider profile.
        prompt: ``ev.prompt.md``, or the revision prompt of a mock review.
        send: Sends one request body and returns the response.
        measure: Measures a text (:func:`measurer`), by default on the scan's model.
        refine: Measures a draft (:func:`refiner`), by default on the scan's model. While it
            finds a failure, the claim is asked for again with the measurement, for up to
            ``REFINE_ROUNDS`` more calls.
        check: Lists where a draft's claim and the unit disagree (:func:`_checker`), by default
            on the scan's model. When it lists any, the claim is asked for again once with the
            list, before the refine rounds.

    Returns:
        The hypothesis file.
    """
    system, task, path = ask_direct.split_prompt(prompt.read_text())
    messages: list[dict] = []
    requests: list = []

    def ask(text: str, read):
        """Send one step of the conversation, and return its checked answer.

        Args:
            text: The user's message.
            read: Reads the answer's JSON text.
        """
        messages.append({"role": "user", "content": f"{text}\n\n{ask_direct.ONLY_JSON}"})
        found, used = ask_direct.valid(provider, system, messages, read, send)
        requests.extend(used)
        return found

    if prompt.name == FIRST_PROMPT:
        claim = _first_claim(ask, task, prompt, measure, refine, check)
    else:  # a mock review's revision: the prompt holds the draft and the measured probes
        claim = ask(task, _read_draft)
    path.write_text(claim.model_dump_json(indent=2) + "\n")
    ask_direct.write_usage(provider, path, requests, [])
    return path


def direct_answer(args: list[str]) -> str | None:
    """Answer an ``ask`` command for the proposer or the reviewer with plain API calls.

    Args:
        args: The ``ask`` command's arguments.

    Returns:
        The model to record, or None when a session has to answer.
    """
    from openinterpretability.cli.runs.cli_loop import _asked_model
    from openinterpretability.loops import experiment_loop as el
    from openinterpretability.sessions import providers

    if args[args.index("--agent") + 1] != "neuron-proposer":
        return ask_direct.direct_review(args)
    name = args[args.index("--provider") + 1]
    provider = providers.load(name)
    if not ask_direct.supported(provider):
        return None
    try:
        path = propose(provider, Path(args[-1]))
    except ask_direct.DirectError as exc:
        return ask_direct.fall_back(provider, exc)
    el.say(f"{name} wrote {path} with plain calls")
    return _asked_model(name)
