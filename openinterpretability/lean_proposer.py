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

from openinterpretability import ask_direct

if TYPE_CHECKING:
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.providers import Provider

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
two sentences that let a stranger label any text, "texts": [30 new short texts]}}. Make 20 that
the reading says are quiet but that could break it, and 10 that it says are active in contexts
you have not tried."""
WRITE = """Measured:
{table}

Now write the final object in the response schema. The explanation must predict every measured
text: name what fires, including weak and surprising classes, and name what stays quiet. State a
general rule first, and don't list single words unless the unit is a word list. Put 20 to 30
measured texts in self_checks, labelled by your explanation. Give 5 to 8 counterfactual pairs
built from measured texts."""
JEV = """Jev, a reader model, read your explanation and said what it predicts for each text below.
The unit was then measured on each text. The texts come from the corpus, not from you, and the
reviewer will write texts like them.

{report}

Revise the object so that the explanation predicts what the unit did:
- Unit fires, claim says inactive: widen the explanation to cover the text, or name its class as
  active. Never leave the text out.
- Unit quiet, claim says active: narrow the explanation to what fires.
Change the counterfactuals and self_checks to agree with the new explanation. Jev can misread an
explanation. If yours already predicts what the unit did, make its wording plainer."""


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


def jev_checker(evidence_file: Path) -> Callable[[HypothesisDraft], str | None]:
    """A function that lists the mined texts where Jev's reading of a draft is wrong (#12292).

    It runs the check of ``measure --disagreements`` (#9221). The unit is measured on near misses
    from the corpus and on the draft's ``self_checks``, and Jev reads the explanation on each.

    Args:
        evidence_file: The scan's evidence.

    Returns:
        A function from a draft to the report of
        :func:`.measure_disagreements.format_disagreements`. It gives None when nothing
        disagrees, with no TypeSafe key, or when the check fails, because the check only advises.
    """
    import click

    from openinterpretability.agents import jev
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.exceptions import AgentError
    from openinterpretability.core.schemas import ReviewPolicy, ScanEvidence
    from openinterpretability.measure_disagreements import (
        disagreements_report,
        format_disagreements,
    )

    try:
        jev.api_key()
    except AgentError:
        return lambda _claim: None
    evidence = ScanEvidence.model_validate_json(evidence_file.read_text())
    runner = _load_runner(evidence.identifier.model_name, "cpu", "float32")

    def check(claim: HypothesisDraft) -> str | None:
        """Report where Jev's reading of ``claim`` and the unit disagree.

        Args:
            claim: The draft.

        Returns:
            The report, or None when there is nothing to revise.
        """
        try:
            report = disagreements_report(runner, evidence, claim, ReviewPolicy())
        except (AgentError, click.ClickException):  # an inverse claim, or Jev failed
            return None
        if not (report["too_narrow_total"] or report["too_broad_total"]):
            return None
        return format_disagreements(report)

    return check


def _improve(claim, ask, evidence: Path, refine=None, jev_check=None):
    """Revise a first claim with Jev's report, then in the measured refine rounds.

    Args:
        claim: The first claim.
        ask: Sends one message of the conversation and returns its checked answer.
        evidence: The scan's evidence.
        refine: Measures a draft (:func:`refiner`), or None for the scan's model.
        jev_check: Reports Jev's disagreements (:func:`jev_checker`), or None for Jev's.

    Returns:
        The last claim.
    """
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.agents.proposer_refine import REFINE_ROUNDS

    draft = HypothesisDraft.model_validate_json
    jev_check = jev_check or jev_checker(evidence)
    if report := jev_check(claim):  # the hard negatives a reviewer would find (#12292)
        claim = ask(JEV.format(report=report), draft)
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
    jev_check: Callable[[HypothesisDraft], str | None] | None = None,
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
        jev_check: Lists the mined texts where Jev reads the claim wrongly (:func:`jev_checker`).
            When it lists any, the claim is asked for once more, before the refine rounds.

    Returns:
        The hypothesis file.
    """
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.core.schemas import ReviewPolicy

    system, task, path = ask_direct.split_prompt(prompt.read_text())
    messages: list[dict] = []
    requests: list = []

    def ask(text: str, check):
        """Send one step of the conversation, and return its checked answer.

        Args:
            text: The user's message.
            check: Reads the answer's JSON text.
        """
        messages.append({"role": "user", "content": f"{text}\n\n{ask_direct.ONLY_JSON}"})
        found, used = ask_direct.valid(provider, system, messages, check, send)
        requests.extend(used)
        return found

    draft = HypothesisDraft.model_validate_json
    if prompt.name == FIRST_PROMPT:
        line = ReviewPolicy().activation_threshold
        measure = measure or measurer(prompt.with_name(EVIDENCE))
        first = ask(f"{task}\n\n{READ.format(line=line)}", lambda t: texts_of(t, FIRST))
        rows = table(first, measure, line)
        second = ask(BREAK.format(table=rows), lambda t: texts_of(t, SECOND))
        claim = ask(WRITE.format(table=table(second, measure, line)), draft)
        claim = _improve(claim, ask, prompt.with_name(EVIDENCE), refine, jev_check)
    else:  # a mock review's revision: the prompt holds the draft and the measured probes
        claim = ask(task, draft)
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
    from openinterpretability import experiment_loop as el
    from openinterpretability import providers
    from openinterpretability.cli_loop import _asked_model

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
