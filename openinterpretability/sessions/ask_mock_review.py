"""Mock-review a draft in ``ask`` sessions, before it is submitted (#9514).

A driving session mock-reviews each draft (:mod:`openinterpretability.sessions.mock_review`, #9212).
``open-interpretability loop --ask`` has no driving session, so :func:`review_draft` does it.
In each round, a mock reviewer writes probes from the draft, with no activations. The
probes are measured on the unit. When the draft misses a gate, the proposer gets the
measured probes and revises the draft.

The mock review only advises. If a round fails, the run goes on with the last valid draft.
The real reviewer never sees a mock probe.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.loops.draw_review import Step
from openinterpretability.sessions.mock_review import MAX_MOCK_REVIEW_ROUNDS, MOCK_SUBDIR

if TYPE_CHECKING:
    from collections.abc import Callable

TITLE = "Mock-review the draft in its own sessions"
STATE = "mock.json"  # the finished mock review, in the mock folder: `--resume` skips it
FIRST_ROUND = "round-1"  # the round that the step's commands name
CLI = "uv run open-interpretability"
TASK = """# Revise your draft

You wrote the draft below for the unit above. A mock reviewer then wrote probes for it, and
the probes were measured on the unit. The draft missed at least one gate that the real review
also applies. The real reviewer will write other probes of the same kinds.

Revise the draft so that it predicts every measured probe:
- **A hard negative that fired:** widen the explanation to cover it, or name its class as
  active. Never leave it out.
- **A holdout that stayed quiet:** narrow the explanation to what fires.
- Change the counterfactuals and `self_checks` to agree with the new explanation. Add the
  failed probes to `self_checks`.

Start from this draft. Don't write new candidate drafts. The evidence file is `{evidence}`:
use that path with `open-interpretability measure`. Check the revised draft with
`uv run open-interpretability measure {evidence} --hypothesis {draft}` before you stop.

The draft:
{old}

The measured probes:
{report}

# Response

Write the revised JSON object, in the same schema, to `{draft}`.
"""


@dataclass
class MockReview:
    """The mock rounds that ran, for the submission's costs.

    Attributes:
        probes: The probes file of each finished round.
        model: The model that the mock reviewer's session printed.
    """

    probes: list[str] = field(default_factory=list)
    model: str = ""

    def submit_options(self) -> str:
        """The options that record the mock review in the submission, or ``""``.

        Returns:
            One ``--mock-probes`` for each round, then ``--mock-reviewer-model``.

        Examples:
            >>> MockReview(["a.json", "b.json"], "external/m").submit_options()
            ' --mock-probes a.json --mock-probes b.json --mock-reviewer-model external/m'
            >>> MockReview().submit_options()
            ''
        """
        if not self.probes:
            return ""
        files = "".join(f" --mock-probes {path}" for path in self.probes)
        return f"{files} --mock-reviewer-model {self.model}"


def mock_step(out: str, provider: str) -> Step:
    """The step that mock-reviews the draft in ``out`` under ``provider``.

    Args:
        out: The draw's exchange folder, with ``ev.json`` and ``ev.hypothesis.json``.
        provider: The provider whose sessions answer as the mock reviewer and the proposer.

    Returns:
        A step with the commands of the first round: write the prompt, ask, measure.

    Examples:
        >>> [c.split()[3] for c in mock_step("x", "deepseek").commands]
        ['review', 'ask', 'measure']
    """
    mock = f"{out}/{MOCK_SUBDIR}/{FIRST_ROUND}"
    return Step(
        f"{TITLE} (at most {MAX_MOCK_REVIEW_ROUNDS} rounds)",
        [
            f"{CLI} review --evidence {out}/ev.json --hypothesis {out}/ev.hypothesis.json "
            f"--emit-prompt {mock}.prompt.md",
            f"{CLI} ask --provider {provider} --agent neuron-reviewer {mock}.prompt.md",
            f"{CLI} measure {out}/ev.json --probes {mock}.probes.json --json",
        ],
        "If the draft misses a gate, have the proposer revise it with the measured probes, "
        "then run the next round. Never give the mock probes to the real reviewer.",
    )


def review_draft(
    step: Step,
    command: Callable[[str], None],
    sh: Callable[[list[str]], str],
    ask: Callable[[list[str]], str],
    say: Callable[[str], None],
    resume: bool = False,
    reviewer: str = "",
) -> MockReview:
    """Run the mock rounds of ``step`` (:func:`mock_step`), and revise the draft after a miss.

    Args:
        step: The mock-review step.
        command: Runs one command in this process.
        sh: Runs a subprocess and returns its output.
        ask: Runs one ``ask`` session and returns the model that it printed.
        say: Prints a progress line.
        resume: Return the saved result of a finished mock review, when there is one.
        reviewer: The provider of the mock reviewer; the proposer's provider by default.

    Returns:
        The rounds that finished.

    Examples:
        >>> folder = getfixture("tmp_path")
        >>> _ = (folder / "ev.hypothesis.json").write_text("{}")
        >>> review_draft(mock_step(str(folder), "p"), lambda c: None, lambda a: '{"passed": true}',
        ...              lambda a: "external/m", print).model
        mock review 1: passed
        'external/m'
    """
    from openinterpretability.sessions.ask_run_state import is_fresh

    emit, asked, measure = step.commands
    evidence, provider = Path(measure.split()[4]), asked.split()[5]
    asked = asked.replace(f"--provider {provider} ", f"--provider {reviewer or provider} ")
    state = evidence.parent / MOCK_SUBDIR / STATE
    draft = evidence.with_name("ev.hypothesis.json")
    if resume and is_fresh(state, (evidence, draft)):
        say(f"resume: keeping the mock review in {state}")
        return MockReview(**json.loads(state.read_text()))
    state.parent.mkdir(exist_ok=True)
    done = MockReview()
    for number in range(1, MAX_MOCK_REVIEW_ROUNDS + 1):
        name = f"round-{number}"
        kept = draft.read_text()
        try:
            command(emit.replace(FIRST_ROUND, name))
            model = ask(asked.replace(FIRST_ROUND, name).split())
            report = _report(sh(measure.replace(FIRST_ROUND, name).split()))
            done.probes.append(measure.replace(FIRST_ROUND, name).split()[6])
            done.model = model
            say(f"mock review {number}: {_summary(report)}")
            if report["passed"]:
                break
            _revise(provider, evidence, draft, report, number, ask)
        except Exception as exc:  # the mock review only advises, so the experiment goes on
            say(f"mock review {number} failed, so the last valid draft is kept: {exc}")
            draft.write_text(kept)
            break
    state.write_text(json.dumps({"probes": done.probes, "model": done.model}) + "\n")
    return done


def _report(output: str) -> dict:
    """The JSON report in the output of ``measure --json``.

    Args:
        output: The command's stdout. Lines before the JSON object are ignored.

    Returns:
        The report of :func:`openinterpretability.sessions.mock_review.measure_probes_report`.

    Examples:
        >>> _report('loading\\n{"passed": true}')
        {'passed': True}
    """
    return json.loads(output[output.index("{") :])


def _summary(report: dict) -> str:
    """The round's result in a few words.

    Args:
        report: The measured probes.

    Returns:
        ``passed``, or the gates that the draft missed.

    Examples:
        >>> _summary({"passed": True}), _summary({"passed": False, "failed_gates": ["a", "b"]})
        ('passed', 'missed a, b')
    """
    return "passed" if report["passed"] else "missed " + ", ".join(report["failed_gates"])


def _revise(
    provider: str,
    evidence: Path,
    draft: Path,
    report: dict,
    number: int,
    ask: Callable[[list[str]], str],
) -> None:
    """Have the proposer revise ``draft`` with the measured probes, and add up its usage.

    Args:
        provider: The provider whose session answers.
        evidence: The scan's evidence file.
        draft: The draft, which the proposer rewrites.
        report: The measured probes.
        number: The round, for the prompt's name.
        ask: Runs one ``ask`` session and returns the model that it printed.

    Raises:
        ValueError: The revised draft doesn't match the schema.
    """
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.core.costs import usage_path
    from openinterpretability.core.fence import fence
    from openinterpretability.sessions.mock_review import format_mock_review_report

    # The proposer's first prompt, without its own response section: the task names a new one.
    first = evidence.with_name("ev.prompt.md").read_text().rpartition("\n# Response\n")[0]
    task = TASK.format(evidence=evidence, draft=draft, old=fence(draft.read_text()),
                       report=fence(format_mock_review_report(report)))  # fmt: skip
    prompt = evidence.with_name(f"ev.revise-{number}.prompt.md")
    prompt.write_text(f"{first}\n{task}")
    usage = usage_path(draft)
    before = usage.read_text() if usage.is_file() else None
    ask(f"{CLI} ask --provider {provider} --agent neuron-proposer {prompt}".split())
    if before is not None and usage.read_text() != before:
        usage.write_text(_added(before, usage.read_text()))
    HypothesisDraft.model_validate_json(draft.read_text())


def _added(first: str, second: str) -> str:
    """The usage of two sessions that wrote one answer, as one usage file's text.

    Args:
        first: The earlier session's usage file.
        second: The later session's usage file.

    Returns:
        The JSON text with every request of both, and the later session's model and source.
    """
    from openinterpretability.core.costs import ExternalUsage

    a, b = (ExternalUsage.model_validate_json(text) for text in (first, second))
    total = ExternalUsage.of([*a.per_request, *b.per_request], model=b.model, source=b.source)
    return total.model_dump_json(indent=2) + "\n"
