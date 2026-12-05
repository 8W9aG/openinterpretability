"""Run a draw's steps with no driving session: each agent answers in an ``ask`` session (#9215).

A driving Claude Code session ran ``choose-next-experiment``'s fixed steps, and it used
most of an experiment's tokens. Only the agents need a model. Here the loop runs the
steps that :func:`openinterpretability.draw_steps.steps` writes. ``open-interpretability``
commands run in this process, as in ``open-interpretability loop``. Each ``ask`` command
runs as a subprocess, which starts one headless session for one agent. The runner reads
the model that ``ask`` prints and fills it in where a later command needs it. It repeats
the reviewer's token check while the reviewer changes its probes. Any failure stops the
run with a :class:`~openinterpretability.experiment_loop.LoopError`. The runner never
guesses a missing value.
"""

from __future__ import annotations

import hashlib
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from openinterpretability import experiment_loop as el
from openinterpretability.agents import token_check
from openinterpretability.draw_review import ASKED_PROPOSER, ASKED_REVIEWER, Step

TOKEN_CHECK_ROUNDS = 3  # the token check's rounds at most (choose-next-experiment, step 7)
MODEL_LINE = "model: "  # the line that `ask` prints
# The placeholder that the model of each asked agent fills in.
PLACEHOLDERS = {"neuron-proposer": ASKED_PROPOSER, "neuron-reviewer": ASKED_REVIEWER}
ASK = "ask"
CHECK_PROBES = "--check-probes"
EMIT_PROMPT = "--emit-prompt"  # the `review` option that writes the reviewer's prompt
PLACEHOLDER = re.compile(r"<[^<>\s][^<>]*>")  # a value that a driving agent fills in
# Draws that still need a driving session: an agent writes a circuit's task, and an
# explanation's narrator answers while `explain` waits.
DRIVER_KINDS = ("circuit", "explanation")


@dataclass(frozen=True)
class Asks:
    """The providers whose ``ask`` sessions answer, and the judge model (#9215).

    Attributes:
        proposer: The provider whose session answers the proposer prompt.
        reviewer: The provider whose session answers the reviewer prompts.
        judge: The model that scores the explanation, such as Jev.
    """

    proposer: str
    reviewer: str
    judge: str

    def step_options(self) -> dict:
        """The keyword arguments of :func:`openinterpretability.draw_steps.steps` for asks.

        Returns:
            The judge, and the providers of the reviewer and the proposer.

        Examples:
            >>> Asks("muse", "deepseek", "j/m").step_options()["proposer_provider"]
            'muse'
        """
        return {
            "judge": self.judge,
            "reviewer_provider": self.reviewer,
            "proposer_provider": self.proposer,
        }


class Plain:
    """Runs each command of a step as it is: the loop's runner without ``--ask``."""

    def run(self, step: Step) -> None:
        """Run every command of ``step``, in order.

        Args:
            step: One step of the draw.

        Examples:
            >>> Plain().run(Step("nothing to run", []))
        """
        for command in step.commands:
            el.run_command(command)


class DraftRejected(el.LoopError):
    """A check before the review rejected the draft, so no reviewer or judge ran (#9218)."""


@dataclass
class Runner:
    """Runs one draw's steps, and keeps the models that ``ask`` printed.

    Attributes:
        models: Each placeholder that is known, and the model that fills it in.
        sh: Runs a subprocess and returns its stdout (tests replace it).
        command: Runs one command of a step (tests replace it).
        pre_review: The checks of a submitted draft, before the reviewer's prompt is
            written. Each gets the submission's path and returns None, or the reason that
            the draft fails. The list is empty until #9209 and #9212 add checks (#9218).
    """

    models: dict[str, str] = field(default_factory=dict)
    sh: object = el.sh
    command: object = el.run_command
    pre_review: tuple = ()

    def run(self, step: Step) -> None:
        """Run every command of ``step``. A token-check step repeats while the probes change.

        Args:
            step: One step of the draw.

        Examples:
            >>> ran = []
            >>> Runner(command=ran.append).run(Step("t", ["git push"]))
            >>> ran
            ['git push']
        """
        probes = _checked_probes(step)
        if probes is None:
            for command in step.commands:
                self.run_command(command)
            return
        for _ in range(TOKEN_CHECK_ROUNDS):
            before = _digest(probes)
            for command in step.commands:
                self.run_command(command)
                # `review --check-probes` writes no prompt when nothing needs a check (#9225).
                if CHECK_PROBES in command and not token_check.prompt_path(probes).exists():
                    el.say(f"{token_check.SKIPPED}: the reviewer is not asked again")
                    return
            if _digest(probes) == before:
                return
            el.say("the reviewer changed its probes: check them again")

    def run_command(self, command: str) -> None:
        """Fill in the known models, then run ``command``, or skip a ``usage`` command.

        ``ask`` writes the answer's usage file itself, so a step's ``usage <agent ID>``
        command has nothing left to do.

        Args:
            command: One command of a step.

        Raises:
            el.LoopError: A placeholder is still unknown, or ``ask`` printed no model.

        Examples:
            >>> ran = []
            >>> run = Runner(models={ASKED_REVIEWER: "external/r"}, command=ran.append)
            >>> run.run_command(f"open-interpretability review --agent-model {ASKED_REVIEWER}")
            >>> run.run_command("uv run open-interpretability usage <agent ID> --answer a.json")
            >>> ran
            ['open-interpretability review --agent-model external/r']
        """
        for placeholder, model in self.models.items():
            command = command.replace(placeholder, model)
        args = shlex.split(command)
        sub = args[3:4] if tuple(args[:3]) == el.OPENINTERPRETABILITY else []
        if sub == ["usage"]:
            return
        if PLACEHOLDER.search(command):
            raise el.LoopError(f"no value for a placeholder in `{command}`")
        if sub == [ASK]:
            self._ask(args)
            return
        if sub == ["review"] and EMIT_PROMPT in args:
            self.check_draft(args)
        self.command(command)

    def check_draft(self, args: list[str]) -> None:
        """Run the checks before the review on the draft that ``args`` reviews (#9218).

        Args:
            args: The arguments of the ``review --emit-prompt`` command.

        Raises:
            DraftRejected: A check gave a reason.

        Examples:
            >>> run = Runner(pre_review=(lambda path: f"{path} is too broad",))
            >>> run.check_draft(["review", "--audit-file", "s.json", "--emit-prompt", "p.md"])
            Traceback (most recent call last):
            ...
            openinterpretability.experiment_run.DraftRejected: s.json is too broad
        """
        submission = Path(args[args.index("--audit-file") + 1])
        for check in self.pre_review:
            if (reason := check(submission)) is not None:
                raise DraftRejected(reason)

    def _ask(self, args: list[str]) -> None:
        """Run one ``ask`` session and keep the model that it prints.

        Args:
            args: The ``ask`` command's arguments.

        Raises:
            el.LoopError: ``ask`` failed or printed no model.
        """
        agent = args[args.index("--agent") + 1]
        out = self.sh(args)
        models = [line.removeprefix(MODEL_LINE).strip() for line in out.splitlines()
                  if line.startswith(MODEL_LINE)]  # fmt: skip
        if not models:
            raise el.LoopError(f"`ask --agent {agent}` printed no model")
        if agent in PLACEHOLDERS:
            self.models[PLACEHOLDERS[agent]] = models[-1]


def step_options(options: el.Options) -> dict:
    """The judge and the asked agents' providers, for :func:`.draw_steps.steps`.

    Args:
        options: The loop's options.

    Returns:
        Keyword arguments: the ``--ask`` options (#9215), else the judge if one is set.

    Examples:
        >>> step_options(el.Options("a/p", "b/r", judge="j/m"))
        {'judge': 'j/m'}
    """
    if options.asks is not None:
        return options.asks.step_options()
    return {"judge": j} if (j := getattr(options, "judge", None)) else {}


def runner(options: el.Options):
    """A new :class:`Runner` for one draw with ``--ask`` (#9215), else None.

    Args:
        options: The loop's options.

    Returns:
        The runner, or None to run each command as it is.

    Examples:
        >>> runner(el.Options("a/p", "b/r")) is None
        True
    """
    return None if options.asks is None else Runner()


def draw_work(options: el.Options, plan) -> tuple[list[Step], Runner | None]:
    """The steps of ``plan``'s draw for the loop's agents, judge and corpus, and its runner.

    Args:
        options: The loop's options.
        plan: The draw.

    Returns:
        Every step, from the claim to the post, and a new :class:`Runner` for a loop
        with ``--ask`` (#9215), else None.
    """
    corpus = options.corpus or "corpus.jsonl"
    found = el.steps(plan, corpus, options.proposer, options.reviewer,
                     weekly_corpus=options.corpus is None, **step_options(options))  # fmt: skip
    return found, runner(options)


def skipped_kinds(options: el.Options, agent_only: tuple[str, ...]) -> tuple[str, ...]:
    """The draw kinds that the loop draws again past: ``agent_only``, or with ``--ask`` more.

    Args:
        options: The loop's options.
        agent_only: The kinds whose steps need an agent to write a file.

    Returns:
        :data:`DRIVER_KINDS` for a loop with ``--ask`` (#9215), else ``agent_only``.

    Examples:
        >>> skipped_kinds(el.Options("a/p", "b/r"), ("circuit",))
        ('circuit',)
    """
    return agent_only if options.asks is None else DRIVER_KINDS


def _checked_probes(step: Step) -> Path | None:
    """The probes file that ``step`` checks as tokens, or None for any other step.

    Args:
        step: One step of the draw.

    Returns:
        The path after ``--check-probes``, when the step also asks the reviewer again.

    Examples:
        >>> s = Step("t", ["uv run open-interpretability review --check-probes p.json",
        ...                "uv run open-interpretability ask --agent neuron-reviewer c.md"])
        >>> _checked_probes(s), _checked_probes(Step("t", ["git push"]))
        (PosixPath('p.json'), None)
    """
    found = None
    for command in step.commands:
        args = shlex.split(command)
        if CHECK_PROBES in args:
            found = Path(args[args.index(CHECK_PROBES) + 1])
    asks = any(shlex.split(command)[3:4] == [ASK] for command in step.commands)
    return found if asks else None


def _digest(path: Path) -> str:
    """The file's SHA-256, or "" when it doesn't exist.

    Args:
        path: The file.

    Returns:
        The hex digest.

    Examples:
        >>> _digest(Path("no-such-file.json"))
        ''
    """
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""
