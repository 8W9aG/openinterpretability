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

from openinterpretability import ask_mock_review
from openinterpretability import experiment_loop as el
from openinterpretability.agents import token_check
from openinterpretability.ask_direct import direct_review
from openinterpretability.ask_run_state import load_run, save_run
from openinterpretability.draw_review import ASKED_PROPOSER, ASKED_REVIEWER, Step
from openinterpretability.lean_proposer import direct_answer

MODEL_LINE = "model: "  # the line that `ask` prints
# The placeholder that the model of each asked agent fills in.
PLACEHOLDERS = {"neuron-proposer": ASKED_PROPOSER, "neuron-reviewer": ASKED_REVIEWER}
# Answer file written for each prompt filename when resuming a stopped run (#9215).
ASK_ANSWERS = {"ev.prompt.md": "ev.hypothesis.json", "review.prompt.md": "review.probes.json"}
# Command flags whose output file proves the step finished on `--resume` (#9215).
OUTPUT_FLAGS = ("--evidence-out", "--emit-prompt", "--out")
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
        mock: The provider of the mock reviewer, or "" for the proposer's (#9977).
        session: Propose in a Claude Code session, not with plain calls (#10093).
    """

    proposer: str
    reviewer: str
    judge: str
    mock: str = ""
    session: bool = False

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
        exchange_dir: The draw's exchange folder, for saving ``run.json`` so a stopped run
            can resume (#9215).
        resume: Skip commands whose output or answer file already exists (#9215).
        mock: The mock review of the draft, which the submit command records (#9514).
        direct: Answers a reviewer prompt with one API call (``ask_direct``, #9948), or
            None to run a session for each agent.
        mock_reviewer: The provider of the mock reviewer, or "" for the proposer's (#9977).
    """

    models: dict[str, str] = field(default_factory=dict)
    sh: object = el.sh
    command: object = el.run_command
    pre_review: tuple = ()
    exchange_dir: Path | None = None
    resume: bool = False
    mock: ask_mock_review.MockReview = field(default_factory=ask_mock_review.MockReview)
    direct: object = None
    mock_reviewer: str = ""
    _steps: list[Step] = field(default_factory=list, repr=False)

    def start(self, steps: list[Step]) -> None:
        """Save ``steps`` and known models to ``run.json`` before running (#9215).

        Args:
            steps: The draw's work steps.
        """
        self._steps = list(steps)
        if self.exchange_dir is not None:
            save_run(self.exchange_dir, self._steps, self.models)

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
        if step.title.startswith(ask_mock_review.TITLE):
            self.mock = ask_mock_review.review_draft(
                step,
                self.command,
                self.sh,
                self._session,
                el.say,
                self.resume,
                self.mock_reviewer,
            )
            return
        probes = _checked_probes(step)
        if probes is None:
            for command in step.commands:
                self.run_command(command)
            return
        for number in range(1, token_check.TOKEN_CHECK_ROUNDS + 1):
            before = _digest(probes)
            for command in step.commands:
                self.run_command(command)
                # `review --check-probes` writes no prompt when nothing needs a check (#9225).
                if CHECK_PROBES in command and not token_check.prompt_path(probes).exists():
                    el.say(f"{token_check.SKIPPED}: the reviewer is not asked again")
                    return
            if _digest(probes) == before:
                return
            if number < token_check.TOKEN_CHECK_ROUNDS:  # only when a round follows (#12827)
                el.say("the reviewer changed its probes: check them again")

    def run_command(self, command: str) -> None:
        """Fill in the known models, then run ``command``, or skip a ``usage`` command.

        ``ask`` writes the answer's usage file itself, so a step's ``usage <agent ID>``
        command has nothing left to do. On ``--resume``, a command whose output or answer
        file already exists is skipped (#9215).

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
        if self.resume and (out := _command_output(args)) is not None and out.is_file():
            el.say(f"resume: skipping finished step ({out})")
            return
        if sub == ["review"] and EMIT_PROMPT in args:
            self.check_draft(args)
        if sub == ["audit"] and "--hypothesis" in args:
            command += self.mock.submit_options()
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

        On ``--resume``, skip when the prompt's answer file already exists and recover its
        model from saved state or the provider profile (#9215).

        Args:
            args: The ``ask`` command's arguments.

        Raises:
            el.LoopError: ``ask`` failed or printed no model.
        """
        agent = args[args.index("--agent") + 1]
        if self.resume and (answer := _ask_answer(args)) is not None and answer.is_file():
            self._recover_model(agent, args)
            el.say(f"resume: keeping existing {answer}")
            return
        model = self._session(args)
        if agent in PLACEHOLDERS:
            self.models[PLACEHOLDERS[agent]] = model
            if self.exchange_dir is not None and self._steps:
                save_run(self.exchange_dir, self._steps, self.models)

    def _session(self, args: list[str]) -> str:
        """Run one ``ask`` session and return the model that it printed.

        Args:
            args: The ``ask`` command's arguments.

        Raises:
            el.LoopError: ``ask`` failed or printed no model.
        """
        if self.direct is not None and (model := self.direct(args)) is not None:
            return model
        models = [line.removeprefix(MODEL_LINE).strip() for line in self.sh(args).splitlines()
                  if line.startswith(MODEL_LINE)]  # fmt: skip
        if not models:
            agent = args[args.index("--agent") + 1]
            raise el.LoopError(f"`ask --agent {agent}` printed no model")
        return models[-1]

    def _recover_model(self, agent: str, args: list[str]) -> None:
        """Fill ``agent``'s placeholder from ``--provider`` when resuming a finished ``ask``.

        Args:
            agent: The ``--agent`` name from ``args``.
            args: The split ``ask`` command tokens.
        """
        if agent not in PLACEHOLDERS or PLACEHOLDERS[agent] in self.models:
            return
        from openinterpretability.cli_loop import _asked_model

        provider = args[args.index("--provider") + 1]
        self.models[PLACEHOLDERS[agent]] = _asked_model(provider)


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


def runner(options: el.Options, exchange_dir: Path | None = None):
    """A new :class:`Runner` for one draw with ``--ask`` (#9215), else None.

    Args:
        options: The loop's options.
        exchange_dir: Exchange folder where ``run.json`` is saved for ``--resume``.

    Returns:
        The runner, or None to run each command as it is.

    Examples:
        >>> runner(el.Options("a/p", "b/r")) is None
        True
    """
    if options.asks is None:
        return None
    direct = direct_review if options.asks.session else direct_answer
    return Runner(exchange_dir=exchange_dir, direct=direct, mock_reviewer=options.asks.mock)


def draw_work(options: el.Options, plan) -> tuple[list[Step], Runner | None]:
    """The steps of ``plan``'s draw for the loop's agents, judge and corpus, and its runner.

    Args:
        options: The loop's options.
        plan: The draw.

    Returns:
        Every step, from the claim to the post, and a new :class:`Runner` for a loop
        with ``--ask`` (#9215), else None.
    """
    from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR
    from openinterpretability.draw_steps import draw_slug
    from openinterpretability.planner import claim_key

    corpus = options.corpus or "corpus.jsonl"
    found = el.steps(plan, corpus, options.proposer, options.reviewer,
                     weekly_corpus=options.corpus is None, **step_options(options))  # fmt: skip
    if options.asks is None:
        return found, None
    slug = draw_slug(plan.choice)
    exchange_dir = Path(DEFAULT_EXCHANGE_DIR) / claim_key(slug) if slug else None
    return found, runner(options, exchange_dir)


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


def _command_output(args: list[str]) -> Path | None:
    """The output path that a command writes when resumable, or None (#9215).

    Args:
        args: Split command tokens.

    Returns:
        The path after ``--evidence-out``, ``--emit-prompt``, or ``--out``, or None.
    """
    for flag in OUTPUT_FLAGS:
        if flag in args:
            return Path(args[args.index(flag) + 1])
    return None


def _ask_answer(args: list[str]) -> Path | None:
    """The answer file written for an ``ask`` prompt when resumable, or None (#9215).

    Args:
        args: Split ``ask`` command tokens, ending with the prompt path.

    Returns:
        The sibling answer path for ``ev.prompt.md`` or ``review.prompt.md``, else None.
    """
    prompt = Path(args[-1])
    name = ASK_ANSWERS.get(prompt.name)
    return prompt.with_name(name) if name else None


def resume_run(exchange_dir: Path, runner_obj: Runner | None = None) -> None:
    """Resume a stopped ``--ask`` run from ``exchange_dir`` without resetting (#9215).

    Args:
        exchange_dir: The exchange directory holding ``run.json`` and prior artifacts.
        runner_obj: Optional :class:`Runner` (tests pass one with fakes).
    """
    steps, models = load_run(exchange_dir)
    run = runner_obj or Runner(
        models=models, exchange_dir=exchange_dir, resume=True, direct=direct_answer
    )
    if runner_obj is not None:
        run.models.update(models)
        run.resume = True
        run.exchange_dir = exchange_dir
    el.run_steps(steps, run)


def step_providers(
    judge: str, reviewer_provider: str | None, proposer_provider: str | None = None
) -> dict:
    """Validate step providers and resolve the judge for ``next --steps`` (#8425, #9215).

    Args:
        judge: ``--judge`` value (``auto``, ``none``, or a model ID).
        reviewer_provider: ``--reviewer-provider``, or None.
        proposer_provider: ``--proposer-provider``, or None.

    Returns:
        Keyword arguments for :func:`openinterpretability.draw_steps.steps`.

    Raises:
        click.BadParameter: A named provider profile does not exist.
    """
    import click

    from openinterpretability import providers
    from openinterpretability.agents.jev import resolve_judge

    # Validate each named provider before printing steps so unknown profiles fail early.
    pairs = ((reviewer_provider, "--reviewer-provider"), (proposer_provider, "--proposer-provider"))
    for name, flag in pairs:
        if name:
            try:
                providers.load(name)
            except ValueError as exc:
                raise click.BadParameter(str(exc), param_hint=flag) from exc
    chosen = resolve_judge(judge)
    click.echo("Judge: " + (chosen or "the subagent judges"))
    return {"judge": chosen, "reviewer_provider": reviewer_provider,
            "proposer_provider": proposer_provider}  # fmt: skip
