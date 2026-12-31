"""The options that several commands share, and the library-noise switch.

Import them from :mod:`openinterpretability.cli`, which exports them.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli.cli_helpers import _contributor
from openinterpretability.cli.cli_memory import memory_option
from openinterpretability.core.contributors import CONTRIBUTOR_ENV
from openinterpretability.core.paths import DEFAULT_WIKI_DIR

dtype_option = click.option(
    "--dtype",
    type=click.Choice(["auto", "float32", "bfloat16", "float16"]),
    default="float32",
    show_default=True,
)


model_options = [
    memory_option,
    click.option(
        "--device",
        default="auto",
        show_default=True,
        help="cpu, cuda, cuda:N, mps, ane or auto: a free CUDA GPU, else MPS if it is free, "
        "else scans on the ANE (Apple's Neural Engine) and the rest on the CPU. See "
        "docs/experiments.md, Devices.",
    ),
    dtype_option,
]


def wiki_dir_option(help: str | None = None, *, exists: bool = False):
    """The ``--wiki-dir`` option that every command shares.

    It is the registry root, by default :data:`~openinterpretability.core.paths.DEFAULT_WIKI_DIR`.

    Args:
        help: Help text shown for the ``--wiki-dir`` CLI option.
        exists: If True, require the directory to exist before running the command.

    Returns:
        The Click decorator that adds the option.

    Examples:
        >>> command = click.command("demo")(wiki_dir_option()(lambda **options: None))
        >>> [option.name for option in command.params]
        ['wiki_dir']
    """
    return click.option(
        "--wiki-dir",
        default=DEFAULT_WIKI_DIR,
        show_default=True,
        type=click.Path(exists=exists, file_okay=False, path_type=Path),
        help=help,
    )


wiki_option = wiki_dir_option(
    "Registry root: the experiment's record and page go in experiments/<slug>/. "
    "Pass --wiki-dir '' to skip (then --out is required).",
)


explanation_scores_option = click.option(
    "--explanation-scores",
    "scores_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="ExplanationScores JSON from `open-interpretability score` for this explanation, "
    "recorded in the verdict (reported, not gated).",
)


def recorded_model_option(_ctx, _param, value):
    """Click callback for model options: return the name to record.

    The name is after ``$OPENINTERPRETABILITY_MODEL_ALIASES``
    (``openinterpretability.agents.base.recorded_model``).

    Args:
        _ctx: Click context (unused).
        _param: Click parameter (unused).
        value: Raw model option value passed on the command line.

    Returns:
        The name to record.

    Raises:
        click.BadParameter: ``value`` is not a model name that can be recorded.

    Examples:
        >>> getfixture("monkeypatch").delenv("OPENINTERPRETABILITY_MODEL_ALIASES", raising=False)
        >>> recorded_model_option(None, None, "external/claude-opus-5-5")
        'external/claude-opus-5-5'
    """
    from openinterpretability.agents.base import recorded_model

    try:
        return recorded_model(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


def contributor_option(role: str):
    """``--contributor``: the human behind this step, recorded beside the agent model.

    Args:
        role: Role label shown in the option help text.

    Returns:
        The Click decorator that adds the option.

    Examples:
        >>> command = click.command("demo")(contributor_option("reviewer")(lambda **options: None))
        >>> [option.name for option in command.params]
        ['contributor']
    """
    return click.option(
        "--contributor",
        envvar=CONTRIBUTOR_ENV,
        callback=_contributor,
        help=f"Your public handle (e.g. GitHub username, never an email), recorded as the "
        f"{role}'s contributor (or ${CONTRIBUTOR_ENV}). Default: none recorded.",
    )


def quiet_libraries(quiet: bool) -> None:
    """Keep Hugging Face and torch noise out of the output agents read.

    Always drop torch's macOS note about redirects; drop progress bars when stderr
    isn't a terminal or ``quiet``; with ``quiet``, also library warnings. Set before
    ``transformers`` and ``huggingface_hub`` are imported, which read the environment
    then; variables the user set win.

    Args:
        quiet: If True, silence transformers verbosity and Python warnings.

    Examples:
        A variable that you set stays as it is:

        >>> import os
        >>> getfixture("monkeypatch").setenv("HF_HUB_DISABLE_PROGRESS_BARS", "0")
        >>> quiet_libraries(False)
        >>> os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]
        '0'
    """
    import logging
    import os
    import sys
    import warnings

    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    if quiet or not sys.stderr.isatty():
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    if quiet:
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
        warnings.filterwarnings("ignore")


def with_model_options(fn):
    """Add the shared model options (:data:`model_options`) to a command.

    Args:
        fn: Click command function to decorate.

    Returns:
        The command function, with the options added.

    Examples:
        >>> command = click.command("demo")(with_model_options(lambda **options: None))
        >>> [option.name for option in command.params]
        ['memory', 'device', 'dtype']
    """
    for option in reversed(model_options):
        fn = option(fn)
    return fn
