"""Shared constants and provider helpers for the agent-family comparison."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

SEED = 8112
MODELS = ("EleutherAI/pythia-70m", "openai-community/gpt2")
UNITS_PER_MODEL = 6
FAMILIES = ("deepseek", "groq")
OTHER = {"deepseek": "groq", "groq": "deepseek"}
BUDGET_USD = 30.0
SCAN_TOKENS = 20_000
SCORE_WINDOWS = 200
_CLI_BIN = Path(sys.executable).with_name("open-interpretability")
CLI = [str(_CLI_BIN)] if _CLI_BIN.exists() else ["uv", "run", "open-interpretability"]
MODEL_LINE = re.compile(r"^model: (external/\S+)$", re.MULTILINE)
NUMBER = re.compile(r"L(\d+)/N(\d+)-")


def model_name(provider: str) -> str:
    """Return the recorded model name for a provider profile.

    Args:
        provider: A provider profile name, such as ``deepseek`` or ``groq``.

    Returns:
        The external model name recorded in records.
    """
    from openinterpretability.core.agent_names import canonical_agent
    from openinterpretability.sessions import providers

    return "external/" + canonical_agent(providers.load(provider).driver)


def asked_model(output: str) -> str:
    """Read the model line that ``open-interpretability ask`` prints.

    Args:
        output: The command's standard output.

    Returns:
        The external model name.

    Raises:
        ValueError: The output has no model line.
    """
    found = MODEL_LINE.search(output)
    if found is None:
        raise ValueError("ask printed no model")
    return found.group(1)


def sh(args: list[str]) -> str:
    """Run ``args`` and return its standard output.

    Args:
        args: The command and its arguments.

    Returns:
        The command's standard output.
    """
    done = subprocess.run(args, check=True, capture_output=True, text=True, timeout=3600)
    return done.stdout


def normalize(args: list[str]) -> list[str]:
    """Replace a ``uv run open-interpretability`` prefix with the current interpreter's CLI.

    Args:
        args: Command tokens, from a prompt command or a test.

    Returns:
        The tokens with the CLI prefix normalised.
    """
    if args[:3] == ["uv", "run", "open-interpretability"]:
        return [*CLI, *args[3:]]
    return list(args)


def ask_model(args: list[str], run=sh) -> str:
    """Answer an ``ask`` command directly when the provider supports plain API calls.

    Args:
        args: The ``ask`` command tokens.
        run: Runs a command and returns its standard output.

    Returns:
        The external model name that answered.
    """
    from openinterpretability.sessions import ask_direct, providers
    from openinterpretability.sessions.lean_proposer import direct_answer

    command = normalize(args)
    agent = command[command.index("--agent") + 1]
    provider = command[command.index("--provider") + 1]
    if agent == "neuron-proposer":
        model = direct_answer(command)
    else:
        model = ask_direct.direct_review(command)
    if model is not None:
        return model
    if ask_direct.supported(providers.load(provider)):
        raise RuntimeError(f"{provider} did not answer with its direct API")
    return asked_model(run(command))
