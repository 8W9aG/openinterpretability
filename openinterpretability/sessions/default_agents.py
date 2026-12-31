"""The proposer and reviewer that a loop uses when no option names them (#10128).

The two ordered lists below are the only definition of the default pair.
``open-interpretability loop`` reads them through :func:`choose`, and
``scripts/experiment-loop.sh`` through ``open-interpretability provider pair``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from openinterpretability.core.agent_names import canonical_agent
from openinterpretability.sessions import providers

# The proposer is the first of these profiles that has a key.
# Evidence: pythia-70m neuron records from 1 to 8 December 2026 (#10128). DeepSeek's
# hypotheses were VERIFIED in 58 of 284 records (20%) with Muse as the reviewer. Muse's
# were VERIFIED in 12 of 163 (7%) with DeepSeek as the reviewer.
# Groq is not here. A test on 2026-12-09 ran its GPT-OSS 120B on 19 scans, and DeepSeek also
# had scores for 17 of those units. GPT-OSS passed the gates on none of the 17. DeepSeek
# passed on 4. Add Groq only after a test shows otherwise.
# Claude Haiku took Muse's place on 2026-12-14 (#13183), and left on 2026-12-26 (#15751):
# Claude Code and the Anthropic API stopped working on ML research projects, so a Claude
# model in the default pair stalls the loop. Z.ai's GLM is another family from DeepSeek, and
# it drives Claude Code through an Anthropic-compatible endpoint. No Claude profile is here.
PROPOSERS = ("deepseek", "zai")

# The reviewer is the first of these profiles that has a key and another model than the
# proposer's. Z.ai is first because it is an independent reviewer of the best proposer.
# DeepSeek reviews when Z.ai proposes.
REVIEWERS = ("zai", "deepseek")


def default_model() -> str:
    """The LiteLLM model of the first default proposer: the default of every agent option.

    Returns:
        The ``litellm_model`` of ``PROPOSERS[0]``, for example ``deepseek/deepseek-flash``.

    Examples:
        >>> default_model()
        'deepseek/deepseek-flash'
    """
    return providers.load(PROPOSERS[0]).litellm_model


def default_external() -> str:
    """The ``external/<model>`` name of the first default reviewer, for judge options.

    Returns:
        ``external/`` and the canonical name of ``REVIEWERS[0]``'s model.

    Examples:
        >>> default_external().startswith("external/")
        True
    """
    return f"external/{_model(REVIEWERS[0])}"


@dataclass(frozen=True)
class Pair:
    """The provider profiles of the two agents, and why they were chosen."""

    proposer: str
    reviewer: str
    reason: str


def _model(name: str) -> str:
    """The canonical name of the model that profile ``name`` answers with.

    Args:
        name: Provider profile name.

    Returns:
        The model name that records compare.
    """
    return canonical_agent(providers.load(name).driver)


def _has_key(name: str) -> bool:
    """Whether profile ``name`` has an API key, or needs none.

    Args:
        name: Provider profile name.

    Returns:
        True when :func:`openinterpretability.sessions.providers.key` finds one, or when the
        profile has ``key_required = false``, because Claude Code then uses its own login.
    """
    provider = providers.load(name)
    return not provider.key_required or providers.key(provider) is not None


def choose(has_key: Callable[[str], bool] | None = None) -> Pair:
    """Choose the default proposer and reviewer from the keys that are available.

    With one key only, that provider does both, and the reason says that the review is
    not independent.

    Args:
        has_key: Whether a provider profile has a key. None reads :func:`_has_key`.

    Returns:
        The pair.

    Raises:
        ValueError: No provider on :data:`PROPOSERS` has a key.

    Examples:
        >>> pair = choose(lambda name: True)
        >>> pair.proposer, pair.reviewer
        ('deepseek', 'zai')
        >>> choose(lambda name: name == "zai").reviewer
        'zai'
    """
    has_key = has_key or _has_key
    proposer = next((name for name in PROPOSERS if has_key(name)), None)
    if proposer is None:
        keys = " or ".join(f"${providers.load(name).key_env}" for name in PROPOSERS)
        raise ValueError(f"no API key for a default proposer: set {keys}")
    why = f"{proposer} is the first of {', '.join(PROPOSERS)} with a key"
    for name in REVIEWERS:
        if _model(name) != _model(proposer) and has_key(name):
            order = ", ".join(REVIEWERS)
            why += f"; {name} is the first of {order} with a key and another model"
            return Pair(proposer, name, why)
    why += "; no other reviewer has a key, so the review is not independent"
    return Pair(proposer, proposer, why)


def describe(pair: Pair) -> str:
    """The line that a loop prints for the pair that it chose.

    Args:
        pair: The chosen pair.

    Returns:
        One line with the two providers and the reason.

    Examples:
        >>> describe(Pair("a", "b", "both have keys"))
        'Agents: a proposes, b reviews (both have keys).'
    """
    return f"Agents: {pair.proposer} proposes, {pair.reviewer} reviews ({pair.reason})."
