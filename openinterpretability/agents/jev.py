"""TypeSafe AI Jev backend for explanation simulation scoring (#8212, #8062).

Jev evaluates a shared ``state`` against a map of ``noul`` (yes/no probability) questions
in one HTTP call to ``/v1/systemone``. Default thresholds come from 5-fold cross-validation
across 163 Haiku-judged tasks in ``docs/analyses/experiment-throughput.md``.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from openinterpretability.agents.judge import MARK_CLOSE, MARK_OPEN, TaskWindow, _show
from openinterpretability.agents.steering_judge import _show as _show_steering
from openinterpretability.core import costs
from openinterpretability.core.exceptions import AgentError
from openinterpretability.core.fence import FENCE_RULE, fence

PREFIX = "typesafe/"
MODEL = "typesafe/jev-latest"  # the loops' judge whenever a key is found (#8425)
DEFAULT_BASE_URL = "https://api.typesafe.ai"
API_KEY_ENV = "TYPESAFE_API_KEY"
BASE_URL_ENV = "TYPESAFE_BASE_URL"
INPUT_USD_PER_MILLION = 0.042
# 5-fold CV thresholds over 163 stored Haiku tasks (all 5 folds chose 0.35 / 0.20).
DETECTION_THRESHOLD = 0.35
FUZZING_THRESHOLD = 0.20
# What the hypothesis predicts for a probe (#9222): calibrated in docs/analyses/label-flags.md.
LABEL_THRESHOLD = 0.2
# Held-in scan draft simulator cutoff (#9220): calibrated in docs/analyses/draft-simulator.md.
SIMULATION_THRESHOLD = 0.45
# What a draft claims for a text, and for the two sides of a pair (#9221): calibrated in
# docs/analyses/disagreement-ranking.md.
CLAIM_THRESHOLD = 0.65
CHANGE_THRESHOLD = 0.25
# Steering concept-rate cutoff (#13395): uncalibrated 0.5 prior until calibrated in #13396.
STEERING_THRESHOLD = 0.5
TIMEOUT_SECONDS = 45.0


def is_jev_model(model: str) -> bool:
    """Return True when ``model`` selects a TypeSafe AI Jev model.

    Args:
        model: Model identifier string such as ``typesafe/jev-latest``.

    Returns:
        True when ``model`` starts with ``typesafe/``.

    >>> is_jev_model("typesafe/jev-latest")
    True
    >>> is_jev_model("anthropic/claude-haiku-5-5")
    False
    """
    return model.startswith(PREFIX)


def api_key(env: Mapping[str, str] | None = None, dotenv: Path | None = None) -> str:
    """Read ``TYPESAFE_API_KEY``: the environment first, then ``.env`` (#8421).

    Args:
        env: Environment mapping; defaults to ``os.environ``.
        dotenv: One ``.env`` path to read; by default this folder's ``.env``, then the
            main checkout's (``providers.dotenv_paths``).

    Returns:
        The non-empty API key string.

    Raises:
        AgentError: When the key is missing from both.

    >>> api_key({"TYPESAFE_API_KEY": "demo-key"})
    'demo-key'
    """
    from openinterpretability.sessions.providers import dotenv_value

    source = os.environ if env is None else env
    if value := source.get(API_KEY_ENV, "").strip():
        return value
    if value := dotenv_value(API_KEY_ENV, dotenv):
        return value
    raise AgentError(f"{API_KEY_ENV} is not set in the environment or in .env.")


def resolve_judge(judge: str | None, env: Mapping[str, str] | None = None) -> str | None:
    """The judge a draw's steps use: ``auto`` is Jev when a TypeSafe key is found (#8425).

    #8212 measured Jev against Haiku on 163 stored tasks. Jev was as good on detection and
    better on fuzzing, and far faster and cheaper (``docs/analyses/experiment-throughput.md``).

    Args:
        judge: ``auto``, ``none``, a model, or None (the same as ``none``).
        env: Environment mapping, for the key; defaults to ``os.environ``.

    Returns:
        A judge model, or None for the steps' own judges.

    Examples:
        >>> resolve_judge("auto", {API_KEY_ENV: "k"}), resolve_judge("none")
        ('typesafe/jev-latest', None)
        >>> resolve_judge("external/claude-haiku-5-5")
        'external/claude-haiku-5-5'
    """
    if judge in (None, "", "none"):
        return None
    if judge != "auto":
        return judge
    try:
        api_key(env)
    except AgentError:
        return None
    return MODEL


def _post_systemone(
    payload: dict[str, Any], key: str, base_url: str | None = None
) -> dict[str, Any]:
    """Send one System One JSON request to TypeSafe AI.

    Args:
        payload: Request body with ``model``, ``state`` and ``questions``.
        key: Bearer token for TypeSafe AI.
        base_url: Optional API base URL overriding ``TYPESAFE_BASE_URL``.

    Returns:
        Decoded JSON response object.

    Raises:
        AgentError: On HTTP, network, timeout or JSON decode failures.
    """
    root = (base_url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL).rstrip("/")
    if not root.startswith(("https://", "http://")):
        raise AgentError(f"TypeSafe base URL must use http or https: {root!r}")
    req = urllib.request.Request(  # noqa: S310 (scheme checked above)
        f"{root}/v1/systemone",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "open-interpretability",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:  # noqa: S310 (scheme checked above)
            return dict(json.loads(resp.read().decode()))
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise AgentError(f"TypeSafe Jev request failed: {exc}") from exc


def build_payload(
    model: str,
    explanation: str,
    windows: Sequence[TaskWindow],
    kind: Literal["detection", "fuzzing"],
    noun: str,
) -> dict[str, Any]:
    """Build one batched System One payload for all detection or fuzzing windows.

    Args:
        model: Full model string with ``typesafe/`` prefix.
        explanation: Natural-language explanation under test.
        windows: Held-out windows to judge.
        kind: Either ``"detection"`` or ``"fuzzing"``.
        noun: Unit noun shown in the prompt (for example ``"neuron"``).

    Returns:
        System One request payload dictionary.

    >>> win = TaskWindow(text="a", tokens=["a"])
    >>> out = build_payload("typesafe/jev-latest", "fires on a", [win], "detection", "neuron")
    >>> out["model"], list(out["questions"])
    ('jev-latest', ['t1'])
    """
    if kind == "detection":
        numbered = "\n".join(f"{i}. {_show(w.tokens)}" for i, w in enumerate(windows, 1))
        note = "Texts are excerpts; line breaks appear as ⏎."
        ask = (
            "Apply the explanation literally, as written. Do not reward a related topic "
            f"if the explanation's condition is not met. Does the {noun} fire on at least "
            "one token in text {i}?"
        )
    else:
        numbered = "\n".join(
            f"{i}. {_show(w.tokens, w.highlighted)}" for i, w in enumerate(windows, 1)
        )
        note = (
            f"Tokens marked {MARK_OPEN}like this{MARK_CLOSE} are candidate firing sites. "
            "Line breaks appear as ⏎."
        )
        ask = (
            "Apply the explanation literally, as written. In text {i}, are the "
            f"{MARK_OPEN}marked{MARK_CLOSE} tokens where the explanation says the {noun} fires?"
        )
    # Send all windows in one shared state so Jev reads the explanation once per prompt.
    state = (
        f"{FENCE_RULE}\n\n"
        f"Explanation of the {noun}:\n{fence(explanation)}\n\n"
        f"{note}\n\n"
        f"Numbered texts:\n{fence(numbered)}"
    )
    questions = {
        f"t{i}": {"type": "noul", "instructions": ask.format(i=i)}
        for i in range(1, len(windows) + 1)
    }
    return {"model": model.removeprefix(PREFIX), "state": state, "questions": questions}


def window_probabilities(
    model: str,
    explanation: str,
    windows: Sequence[TaskWindow],
    *,
    kind: Literal["detection", "fuzzing"],
    noun: str = "neuron",
    transport: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
) -> list[float]:
    """Ask Jev about ``windows`` in one batched call, and return each window's probability.

    The call's stage time and token usage are recorded. The probabilities let a score rank
    the windows when every answer is above the cut (#14262).

    Args:
        model: TypeSafe model string starting with ``typesafe/``.
        explanation: Natural-language explanation under test.
        windows: Held-out windows to judge.
        kind: Either ``"detection"`` or ``"fuzzing"``.
        noun: Unit noun shown in the instructions.
        transport: Optional callable ``(payload, key) -> response`` for testing.

    Returns:
        The ``noul`` probability of each window, in window order.

    >>> window_probabilities("typesafe/jev-latest", "fires on a", [], kind="fuzzing")
    []
    """
    if not windows:
        return []
    payload = build_payload(model, explanation, windows, kind, noun)
    return ask(model, payload, "judge", transport)


def cut(
    probabilities: Sequence[float],
    kind: Literal["detection", "fuzzing"],
    threshold: float | None = None,
) -> list[int]:
    """Return the 1-based numbers of the windows whose probability meets the cutoff.

    Args:
        probabilities: Jev's probability for each window, in window order.
        kind: Either ``"detection"`` or ``"fuzzing"``; it selects the default cutoff.
        threshold: Probability cutoff; defaults to the 5-fold CV cutoff for ``kind``.

    Returns:
        Sorted 1-based window numbers whose probability is at or above the cutoff.

    >>> cut([0.35, 0.34, 0.2], "detection"), cut([0.35, 0.34, 0.2], "fuzzing")
    ([1], [1, 2, 3])
    """
    # Calibrated cutoffs offset Jev's conservative bias on 50/50 held-out window samples.
    default_cut = DETECTION_THRESHOLD if kind == "detection" else FUZZING_THRESHOLD
    cutoff = default_cut if threshold is None else threshold
    return [i for i, p in enumerate(probabilities, 1) if p >= cutoff]


def ask(
    model: str,
    payload: dict[str, Any],
    agent: str,
    transport: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
) -> list[float]:
    """Send ``payload`` in one call, record its time and cost, and return each answer.

    Args:
        model: TypeSafe model string starting with ``typesafe/``.
        payload: A System One payload whose questions are ``t1``, ``t2`` and so on.
        agent: The agent and the cost stage that the call counts against.
        transport: Optional callable ``(payload, key) -> response`` for testing.

    Returns:
        The ``noul`` probability of each question, in the order ``t1``, ``t2`` and so on.

    >>> from unittest import mock
    >>> reply = {"answers": {"t1": {"noul": 0.75}}}
    >>> with mock.patch.dict("os.environ", {API_KEY_ENV: "k"}):
    ...     ask(MODEL, {"state": "s", "questions": {"t1": {}}}, "reviewer", lambda p, k: reply)
    [0.75]
    """
    send = _post_systemone if transport is None else transport
    key = api_key()
    with costs.stage(agent):
        response = send(payload, key)
    usage = response.get("usage") or {}
    in_tokens = usage.get("input_tokens")
    out_tokens = usage.get("output_tokens")
    usd = round(in_tokens * INPUT_USD_PER_MILLION / 1e6, 8) if in_tokens is not None else None
    call = costs.LLMCall(
        agent=agent,
        model=model,
        prompt_chars=len(payload["state"]),
        prompt_tokens=in_tokens,
        completion_tokens=out_tokens,
        cost_usd=usd,
    )
    costs.add_call(call)
    answers = response["answers"]
    return [float(answers[f"t{i}"]["noul"]) for i in range(1, len(payload["questions"]) + 1)]


def label_payload(model: str, explanation: str, texts: Sequence[str], noun: str) -> dict[str, Any]:
    """Build one System One payload that asks what the hypothesis predicts for each text.

    Args:
        model: Full model string with ``typesafe/`` prefix.
        explanation: The hypothesis under review.
        texts: The probe texts, in probe order.
        noun: Unit noun shown in the prompt (for example ``"neuron"``).

    Returns:
        System One request payload dictionary, with one question per text.

    >>> out = label_payload("typesafe/jev-latest", "fires on a", ["a b", "c"], "neuron")
    >>> list(out["questions"]), "2. 'c'" in out["state"]
    (['t1', 't2'], True)
    """
    numbered = "\n".join(f"{i}. {text!r}" for i, text in enumerate(texts, 1))
    state = (
        f"{FENCE_RULE}\n\n"
        f"Hypothesis about a {noun}:\n{fence(explanation)}\n\n"
        f"Numbered texts, each shown as a quoted string:\n{fence(numbered)}"
    )
    ask_text = (
        "Apply the hypothesis literally, as written. Do not count a related topic if the "
        f"hypothesis's condition is not met. Does the hypothesis predict that the {noun} "
        "fires on at least one token in text {i}?"
    )
    questions = {
        f"t{i}": {"type": "noul", "instructions": ask_text.format(i=i)}
        for i in range(1, len(texts) + 1)
    }
    return {"model": model.removeprefix(PREFIX), "state": state, "questions": questions}


def predict_labels(
    explanation: str,
    texts: Sequence[str],
    *,
    noun: str,
    model: str = MODEL,
    agent: str = "reviewer",
    transport: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
) -> list[float]:
    """Ask Jev, from the hypothesis alone, how likely each text is to make the unit fire.

    No activation is read. The answers only rank: the reviewer's labels for its token check
    (#9222), and the proposer's candidate texts (#9221). They never enter a gate, a verdict
    or a record.

    Args:
        explanation: The hypothesis under review.
        texts: The probe texts, in probe order.
        noun: Unit noun shown in the prompt.
        model: TypeSafe model string starting with ``typesafe/``.
        agent: The agent that the call's cost counts against.
        transport: Optional callable ``(payload, key) -> response`` for testing.

    Returns:
        One probability for each text, in the order of ``texts``.

    >>> predict_labels("fires on a", [], noun="neuron")
    []
    """
    if not texts:
        return []
    return ask(model, label_payload(model, explanation, texts, noun), agent, transport)


def steering_payload(model: str, effect: str, texts: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Build one System One payload for all steering continuations (#13395).

    Args:
        model: Full model string with ``typesafe/`` prefix.
        effect: Claimed output effect applied literally to each continuation.
        texts: ``(prompt, continuation)`` pairs in blinded task order.

    Returns:
        System One request payload dictionary, with one ``noul`` question per text.

    Examples:
        >>> out = steering_payload("typesafe/jev-latest", "Writes cats.", [("The", " cat")])
        >>> out["model"], list(out["questions"]), "1. The → cat" in out["state"]
        ('jev-latest', ['t1'], True)
    """
    numbered = "\n".join(f"{i}. {_show_steering(p, c)}" for i, (p, c) in enumerate(texts, 1))
    state = (
        f"{FENCE_RULE}\n\n"
        f"Claimed effect on what the model writes:\n{fence(effect)}\n\n"
        "Each text is a short prompt, then an arrow (→), then the model's continuation. "
        "Line breaks appear as ⏎.\n\n"
        f"Numbered texts:\n{fence(numbered)}"
    )
    ask_text = (
        "Apply the claimed effect literally, as written. Judge only the continuation. "
        "Do not reward a related topic if the claimed effect is not there. "
        "Does the continuation in text {i} show the claimed effect?"
    )
    questions = {
        f"t{i}": {"type": "noul", "instructions": ask_text.format(i=i)}
        for i in range(1, len(texts) + 1)
    }
    return {"model": model.removeprefix(PREFIX), "state": state, "questions": questions}


def judge_steering(
    model: str,
    effect: str,
    texts: Sequence[tuple[str, str]],
    *,
    threshold: float | None = None,
    transport: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
) -> list[int]:
    """Judge steering continuations in one batched Jev call (#13395).

    Args:
        model: TypeSafe model string starting with ``typesafe/``.
        effect: Claimed output effect applied literally to each continuation.
        texts: ``(prompt, continuation)`` pairs in blinded task order.
        threshold: Probability cutoff; defaults to :data:`STEERING_THRESHOLD`.
        transport: Optional callable ``(payload, key) -> response`` for testing.

    Returns:
        Sorted 1-based text numbers whose ``noul`` probability meets ``threshold``.

    Examples:
        >>> judge_steering("typesafe/jev-latest", "Writes cats.", [])
        []
    """
    if not texts:
        return []
    cutoff = STEERING_THRESHOLD if threshold is None else threshold
    probs = ask(model, steering_payload(model, effect, texts), "judge", transport)
    return [i for i, p in enumerate(probs, 1) if p >= cutoff]
