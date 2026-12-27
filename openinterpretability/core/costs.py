"""What an experiment cost to run: wall time per stage and usage per LLM call.

Reported, never gated. Each command measures stages in a per-process collector (:func:`stage`,
:func:`add_call`). Written files carry costs forward (evidence → submission → record; score task
→ scores → record), so each record holds the cost of every step that produced it.

When ``OPENINTERPRETABILITY_COSTS_LOG`` is set, every command also appends its measurements to
that JSON-lines ledger. ``open-interpretability costs`` summarises the ledger.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from openinterpretability.core.records.cost_records import (
    ExperimentCosts as ExperimentCosts,
)
from openinterpretability.core.records.cost_records import (
    ExternalUsage as ExternalUsage,
)
from openinterpretability.core.records.cost_records import (
    LLMCall as LLMCall,
)
from openinterpretability.core.records.cost_records import (
    RequestUsage as RequestUsage,
)
from openinterpretability.core.records.cost_records import (
    StageTiming as StageTiming,
)
from openinterpretability.core.records.cost_records import (
    merge as merge,
)
from openinterpretability.core.runtime import pricing

LEDGER_ENV = "OPENINTERPRETABILITY_COSTS_LOG"


# This process's measurements. Commands are short-lived, so module state is enough; the
# CLI resets it when each command starts. A lock guards concurrent LLM calls (#8211).
_LOCK = threading.Lock()
_stages: list[StageTiming] = []
_calls: list[LLMCall] = []


def reset() -> None:
    """Clear this process's measurements, so that one command does not count another's.

    Examples:
        >>> add_stage("scan", 1.0)
        >>> reset()
        >>> measured().stages
        []
    """
    with _LOCK:
        _stages.clear()
        _calls.clear()


def add_stage(name: str, seconds: float) -> None:
    """Record that stage ``name`` took ``seconds``, rounded to the millisecond, and its memory.

    The CUDA peak is reset for the next stage, and MPS's cache is released.

    Args:
        name: Stage label such as ``scan`` or ``gates``.
        seconds: Elapsed wall-clock time for the stage.

    Examples:
        >>> reset()
        >>> add_stage("scan", 1.23456)
        >>> [(s.stage, s.seconds) for s in measured().stages]
        [('scan', 1.235)]
        >>> reset()
    """
    rss, cuda = _peak_memory_mb()
    timing = StageTiming(
        stage=name, seconds=round(max(seconds, 0.0), 3), peak_rss_mb=rss, peak_cuda_mb=cuda
    )
    with _LOCK:
        _stages.append(timing)
    _reset_cuda_peak()
    _release_mps_cache()


def _peak_memory_mb() -> tuple[int | None, int | None]:
    """(peak resident memory of this process, peak CUDA allocation since the last reset)."""
    rss = None
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = round(peak / 2**20) if sys.platform == "darwin" else round(peak / 2**10)
    except (ImportError, OSError):  # no resource module (Windows)
        pass
    return rss, _cuda_peak_mb()


def _cuda_peak_mb() -> int | None:
    """Return peak PyTorch CUDA allocation in MiB since the last reset, or None."""
    torch = sys.modules.get("torch")  # never import torch just to ask
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None
    peak: int = torch.cuda.max_memory_allocated()
    return round(peak / 2**20)


def _release_mps_cache() -> None:
    """Give memory that PyTorch's MPS allocator keeps for reuse back to the system.

    On Apple silicon the GPU shares CPU memory, and the allocator keeps freed blocks (2.8 GB
    above Qwen2.5-0.5B weights across stages). Later stages use new blocks, so little is lost.
    """
    torch = sys.modules.get("torch")
    if torch is None or not torch.backends.mps.is_available():
        return
    if torch.mps.current_allocated_memory():  # a CPU run never touches Metal
        torch.mps.empty_cache()


def _reset_cuda_peak() -> None:
    """Reset PyTorch's CUDA peak memory counter when CUDA is already initialised."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats()


def add_call(call: LLMCall) -> None:
    """Record one LLM request of this process.

    Args:
        call: Completed LLM call measurement to append to the process collector.

    Examples:
        >>> reset()
        >>> add_call(LLMCall(agent="judge", model="m"))
        >>> [call.agent for call in measured().llm_calls]
        ['judge']
        >>> reset()
    """
    with _LOCK:
        _calls.append(call)


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Time the ``with`` block as stage ``name``, also when it raises.

    Args:
        name: Stage label recorded when the block exits.

    Yields:
        Nothing. The block runs.

    Examples:
        >>> reset()
        >>> with stage("scan"):
        ...     pass
        >>> [s.stage for s in measured().stages]
        ['scan']
        >>> reset()
    """
    _reset_cuda_peak()
    start = time.perf_counter()
    try:
        yield
    finally:
        add_stage(name, time.perf_counter() - start)


def laps() -> Callable[[str], None]:
    """A timer: each ``lap(name)`` records the time since the previous lap (or start).

    Returns:
        The ``lap`` function.

    Examples:
        >>> reset()
        >>> lap = laps()
        >>> lap("load")
        >>> lap("scan")
        >>> [s.stage for s in measured().stages]
        ['load', 'scan']
        >>> reset()
    """
    _reset_cuda_peak()
    last = time.perf_counter()

    def lap(name: str) -> None:
        """Record the elapsed time since the previous lap as stage ``name``.

        Args:
            name: Stage label for the finished interval.
        """
        nonlocal last
        now = time.perf_counter()
        add_stage(name, now - last)
        last = now

    return lap


def measured() -> ExperimentCosts:
    """What this process has measured so far.

    Returns:
        A copy of the stages and the calls so far.

    Examples:
        >>> reset()
        >>> measured()
        ExperimentCosts(stages=[], llm_calls=[])
    """
    with _LOCK:
        return ExperimentCosts(stages=list(_stages), llm_calls=list(_calls))


def usage_path(answer: Path) -> Path:
    """Where an answer's usage goes: ``ev.hypothesis.json`` → ``ev.hypothesis.usage.json``.

    Args:
        answer: Path to an external agent's JSON answer file.

    Returns:
        The path.

    Examples:
        >>> usage_path(Path("ev.hypothesis.json")).name
        'ev.hypothesis.usage.json'
    """
    return answer.with_name(answer.name.removesuffix(".json") + ".usage.json")


def add_external(agent: str, model: str, prompt: Path, answer: Path) -> None:
    """Record a prompt answered from a file.

    Records prompt size, elapsed time and usage from ``usage_path(answer)`` when present.

    Args:
        agent: Agent role name such as ``proposer`` or ``reviewer``.
        model: Recorded model name for pricing and logging.
        prompt: Prompt file written for the external agent.
        answer: Answer file written by the external agent.

    Examples:
        >>> prompt = getfixture("tmp_path") / "ev.prompt.md"
        >>> _ = prompt.write_text("Judge it.")
        >>> reset()
        >>> add_external("judge", "external/m", prompt, prompt.with_name("missing.json"))
        >>> [(call.external, call.prompt_chars) for call in measured().llm_calls]
        [(True, 9)]
        >>> reset()
    """
    if prompt.exists() and answer.exists():
        add_stage(agent, answer.stat().st_mtime - prompt.stat().st_mtime)
    chars = len(prompt.read_text()) if prompt.exists() else None
    fields: dict[str, Any] = {}
    if (usage_file := usage_path(answer)).exists():
        usage = ExternalUsage.model_validate_json(usage_file.read_text())
        _check_model(usage, model, usage_file)
        fields = usage.call_fields(model)
    add_call(LLMCall(agent=agent, model=model, external=True, prompt_chars=chars, **fields))


def _check_model(usage: ExternalUsage, model: str, usage_file: Path) -> None:
    """Warn when the transcript names a different model from the recorded one.

    Skips warning when ``$OPENINTERPRETABILITY_MODEL_ALIASES`` is set; prices ``model``.

    Args:
        usage: Parsed external usage data from the answerer transcript.
        model: Recorded model name that will be stored and priced.
        usage_file: Path to the usage file, named in the warning message.
    """
    from openinterpretability.agents.base import MODEL_ALIASES_ENV

    reported = usage.model and {pricing.price_key(m) for m in usage.model.split(",")}
    if (
        reported
        and pricing.price_key(model) not in reported
        and not os.environ.get(MODEL_ALIASES_ENV)
    ):
        print(
            f"warning: {usage_file} was answered by {usage.model}, but {model} is being "
            "recorded and priced.",
            file=sys.stderr,
        )


def usage_of(responses: Iterable[object]) -> dict[str, int | float]:
    """Token counts and cost summed over raw LiteLLM responses (one per attempt).

    Args:
        responses: Raw LiteLLM response objects collected across retries.

    Returns:
        The totals by field name, and the number of attempts.

    Examples:
        >>> from types import SimpleNamespace
        >>> usage = SimpleNamespace(prompt_tokens=9, completion_tokens=1)
        >>> reply = SimpleNamespace(usage=usage, _hidden_params={"response_cost": 0.5})
        >>> usage_of([reply, reply])
        {'attempts': 2, 'prompt_tokens': 18, 'completion_tokens': 2, 'cost_usd': 1.0}
    """
    totals: dict[str, int | float] = {"attempts": 0}
    for response in responses:
        totals["attempts"] += 1
        usage = getattr(response, "usage", None)
        details = getattr(usage, "prompt_tokens_details", None)
        values = {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "cached_tokens": getattr(details, "cached_tokens", None),
            "cache_write_tokens": getattr(details, "cache_creation_tokens", None),
            "cost_usd": _cost(response),
        }
        for key, value in values.items():
            if isinstance(value, int | float):
                totals[key] = totals.get(key, 0) + value
    return totals


def _cost(response: object) -> float | None:
    """Return USD cost reported by or computed for one LiteLLM response, or None.

    Args:
        response: Raw LiteLLM response object from one completion attempt.
    """
    hidden = getattr(response, "_hidden_params", None) or {}
    if hidden.get("response_cost") is not None:
        return float(hidden["response_cost"])
    try:
        import litellm

        return float(litellm.completion_cost(completion_response=response))
    except Exception:  # an unpriced model, or not a LiteLLM response
        return None


def append_ledger(command: str, seconds: float) -> None:
    """Append this process's measurements to ``$OPENINTERPRETABILITY_COSTS_LOG``, if set.

    Args:
        command: CLI command name written to the ledger entry.
        seconds: Total wall-clock seconds for the command.

    Examples:
        >>> ledger = getfixture("tmp_path") / "costs.jsonl"
        >>> getfixture("monkeypatch").setenv(LEDGER_ENV, str(ledger))
        >>> append_ledger("audit", 2.0)
        >>> json.loads(ledger.read_text())["command"]
        'audit'
    """
    path = os.environ.get(LEDGER_ENV)
    if not path:
        return
    entry = {"command": command, "seconds": round(seconds, 3), **measured().model_dump()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


ROLE_ORDER = ("proposer", "reviewer", "judge")


def by_agent(
    experiments: Iterable[tuple[str | None, ExperimentCosts | None]],
    name: Callable[[str], str] = str,
) -> list[dict[str, Any]]:
    """LLM cost per experiment for each (role, model), from (verdict status, costs) pairs.

    An experiment counts as priced when every call for that role and model has a cost.
    ``mean_usd`` averages priced runs; ``usd_per_verified`` divides by VERIFIED runs.

    Args:
        experiments: Pairs of ``(verdict_status, costs)`` across experiments.
        name: Normaliser mapping a call's model name to its display group name.

    Returns:
        One row for each role and model, in the order of :data:`ROLE_ORDER`.

    Examples:
        >>> run = ExperimentCosts(llm_calls=[LLMCall(agent="judge", model="m", cost_usd=0.5)])
        >>> row = by_agent([("VERIFIED", run), ("REJECTED", run)])[0]
        >>> row["experiments"], row["mean_usd"], row["usd_per_verified"]
        (2, 0.5, 1.0)
    """
    groups: dict[tuple[str, str], dict[str, float]] = {}
    for status, run in experiments:
        calls: dict[tuple[str, str], list[LLMCall]] = {}
        for call in run.llm_calls if run else ():
            calls.setdefault((call.agent, name(call.model)), []).append(call)
        for key, cs in calls.items():
            g = groups.setdefault(key, {"experiments": 0, "priced": 0, "usd": 0.0, "verified": 0})
            g["experiments"] += 1
            priced = [c.cost_usd for c in cs if c.cost_usd is not None]
            # Count an experiment as priced only when every call in the group has a cost.
            if len(priced) == len(cs):
                g["priced"] += 1
                g["usd"] += sum(priced)
                g["verified"] += status == "VERIFIED"
    rows = [
        {
            "agent": agent,
            "model": model,
            **g,
            "mean_usd": g["usd"] / g["priced"] if g["priced"] else None,
            "usd_per_verified": g["usd"] / g["verified"] if g["verified"] else None,
        }
        for (agent, model), g in groups.items()
    ]
    order = {r: i for i, r in enumerate(ROLE_ORDER)}
    return sorted(rows, key=lambda r: (order.get(r["agent"], len(order)), -r["priced"], r["model"]))
