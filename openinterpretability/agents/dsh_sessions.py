"""DeepSeek headless sessions for the issue and experiment loops (#15756)."""

import json
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path

from openinterpretability.core.records.cost_records import ExternalUsage, RequestUsage
from openinterpretability.core.runtime.pricing import deepseek_peak
from openinterpretability.core.runtime.session_lines import stamp, utc_now
from openinterpretability.sessions import providers

DEFAULT = "deepseek-flash"


def available(at: datetime) -> bool:
    """Check the discount and credentials without printing the key.

    Args:
        at: Time of harness selection.

    Returns:
        Whether the loop can use the discount.

    Examples:
        >>> available(datetime.fromisoformat("2026-12-14T01:00+00:00"))
        False
    """
    return not deepseek_peak(at) and bool(providers.key(providers.load("deepseek")))


def command(model: str, env: dict[str, str]) -> list[str]:
    """Set the child key and select the model with a headless profile patch.

    Args:
        model: DeepSeek model name.
        env: Child environment.

    Returns:
        Arguments for dsh. The task comes from stdin.

    Raises:
        ValueError: The key is missing or the model is unknown.

    Examples:
        >>> getfixture("monkeypatch").setenv("DEEPSEEK_API_KEY", "test")
        >>> command(DEFAULT, {})[:2]
        ['dsh', 'headless']
    """
    key = providers.key(providers.load("deepseek"))
    if not key:
        raise ValueError("dsh requires DEEPSEEK_API_KEY")
    env["DEEPSEEK_API_KEY"] = key
    if model not in (DEFAULT, "deepseek-v4-pro"):
        raise ValueError(f"Unsupported dsh model: {model}")
    patch = Path(__file__).parents[1] / "data" / f"{model}.yml"
    return [
        env.get("DSH_BIN") or "dsh",
        "headless",
        "--patch",
        str(patch),
        "--json",
        "--permission-mode",
        "danger-full-access",
        "--approval-policy",
        "never",
        "-",
    ]


def follow(
    lines: Iterable[str],
    result: Path,
    ledger: Path,
    echo: Callable[[str], None],
    model: str,
    now: Callable[[], datetime] = utc_now,
) -> None:
    """Log headless events and price each step at its start time.

    Args:
        lines: JSON lines from dsh.
        result: Session summary file.
        ledger: File for driver charges.
        echo: Display a timestamped line.
        model: Selected model.
        now: Clock for events.

    Examples:
        >>> folder = getfixture("tmp_path")
        >>> result = folder / "run.json"
        >>> lines = ['{"type":"session"}', '{"type":"final","text":"Done"}']
        >>> follow(lines, result, folder / "costs.jsonl", list().append, DEFAULT)
        >>> json.loads(result.read_text())["result"]
        'Done'
    """
    requests = []
    started = at = now()
    steps = 0
    answer = ""
    # A step can cross a price boundary before dsh reports its tokens.
    for event in _events(lines, result):
        kind = event.get("type")
        if kind == "status" and event.get("phase") == "step_start":
            at = now()
        elif kind == "status" and event.get("phase") == "step_end":
            steps += 1
            if usage := event.get("usage"):
                requests.append(
                    RequestUsage(
                        at=at,
                        input_tokens=usage["inputTokens"],
                        output_tokens=usage["outputTokens"],
                        cache_read_tokens=usage.get("cacheReadTokens", 0),
                    )
                )
        elif kind == "tool_call":
            echo(stamp(f"{event['tool']} {event['input']}", now))
        elif kind in ("text", "final"):
            echo(stamp(event["text"], now))
            if kind == "final":
                answer = event["text"]
    _save(result, ledger, model, requests, steps, answer, (now() - started).total_seconds())


def _events(lines: Iterable[str], result: Path) -> Iterable[dict]:
    """Save the raw stream and yield its JSON objects.

    Args:
        lines: Standard output of dsh.
        result: Session summary path.

    Yields:
        Each event object.
    """
    with result.with_suffix(".events.jsonl").open("w") as events:
        for raw in lines:
            events.write(raw.rstrip("\n") + "\n")
            events.flush()
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if isinstance(event, dict):
                yield event


def _save(
    result: Path,
    ledger: Path,
    model: str,
    requests: list[RequestUsage],
    steps: int,
    answer: str,
    seconds: float,
) -> None:
    """Charge the ledger once. The summary points to the charge.

    Args:
        result: Session summary path.
        ledger: File for driver charges.
        model: Selected model.
        requests: Complete usage samples.
        steps: Number of steps, including those without usage.
        answer: Final text.
        seconds: Elapsed time.
    """
    total = ExternalUsage.of(requests)
    call = dict(agent="driver", model=model, **total.call_fields(model))
    # A retry without a sample leaves the cost of the whole step unknown.
    if not steps or steps != len(requests):
        call = dict(agent="driver", model=model, cost_usd=None)
    entry = dict(command="dsh", seconds=seconds, llm_calls=[call])
    with ledger.open("a") as out:
        print(json.dumps(entry), file=out)
    tokens = dict(
        inputTokens=total.input_tokens,
        outputTokens=total.output_tokens,
        cacheReadInputTokens=total.cache_read_tokens,
    )
    summary = dict(
        harness="dsh",
        result=answer,
        num_turns=steps,
        modelUsage={model: tokens},
        duration_ms=round(seconds * 1000),
        ledger_cost_usd=call["cost_usd"],
        usage=dict(
            input_tokens=total.input_tokens,
            output_tokens=total.output_tokens,
            cache_read_input_tokens=total.cache_read_tokens,
        ),
    )
    result.write_text(json.dumps(summary))
