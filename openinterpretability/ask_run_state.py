"""The saved state of a ``loop --ask`` run, so that a stopped run can resume (#9215)."""

from __future__ import annotations

import json
from pathlib import Path

from openinterpretability import experiment_loop as el
from openinterpretability.draw_review import Step

RUN_STATE = "run.json"  # saved steps and models inside the draw's exchange folder (#9215)


def save_run(exchange_dir: Path, steps: list[Step], models: dict[str, str]) -> Path:
    """Write ``steps`` and known ``models`` to ``run.json`` inside ``exchange_dir`` (#9215).

    Args:
        exchange_dir: The draw's exchange directory.
        steps: The draw's work steps.
        models: Placeholders mapped to discovered model IDs.

    Returns:
        Path to the written ``run.json`` file.
    """
    exchange_dir.mkdir(parents=True, exist_ok=True)
    path = exchange_dir / RUN_STATE
    payload = {
        "steps": [{"title": s.title, "commands": s.commands, "note": s.note} for s in steps],
        "models": dict(models),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def load_run(exchange_dir: Path) -> tuple[list[Step], dict[str, str]]:
    """Read saved steps and discovered models from ``exchange_dir / run.json`` (#9215).

    Args:
        exchange_dir: The stopped draw's exchange directory.

    Returns:
        ``(steps, models)`` from ``run.json``.

    Raises:
        el.LoopError: ``run.json`` is missing or invalid.
    """
    path = exchange_dir / RUN_STATE
    if not path.is_file():
        raise el.LoopError(f"no {RUN_STATE} in {exchange_dir}: nothing to resume")
    try:
        raw = json.loads(path.read_text())
        steps = [Step(s["title"], list(s["commands"]), s.get("note", "")) for s in raw["steps"]]
        models = dict(raw.get("models", {}))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise el.LoopError(f"cannot read {path}: {exc}") from exc
    return steps, models
