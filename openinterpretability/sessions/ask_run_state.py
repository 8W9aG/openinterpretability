"""The saved state of a ``loop --ask`` run, so that a stopped run can resume (#9215)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR
from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops.draw_review import Step

RUN_STATE = "run.json"  # saved steps and models inside the draw's exchange folder (#9215)
# Command flags whose output file proves the step finished on `--resume` (#9215).
OUTPUT_FLAGS = ("--evidence-out", "--emit-prompt", "--out")
# Command flags naming input files whose modification times invalidate stale outputs (#13323).
INPUT_FLAGS = (
    "--audit-file",
    "--evidence",
    "--hypothesis",
    "--corpus",
    "--reuse-scan",
    "--supersedes",
    "--sister-of",
    "--same-as",
)


def save_run(
    exchange_dir: Path,
    steps: list[Step],
    models: dict[str, str],
    cwd: Path | None = None,
) -> Path:
    """Write ``steps``, ``models``, and ``cwd`` to ``run.json`` inside ``exchange_dir`` (#9215).

    Args:
        exchange_dir: The draw's exchange directory.
        steps: The draw's work steps.
        models: Placeholders mapped to discovered model IDs.
        cwd: Working directory for resolving relative step paths on ``--resume`` (#13323).

    Returns:
        Path to the written ``run.json`` file.

    Examples:
        >>> folder = getfixture("tmp_path")
        >>> save_run(folder, [Step("t", ["git push"])], {}).name
        'run.json'
    """
    exchange_dir.mkdir(parents=True, exist_ok=True)
    path = exchange_dir / RUN_STATE
    payload = {
        "steps": [{"title": s.title, "commands": s.commands, "note": s.note} for s in steps],
        "models": dict(models),
        "cwd": str((cwd or Path.cwd()).resolve()),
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

    Examples:
        >>> folder = getfixture("tmp_path")
        >>> _ = save_run(folder, [Step("t", ["git push"])], {"<model>": "external/m"})
        >>> steps, models = load_run(folder)
        >>> steps[0].commands, models
        (['git push'], {'<model>': 'external/m'})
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


def run_workdir(exchange_dir: Path) -> Path | None:
    """Working directory for resuming ``exchange_dir``: saved ``cwd`` or worktree root (#13323).

    Args:
        exchange_dir: The stopped draw's exchange directory.

    Returns:
        The saved working directory, or the inferred worktree root when ``exchange_dir``
        is under ``exchange/``, else None.

    Raises:
        el.LoopError: The saved ``cwd`` does not exist and no ``exchange/`` fallback applies.

    Examples:
        >>> folder = getfixture("tmp_path")
        >>> _ = save_run(folder, [Step("t", ["git push"])], {}, cwd=folder)
        >>> run_workdir(folder) == folder.resolve()
        True
    """
    resolved = exchange_dir.resolve()
    raw = json.loads((resolved / RUN_STATE).read_text())
    in_exchange = resolved.parent.name == Path(DEFAULT_EXCHANGE_DIR).name
    fallback = resolved.parent.parent if in_exchange else None
    saved = raw.get("cwd")
    if saved:
        workdir = Path(saved)
        if workdir.is_dir():
            return workdir
        if fallback is not None:
            return fallback
        raise el.LoopError(f"saved working directory does not exist: {workdir}")
    return fallback


def command_output(args: list[str]) -> Path | None:
    """The output path that a command writes when resumable, or None (#9215).

    Args:
        args: Split command tokens.

    Returns:
        The path after ``--evidence-out``, ``--emit-prompt``, or ``--out``, or None.

    Examples:
        >>> command_output(["score", "--out", "score.scores.json"])
        PosixPath('score.scores.json')
    """
    for flag in OUTPUT_FLAGS:
        if flag in args:
            return Path(args[args.index(flag) + 1])
    return None


def command_inputs(args: list[str]) -> list[Path]:
    """Input file paths named by flags in ``args`` (#13323).

    Args:
        args: Split command tokens.

    Returns:
        Paths following each flag in :data:`INPUT_FLAGS` that appears in ``args``.

    Examples:
        >>> command_inputs(["score", "--audit-file", "s.json", "--out", "o.json"])
        [PosixPath('s.json')]
    """
    return [Path(args[args.index(flag) + 1]) for flag in INPUT_FLAGS if flag in args]


def is_fresh(output: Path, inputs: Iterable[Path] = ()) -> bool:
    """Return True when ``output`` exists and is at least as new as every existing input (#13323).

    Args:
        output: Output file that a step writes.
        inputs: Input files that the step reads. Any existing input newer than ``output``
            marks ``output`` stale.

    Returns:
        True when ``output`` is a file and no existing input has a newer modification time.

    Examples:
        >>> folder = getfixture("tmp_path")
        >>> is_fresh(folder / "missing.json")
        False
    """
    if not output.is_file():
        return False
    out_mtime = output.stat().st_mtime_ns
    return all(out_mtime >= inp.stat().st_mtime_ns for inp in inputs if inp.is_file())
