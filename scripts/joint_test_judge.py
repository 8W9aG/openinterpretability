"""Blinded DeepSeek Flash judge runner for the joint test table (#15706)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import click
from joint_test_schema import JUDGE_PROVIDER
from pydantic import BaseModel, Field

SIM_SCALE = 10
DEFAULT_WORKERS = 12
DET_SCHEMA = (
    '\n\nReturn JSON matching `{"active": [1, 3]}` where `active` is the list of '
    "1-based text numbers where the neuron fires (or `[]` if none)."
)
FUZZ_SCHEMA = (
    '\n\nReturn JSON matching `{"correct": [2, 5]}` where `correct` is the list of '
    "1-based text numbers whose marked tokens match the explanation (or `[]` if none)."
)
STEER_SCHEMA = (
    '\n\nReturn JSON matching `{"shown": [1, 4]}` where `shown` is the list of '
    "1-based text numbers whose continuation shows the claimed effect (or `[]` if none)."
)


class SimEntry(BaseModel):
    """One predicted non-zero token activation in a simulation answer."""

    text: int = Field(ge=0)
    token: int = Field(ge=0)
    value: int = Field(ge=0, le=SIM_SCALE)


class SimAnswer(BaseModel):
    """Validated JSON response for per-token simulation."""

    activations: list[SimEntry]


def _sim_system_prompt() -> str:
    """Return the system prompt for blinded per-token simulation.

    Returns:
        System prompt string.
    """
    from openinterpretability.core.fence import FENCE_RULE

    return (
        "You simulate a single neuron pole in a language model from its explanation alone. "
        "Predict integer activation strengths from 1 (weak) to 10 (peak) for tokens where the "
        "explanation literally says the pole fires. Omit all 0-activation tokens. " + FENCE_RULE
    )


def _sim_user_prompt(explanation: str, pole: str, windows: Sequence[dict[str, Any]]) -> str:
    """Build the user prompt for per-token simulation over ``windows``.

    Args:
        explanation: Natural-language explanation to apply literally.
        pole: ``"positive"`` or ``"negative"``.
        windows: List of serialized simulation windows.

    Returns:
        Prompt text asking for a JSON ``SimAnswer``.
    """
    from openinterpretability.core.fence import fence
    from openinterpretability.coverage_simulation import show_window

    texts = "\n\n".join(
        f"Text {i}:\n{fence(show_window(w['tokens']))}" for i, w in enumerate(windows)
    )
    return (
        f"Explanation of the {pole} neuron pole:\n\n{fence(explanation)}\n\n"
        "Each token follows its zero-based index in brackets, such as `[4] cat`. "
        "Newlines appear as ⏎. Give an integer value from 1 (weak) to 10 (peak) for each "
        "token where the explanation says the pole fires, and omit every other token.\n\n"
        'Return JSON matching `{"activations": [{"text": 0, "token": 4, "value": 7}]}` '
        "(or an empty list if none fire).\n\n"
        f"{texts}"
    )


def _checked_index_answer(model_cls: type[BaseModel], field: str, limit: int):
    """Build a validator that parses ``model_cls`` and verifies 1-based indices <= ``limit``.

    Args:
        model_cls: Pydantic model class (DetectionAnswer, FuzzingAnswer, or EffectAnswer).
        field: Name of the integer list field on ``model_cls``.
        limit: Maximum valid 1-based text number.

    Returns:
        Callable validating a JSON string into ``model_cls``.
    """

    def check(raw: str) -> BaseModel:
        """Validate raw JSON text and verify all indices are in ``1..limit``.

        Args:
            raw: JSON string from the model.

        Returns:
            Validated Pydantic object.

        Raises:
            ValueError: When any index is outside ``1..limit``.
        """
        obj = model_cls.model_validate_json(raw)
        bad = [n for n in getattr(obj, field) if not (1 <= n <= limit)]
        if bad:
            raise ValueError(f"text numbers out of range 1..{limit}: {bad[:5]}")
        return obj

    return check


def _checked_sim_answer(windows: Sequence[dict[str, Any]]):
    """Build a validator for :class:`SimAnswer` bounded by ``windows``.

    Args:
        windows: Serialized simulation windows giving valid text and token ranges.

    Returns:
        Callable validating a JSON string into :class:`SimAnswer`.
    """
    lengths = [len(w["tokens"]) for w in windows]
    # Precompute each window's token count so out-of-range predictions fail fast.

    def check(raw: str) -> SimAnswer:
        """Validate raw JSON text and check text and token bounds.

        Args:
            raw: JSON string from the model.

        Returns:
            Validated :class:`SimAnswer`.

        Raises:
            ValueError: When a text or token index is out of range.
        """
        obj = SimAnswer.model_validate_json(raw)
        for item in obj.activations:
            if item.text >= len(lengths):
                raise ValueError(f"text {item.text} out of range 0..{len(lengths) - 1}")
            if item.token >= lengths[item.text]:
                raise ValueError(f"token {item.token} out of range for text {item.text}")
        return obj

    return check


def _call_judge(
    provider: Any,
    system: str,
    prompt: str,
    check: Callable[[str], BaseModel],
    out_path: Path,
    send: Callable[[Any, dict], dict] | None = None,
) -> Path:
    """Run one blinded judge call through ``ask_direct.valid`` and write JSON to ``out_path``.

    Args:
        provider: Loaded DeepSeek provider profile.
        system: System prompt string.
        prompt: User prompt string.
        check: Validator accepting raw JSON and returning a Pydantic model.
        out_path: Destination JSON file path.
        send: Optional transport callable for tests.

    Returns:
        ``out_path`` after writing the validated answer JSON.
    """
    from openinterpretability.sessions.ask_direct import ONLY_JSON, valid

    messages = [{"role": "user", "content": f"{prompt}\n\n{ONLY_JSON}"}]
    ans, _ = valid(provider, system, messages, check, send=send, effort="none")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(ans.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out_path


def _score_bundle_jobs(
    exp: str, prefix: str, bundle: dict[str, Any], unit_dir: Path
) -> list[tuple[str, str, Any, Path]]:
    """Build pending detection and fuzzing judge jobs for one window bundle.

    Args:
        exp: Explanation text under test.
        prefix: Output filename prefix (``"own"`` or ``"transfer"``).
        bundle: Serialized window bundle dictionary.
        unit_dir: Per-unit working folder.

    Returns:
        List of ``(system, prompt, validator, out_path)`` tuples.
    """
    from openinterpretability.agents.judge import (
        DetectionAnswer,
        ExplanationJudge,
        FuzzingAnswer,
        TaskWindow,
    )

    # Detection and fuzzing run as separate calls so fuzzing marks never leak into detection.
    jobs: list[tuple[str, str, Any, Path]] = []
    det_out = unit_dir / f"{prefix}.detection.json"
    if not det_out.exists() and bundle["detection"]:
        tw = [TaskWindow(text=w["text"], tokens=w["tokens"]) for w in bundle["detection"]]
        jobs.append(
            (
                ExplanationJudge.system_prompt,
                ExplanationJudge.detection_prompt(exp, tw) + DET_SCHEMA,
                _checked_index_answer(DetectionAnswer, "active", len(tw)),
                det_out,
            )
        )
    fuzz_out = unit_dir / f"{prefix}.fuzzing.json"
    if not fuzz_out.exists() and bundle["fuzzing"]:
        tw = [
            TaskWindow(text=w["text"], tokens=w["tokens"], highlighted=w["highlighted"])
            for w in bundle["fuzzing"]
        ]
        jobs.append(
            (
                ExplanationJudge.system_prompt,
                ExplanationJudge.fuzzing_prompt(exp, tw) + FUZZ_SCHEMA,
                _checked_index_answer(FuzzingAnswer, "correct", len(tw)),
                fuzz_out,
            )
        )
    return jobs


def _unit_judge_jobs(unit: dict[str, Any], unit_dir: Path) -> list[tuple[str, str, Any, Path]]:
    """Build all pending blinded judge jobs for one unit.

    Args:
        unit: Manifest unit entry.
        unit_dir: Per-unit working directory containing window and steering tasks.

    Returns:
        List of ``(system, prompt, validator, out_path)`` tuples for unanswered tasks.
    """
    from openinterpretability.agents.steering_judge import EffectAnswer, SteeringJudge
    from openinterpretability.scans.steering_effect import SteeringEffectTask, judge_texts

    # Skip any task with an existing answer file so interrupted runs resume cleanly.
    exp = unit["explanation"]
    own = json.loads((unit_dir / "own.windows.json").read_text(encoding="utf-8"))
    sis = json.loads((unit_dir / "sister.windows.json").read_text(encoding="utf-8"))
    # Detection and fuzzing run as separate calls so fuzzing marks never leak into detection.
    jobs: list[tuple[str, str, Any, Path]] = []
    sim_out = unit_dir / "sim.json"
    if not sim_out.exists() and own.get("simulation"):
        sim_w = own["simulation"]
        jobs.append(
            (
                _sim_system_prompt(),
                _sim_user_prompt(exp, unit["pole"], sim_w),
                _checked_sim_answer(sim_w),
                sim_out,
            )
        )
    jobs.extend(_score_bundle_jobs(exp, "own", own, unit_dir))
    jobs.extend(_score_bundle_jobs(exp, "transfer", sis, unit_dir))
    steer_out = unit_dir / "steering.json"
    if not steer_out.exists() and (unit_dir / "steering.task.json").exists():
        task = SteeringEffectTask.model_validate_json(
            (unit_dir / "steering.task.json").read_text(encoding="utf-8")
        )
        jobs.append(
            (
                SteeringJudge.system_prompt,
                SteeringJudge.prompt(task.output_effect, judge_texts(task)) + STEER_SCHEMA,
                _checked_index_answer(EffectAnswer, "shown", len(task.texts)),
                steer_out,
            )
        )
    return jobs


def run_judges(
    manifest: Sequence[dict[str, Any]],
    work_dir: Path,
    *,
    workers: int = DEFAULT_WORKERS,
    provider_name: str = JUDGE_PROVIDER,
    send: Callable[[Any, dict], dict] | None = None,
) -> tuple[int, int]:
    """Run all pending blinded judge prompts concurrently and return ``(done, failed)``.

    Args:
        manifest: Unit manifest list.
        work_dir: Working directory holding per-unit measurement files.
        workers: Maximum concurrent API calls.
        provider_name: Provider profile name in ``providers.toml``.
        send: Optional transport callable for tests.

    Returns:
        Tuple ``(completed_count, failed_count)``.
    """
    from openinterpretability.sessions import providers
    from openinterpretability.sessions.ask_direct import DirectError

    # Log API errors per task so one failed call never aborts the rest of the batch.
    provider = providers.load(provider_name)
    all_jobs = [job for u in manifest for job in _unit_judge_jobs(u, work_dir / u["unit_id"])]
    if not all_jobs:
        return 0, 0
    click.echo(f"Running {len(all_jobs)} blinded {provider.name} judge calls…", err=True)
    done, failed = 0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(_call_judge, provider, sys_p, usr_p, chk, out_p, send): out_p
            for sys_p, usr_p, chk, out_p in all_jobs
        }
        for fut in as_completed(futs):
            try:
                fut.result()
                done += 1
            except DirectError as exc:
                failed += 1
                click.echo(f"judge failed for {futs[fut]}: {exc}", err=True)
            if (done + failed) % 50 == 0 or (done + failed) == len(all_jobs):
                click.echo(f"  judges: {done} done, {failed} failed / {len(all_jobs)}", err=True)
    return done, failed
