"""Schedules, statistics and shared readers for the drift analysis (issue #16473)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from granger_stats import betainc

PYTHIA_TOTAL = 143_000
PYTHIA_WARMUP = 1_430  # 1% of the total steps
PYTHIA_PEAK = 1.0e-3
PYTHIA_MIN = 1.0e-4
# OLMo 2 1B's official configs: configs/official-0425/OLMo2-1B-stage1.yaml and stage2.
OLMO_TOKENS_PER_STEP = 512 * 4_096
OLMO_PEAK = 4.0e-4
OLMO_ALPHA_F = 0.1
OLMO_STAGE1_WARMUP = 8_388_608_000
OLMO_STAGE1_TMAX = 5.0e12
OLMO_STAGE2_LR = 74_487e-9
OLMO_STAGE2_TMAX = 50.0e9


def pythia_lr(step: int) -> float:
    """Learning rate of Pythia-70m at ``step``, from its official 70M config.

    The rate rises linearly from 0 to 1e-3 over 1,430 steps, then follows a cosine decay to
    1e-4 over 143,000 steps.

    Args:
        step: Optimiser step, from 0 to 143,000.

    Returns:
        The learning rate.

    Examples:
        >>> round(pythia_lr(0), 8), round(pythia_lr(1430), 8), round(pythia_lr(143000), 8)
        (0.0, 0.001, 0.0001)
    """
    step = max(0, min(int(step), PYTHIA_TOTAL))
    if step < PYTHIA_WARMUP:
        return PYTHIA_PEAK * step / PYTHIA_WARMUP
    progress = (step - PYTHIA_WARMUP) / (PYTHIA_TOTAL - PYTHIA_WARMUP)
    return PYTHIA_MIN + (PYTHIA_PEAK - PYTHIA_MIN) * 0.5 * (1.0 + math.cos(math.pi * progress))


PYTHIA_LRS = tuple(pythia_lr(s) for s in range(1, PYTHIA_TOTAL + 1))
PYTHIA_PREFIX = tuple(float(x) for x in np.concatenate(([0.0], np.cumsum(PYTHIA_LRS))))


def pythia_lr_sum(start: int, end: int) -> float:
    """The learning rate of Pythia-70m summed over the steps after ``start`` to ``end``.

    Args:
        start: Previous checkpoint step.
        end: Later checkpoint step.

    Returns:
        The sum of ``pythia_lr(s)`` for ``s`` in ``start + 1 .. end``.

    Examples:
        >>> pythia_lr_sum(0, 143000) > pythia_lr_sum(0, 16000) > 0
        True
    """
    start = max(0, min(int(start), PYTHIA_TOTAL))
    end = max(start, min(int(end), PYTHIA_TOTAL))
    return PYTHIA_PREFIX[end] - PYTHIA_PREFIX[start]


def olmo_stage1_lr(step: int) -> float:
    """OLMo 2 1B's Stage 1 learning rate at a Stage 1 step.

    Args:
        step: Stage 1 step number.

    Returns:
        The learning rate from the official cosine-with-warmup schedule.
    """
    tokens = step * OLMO_TOKENS_PER_STEP
    if tokens < OLMO_STAGE1_WARMUP:
        return OLMO_PEAK * tokens / OLMO_STAGE1_WARMUP
    progress = min(1.0, (tokens - OLMO_STAGE1_WARMUP) / (OLMO_STAGE1_TMAX - OLMO_STAGE1_WARMUP))
    floor = OLMO_ALPHA_F * OLMO_PEAK
    return floor + (OLMO_PEAK - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def olmo_stage2_lr(step: int) -> float:
    """OLMo 2 1B's Stage 2 learning rate at a Stage 2 step.

    Stage 2 starts at the Stage 1 final rate and decays linearly to zero over 50B tokens.

    Args:
        step: Stage 2 step number.

    Returns:
        The learning rate.
    """
    tokens = step * OLMO_TOKENS_PER_STEP
    return OLMO_STAGE2_LR * max(0.0, 1.0 - tokens / OLMO_STAGE2_TMAX)


def olmo_lr(revision: str) -> tuple[float, str]:
    """OLMo 2 1B's learning rate at a checkpoint revision, and its stage.

    Args:
        revision: Checkpoint revision, such as ``stage1-step16000-tokens336B``.

    Returns:
        ``(lr, stage)``.

    Examples:
        >>> round(olmo_lr("stage2-ingredient3-step23852-tokens51B")[0], 9)
        0.0
    """
    stage, step = olmo_step(revision)
    if stage == "stage2":
        return olmo_stage2_lr(step), stage
    return olmo_stage1_lr(step), stage


OLMO_STAGE1_STEPS = 1_907_359
OLMO_STAGE2_STEPS = 23_852
_OLMO_PREFIX: dict[str, np.ndarray] = {}


def _olmo_prefix(stage: str) -> np.ndarray:
    """Cumulative learning rate of one OLMo 2 1B stage, indexed by step.

    Args:
        stage: ``"stage1"`` or ``"stage2"``.

    Returns:
        Array ``p`` with ``p[s]`` the sum of the stage's rates for steps 1..s.
    """
    if stage not in _OLMO_PREFIX:
        top = OLMO_STAGE1_STEPS if stage == "stage1" else OLMO_STAGE2_STEPS
        steps = np.arange(top + 1, dtype=np.float64)
        tokens = steps * OLMO_TOKENS_PER_STEP
        if stage == "stage1":
            progress = np.clip(
                (tokens - OLMO_STAGE1_WARMUP) / (OLMO_STAGE1_TMAX - OLMO_STAGE1_WARMUP), 0.0, 1.0
            )
            floor = OLMO_ALPHA_F * OLMO_PEAK
            rates = np.where(
                tokens < OLMO_STAGE1_WARMUP,
                OLMO_PEAK * tokens / OLMO_STAGE1_WARMUP,
                floor + (OLMO_PEAK - floor) * 0.5 * (1.0 + np.cos(np.pi * progress)),
            )
        else:
            rates = OLMO_STAGE2_LR * np.clip(1.0 - tokens / OLMO_STAGE2_TMAX, 0.0, 1.0)
        _OLMO_PREFIX[stage] = np.concatenate(([0.0], np.cumsum(rates)))
    return _OLMO_PREFIX[stage]


def olmo_step(revision: str) -> tuple[str, int]:
    """The stage and step of an OLMo 2 1B revision name.

    Args:
        revision: Checkpoint revision name.

    Returns:
        ``(stage, step)``.

    Examples:
        >>> olmo_step("stage1-step16000-tokens336B")
        ('stage1', 16000)
    """
    stage = "stage2" if revision.startswith("stage2") else "stage1"
    step = int(revision.split("step", 1)[1].split("-", 1)[0])
    return stage, step


def olmo_lr_sum(prev_revision: str, revision: str) -> float:
    """The OLMo 2 1B learning rate summed over the steps between two revisions.

    Args:
        prev_revision: Previous checkpoint revision.
        revision: Later checkpoint revision.

    Returns:
        The sum over the interval; a Stage 1 to Stage 2 jump adds the Stage 2 steps.
    """
    prev_stage, prev_step = olmo_step(prev_revision)
    stage, step = olmo_step(revision)
    if prev_stage == stage:
        prefix = _olmo_prefix(stage)
        return float(prefix[stage_max(step, prefix)] - prefix[prev_step])
    if stage == "stage2":
        return float(_olmo_prefix("stage2")[step])
    return 0.0


def stage_max(step: int, prefix: np.ndarray) -> int:
    """Clamp a step to the largest index of ``prefix``.

    Args:
        step: Step number.
        prefix: Cumulative array indexed by step.

    Returns:
        ``min(step, len(prefix) - 1)``.
    """
    return min(int(step), len(prefix) - 1)


def clean(value):
    """``value`` as itself, or ``None`` when it is ``None`` or not finite.

    Args:
        value: Value to clean.

    Returns:
        The finite value or ``None``.
    """
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation of two equal-length lists, or ``None`` when constant.

    Args:
        xs: First values.
        ys: Second values.

    Returns:
        The correlation, or ``None`` if either series has no variance.

    Examples:
        >>> spearman([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
        1.0
    """
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return None
    return cov / math.sqrt(vx * vy)


def _ranks(values: list[float]) -> list[float]:
    """Average ranks, starting at 1, with ties given their mean rank.

    Args:
        values: Values to rank.

    Returns:
        The ranks, in input order.

    Examples:
        >>> _ranks([10.0, 20.0, 20.0, 30.0])
        [1.0, 2.5, 2.5, 4.0]
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman_p(rho: float | None, n: int) -> float | None:
    """Two-sided p-value of a Spearman correlation from the t approximation.

    Args:
        rho: The correlation.
        n: Number of pairs.

    Returns:
        The p-value, or ``None`` when ``rho`` is ``None`` or ``n < 3``.

    Examples:
        >>> round(spearman_p(1.0, 10), 6), spearman_p(0.5, 2)
        (0.0, None)
    """
    if rho is None or n < 3:
        return None
    if abs(rho) >= 1.0:
        return 0.0
    t2 = rho * rho * (n - 2) / (1.0 - rho * rho)
    return float(betainc((n - 2) / 2.0, 0.5, (n - 2) / (n - 2 + t2)))


def correlation_row(name: str, scope: str, xs: list, ys: list, note: str = "") -> dict:
    """A correlation row from paired values, dropping pairs with a ``None``.

    Args:
        name: Name of the comparison.
        scope: Which run and intervals it covers.
        xs: First values.
        ys: Second values.
        note: Optional note about the measure.

    Returns:
        A row with table ``correlation``.
    """
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys, strict=True)
             if x is not None and y is not None]  # fmt: skip
    rx = [x for x, _ in pairs]
    ry = [y for _, y in pairs]
    rho = spearman(rx, ry)
    p = None if rho is None else spearman_p(rho, len(pairs))
    return {
        "table": "correlation",
        "name": name,
        "scope": scope,
        "n": len(pairs),
        "rho": None if rho is None else round(rho, 4),
        "p": None if p is None else round(p, 5),
        "note": note,
    }


def rows_of(path: Path) -> list[dict]:
    """Read the JSONL rows of ``path``.

    Args:
        path: JSONL file.

    Returns:
        The parsed rows.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def positive(slug: str) -> bool:
    """Whether a pole slug is a positive pole.

    Args:
        slug: Pole slug.

    Returns:
        True when the slug does not end in ``-negative``.

    Examples:
        >>> positive("m/L1/N2-positive"), positive("m/L1/N2-negative")
        (True, False)
    """
    return not slug.endswith("-negative")


def pole_key(slug: str) -> tuple[int, int]:
    """The ``(layer, neuron)`` of a pole slug, for matching an SVA circuit.

    Args:
        slug: Pole slug such as ``EleutherAI--pythia-70m/L0/N780-positive``.

    Returns:
        ``(layer, neuron_idx)``.

    Examples:
        >>> pole_key("EleutherAI--pythia-70m/L0/N780-positive")
        (0, 780)
    """
    parts = slug.split("/")
    return int(parts[1][1:]), int(parts[2][1:].split("-", 1)[0])


def sva_index(rows: list[dict]) -> dict[int, dict]:
    """The SVA circuit data by step.

    Args:
        rows: Rows of ``results.sva.jsonl``.

    Returns:
        ``{step: {"k50", "accuracy", "gap", "necessity", "neurons", "top"}}`` where
        ``neurons`` is a set of ``(layer, neuron)`` and ``top`` maps a pair to
        ``(rank, attribution)``.
    """
    out = {}
    for row in rows:
        if row.get("table") != "checkpoint":
            continue
        top = {
            (int(layer), int(neuron)): (rank + 1, float(value))
            for rank, (layer, neuron, value) in enumerate(row.get("top_neurons", []))
        }
        out[int(row["step"])] = {
            "k50": int(row["k50"]),
            "accuracy": float(row["accuracy"]),
            "gap": float(row["full"]),
            "necessity": float(row["necessity"]),
            "neurons": {(int(layer), int(neuron)) for layer, neuron in row["neurons"]},
            "top": top,
        }
    return out


def _median(values: list[float]) -> float | None:
    """Median of the non-``None`` values, or ``None`` when empty.

    Args:
        values: Values to summarize; ``None`` entries are left out.

    Returns:
        The median, or ``None`` when no value is left.
    """
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else 0.5 * (vals[mid - 1] + vals[mid])
