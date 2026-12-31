"""Pure helpers for judge scoring of Qwen2.5-0.5B NLA readings (#8917)."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from nla_pilot_lib import BASE_MODEL, LAYER, WORK
from nla_score_report import (
    ARMS as ARMS,
)
from nla_score_report import (
    METRICS as METRICS,
)
from nla_score_report import (
    NULL_PAIRS as NULL_PAIRS,
)
from nla_score_report import (
    render_report as render_report,
)
from nla_score_report import (
    summarise_arm as summarise_arm,
)
from nla_score_report import (
    summarise_pair as summarise_pair,
)
from nla_score_report import (
    summarise_vs_agent as summarise_vs_agent,
)

from openinterpretability.agents.judge import ExplanationJudge, TaskWindow, answered
from openinterpretability.builder.archive.wiki import experiment_id
from openinterpretability.core.records.cost_records import LLMCall, RequestUsage
from openinterpretability.core.runtime.pricing import cost_usd, price_key
from openinterpretability.scans.baseline import metric, rescored

PILOT_2X = WORK / "pilot-2x"
SCORE_DIR = WORK / "score-2x"
# Conservative rough ratio used only for offline dry-run cost estimates.
CHARS_PER_TOKEN = 4
ESTIMATED_OUTPUT_TOKENS = 80
PLACEHOLDER_READING = " ".join(["feature"] * 120)


def judge_matches(recorded: str | None, target: str) -> bool:
    """Return whether a record's ``recorded`` judge matches ``target``.

    An explicit ``external/...`` target matches only that exact name. A provider-prefixed
    target such as ``anthropic/claude-haiku-5-5`` matches both itself and the registry's
    corresponding ``external/claude-haiku-5-5`` name.

    Args:
        recorded: Judge model string stored on a registry record, or None.
        target: Target judge model string from the command line.

    Returns:
        True when ``recorded`` and ``target`` name the same judge.
    """
    if not recorded:
        return False
    if recorded == target:
        return True
    if target.startswith("external/"):
        return False
    return price_key(recorded) == price_key(target)


def _unit_entry(path: Path, record) -> dict:
    """Build one unit metadata dict from a verified ``AuditRecord``.

    Args:
        path: Path to the archived JSON record.
        record: Verified :class:`AuditRecord` with explanation scores and top examples.
    """
    sub, scores = record.submission, record.verdict.explanation_scores
    ident, top = sub.identifier, sub.top_examples[0]
    return {
        "slug": ident.slug,
        "experiment_id": experiment_id(record),
        "record_path": str(path),
        "layer": ident.layer,
        "neuron_idx": ident.neuron_idx,
        "pole": ident.pole,
        "judge_model": scores.judge_model,
        "agent_explanation": scores.explanation,
        "agent_detection": metric(scores, "detection"),
        "agent_fuzzing": metric(scores, "fuzzing"),
        "n_detection_windows": len(scores.detection_windows),
        "n_fuzzing_windows": len(scores.fuzzing_windows),
        "top_text": top.text,
        "top_token_index": top.max_token_index,
    }


def _is_eligible(record, model_name: str, max_layer: int) -> bool:
    """Return whether ``record`` is a verified neuron pole below ``max_layer`` with windows.

    Args:
        record: Candidate :class:`AuditRecord`.
        model_name: Required model name.
        max_layer: Exclusive upper bound on layer index.
    """
    sub, verdict = record.submission, record.verdict
    ident = sub.identifier
    scores = verdict.explanation_scores if verdict else None
    return bool(
        verdict
        and verdict.status == "VERIFIED"
        and ident.kind == "mlp_neuron_pole"
        and ident.model_name == model_name
        and ident.layer < max_layer
        and scores
        and scores.detection_windows
        and scores.fuzzing_windows
        and sub.top_examples
    )


def eligible_records(
    archive: list[tuple[Path, object]],
    *,
    model_name: str = BASE_MODEL,
    max_layer: int = LAYER,
    judge_model: str | None = None,
) -> tuple[list[dict], Counter[str]]:
    """Collect verified neuron poles below ``max_layer`` that have held-out windows.

    Args:
        archive: ``(path, AuditRecord)`` pairs from :func:`load_archive_paths`.
        model_name: Model name to filter on.
        max_layer: Exclusive upper bound on layer index.
        judge_model: Optional judge filter for same-judge pairing.

    Returns:
        Sorted unit metadata dicts and a counter of all eligible judges.
    """
    by_slug: dict[str, dict] = {}
    for path, record in archive:
        if not _is_eligible(record, model_name, max_layer):
            continue
        entry = _unit_entry(path, record)
        prev = by_slug.get(entry["slug"])
        if prev is None or entry["experiment_id"] > prev["experiment_id"]:
            by_slug[entry["slug"]] = entry
    all_entries = sorted(by_slug.values(), key=lambda e: (e["layer"], e["neuron_idx"], e["pole"]))
    judge_counts = Counter(e["judge_model"] or "none" for e in all_entries)
    if judge_model is None:
        return all_entries, judge_counts
    return [e for e in all_entries if judge_matches(e["judge_model"], judge_model)], judge_counts


def stratified_sample(entries: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Draw up to ``n`` entries round-robin across layers with a deterministic shuffle.

    Args:
        entries: Eligible unit metadata dicts with ``layer`` and ``slug`` keys.
        n: Maximum number of units to select.
        seed: Random seed for ordering within each layer.

    Returns:
        Selected entries, sorted by layer, neuron index and pole.
    """
    if n <= 0 or not entries:
        return []
    by_layer: dict[int, list[dict]] = {}
    for entry in entries:
        by_layer.setdefault(entry["layer"], []).append(entry)
    rng = random.Random(seed)
    queues = []
    for layer in sorted(by_layer):
        bucket = sorted(by_layer[layer], key=lambda e: e["slug"])
        rng.shuffle(bucket)
        queues.append(bucket)
    picked: list[dict] = []
    while len(picked) < n and any(queues):
        for bucket in queues:
            if bucket and len(picked) < n:
                picked.append(bucket.pop(0))
    return sorted(picked, key=lambda e: (e["layer"], e["neuron_idx"], e["pole"]))


def signed_direction(down_weight, neuron_idx: int, pole: str):
    """Return the signed ``w_out`` column for ``neuron_idx`` and ``pole``.

    Args:
        down_weight: MLP down-projection weight tensor ``[d_model, d_mlp]``.
        neuron_idx: Neuron index along the MLP width.
        pole: ``"positive"`` or ``"negative"``.

    Returns:
        Float32 CPU vector of shape ``[d_model]``.

    Raises:
        ValueError: When ``pole`` is neither ``"positive"`` nor ``"negative"``.
    """
    if pole not in ("positive", "negative"):
        raise ValueError(f"unknown pole: {pole!r}")
    vec = down_weight[:, neuron_idx].float().cpu()
    return vec if pole == "positive" else -vec


def matched_random_direction(direction, slug: str, seed: int):
    """Return a deterministic random vector with the same Euclidean norm as ``direction``.

    Args:
        direction: Reference 1D tensor whose shape and norm are matched.
        slug: Unit slug mixed into the per-unit seed.
        seed: Base random seed.

    Returns:
        Float32 CPU tensor with the same shape and norm as ``direction``.
    """
    import torch

    digest = hashlib.sha256(f"{seed}|{slug}".encode()).digest()
    unit_seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
    gen = torch.Generator().manual_seed(unit_seed)
    noise = torch.nn.functional.normalize(
        torch.randn(direction.shape, generator=gen, dtype=torch.float32), dim=-1
    )
    return noise * direction.float().norm()


def estimate_tokens(prompt: str) -> int:
    """Estimate input tokens for ``prompt`` plus the judge system prompt.

    Args:
        prompt: User prompt text sent to :class:`ExplanationJudge`.

    Returns:
        Estimated input token count, at least 1.
    """
    chars = len(ExplanationJudge.system_prompt) + len(prompt)
    return max(1, math.ceil(chars / CHARS_PER_TOKEN))


def estimate_cost(
    records: list[tuple[dict, object]],
    readings: dict[str, dict[str, str]],
    judge_model: str,
    done: set[tuple[str, str]],
    *,
    output_tokens: int = ESTIMATED_OUTPUT_TOKENS,
) -> dict:
    """Estimate pending judge calls, tokens and USD cost with no API call.

    Args:
        records: ``(sample_entry, AuditRecord)`` pairs to estimate.
        readings: Map from slug to ``{arm: reading_text}``; may be empty before verbalizing.
        judge_model: Target judge model name for :func:`cost_usd`.
        done: Already-scored ``(slug, arm)`` pairs to skip.
        output_tokens: Estimated output tokens per structured judge reply.

    Returns:
        Summary dict with ``calls``, ``input_tokens``, ``output_tokens`` and ``cost_usd``.
    """
    requests = []
    total_in = 0
    for entry, record in records:
        slug = entry["slug"]
        scores = record.verdict.explanation_scores
        det_win = [TaskWindow(text=w.text, tokens=w.tokens) for w in scores.detection_windows]
        fuz_win = [
            TaskWindow(text=w.text, tokens=w.tokens, highlighted=w.highlighted)
            for w in scores.fuzzing_windows
        ]
        # Render the exact judge prompts so input-token counts reflect real window lengths.
        for arm in ARMS:
            if (slug, arm) in done:
                continue
            text = readings.get(slug, {}).get(arm) or PLACEHOLDER_READING
            for prompt in (
                ExplanationJudge.detection_prompt(text, det_win),
                ExplanationJudge.fuzzing_prompt(text, fuz_win),
            ):
                in_tok = estimate_tokens(prompt)
                total_in += in_tok
                requests.append(
                    SimpleNamespace(
                        at=None,
                        input_tokens=in_tok,
                        output_tokens=output_tokens,
                        cache_read_tokens=0,
                        cache_write_5m_tokens=0,
                        cache_write_1h_tokens=0,
                    )
                )
    return {
        "judge_model": judge_model,
        "calls": len(requests),
        "input_tokens": total_in,
        "output_tokens": len(requests) * output_tokens,
        "cost_usd": cost_usd(judge_model, requests),
    }


def score_arm_answers(
    entry: dict,
    record,
    arm: str,
    reading: str,
    det_active: list[int],
    fuz_correct: list[int],
    judge_model: str,
    cost: float = 0.0,
) -> dict:
    """Score one arm's judge answers on the record's held-out windows.

    Args:
        entry: Sample metadata dict for the unit.
        record: The unit's :class:`AuditRecord`.
        arm: Arm name in :data:`ARMS`.
        reading: AV explanation text judged on the windows.
        det_active: One-based active window numbers from detection.
        fuz_correct: One-based correct window numbers from fuzzing.
        judge_model: Judge model that produced the answers.
        cost: Measured API cost in USD for this ``(slug, arm)`` pair.

    Returns:
        JSON-serialisable score row dict.
    """
    scores = record.verdict.explanation_scores
    det_bool = answered(det_active, len(scores.detection_windows), "detection")
    fuz_bool = answered(fuz_correct, len(scores.fuzzing_windows), "fuzzing")
    # Reuse rescored so balanced accuracy matches patchscope-baseline exactly.
    res = rescored(scores, reading, judge_model=judge_model, detection=det_bool, fuzzing=fuz_bool)
    return {
        "slug": entry["slug"],
        "experiment_id": entry["experiment_id"],
        "layer": entry["layer"],
        "neuron_idx": entry["neuron_idx"],
        "pole": entry["pole"],
        "arm": arm,
        "reading": reading,
        "judge_model": judge_model,
        "agent_judge_model": scores.judge_model,
        "same_judge": judge_matches(scores.judge_model, judge_model),
        "agent_detection": metric(scores, "detection"),
        "agent_fuzzing": metric(scores, "fuzzing"),
        "detection": metric(res, "detection"),
        "fuzzing": metric(res, "fuzzing"),
        "detection_answer": det_active,
        "fuzzing_answer": fuz_correct,
        "cost_usd": round(cost, 6),
    }


def read_scores(path: Path) -> list[dict]:
    """Read scored JSONL rows from ``path``, or return an empty list when missing.

    Args:
        path: Path to ``scores.jsonl``.

    Returns:
        List of parsed score row dicts.
    """
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def measured_pair_cost(llm_calls: list[LLMCall], judge_model: str) -> float:
    """Return total USD cost for ``llm_calls``, pricing token counts when LiteLLM returns None.

    Args:
        llm_calls: Completed :class:`LLMCall` records from ``cost_tracker.measured().llm_calls``.
        judge_model: Judge model string for list-price fallback.

    Returns:
        Total USD spend across ``llm_calls``.
    """
    total = 0.0
    for call in llm_calls:
        if call.cost_usd is not None:
            total += call.cost_usd
            continue
        cached = call.cached_tokens or 0
        req = RequestUsage(
            input_tokens=max(0, (call.prompt_tokens or 0) - cached),
            cache_read_tokens=cached,
            output_tokens=call.completion_tokens or 0,
        )
        total += cost_usd(judge_model, [req]) or 0.0
    return total
