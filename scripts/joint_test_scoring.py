"""Metric scoring and embedding AUROC computation for the joint test table (#15706)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import click
from joint_test_judge import SimAnswer
from joint_test_schema import (
    JUDGE_MODEL,
    QUANTILES,
    SimulationResult,
    SteeringResult,
)


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Return Pearson correlation between ``xs`` and ``ys``, or ``None`` if degenerate.

    Args:
        xs: First numeric sequence.
        ys: Second numeric sequence of the same length.

    Returns:
        Pearson r rounded to 5 decimals, or ``None``.
    """
    if len(xs) < 2:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    dx, dy = [x - mx for x in xs], [y - my for y in ys]
    vx, vy = sum(a * a for a in dx), sum(b * b for b in dy)
    if vx <= 0.0 or vy <= 0.0:
        return None
    return round(sum(a * b for a, b in zip(dx, dy, strict=True)) / math.sqrt(vx * vy), 5)


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Return average 1-based ranks for ``values`` with midrank ties.

    Args:
        values: Numeric sequence to rank.

    Returns:
        List of average ranks aligned with ``values``.
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        avg = (i + j + 1) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Return Spearman rank correlation between ``xs`` and ``ys``, or ``None`` if degenerate.

    Args:
        xs: First numeric sequence.
        ys: Second numeric sequence of the same length.

    Returns:
        Spearman rho rounded to 5 decimals, or ``None``.
    """
    return None if len(xs) < 2 else _pearson(_average_ranks(xs), _average_ranks(ys))


def score_simulation(bundle: dict[str, Any], answer_path: Path) -> SimulationResult | None:
    """Compute per-token and window-level simulation metrics from ``answer_path``.

    Args:
        bundle: Own-unit ``own.windows.json`` bundle containing ``simulation`` windows.
        answer_path: Path to ``sim.json``.

    Returns:
        :class:`SimulationResult`, or ``None`` if the answer or windows are missing.
    """
    from openinterpretability.harness.scoring.explanation_scores import auroc

    # Skip token position 0 when first_token_floor is set so attention sinks never skew r.
    windows = bundle.get("simulation") or []
    if not windows or not answer_path.exists():
        return None
    ans = SimAnswer.model_validate_json(answer_path.read_text(encoding="utf-8"))
    preds = [[0.0] * len(w["tokens"]) for w in windows]
    for entry in ans.activations:
        preds[entry.text][entry.token] = float(entry.value)
    threshold = float(bundle["threshold"])
    real_toks, pred_toks, real_peaks, pred_peaks, labels = [], [], [], [], []
    for w, prow in zip(windows, preds, strict=True):
        start = int(w["start"])
        r_slice, p_slice = w["activations"][start:], prow[start:]
        real_toks.extend(r_slice)
        pred_toks.extend(p_slice)
        real_peaks.append(max(r_slice, default=0.0))
        pred_peaks.append(max(p_slice, default=0.0))
        labels.append(real_peaks[-1] >= threshold)
    pos = [p > 0.0 for p, y in zip(pred_peaks, labels, strict=True) if y]
    neg = [p <= 0.0 for p, y in zip(pred_peaks, labels, strict=True) if not y]
    rates = [sum(g) / len(g) for g in (pos, neg) if g]
    win_roc = auroc(pred_peaks, labels) if any(labels) and not all(labels) else None
    return SimulationResult(
        pearson=_pearson(pred_toks, real_toks),
        spearman=_spearman(pred_peaks, real_peaks),
        window_auroc=None if win_roc is None else round(win_roc, 5),
        window_balanced_accuracy=round(sum(rates) / len(rates), 5) if rates else None,
        n_windows=len(windows),
        n_active_windows=sum(labels),
        n_predicted_tokens=sum(1 for e in ans.activations if e.value > 0),
        judge_model=JUDGE_MODEL,
    )


def _score_one_task(
    raw_windows: Sequence[dict[str, Any]],
    ans_path: Path,
    threshold: float,
    edges: list[float],
    fuzzing: bool,
):
    """Score either detection or fuzzing answers for one window list.

    Args:
        raw_windows: Serialized window dicts.
        ans_path: Answer JSON path.
        threshold: Active threshold.
        edges: Quantile edges.
        fuzzing: True for fuzzing, False for detection.

    Returns:
        :class:`~openinterpretability.core.analysis.explanation.JudgeScore` or ``None``.
    """
    from openinterpretability.agents.judge import DetectionAnswer, FuzzingAnswer, answered
    from openinterpretability.harness.scoring.explanation_scores import label_windows
    from openinterpretability.harness.scoring.heldout_windows import Window
    from openinterpretability.harness.scoring.judge_scores import judge_score

    # Parse either detection or fuzzing indices and score with the package's judge_score.
    if not raw_windows or not ans_path.exists():
        return None
    if fuzzing:
        indices = FuzzingAnswer.model_validate_json(ans_path.read_text(encoding="utf-8")).correct
        name = "fuzzing"
    else:
        indices = DetectionAnswer.model_validate_json(ans_path.read_text(encoding="utf-8")).active
        name = "detection"
    judged = answered(indices, len(raw_windows), name)
    wins = [
        Window(
            w["text"],
            list(w["tokens"]),
            list(w["activations"]),
            highlighted=tuple(w["highlighted"]) if fuzzing else (),
            start=w["start"],
        )
        for w in raw_windows
    ]
    return judge_score(
        label_windows(wins, threshold, edges, fuzzing=fuzzing, judged=judged), QUANTILES
    )


def score_window_set(
    bundle: dict[str, Any], det_path: Path, fuzz_path: Path, emb_auroc: float | None
) -> dict[str, Any]:
    """Score detection and fuzzing answers against pre-measured window labels.

    Args:
        bundle: Serialized window bundle (``own.windows.json`` or ``sister.windows.json``).
        det_path: Path to detection answer JSON.
        fuzz_path: Path to fuzzing answer JSON.
        emb_auroc: Pre-computed embedding AUROC on detection windows, or ``None``.

    Returns:
        Dictionary of detection, fuzzing, and embedding metrics.
    """
    threshold = float(bundle["threshold"])
    edges = [float(e) for e in bundle["quantile_edges"]]
    det = _score_one_task(bundle["detection"], det_path, threshold, edges, fuzzing=False)
    fuzz = _score_one_task(bundle["fuzzing"], fuzz_path, threshold, edges, fuzzing=True)
    return {
        "detection_ba": round(det.balanced_accuracy, 5) if det else None,
        "detection_tpr": round(det.true_positive_rate, 5) if det else None,
        "detection_specificity": round(1.0 - det.false_positive_rate, 5) if det else None,
        "fuzzing_ba": round(fuzz.balanced_accuracy, 5) if fuzz else None,
        "fuzzing_tpr": round(fuzz.true_positive_rate, 5) if fuzz else None,
        "fuzzing_specificity": round(1.0 - fuzz.false_positive_rate, 5) if fuzz else None,
        "embedding_auroc": None if emb_auroc is None else round(emb_auroc, 5),
        "active_windows": int(bundle["active_windows"]),
        "candidate_windows": int(bundle["candidate_windows"]),
        "judge_model": JUDGE_MODEL,
    }


def score_steering_unit(unit_dir: Path) -> SteeringResult | None:
    """Score blinded steering concept rates and attach stored KL and fluency metrics.

    Args:
        unit_dir: Per-unit folder holding ``steering.task.json``, ``steering.meta.json``,
            and ``steering.json``.

    Returns:
        :class:`SteeringResult`, or ``None`` if any required file is absent.
    """
    from openinterpretability.agents.steering_judge import EffectAnswer
    from openinterpretability.steering_effect import SteeringEffectTask, concept_rate

    # Pair best clamped rate against the control rate at the same clamp multiple.
    paths = [unit_dir / f for f in ("steering.task.json", "steering.meta.json", "steering.json")]
    if not all(p.exists() for p in paths):
        return None
    task = SteeringEffectTask.model_validate_json(paths[0].read_text(encoding="utf-8"))
    meta = json.loads(paths[1].read_text(encoding="utf-8"))
    ans = EffectAnswer.model_validate_json(paths[2].read_text(encoding="utf-8"))
    rate = concept_rate(task, ans, JUDGE_MODEL)
    clamped = [v for v in rate.clamped if v is not None]
    best = max(clamped) if clamped else None
    best_i = rate.clamped.index(best) if best is not None else None
    ctrl = rate.control[best_i] if best_i is not None and best_i < len(rate.control) else None
    return SteeringResult(
        baseline_rate=rate.baseline,
        ablated_rate=rate.ablated,
        clamped_rates=list(rate.clamped),
        control_rates=list(rate.control),
        prompted_rate=rate.prompted,
        best_clamped_rate=best,
        lift_over_baseline=round(best - rate.baseline, 5)
        if best is not None and rate.baseline is not None
        else None,
        lift_over_control=round(best - ctrl, 5) if best is not None and ctrl is not None else None,
        unit_kl=[round(float(v), 5) for v in meta["unit_kl"]],
        control_kl=[round(float(v), 5) for v in meta["control_kl"]],
        fluency_baseline=meta["fluency_baseline"],
        fluency_clamped=list(meta["fluency_clamped"]),
        fluency_control=list(meta["fluency_control"]),
        n_texts=rate.texts,
        judge_model=JUDGE_MODEL,
    )


def _bundle_embedding_auroc(
    bundle: dict[str, Any] | None, qvec: Any, vecs: Any, index: dict[str, int]
) -> float | None:
    """Compute embedding AUROC for one bundle's detection windows.

    Args:
        bundle: Serialized window bundle, or ``None``.
        qvec: Unit-length query embedding vector for the explanation.
        vecs: Embedding matrix of all unique texts.
        index: Text-to-row lookup dictionary.

    Returns:
        AUROC float, or ``None`` when detection has only one class.
    """
    from openinterpretability.harness.scoring.explanation_scores import auroc

    if not bundle or not bundle["detection"]:
        return None
    thresh = float(bundle["threshold"])
    labels = [
        max(w["activations"][w["start"] :], default=0.0) >= thresh for w in bundle["detection"]
    ]
    if not any(labels) or all(labels):
        return None
    sims = [float((vecs[index[w["text"]]] @ qvec).item()) for w in bundle["detection"]]
    return auroc(sims, labels)


def compute_embeddings(
    manifest: Sequence[dict[str, Any]],
    work_dir: Path,
    *,
    embed_fn: Callable[[str, Sequence[str]], Any] | None = None,
) -> dict[tuple[str, str], float | None]:
    """Compute embedding AUROC for every unit's own and sister detection windows in one batch.

    Args:
        manifest: Unit manifest list.
        work_dir: Working directory holding ``own.windows.json`` and ``sister.windows.json``.
        embed_fn: Optional embedding callable ``(model_name, texts) -> tensor`` for tests.

    Returns:
        Mapping ``(unit_id, "own" | "transfer") -> embedding_auroc | None``.
    """
    from openinterpretability.harness.scoring import explanation_scores as es

    # Reuse cached embedding AUROCs under work_dir so re-collecting skips re-encoding.
    cache_path = work_dir / "embeddings.json"
    if embed_fn is None and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return {(k.split("|", 1)[0], k.split("|", 1)[1]): v for k, v in raw.items()}
    unique: dict[str, int] = {}
    bundles: dict[tuple[str, str], dict[str, Any]] = {}
    for u in manifest:
        uid = u["unit_id"]
        unique.setdefault(u["explanation"], len(unique))
        for kind, fname in (("own", "own.windows.json"), ("transfer", "sister.windows.json")):
            path = work_dir / uid / fname
            if not path.exists():
                continue
            bundle = json.loads(path.read_text(encoding="utf-8"))
            bundles[(uid, kind)] = bundle
            for w in bundle["detection"]:
                unique.setdefault(w["text"], len(unique))
    if not unique:
        return {}
    ordered = [text for text, _ in sorted(unique.items(), key=lambda kv: kv[1])]
    model = es.DEFAULT_EMBEDDING_MODEL
    click.echo(f"Embedding {len(ordered)} unique texts with {model}…", err=True)
    vecs = (embed_fn or es.embed)(model, ordered)
    out = {
        (u["unit_id"], kind): _bundle_embedding_auroc(
            bundles.get((u["unit_id"], kind)), vecs[unique[u["explanation"]]], vecs, unique
        )
        for u in manifest
        for kind in ("own", "transfer")
    }
    if embed_fn is None:
        cache_path.write_text(
            json.dumps({f"{k[0]}|{k[1]}": v for k, v in out.items()}, indent=1) + "\n",
            encoding="utf-8",
        )
    return out
