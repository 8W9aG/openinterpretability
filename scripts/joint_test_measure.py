"""Batched held-out window measurement and uniform steering stage for #15706.

Loads each model once per stage to measure target units over ``corpus.jsonl``.
Then it runs uniform steering samples across all 200 units.
"""

from __future__ import annotations

import gc
import json
import random
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import click
import torch
from joint_test_sample import corpus_texts, load_model_runner, model_key
from joint_test_schema import (
    ACTIVE_FRACTION,
    CORPUS_PATH,
    MAX_WINDOWS,
    PER_QUANTILE,
    QUANTILES,
    SIM_PER_QUANTILE,
    WINDOW_SEED,
    WINDOW_TOKENS,
)

BATCH_SIZE = 32
TOP_EXCLUDE_DOCS = 10
MAX_PROMPTING_CHARS = 1200


def _cut_windows_with_docs(
    runner: Any, texts: Sequence[str], window_tokens: int
) -> tuple[list[str], list[int]]:
    """Split ``texts`` into fixed-length windows while tracking each window's source doc index.

    Args:
        runner: Loaded hook runner providing the tokenizer.
        texts: Corpus documents.
        window_tokens: Token length per cut window.

    Returns:
        Tuple of ``(window texts, source document indices)``.
    """
    tok = runner.tokenizer
    pieces: list[str] = []
    doc_ids: list[int] = []
    for doc_idx, text in enumerate(texts):
        ids = tok.encode(text, add_special_tokens=False)
        for start in range(0, len(ids), window_tokens):
            chunk = ids[start : start + window_tokens]
            if len(chunk) * 2 < window_tokens and start > 0:
                continue
            piece = tok.decode(chunk)
            if piece.strip():
                pieces.append(piece)
                doc_ids.append(doc_idx)
    return pieces, doc_ids


@torch.no_grad()
def _batched_window_strengths(
    runner: Any,
    windows: Sequence[str],
    poles: Sequence[tuple[int, int, str]],
    batch_size: int = BATCH_SIZE,
) -> tuple[list[list[str]], dict[tuple[int, int, str], list[list[float]]]]:
    """Measure per-token strengths of all ``poles`` over ``windows`` in one batched pass.

    Args:
        runner: Loaded hook runner.
        windows: Window texts to run independently.
        poles: Unique ``(layer, neuron_idx, pole)`` tuples to capture.
        batch_size: Number of windows per forward batch.

    Returns:
        Tuple of ``(per-window token lists, {pole: per-window strength lists})``.
    """
    layers = sorted({layer for layer, _, _ in poles})
    # Capture only layers needed by target poles so one forward pass serves every unit.
    by_layer: dict[int, list[tuple[int, int, str]]] = {}
    for pole in poles:
        by_layer.setdefault(pole[0], []).append(pole)
    tokens_out: list[list[str]] = []
    acts_out: dict[tuple[int, int, str], list[list[float]]] = {p: [] for p in poles}
    tok = runner.tokenizer
    for start in range(0, len(windows), batch_size):
        batch = list(windows[start : start + batch_size])
        encoded = runner.encode(batch)
        cache = runner.layer_activations(encoded, layers)
        ids = encoded["input_ids"]
        mask = encoded.get("attention_mask", torch.ones_like(ids)).bool()
        lengths = [int(mask[row].sum().item()) for row in range(len(batch))]
        for row in range(len(batch)):
            tokens_out.append([tok.decode([i]) for i in ids[row][mask[row]].tolist()])
        for layer, layer_poles in by_layer.items():
            tensor = cache[layer].float().cpu()
            for pole in layer_poles:
                _, idx, side = pole
                raw = tensor[:, :, idx]
                strength = raw.clamp(min=0.0) if side == "positive" else (-raw).clamp(min=0.0)
                for row, length in enumerate(lengths):
                    acts_out[pole].append([round(v, 5) for v in strength[row, :length].tolist()])
    return tokens_out, acts_out


def infer_peak_and_floor(
    acts: Sequence[Sequence[float]],
    doc_ids: Sequence[int],
    stored_peak: float | None,
    stored_floor: bool | None,
) -> tuple[float, bool, set[int]]:
    """Infer ``max_activation``, ``first_token_floor``, and top-doc exclusions when missing.

    Args:
        acts: Per-window per-token strengths across the measured windows.
        doc_ids: Source document index of each window.
        stored_peak: Stored ``max_activation`` from a registry record, or ``None``.
        stored_floor: Stored ``first_token_floor`` boolean, or ``None``.

    Returns:
        Tuple of ``(max_activation, first_token_floor, top doc indices to exclude)``.
    """
    if stored_peak is not None and stored_floor is not None:
        # Reuse stored scan peaks and floors for registry records when both are present.
        return float(stored_peak), bool(stored_floor), set()
    peak_all = max((max(row, default=0.0) for row in acts), default=0.0)
    peak_no0 = max((max(row[1:], default=0.0) for row in acts), default=0.0)
    if stored_floor is not None:
        floor = bool(stored_floor)
    elif peak_all <= 0.0:
        floor = False
    else:
        thresh_all = ACTIVE_FRACTION * peak_all
        first_hits = sum(1 for row in acts if row and row[0] >= thresh_all)
        floor = (first_hits / max(len(acts), 1)) >= 0.5
    peak = float(stored_peak) if stored_peak is not None else (peak_no0 if floor else peak_all)
    start = int(floor)
    doc_peaks: dict[int, float] = {}
    for doc_id, row in zip(doc_ids, acts, strict=True):
        val = max(row[start:], default=0.0)
        if val > doc_peaks.get(doc_id, -1.0):
            doc_peaks[doc_id] = val
    ranked = sorted(doc_peaks.items(), key=lambda kv: -kv[1])
    return peak, floor, {doc_id for doc_id, _ in ranked[:TOP_EXCLUDE_DOCS]}


def _make_fuzzing_windows(rng, fuzz_act, inactive, chosen, threshold, placed_fn) -> list[Any]:
    """Create real-marked and matched-shape decoy fuzzing windows.

    Args:
        rng: Random number generator.
        fuzz_act: Active windows reserved for fuzzing.
        inactive: Inactive windows pool.
        chosen: Window texts already used in detection.
        threshold: Active-token threshold.
        placed_fn: ``placed`` decoy-placement helper from ``heldout_windows``.

    Returns:
        List of highlighted fuzzing :class:`Window` objects.
    """
    fuzz = []
    shapes = [w.hot(threshold) for w in fuzz_act]
    for i, w in enumerate(fuzz_act):
        hot, cold = w.hot(threshold), w.cold(threshold)
        marks = hot if i % 2 == 0 or len(cold) < len(hot) else placed_fn(rng, hot, cold)
        fuzz.append(replace(w, highlighted=tuple(sorted(marks))))
    rest = [w for w in inactive if w.text not in chosen]
    for w in rng.sample(rest, min(len(rest), len(fuzz_act) // 2)):
        cold = list(range(w.start, len(w.tokens)))
        marks = placed_fn(rng, rng.choice(shapes), cold)
        fuzz.append(replace(w, highlighted=tuple(sorted(marks))))
    return fuzz


def _make_sim_windows(rng, bins, inactive) -> list[Any]:
    """Draw a balanced 30-window sample (3 per quantile active + matching inactive).

    Args:
        rng: Random number generator.
        bins: Quantile-stratified active window bins.
        inactive: Inactive window pool.

    Returns:
        Shuffled list of simulation :class:`Window` objects.
    """
    sim_act = [w for b in bins for w in rng.sample(b, min(len(b), SIM_PER_QUANTILE))]
    sim = sim_act + rng.sample(inactive, min(len(inactive), len(sim_act)))
    rng.shuffle(sim)
    return sim


def _serialize_window(w: Any) -> dict[str, Any]:
    """Serialize one :class:`Window` to a JSON-ready dict.

    Args:
        w: Window object.

    Returns:
        Dictionary with text, tokens, activations, start, and highlighted indices.
    """
    return {
        "text": w.text,
        "tokens": list(w.tokens),
        "activations": list(w.activations),
        "start": int(w.start),
        "highlighted": list(w.highlighted),
    }


def _pack_bundle(
    threshold: float,
    edges: list[float],
    candidate_windows: int,
    active_windows: int,
    detection: Sequence[Any],
    fuzzing: Sequence[Any],
    simulation: Sequence[Any] | None,
) -> dict[str, Any]:
    """Pack sampled window sets and metadata into one dictionary.

    Args:
        threshold: Active threshold for the unit.
        edges: Quantile boundary peaks.
        candidate_windows: Total held-out candidate windows evaluated.
        active_windows: Count of active windows among candidates.
        detection: Detection windows.
        fuzzing: Fuzzing windows.
        simulation: Optional per-token simulation windows.

    Returns:
        Serialized window bundle dictionary.
    """
    bundle: dict[str, Any] = {
        "threshold": round(float(threshold), 6),
        "quantile_edges": [round(float(e), 6) for e in edges],
        "candidate_windows": int(candidate_windows),
        "active_windows": int(active_windows),
        "detection": [_serialize_window(w) for w in detection],
        "fuzzing": [_serialize_window(w) for w in fuzzing],
    }
    if simulation is not None:
        bundle["simulation"] = [_serialize_window(w) for w in simulation]
    return bundle


def build_window_samples(
    windows: Sequence[str],
    tokens_list: Sequence[list[str]],
    acts: Sequence[list[float]],
    doc_ids: Sequence[int],
    *,
    excluded_docs: set[int],
    peak: float,
    skip_first: bool,
    seed: int,
    include_sim: bool,
) -> dict[str, Any]:
    """Sample detection, fuzzing, and optional simulation windows from measured activations.

    Args:
        windows: Measured window texts.
        tokens_list: Decoded token lists aligned with ``windows``.
        acts: Per-token activation lists aligned with ``windows``.
        doc_ids: Document index of each window.
        excluded_docs: Source document indices excluded as held-in top examples.
        peak: Unit's ``max_activation``.
        skip_first: Whether to ignore token position 0.
        seed: Deterministic RNG seed for quantile sampling and shuffling.
        include_sim: Whether to draw a 30-window balanced per-token simulation sample.

    Returns:
        Dictionary of serialized detection, fuzzing, and optional simulation tasks.
    """
    from openinterpretability.harness.scoring.heldout_windows import Window, placed

    # Hold out top-example documents so every sampled window is unseen text.
    rng, threshold, start = random.Random(seed), ACTIVE_FRACTION * peak, int(skip_first)
    measured = [
        Window(text=w, tokens=t, activations=a, start=start)
        for w, t, a, doc_id in zip(windows, tokens_list, acts, doc_ids, strict=True)
        if doc_id not in excluded_docs
    ]
    active = sorted((w for w in measured if w.peak >= threshold), key=lambda w: w.peak)
    inactive = [w for w in measured if w.peak < threshold]
    if not active:
        det = rng.sample(inactive, min(len(inactive), QUANTILES * PER_QUANTILE))
        sim = rng.sample(inactive, min(len(inactive), QUANTILES * SIM_PER_QUANTILE))
        return _pack_bundle(threshold, [], len(measured), 0, det, [], sim if include_sim else None)
    n = len(active)
    bins = [active[i * n // QUANTILES : (i + 1) * n // QUANTILES] for i in range(QUANTILES)]
    edges = [b[0].peak for b in bins[1:] if b]
    det_act, fuzz_act = [], []
    for members in bins:
        drawn = rng.sample(members, min(len(members), 2 * PER_QUANTILE))
        half = (len(drawn) + 1) // 2
        det_act.extend(drawn[:half])
        fuzz_act.extend(drawn[half:])
    det = det_act + rng.sample(inactive, min(len(inactive), len(det_act)))
    fuzz = _make_fuzzing_windows(rng, fuzz_act, inactive, {w.text for w in det}, threshold, placed)
    rng.shuffle(det)
    rng.shuffle(fuzz)
    sim = _make_sim_windows(rng, bins, inactive) if include_sim else None
    return _pack_bundle(threshold, edges, len(measured), len(active), det, fuzz, sim)


def _excluded_doc_ids(
    texts: Sequence[str], exclude_texts: Sequence[str], top_docs: set[int], exclude_top: bool
) -> set[int]:
    """Return document indices to hold out from scoring windows.

    Args:
        texts: Corpus documents.
        exclude_texts: Stored top-example texts from a registry record.
        top_docs: Inferred top-activating document indices.
        exclude_top: Whether to exclude ``top_docs`` when ``exclude_texts`` is empty.

    Returns:
        Set of document indices to skip.
    """
    if exclude_texts:
        return {i for i, doc in enumerate(texts) if any(e in doc for e in exclude_texts)}
    return top_docs if exclude_top else set()


def _measure_group(
    model_key_str: str, requests: list[dict[str, Any]], texts: Sequence[str], device: str
) -> None:
    """Measure all requested units for one model in a single batched pass over ``texts``.

    Args:
        model_key_str: Trained model name or ``"<model>#init=<seed>"``.
        requests: List of per-unit measurement specs targeting ``model_key_str``.
        texts: Corpus documents.
        device: Torch device name or ``"auto"``.
    """
    pending = [r for r in requests if not Path(r["out_file"]).exists()]
    # Load each model once so all units sharing weights reuse one 4,000-window pass.
    if not pending:
        return
    click.echo(f"Measuring {len(pending)} units on {model_key_str}…", err=True)
    runner = load_model_runner(model_key_str, None, device)
    all_windows, all_doc_ids = _cut_windows_with_docs(runner, texts, WINDOW_TOKENS)
    order = list(range(len(all_windows)))
    random.Random(WINDOW_SEED).shuffle(order)
    order = order[:MAX_WINDOWS]
    sel_windows = [all_windows[i] for i in order]
    sel_doc_ids = [all_doc_ids[i] for i in order]
    unique_poles = list(dict.fromkeys(r["pole_key"] for r in pending))
    tokens_list, acts_by_pole = _batched_window_strengths(runner, sel_windows, unique_poles)
    for req in pending:
        acts = acts_by_pole[req["pole_key"]]
        peak, floor, top_docs = infer_peak_and_floor(
            acts, sel_doc_ids, req["stored_peak"], req["stored_floor"]
        )
        excluded = _excluded_doc_ids(texts, req["exclude_texts"], top_docs, req["exclude_top"])
        bundle = build_window_samples(
            sel_windows,
            tokens_list,
            acts,
            sel_doc_ids,
            excluded_docs=excluded,
            peak=peak,
            skip_first=floor,
            seed=req["seed"],
            include_sim=req["include_sim"],
        )
        bundle["max_activation"] = round(float(peak), 6)
        bundle["first_token_floor"] = bool(floor)
        out_path = Path(req["out_file"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(bundle) + "\n", encoding="utf-8")
    del runner
    gc.collect()


def run_measure_windows(
    manifest: Sequence[dict[str, Any]],
    sisters: dict[str, dict[str, Any]],
    work_dir: Path,
    *,
    device: str = "auto",
    corpus_path: Path = CORPUS_PATH,
) -> None:
    """Run batched held-out window measurements for all own units and sister poles.

    Args:
        manifest: Unit manifest list.
        sisters: Sister-search results keyed by ``unit_id``.
        work_dir: Working directory holding per-unit subfolders.
        device: Torch device name or ``"auto"``.
        corpus_path: Corpus JSONL path.
    """
    texts = corpus_texts(corpus_path)
    # Group own and sister requests by model key so each model loads only once.
    by_model: dict[str, list[dict[str, Any]]] = {}
    for idx, u in enumerate(manifest):
        uid = u["unit_id"]
        by_model.setdefault(model_key(u["model"], u["init_seed"]), []).append(
            {
                "pole_key": (u["layer"], u["neuron"], u["pole"]),
                "stored_peak": u["max_activation"],
                "stored_floor": u["first_token_floor"],
                "exclude_texts": u["exclude_texts"],
                "exclude_top": True,
                "seed": WINDOW_SEED + idx,
                "include_sim": True,
                "out_file": work_dir / uid / "own.windows.json",
            }
        )
        sis = sisters[uid]
        by_model.setdefault(model_key(sis["sister_model"], sis["sister_init_seed"]), []).append(
            {
                "pole_key": (sis["sister_layer"], sis["sister_neuron"], sis["sister_pole"]),
                "stored_peak": None,
                "stored_floor": None,
                "exclude_texts": [],
                "exclude_top": False,
                "seed": WINDOW_SEED + 1000 + idx,
                "include_sim": False,
                "out_file": work_dir / uid / "sister.windows.json",
            }
        )
    for key, requests in by_model.items():
        _measure_group(key, requests, texts, device)


def _steer_one(runner: Any, idx: int, u: dict[str, Any], unit_dir: Path) -> None:
    """Run uniform steering samples for one unit and save task and metadata JSONs.

    Args:
        runner: Loaded hook runner for ``u``'s model and arm.
        idx: Manifest index used to seed the text shuffle.
        u: Manifest unit entry.
        unit_dir: Per-unit working folder holding ``own.windows.json``.
    """
    from openinterpretability.core.schemas import NeuronIdentifier
    from openinterpretability.harness.patching.steering import steering_samples
    from openinterpretability.harness.units import NeuronUnit
    from openinterpretability.steering_effect import effect_task

    # Pass the explanation text uniformly so trained and untrained arms share one protocol.
    own = json.loads((unit_dir / "own.windows.json").read_text(encoding="utf-8"))
    ident = NeuronIdentifier(
        model_name=u["model"], layer=u["layer"], neuron_idx=u["neuron"], pole=u["pole"]
    )
    unit = NeuronUnit(ident, skip_first=bool(own["first_token_floor"]))
    samples = steering_samples(
        runner,
        unit,
        float(own["max_activation"]),
        output_effect=u["explanation"][:MAX_PROMPTING_CHARS],
    )
    task = effect_task(ident.slug, u["explanation"], samples, seed=WINDOW_SEED + idx)
    meta = {
        "unit_kl": list(samples.control.unit_kl) if samples.control else [],
        "control_kl": list(samples.control.control_kl) if samples.control else [],
        "fluency_baseline": samples.fluency.baseline if samples.fluency else None,
        "fluency_clamped": list(samples.fluency.clamped) if samples.fluency else [],
        "fluency_control": list(samples.fluency.control) if samples.fluency else [],
    }
    (unit_dir / "steering.task.json").write_text(
        task.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (unit_dir / "steering.meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


def run_steering(
    manifest: Sequence[dict[str, Any]],
    work_dir: Path,
    *,
    device: str = "auto",
) -> None:
    """Generate uniform steering samples and blinded judge tasks for all 200 units.

    Args:
        manifest: Unit manifest list.
        work_dir: Working directory holding per-unit subfolders and ``own.windows.json``.
        device: Torch device name or ``"auto"``.
    """
    by_model: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, u in enumerate(manifest):
        if not (work_dir / u["unit_id"] / "steering.task.json").exists():
            by_model.setdefault(model_key(u["model"], u["init_seed"]), []).append((idx, u))
    for key, items in by_model.items():
        click.echo(f"Steering {len(items)} units on {key}…", err=True)
        runner = load_model_runner(key, None, device)
        for pos, (idx, u) in enumerate(items, 1):
            _steer_one(runner, idx, u, work_dir / u["unit_id"])
            if pos % 20 == 0 or pos == len(items):
                click.echo(f"  {key}: {pos}/{len(items)} steered", err=True)
        del runner
        gc.collect()
