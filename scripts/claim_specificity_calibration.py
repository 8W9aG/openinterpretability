"""Does an embedding estimate of a claim's precision predict its review? (#9209).

For each stored record, this script ranks the windows of the unit's weekly corpus by their
cosine with the explanation. The top of the ranking is where the claim says that the unit
fires. The script measures the unit on every window, and takes the share of the claimed
windows that fire. Then it tests whether that share predicts the reviewer's specificity.
It calls no LLM. The answers of Jev that it compares with come from the cache of
``scripts/draft_simulator_calibration.py``.

    uv run python scripts/claim_specificity_calibration.py \\
        --jev-cache logs/draft-simulator.jsonl --out docs/analyses/claim-specificity.json
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import click
import numpy as np
import torch
from labinacan.progress import Progress

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from claim_specificity_stats import analyze, band_scores, rank_auroc  # noqa: E402
from draft_simulator_calibration import (  # noqa: E402
    _discover_records,
    _load_cache,
    record_evidence,
)

from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir  # noqa: E402
from openinterpretability.core.schemas import ReviewPolicy  # noqa: E402
from openinterpretability.crossmodel.concept_map import EMBEDDER  # noqa: E402
from openinterpretability.harness.explanation_scores import (  # noqa: E402
    cut_windows,
    embed,
    measure_windows,
)
from openinterpretability.harness.units import attn_implementation, submission_unit  # noqa: E402
from openinterpretability.scans.evidence import read_corpus  # noqa: E402
from openinterpretability.scans.measure_simulate_windows import SIMULATE_WINDOW_TOKENS  # noqa: E402
from openinterpretability.scans.near_misses import window_vectors  # noqa: E402

BATCH = 128  # windows in one forward pass


def unit_peaks(runner: Any, rec: dict[str, Any], windows: list[str], cache: Path) -> np.ndarray:
    """Return the unit's peak on each window, from the cache when it holds them.

    Args:
        runner: The loaded model.
        rec: A record of the unit.
        windows: The windows of the unit's corpus.
        cache: The directory of the cached peaks.
    """
    unit = submission_unit(record_evidence(rec))
    key = json.dumps([rec["identifier"], rec["first_token_floor"], windows], sort_keys=True)
    path = cache / f"{hashlib.sha256(key.encode()).hexdigest()}.npy"
    if path.exists():
        return np.load(path)
    measured = measure_windows(runner, windows, unit, batch_size=BATCH)
    peaks = np.array([window.peak for window in measured], dtype=np.float32)
    cache.mkdir(parents=True, exist_ok=True)
    np.save(path, peaks)
    return peaks


def text_vectors(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Return the vector of each window that Jev answered, with each text embedded once.

    Args:
        rows: The records' rows in Jev's cache.
    """
    texts = list(dict.fromkeys(w["text"] for row in rows for w in row["windows"]))
    return dict(zip(texts, window_vectors(texts).numpy(), strict=True)) if texts else {}


def jev_scores(
    row: dict[str, Any], explanation: np.ndarray, vectors: dict[str, np.ndarray]
) -> dict[str, float]:
    """Return the AUROC of Jev and of the cosine on the windows that Jev answered.

    Args:
        row: The record's row in Jev's cache.
        explanation: The explanation's vector.
        vectors: The vector of each window's text.

    Returns:
        Both scores, or nothing when the windows have one class.
    """
    labels = np.array([w["active"] for w in row["windows"]])
    jev = rank_auroc(np.array(row["probs"]), labels)
    if jev is None:
        return {}
    cosine = np.stack([vectors[w["text"]] for w in row["windows"]]) @ explanation
    return {"jev_auroc": jev, "cosine_auroc_jev_windows": rank_auroc(cosine, labels)}


def backend(rec: dict[str, Any]) -> str | None:
    """Return the attention backend that the record's unit needs.

    Args:
        rec: The record.
    """
    return attn_implementation(record_evidence(rec).identifier)


def score_model(
    model: str, records: list[dict[str, Any]], jev: dict[str, Any], device: str, cache: Path
) -> list[dict[str, Any]]:
    """Return the scored records of one model.

    Args:
        model: The Hugging Face model name.
        records: The model's records.
        jev: Jev's cached rows by record path.
        device: The torch device.
        cache: The directory of the cached peaks.
    """
    from openinterpretability.cli import _load_runner

    # One backend at a time, because two copies of a 1.5B model don't fit on a 12 GB GPU.
    records = sorted(records, key=lambda rec: backend(rec) or "")
    runners: dict[str | None, Any] = {}
    corpora: dict[str, tuple[list[str], np.ndarray]] = {}
    peaks: dict[tuple[str, str], np.ndarray] = {}
    vectors = embed(EMBEDDER, [r["explanation"] for r in records]).numpy()
    answered = [jev[r["record_path"]] for r in records if r["record_path"] in jev]
    jev_vectors = text_vectors(answered)
    line = ReviewPolicy().activation_threshold
    progress, rows = Progress(f"Scoring {model}", len(records)), []
    for rec, vector in zip(records, vectors, strict=True):
        attn = backend(rec)
        if attn not in runners:
            runners.clear()
            gc.collect()
            torch.cuda.empty_cache()
            runners[attn] = _load_runner(model, device, "float32", None, attn)
        path, unit = rec["corpus_path"], (rec["unit_dir"], rec["corpus_path"])
        if path not in corpora:
            texts = read_corpus(Path(path))[0]
            cut = list(dict.fromkeys(cut_windows(runners[attn], texts, SIMULATE_WINDOW_TOKENS)))
            corpora[path] = cut, window_vectors(cut).numpy()
        windows, matrix = corpora[path]
        if unit not in peaks:
            peaks[unit] = unit_peaks(runners[attn], rec, windows, cache)
        found = band_scores(matrix @ vector, peaks[unit] >= line * rec["scale"])
        progress.step()
        if found is None:
            continue
        kept = ("record_path", "unit_dir", "model", "corpus_week", "explanation", "status")
        row = {k: rec[k] for k in (*kept, "specificity")} | found
        if rec["record_path"] in jev:
            row |= jev_scores(jev[rec["record_path"]], vector, jev_vectors)
        rows.append(row)
    return rows


@click.command()
@click.option(
    "--experiments-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=experiments_dir(DEFAULT_WIKI_DIR),
    show_default=True,
)
@click.option(
    "--jev-cache",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("logs/draft-simulator.jsonl"),
    show_default=True,
)
@click.option(
    "--cache",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("logs/claim-specificity"),
    show_default=True,
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("docs/analyses/claim-specificity.json"),
    show_default=True,
)
@click.option("--device", default="cuda", show_default=True)
def main(experiments_dir: Path, jev_cache: Path, cache: Path, out: Path, device: str) -> None:
    """Calibrate the embedding estimate of a claim's precision on the stored records.

    Args:
        experiments_dir: Directory holding archived experiment records.
        jev_cache: Jev's cached answers, from ``draft_simulator_calibration.py``.
        cache: Directory for the measured peaks of each unit.
        out: Output JSON path.
        device: Torch device for the forward passes.
    """
    records, jev = _discover_records(experiments_dir), _load_cache(jev_cache)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_model[rec["model"]].append(rec)
    rows = [
        row
        for model, group in sorted(by_model.items())
        for row in score_model(model, group, jev, device, cache)
    ]
    summary = {"candidates": len(records), "embedder": EMBEDDER} | analyze(rows)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
