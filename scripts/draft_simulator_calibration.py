"""Calibrate Jev as a held-in draft simulator on stored records (issue #9220).

This script reads stored detector records with a locally cached weekly corpus.
For each unit, it samples up to 100 balanced held-in scan windows.
Windows mix top, weak-band and random inactive 32-token slices measured standalone.
It asks Jev one detection question per window in one batched call.
Then it tests whether Jev predicts reviewer specificity, verdict and within-unit rank.

    uv run python scripts/draft_simulator_calibration.py \\
        --cache logs/draft-simulator.jsonl --out docs/analyses/draft-simulator.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from draft_simulator_stats import analyze_records  # noqa: E402

from openinterpretability.agents import jev  # noqa: E402
from openinterpretability.agents.judge import TaskWindow  # noqa: E402
from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir  # noqa: E402
from openinterpretability.core.records import evidence as ev_store  # noqa: E402
from openinterpretability.core.schemas import (  # noqa: E402
    ActivatingExample,
    ReviewPolicy,
    ScanEvidence,
)
from openinterpretability.corpora import weekly_corpus  # noqa: E402
from openinterpretability.harness.units import attn_implementation  # noqa: E402
from openinterpretability.scans.evidence import read_corpus  # noqa: E402
from openinterpretability.scans.measure_simulate import sample_scan_windows  # noqa: E402

NOUN_BY_KIND = {
    "mlp_neuron_pole": "neuron",
    "attn_head": "head",
    "dictionary_feature": "latent",
    "superposition": "direction",
}


def _load_local_top_examples(raw_submission: dict[str, Any]) -> list[ActivatingExample]:
    """Read ``top_examples`` from a record or the local evidence store without network.

    Args:
        raw_submission: Raw submission dictionary from a stored audit record.

    Returns:
        Validated list of activating examples, or empty when missing locally.
    """
    top = raw_submission.get("top_examples")
    if ev_store.is_ref(top):
        try:
            data = ev_store.get(top[ev_store.REF_KEY], fetch=lambda _: None)
        except (ev_store.EvidenceMissing, ValueError):
            return []
        top = json.loads(data)
    return [ActivatingExample.model_validate(x) for x in top] if isinstance(top, list) else []


def _record_entry(path: Path) -> dict[str, Any] | None:
    """Parse one stored detector record if its weekly scan corpus is cached locally.

    Args:
        path: Path to an archived experiment JSON record.

    Returns:
        Normalized record summary dictionary, or ``None`` if ineligible.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    sub, verdict = raw["submission"], raw["verdict"]
    week = (sub.get("provenance") or {}).get("corpus_week")
    ident = sub["identifier"]
    # Keep only detector records whose weekly corpus is cached locally.
    if not week or sub.get("claim", "detector") != "detector":
        return None
    if ident.get("kind", "mlp_neuron_pole") == "superposition":
        return None
    model = ident["model_name"]
    corpus_path = weekly_corpus.cache_path(model, week)
    metrics = verdict.get("metrics") or {}
    scale = sub.get("max_activation") or 0.0
    has_corpus = bool(corpus_path and corpus_path.exists())
    if not has_corpus or metrics.get("specificity") is None or scale <= 0:
        return None
    sens = metrics.get("sensitivity")
    ba = metrics.get("balanced_accuracy")
    return {
        "record_path": str(path),
        "unit_dir": str(path.parent),
        "model": model,
        "corpus_week": week,
        "corpus_path": str(corpus_path),
        "identifier": ident,
        "first_token_floor": bool(sub.get("first_token_floor")),
        "scale": float(scale),
        "explanation": sub["natural_language_explanation"],
        "status": verdict["status"],
        "specificity": float(metrics["specificity"]),
        "sensitivity": None if sens is None else float(sens),
        "balanced_accuracy": None if ba is None else float(ba),
        "raw_submission": sub,
    }


def _discover_records(root: Path) -> list[dict[str, Any]]:
    """Return every stored detector record whose weekly scan corpus is cached locally.

    Args:
        root: Directory containing archived experiment JSON files.

    Returns:
        List of eligible record dictionaries from :func:`_record_entry`.
    """
    return [item for path in sorted(root.rglob("*.json")) if (item := _record_entry(path))]


def _load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load cached record evaluations keyed by ``record_path``.

    Args:
        cache_path: JSONL cache file path.

    Returns:
        Mapping from record path string to cached evaluation row.
    """
    if not cache_path.exists():
        return {}
    lines = cache_path.read_text(encoding="utf-8").splitlines()
    return {r["record_path"]: r for ln in lines if ln.strip() for r in [json.loads(ln)]}


def _append_cache(cache_path: Path, row: dict[str, Any]) -> None:
    """Append one completed record row to ``cache_path``.

    Args:
        cache_path: JSONL cache file path.
        row: Completed evaluation row to serialize as one line.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _call_jev_record(item: tuple[dict[str, Any], list[dict[str, Any]]]) -> dict[str, Any]:
    """Run one batched Jev detection call for a cached record and its sampled windows.

    Args:
        item: Tuple ``(record, windows)`` to evaluate with Jev.

    Returns:
        Completed cache row with Jev probabilities.
    """
    rec, windows = item
    task_windows = [TaskWindow(text=w["text"], tokens=w["tokens"]) for w in windows]
    noun = NOUN_BY_KIND.get(rec["identifier"].get("kind", "mlp_neuron_pole"), "neuron")
    payload = jev.build_payload(jev.MODEL, rec["explanation"], task_windows, "detection", noun)
    probs = jev.ask(jev.MODEL, payload, "proposer")
    return {
        "record_path": rec["record_path"],
        "unit_dir": rec["unit_dir"],
        "model": rec["model"],
        "corpus_week": rec["corpus_week"],
        "explanation": rec["explanation"],
        "status": rec["status"],
        "specificity": rec["specificity"],
        "sensitivity": rec["sensitivity"],
        "balanced_accuracy": rec["balanced_accuracy"],
        "windows": windows,
        "probs": probs,
    }


def record_evidence(rec: dict[str, Any]) -> ScanEvidence:
    """Rebuild the part of a record's scan evidence that measuring its unit needs.

    Args:
        rec: Record summary from :func:`_record_entry`.

    Returns:
        Evidence with the unit, its first-token rule and its top examples. When the top
        examples aren't stored locally, one placeholder carries the unit's max activation.
    """
    fallback = [
        ActivatingExample(
            text="x",
            tokens=["x"],
            activations=[rec["scale"]],
            max_activation=rec["scale"],
            max_token_index=0,
        )
    ]
    return ScanEvidence(
        identifier=rec["identifier"],
        top_examples=_load_local_top_examples(rec["raw_submission"]) or fallback,
        first_token_floor=rec["first_token_floor"],
        head_profile=rec["raw_submission"].get("head_profile"),
    )


def _sample_model_units(
    model: str,
    units: dict[tuple[str, str], list[dict[str, Any]]],
    unit_windows: dict[str, list[dict[str, Any]]],
    corpus_cache: dict[str, list[str]],
    device: str,
    policy: ReviewPolicy,
    limit_left: int,
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Sample held-in windows for all uncached units of one ``model``.

    Args:
        model: Hugging Face model name.
        units: Mapping from ``(unit_dir, corpus_path)`` to records on that unit.
        unit_windows: Cache mapping ``unit_dir`` to sampled windows.
        corpus_cache: Cache mapping corpus path to document texts.
        device: Torch device for forward passes.
        policy: Review policy supplying active thresholds.
        limit_left: Maximum new units to sample, or 0 for unlimited.

    Returns:
        Pending ``(record, windows)`` pairs ready for Jev calls.
    """
    from openinterpretability.cli import _load_runner

    need = [k for k in units if k[0] not in unit_windows]
    runners: dict[str | None, Any] = {}
    # Load each attention backend once per model so unit sampling reuses weights.
    if need:
        click.echo(f"Loading {model} on {device} for {len(need)} units...", err=True)
        runners[None] = _load_runner(model, device, "float32", None, None)
    pending: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for count, ((unit_dir, corpus_path), grp) in enumerate(sorted(units.items())):
        if limit_left and count >= limit_left:
            break
        if unit_dir not in unit_windows:
            rec = grp[0]
            corpus_cache.setdefault(corpus_path, read_corpus(Path(corpus_path))[0])
            ev = record_evidence(rec)
            attn = attn_implementation(ev.identifier)
            if attn not in runners:
                runners[attn] = _load_runner(model, device, "float32", None, attn)
            unit_windows[unit_dir] = sample_scan_windows(
                runners[attn], ev, policy, texts=corpus_cache[corpus_path]
            )["windows"]
        pending.extend((rec, unit_windows[unit_dir]) for rec in grp)
    runners.clear()
    return pending


@click.command()
@click.option(
    "--experiments-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=experiments_dir(DEFAULT_WIKI_DIR),
    show_default=True,
)
@click.option(
    "--cache",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("logs/draft-simulator.jsonl"),
    show_default=True,
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("docs/analyses/draft-simulator.json"),
    show_default=True,
)
@click.option("--device", default="cuda", show_default=True)
@click.option("--workers", default=8, show_default=True, type=int)
@click.option("--limit-units", default=0, show_default=True, type=int)
def main(
    experiments_dir: Path,
    cache: Path,
    out: Path,
    device: str,
    workers: int,
    limit_units: int,
) -> None:
    """Run held-in Jev draft simulator calibration on stored records.

    Args:
        experiments_dir: Directory holding archived experiment records.
        cache: JSONL cache file storing sampled windows and Jev probabilities.
        out: Output JSON path for summary metrics.
        device: Torch device for model forward passes.
        workers: Concurrent worker threads for Jev HTTP calls.
        limit_units: Optional unit limit for smoke runs (0 means all units).
    """
    records, cached = _discover_records(experiments_dir), _load_cache(cache)
    click.echo(f"Found {len(records)} candidate records; {len(cached)} cached.", err=True)
    by_model: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    # Group uncached records by model so each model loads once on the device.
    for rec in records:
        if rec["record_path"] not in cached:
            by_model[rec["model"]][(rec["unit_dir"], rec["corpus_path"])].append(rec)
    policy, corpus_cache = ReviewPolicy(), {}
    unit_windows = {row["unit_dir"]: row["windows"] for row in cached.values()}
    done_units = 0
    for model, units in sorted(by_model.items()):
        left = max(0, limit_units - done_units) if limit_units else 0
        if limit_units and left == 0:
            break
        pending = _sample_model_units(
            model, units, unit_windows, corpus_cache, device, policy, left
        )
        done_units += len({rec["unit_dir"] for rec, _ in pending})
        if pending:
            click.echo(f"Calling Jev on {len(pending)} {model} records...", err=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for row in pool.map(_call_jev_record, pending):
                    cached[row["record_path"]] = row
                    _append_cache(cache, row)
    summary = analyze_records(
        [cached[r["record_path"]] for r in records if r["record_path"] in cached]
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
