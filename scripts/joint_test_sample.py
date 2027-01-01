"""Sample construction and sister-search stage for the joint test table (#15706).

Draws 200 GPT-2 small positive poles under opaque blinded IDs: 80 from the
untrained-null studies and 120 stratified registry records. Finds each unit's
closest sister pole in ``Qwen/Qwen2.5-0.5B`` (trained) or random-init GPT-2
seed 2 (untrained).
"""

from __future__ import annotations

import gc
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click
from joint_test_schema import (
    CORPUS_PATH,
    EARLY_LAYERS,
    MODEL,
    REGISTRY_PER_HALF,
    SAMPLE_SEED,
    TRAINED_SISTER_MODEL,
    UNTRAINED_RUN_FILES,
    UNTRAINED_SISTER_SEED,
)

WIKI_GPT2 = Path("wiki/experiments/openai-community--gpt2")
WIKI_DIR = Path("wiki")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-blank lines of a JSONL file as dictionaries.

    Args:
        path: Path to the JSONL file.

    Returns:
        List of parsed JSON objects.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _set_aside_paths(wiki_dir: Path) -> set[str]:
    """Return relative record paths marked ``set_aside`` in ``wiki/errata.jsonl``.

    Args:
        wiki_dir: Root wiki directory containing ``errata.jsonl``.

    Returns:
        Set of record path strings excluded by errata.
    """
    errata_file = wiki_dir / "errata.jsonl"
    if not errata_file.exists():
        return set()
    excluded: set[str] = set()
    for row in read_jsonl(errata_file):
        if row.get("set_aside"):
            excluded.update(row.get("records") or [])
    return excluded


def _load_untrained_null_units() -> tuple[list[dict[str, Any]], set[tuple[int, int]]]:
    """Load all 80 units from the two untrained-null JSONL studies.

    Returns:
        Tuple of ``(unit entries, set of (layer, neuron) pairs)``.
    """
    units: list[dict[str, Any]] = []
    # Keep both arms of each untrained-null run with their original random-init seeds.
    pairs: set[tuple[int, int]] = set()
    for path, seed, source in UNTRAINED_RUN_FILES:
        for row in read_jsonl(path):
            layer, neuron = int(row["layer"]), int(row["neuron"])
            pairs.add((layer, neuron))
            arm = row["arm"]
            units.append(
                {
                    "arm": arm,
                    "source": source,
                    "model": MODEL,
                    "init_seed": seed if arm == "untrained" else None,
                    "layer": layer,
                    "layer_half": "early" if layer in EARLY_LAYERS else "late",
                    "neuron": neuron,
                    "pole": "positive",
                    "record_path": None,
                    "explanation": row["explanation"],
                    "max_activation": None,
                    "first_token_floor": None,
                    "exclude_texts": [],
                    "probe": {
                        "verdict": row["outcome"],
                        "standing": row["outcome"],
                        "verified": row["outcome"] == "VERIFIED",
                        "balanced_accuracy": row.get("balanced_accuracy"),
                        "specificity": row.get("specificity"),
                        "sensitivity": row.get("sensitivity"),
                    },
                }
            )
    return units, pairs


def _registry_entry(
    layer: int,
    neuron: int,
    half: str,
    data: dict[str, Any],
    path: Path,
) -> dict[str, Any]:
    """Convert one GPT-2 registry record JSON into a manifest unit entry.

    Args:
        layer: Layer index.
        neuron: Neuron index.
        half: ``"early"`` or ``"late"``.
        data: Parsed audit record dictionary.
        path: Path to the record file.

    Returns:
        Manifest entry dictionary.
    """
    sub = data["submission"]
    # Collect stored top-example snippets so scoring holds out their source documents.
    ver = data["verdict"]
    metrics = ver.get("metrics") or {}
    top_examples = sub.get("top_examples") or []
    exclude = [e["text"] for e in top_examples if isinstance(e, dict) and e.get("text")]
    return {
        "arm": "trained",
        "source": "gpt2-registry",
        "model": MODEL,
        "init_seed": None,
        "layer": layer,
        "layer_half": half,
        "neuron": neuron,
        "pole": "positive",
        "record_path": path.as_posix(),
        "explanation": sub["natural_language_explanation"],
        "max_activation": sub.get("max_activation"),
        "first_token_floor": sub.get("first_token_floor"),
        "exclude_texts": exclude,
        "probe": {
            "verdict": ver["status"],
            "standing": ver["status"],
            "verified": ver["status"] == "VERIFIED",
            "balanced_accuracy": metrics.get("balanced_accuracy"),
            "specificity": metrics.get("specificity"),
            "sensitivity": metrics.get("sensitivity"),
        },
    }


def _scan_registry_candidates(
    wiki_gpt2: Path,
    excluded_pairs: set[tuple[int, int]],
    set_aside: set[str],
) -> dict[str, list[dict[str, Any]]]:
    """Index newest non-sister positive GPT-2 poles by layer half.

    Args:
        wiki_gpt2: Directory containing GPT-2 experiment records.
        excluded_pairs: ``(layer, neuron)`` pairs already in the untrained-null arm.
        set_aside: Record paths set aside by errata.

    Returns:
        Dictionary with ``"early"`` and ``"late"`` candidate lists.
    """
    latest: dict[tuple[int, int], tuple[str, dict[str, Any], Path]] = {}
    # Keep only the newest non-sister positive pole record outside the untrained-null pairs.
    for path in sorted(wiki_gpt2.rglob("*.json")):
        if path.as_posix().removeprefix("wiki/experiments/") in set_aside:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        sub, ver = data.get("submission") or {}, data.get("verdict") or {}
        ident = sub.get("identifier") or {}
        if ident.get("kind") != "mlp_neuron_pole" or ident.get("pole") != "positive":
            continue
        if sub.get("sister_of") or not ver.get("status"):
            continue
        key = (int(ident["layer"]), int(ident["neuron_idx"]))
        if key in excluded_pairs:
            continue
        ts = str(ver.get("timestamp") or "")
        if key not in latest or ts > latest[key][0]:
            latest[key] = (ts, data, path)
    buckets: dict[str, list[dict[str, Any]]] = {"early": [], "late": []}
    for (layer, neuron), (_, data, path) in sorted(latest.items()):
        half = "early" if layer in EARLY_LAYERS else "late"
        buckets[half].append(_registry_entry(layer, neuron, half, data, path))
    return buckets


def build_manifest(
    out_path: Path,
    *,
    seed: int = SAMPLE_SEED,
    per_half: int = REGISTRY_PER_HALF,
    wiki_gpt2: Path = WIKI_GPT2,
    wiki_dir: Path = WIKI_DIR,
) -> list[dict[str, Any]]:
    """Build and save the blinded 200-unit sample manifest.

    Args:
        out_path: Destination JSON file for the manifest.
        seed: Random seed for registry sampling and opaque ID shuffling.
        per_half: Number of trained registry poles to draw per layer half.
        wiki_gpt2: Directory containing GPT-2 experiment records.
        wiki_dir: Root wiki directory for errata lookup.

    Returns:
        List of manifest unit dictionaries with opaque ``unit_id`` fields.

    Raises:
        ValueError: When a registry stratum has fewer candidates than ``per_half``.
    """
    null_units, null_pairs = _load_untrained_null_units()
    buckets = _scan_registry_candidates(wiki_gpt2, null_pairs, _set_aside_paths(wiki_dir))
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = list(null_units)
    for half in ("early", "late"):
        pool = buckets[half]
        if len(pool) < per_half:
            raise ValueError(f"need {per_half} {half} registry units, found {len(pool)}")
        chosen.extend(rng.sample(pool, per_half))
    rng.shuffle(chosen)
    for idx, entry in enumerate(chosen):
        entry["unit_id"] = f"j{idx:03d}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    return chosen


def model_key(model: str, init_seed: int | None) -> str:
    """Return a unique string identifier for a trained or random-init model.

    Args:
        model: Base Hugging Face model ID.
        init_seed: Random-init seed, or ``None`` for trained weights.

    Returns:
        Model key string.
    """
    return model if init_seed is None else f"{model}#init={init_seed}"


def load_model_runner(model_name: str, init_seed: int | None, device: str):
    """Load either a trained Hugging Face runner or a seeded random-init GPT-2 runner.

    Args:
        model_name: Hugging Face model ID (or ``"<model>#init=<seed>"`` for sister jobs).
        init_seed: Optional random-init seed; ``None`` loads trained weights.
        device: Torch device name or ``"auto"``.

    Returns:
        Loaded :class:`~openinterpretability.harness.hooks.NeuronHookRunner`.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.runtime.random_init import random_init_runner

    if "#init=" in model_name:
        base, seed_str = model_name.split("#init=", 1)
        model_name, init_seed = base, int(seed_str)
    if init_seed is None:
        return _load_runner(model_name, device, "float32")
    trained = _load_runner(model_name, device, "float32")
    tok, dev = trained.tokenizer, trained.device
    del trained
    gc.collect()
    return random_init_runner(model_name, tok, init_seed, dev)


def corpus_texts(corpus_path: Path = CORPUS_PATH) -> list[str]:
    """Load corpus document texts from ``corpus_path``.

    Args:
        corpus_path: Path to the corpus JSONL file.

    Returns:
        List of corpus document strings.
    """
    from openinterpretability.cli_evidence import read_corpus

    texts, _, _, _ = read_corpus(corpus_path)
    return list(texts)


def _format_job_results(job: Any, items: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Extract top-match sister records per ``unit_id`` from one completed sister job.

    Args:
        job: Completed :class:`~openinterpretability.harness.readouts.sister_passes.Job` object.
        items: Manifest entries belonging to ``job``.

    Returns:
        Dictionary mapping ``unit_id`` to sister metadata.
    """
    out: dict[str, dict[str, Any]] = {}
    # A pole counts as a sister only when it is mutual and beats the rotated reference.
    dst_raw = job.other[0]
    sister_model, sister_seed = (
        (dst_raw.split("#init=", 1)[0], int(dst_raw.split("#init=", 1)[1]))
        if "#init=" in dst_raw
        else (dst_raw, None)
    )
    for u in items:
        found = job.found[(u["layer"], u["neuron"], u["pole"])]
        top, back, ref = found.matches[0], found.back[0], float(found.rotated)
        is_mutual = (
            back.layer == u["layer"] and back.neuron_idx == u["neuron"] and back.pole == u["pole"]
        )
        above = float(top.pearson) > ref
        out[u["unit_id"]] = {
            "sister_model": sister_model,
            "sister_init_seed": sister_seed,
            "sister_layer": int(top.layer),
            "sister_neuron": int(top.neuron_idx),
            "sister_pole": str(top.pole),
            "pearson": round(float(top.pearson), 5),
            "back_pearson": round(float(back.pearson), 5),
            "rotated_ref": round(ref, 5),
            "above_rotated": above,
            "is_mutual": is_mutual,
            "is_sister": bool(is_mutual and above),
        }
    return out


def _build_sister_jobs(
    pending: Sequence[dict[str, Any]],
) -> tuple[list[Any], dict[int, list[dict[str, Any]]]]:
    """Group pending manifest entries into deduplicated sister-search jobs.

    Args:
        pending: Manifest entries lacking sister results.

    Returns:
        Tuple ``(jobs, mapping from id(job) to manifest items)``.
    """
    from openinterpretability.harness.readouts.sister_passes import Job

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for u in pending:
        src = model_key(u["model"], u["init_seed"])
        dst = (
            TRAINED_SISTER_MODEL
            if u["arm"] == "trained"
            else model_key(MODEL, UNTRAINED_SISTER_SEED)
        )
        grouped.setdefault((src, dst), []).append(u)
    jobs: list[Job] = []
    by_job: dict[int, list[dict[str, Any]]] = {}
    for (src, dst), items in sorted(grouped.items()):
        poles = list(dict.fromkeys((u["layer"], u["neuron"], u["pole"]) for u in items))
        job = Job((src, None), (dst, None), poles, dst)
        jobs.append(job)
        by_job[id(job)] = items
    return jobs, by_job


def run_sisters(
    manifest: Sequence[dict[str, Any]],
    out_path: Path,
    *,
    device: str = "auto",
    corpus_path: Path = CORPUS_PATH,
) -> dict[str, dict[str, Any]]:
    """Run sister search for all trained and untrained units in ``manifest``.

    Args:
        manifest: List of unit entries from :func:`build_manifest`.
        out_path: Output JSON path mapping ``unit_id`` to its top sister match record.
        device: Torch device name or ``"auto"``.
        corpus_path: Corpus JSONL path for sister correlation passes.

    Returns:
        Dictionary mapping ``unit_id`` to sister-match metadata.
    """
    from openinterpretability.harness.readouts.sister_passes import search

    # Skip units already saved in out_path so interrupted sister searches resume cleanly.
    results: dict[str, dict[str, Any]] = (
        json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    )
    pending = [u for u in manifest if u["unit_id"] not in results]
    if not pending:
        return results
    jobs, by_job = _build_sister_jobs(pending)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _on_done(job: Any) -> None:
        """Persist results of ``job`` immediately after its backward pass finishes.

        Args:
            job: Completed sister-search job.
        """
        results.update(_format_job_results(job, by_job[id(job)]))
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    search(
        jobs,
        lambda name, _rev: load_model_runner(name, None, device),
        corpus_texts(corpus_path),
        k=1,
        progress=lambda stage, n: click.echo(f"sisters {stage}: {n} positions", err=True),
        done=_on_done,
    )
    return results
