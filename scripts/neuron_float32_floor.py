"""How far float32 moves the activations of a neuron pole (#4187).

For each neuron record of the named models, measure every top example again on this
machine. Measure in float32 with one CPU thread, in float32 with the default threads,
and in float64. Report the largest |difference| over all tokens, in activation units, and the
record's scale. ``scripts/float32_floor_fit.py`` checks the float32 floor that
``reproduce`` computes against these numbers (#8595).

    uv run python scripts/neuron_float32_floor.py \\
        --out docs/analyses/neuron-float32-floor.jsonl [RECORD ...]

``--model`` measures that model's records of both poles in place of :data:`SELECTION`.
``--per-layer N`` measures about N records of each layer and pole, evenly spaced (#8595).

    uv run python scripts/neuron_float32_floor.py --model Qwen/Qwen2.5-0.5B --per-layer 3 \\
        --out docs/analyses/float32-floor-records.jsonl
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from openinterpretability.cli import _load_unit_runner
from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir
from openinterpretability.core.schemas import AuditRecord, NeuronIdentifier
from openinterpretability.harness.runtime.layer_major import map_layer_major, prompt_tokens
from openinterpretability.harness.units import submission_unit

# Each model's poles: Pythia-70m's every pole, GPT-2's negative poles. A negative pole of
# a GELU model has a scale of at most 0.17, so a small absolute move is a large share.
SELECTION = {
    "EleutherAI--pythia-70m": ("positive", "negative"),
    "openai-community--gpt2": ("negative",),
}


def neuron_records(
    wiki_dir: Path = DEFAULT_WIKI_DIR,
    selection: dict[str, tuple[str, ...]] | None = None,
    per_layer: int | None = None,
) -> list[Path]:
    """The neuron records of ``selection`` (default :data:`SELECTION`), by path.

    Args:
        wiki_dir: The wiki that holds the records.
        selection: Each model folder's poles to measure, or None for :data:`SELECTION`.
        per_layer: About how many records of each layer and pole, evenly spaced in
            path order; None for all of them.
    """
    found = []
    for model, poles in (selection or SELECTION).items():
        for pole in poles:
            paths = sorted(experiments_dir(wiki_dir).glob(f"{model}/L*/N*-{pole}/*.json"))
            by_layer: dict[str, list[Path]] = {}
            for path in paths:
                by_layer.setdefault(path.parents[1].name, []).append(path)
            for layer in by_layer.values():
                found += _every_nth(layer, per_layer)
    return sorted(found)


def _every_nth(items: list[Path], n: int | None) -> list[Path]:
    """About ``n`` of ``items``, evenly spaced from the first.

    Args:
        items: The items to choose from.
        n: The number to choose, or None (or 0) for all of them.
    """
    if not n or n >= len(items):
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def _strengths(runner, record: AuditRecord, threads: int | None) -> list[torch.Tensor]:
    """Each top example's per-token activations, measured as ``reproduce`` measures them.

    Args:
        runner: The model runner that computes activations.
        record: The neuron record whose top examples to measure.
        threads: Number of CPU threads to use, or None to keep the current count.
    """
    before = torch.get_num_threads()
    if threads:
        torch.set_num_threads(threads)
    try:
        unit = submission_unit(record.submission)
        texts = [ex.text for ex in record.submission.top_examples]
        rows = map_layer_major(
            runner, partial(unit.strengths, runner), texts,
            tokens=prompt_tokens(runner, texts), logits=False,
        )  # fmt: skip
        return [row[0].double() for row in rows]
    finally:
        torch.set_num_threads(before)


def _largest(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    """The largest |a − b| over the tokens of all examples.

    Args:
        a: First list of per-example activation tensors to compare.
        b: Second list of per-example activation tensors to compare.
    """
    return max((x[: len(y)] - y[: len(x)]).abs().max().item() for x, y in zip(a, b, strict=True))


def _peak_move(record: AuditRecord, measured: list[torch.Tensor]) -> float:
    """The largest |recorded peak − measured peak| over the top examples.

    Args:
        record: The neuron record holding the stored peak activations.
        measured: Newly measured per-token activation tensors for each top example.
    """
    skip = int(submission_unit(record.submission).skip_first)
    pairs = zip(record.submission.top_examples, measured, strict=True)
    return max(abs(ex.max_activation - v[skip:].max().item()) for ex, v in pairs)


def measure(path: Path, runners: dict) -> dict:
    """The largest moves of one record's top examples, in activation units.

    Args:
        path: Path to the JSON audit record file to measure.
        runners: Cache mapping model names to ``(float32, float64)`` runner pairs.
    """
    record = AuditRecord.model_validate_json(path.read_text(encoding="utf-8"))
    sub = record.submission
    ident = sub.identifier
    if not isinstance(ident, NeuronIdentifier):
        raise SystemExit(f"{path} is not a neuron record")
    if ident.model_name not in runners:
        r32 = _load_unit_runner(ident, "cpu", "float32")
        r64 = _load_unit_runner(ident, "cpu", "float32")
        r64.model.double()
        runners[ident.model_name] = (r32, r64)
    r32, r64 = runners[ident.model_name]
    recorded = [torch.tensor(ex.activations, dtype=torch.float64) for ex in sub.top_examples]
    one, default = _strengths(r32, record, 1), _strengths(r32, record, None)
    exact = _strengths(r64, record, None)
    env = record.verdict.environment if record.verdict else None
    return {
        "record": str(path),
        "model": ident.model_name,
        "pole": ident.pole,
        "recorded_on": f"{env.device_name or env.device} ({env.torch_version})" if env else None,
        "scale": round(sub.max_activation, 6),
        "remeasured_vs_recorded": round(
            max(_largest(one, recorded), _largest(default, recorded)), 6
        ),
        "one_vs_default_threads": round(_largest(one, default), 6),
        "recorded_vs_float64": round(_largest(recorded, exact), 6),
        "float32_vs_float64": round(_largest(default, exact), 6),
        "peak_vs_recorded": round(_peak_move(record, default), 6),
    }


def main() -> None:
    """Measure the named records, or every record of :data:`SELECTION`, one row each."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model", action="append", default=[],
        help="measure this model's records of both poles, in place of SELECTION",
    )  # fmt: skip
    parser.add_argument(
        "--per-layer", type=int, help="measure about this many records of each layer and pole"
    )
    parser.add_argument("--append", action="store_true", help="add the rows to --out")
    args = parser.parse_args()
    selection = {m.replace("/", "--"): ("positive", "negative") for m in args.model} or None
    runners: dict = {}
    with args.out.open("a" if args.append else "w", encoding="utf-8") as out:
        for path in args.records or neuron_records(selection=selection, per_layer=args.per_layer):
            row = measure(path, runners)
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(row["record"], row["scale"], row["remeasured_vs_recorded"], flush=True)


if __name__ == "__main__":
    main()
