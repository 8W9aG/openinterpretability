"""The tests of papers/lora-keep/README.md, from its results.jsonl (#6890).

For each LoRA arm and seed it prints one JSON line for each of these:

* ``paired``: the arm's flips against its random null's (same seed). It also gives the arm's
  flips against the full fine-tune's stage-1 flips from ``papers/sequential-tuning/results.jsonl``.
  Each pair has its exact McNemar p-value.
* ``layer_third``: the flips in each third of the layers.
* ``touch``: the flips in the half of the poles whose MLP weights the adapter changes most.
  It gives the flips in the other half too (``touch_in`` + ``touch_out`` of
  ``scripts/lora_keep.py``). A run that changes no MLP weight has no split.
* ``margin``: the flips in each quarter of the poles, nearest a gate first.

    uv run python scripts/lora_keep_stats.py papers/lora-keep/results.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_change_stats import by_margin, flips_by_condition, mcnemar  # noqa: E402

TUNING = Path(__file__).resolve().parents[1] / "papers" / "sequential-tuning" / "results.jsonl"


def full_fine_tune_flips(rows: list[dict]) -> tuple[set[str], set[str]]:
    """The poles that the full fine-tune's stage 1 flips, and the poles that it tests.

    It tests the poles that pass at stage 0. The registry may hold more VERIFIED poles now
    than it did for that paper, so a comparison reads only the poles in both.

    Args:
        rows: The rows of ``papers/sequential-tuning/results.jsonl``.
    """
    pole = [r for r in rows if r["table"] == "pole" and r["arm"] == "base"]
    reproduced = {r["slug"] for r in pole if r["stage"] == 0 and r["keeps"]}
    flipped = {r["slug"] for r in pole if r["stage"] == 1 and r["slug"] in reproduced
               and not r["keeps"]}  # fmt: skip
    return flipped, reproduced


def paired(flips: dict, full: tuple[set[str], set[str]], reproduced: set[str]) -> list[dict]:
    """Each arm's McNemar tests against its null and against the full fine-tune.

    Args:
        flips: The flipped slugs, by ``(condition, seed)``.
        full: The slugs that the full fine-tune flips, and the slugs that it tests.
        reproduced: The poles that reproduce on the base model.
    """
    flipped, tested = full
    shared = reproduced & tested
    out = []
    for (condition, seed), got in sorted(flips.items(), key=lambda kv: str(kv[0])):
        if condition.endswith("_random"):
            continue
        null = flips.get((f"{condition}_random", seed), set())
        theirs, mine = flipped & shared, got & shared
        out.append({
            "table": "paired", "condition": condition, "seed": seed, "flips": len(got),
            "null_flips": len(null), "only_arm_vs_null": len(got - null),
            "only_null": len(null - got),
            "mcnemar_vs_null": round(mcnemar(len(got - null), len(null - got)), 4),
            "full_flips": len(theirs), "shared_poles": len(shared),
            "only_arm_vs_full": len(mine - theirs),
            "only_full": len(theirs - mine),
            "mcnemar_vs_full": round(mcnemar(len(mine - theirs), len(theirs - mine)), 4),
        })  # fmt: skip
    return out


def layer_thirds(rows: list[dict], flips: dict, reproduced: set[str], model: str) -> list[dict]:
    """The flips of each condition in each third of the layers.

    Args:
        rows: The paper's results.
        flips: The flipped slugs, by ``(condition, seed)``.
        reproduced: The poles that reproduce on the base model.
        model: The base model's name.
    """
    layer = {r["slug"]: r["layer"] for r in rows if r["table"] == "pole" and r["model"] == model}
    top = max(layer.values()) + 1
    third = lambda slug: min(2, layer[slug] * 3 // top)  # noqa: E731
    sizes = [sum(third(s) == i for s in reproduced) for i in range(3)]
    return [{"table": "layer_third", "condition": c, "seed": s, "third_sizes": sizes,
             "flips_by_third": [sum(third(x) == i for x in got) for i in range(3)]}
            for (c, s), got in sorted(flips.items(), key=lambda kv: str(kv[0]))]  # fmt: skip


def touch_halves(rows: list[dict], flips: dict, reproduced: set[str], model: str) -> list[dict]:
    """The flips of each run in the more-touched and the less-touched half of the poles.

    Args:
        rows: The paper's results.
        flips: The flipped slugs, by ``(condition, seed)``.
        reproduced: The poles that reproduce on the base model.
        model: The base model's name.
    """
    out = []
    for (condition, seed), got in sorted(flips.items(), key=lambda kv: str(kv[0])):
        touch = {r["slug"]: r["touch_in"] + r["touch_out"] for r in rows
                 if r["table"] == "pole" and r["model"] == model and r["condition"] == condition
                 and r["seed"] == seed and r["slug"] in reproduced}  # fmt: skip
        if not touch or not any(touch.values()):
            continue
        order = sorted(touch, key=lambda s: (touch[s], s))
        low, high = set(order[: len(order) // 2]), set(order[len(order) // 2 :])
        out.append({"table": "touch", "condition": condition, "seed": seed,
                    "sizes": [len(low), len(high)], "flips_less_touched": len(got & low),
                    "flips_more_touched": len(got & high)})  # fmt: skip
    return out


@click.command()
@click.argument("results", nargs=-1, required=True,
                type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--tuning", default=TUNING, type=click.Path(exists=True, path_type=Path),
              help="The sequential-tuning results, for the full fine-tune.")  # fmt: skip
def main(results: tuple[Path, ...], tuning: Path) -> None:
    """Print the tests of each model in ``RESULTS``, one JSON line each.

    Args:
        results: One or more of the paper's JSONL results files.
        tuning: The sequential-tuning results.
    """
    rows = [json.loads(line) for path in results for line in path.read_text().splitlines() if line]
    full = full_fine_tune_flips([json.loads(x) for x in tuning.read_text().splitlines() if x])
    for model in sorted({r["model"] for r in rows if r["table"] == "pole"}):
        poles, flips = flips_by_condition(rows, model)
        reproduced = set(poles)
        found = paired(flips, full, reproduced) + layer_thirds(rows, flips, reproduced, model)
        for row in found + touch_halves(rows, flips, reproduced, model) + by_margin(rows, model):
            click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
