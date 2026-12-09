"""Add the verdicts of run F's audit sample to its file, by arm (#6048).

``scripts/spd_splits.py sample`` draws the sample into ``docs/analyses/spd-split-audits.json``.
Each unit is a latent of the ``gpt2-spd-split4`` preset, and one audit reads it. This script
reads each unit's records from the registry. It keeps the first record of each unit, because
a second record came from a retry of the same audit, not from a new draw. Then it writes the
unit's verdict, its record and its failed gates into the file. It also writes the share
VERIFIED of each arm, with its Wilson 95% interval, and the failed gates of each arm.

    uv run python scripts/spd_split_audits.py --sample docs/analyses/spd-split-audits.json
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import click
from spd_splits import PRESET, WIKI, compact, wilson


def _unit_subpath(unit: dict) -> Path:
    """Relative folder path of one unit under a model's wiki or stops tree.

    Args:
        unit: A sample unit dict.
    """
    if "feature" in unit:
        return Path(f"L{unit['layer']}") / PRESET / f"F{unit['feature']}"
    return Path(f"L{unit['layer']}") / f"N{unit['parent']}-{unit['pole']}"


def records(wiki: Path, unit: dict) -> list[Path]:
    """The records of one sample unit, oldest first.

    Args:
        wiki: The model's folder of experiments.
        unit: A unit of the sample, either a dictionary feature or a parent neuron pole.
    """
    return sorted((wiki / _unit_subpath(unit)).glob("*.json"))


def stop_of(stops: Path, unit: dict) -> dict | None:
    """The latest protocol stop for one unit, or None when no stop file exists.

    Args:
        stops: The model's folder of protocol stop notes.
        unit: A unit of the sample.
    """
    files = sorted((stops / _unit_subpath(unit)).glob("*.md"))
    if not files:
        return None
    text = files[-1].read_text()
    reason = "default-on" if "default-on" in text else ("dead" if "dead" in text else "stopped")
    return {
        "status": "STOPPED",
        "stop_reason": reason,
        "record": files[-1].as_posix(),
        "failed_gates": [],
    }


def _unit_label(unit: dict) -> str:
    """Short label for one unit in error messages.

    Args:
        unit: A sample unit dict.
    """
    if "feature" in unit:
        return f"L{unit['layer']} F{unit['feature']}"
    return f"L{unit['layer']} N{unit['parent']}-{unit['pole']}"


def _matching_verdicts(found: list[Path], proposer: str | None, reviewer: str | None) -> list[dict]:
    """Verdicts of ``found`` that match the optional proposer and reviewer filters.

    Args:
        found: Record paths for one unit, oldest first.
        proposer: Optional proposer model filter.
        reviewer: Optional reviewer model filter.
    """
    verdicts = [verdict_of(path) for path in found]
    if proposer is not None:
        verdicts = [v for v in verdicts if v["proposer"] == proposer]
    if reviewer is not None:
        verdicts = [v for v in verdicts if v["reviewer"] == reviewer]
    return verdicts


def verdict_of(path: Path) -> dict:
    """The verdict, the reviewer and the failed gates of one record.

    Args:
        path: The record's JSON file.
    """
    record = json.loads(path.read_text())
    verdict = record["verdict"]
    gates = (verdict.get("metrics") or {}).get("gates", {})
    return {
        "status": verdict["status"],
        "record": path.as_posix(),
        "proposer": record["submission"]["submitting_agent_model"],
        "reviewer": verdict["reviewer_agent_model"],
        "failed_gates": sorted(gate for gate, ok in gates.items() if not ok),
    }


def arms(units: list[dict]) -> dict:
    """Each arm's verdict counts, its share VERIFIED with its interval, and its failed gates.

    Args:
        units: The sample's units, each with its arm and its audit.

    >>> arms([{"arm": "a", "audit": {"status": "VERIFIED", "failed_gates": []}},
    ...       {"arm": "a", "audit": {"status": "REJECTED", "failed_gates": ["specificity"]}}])
    ... # doctest: +NORMALIZE_WHITESPACE
    {'a': {'units': 2, 'verdicts': {'REJECTED': 1, 'VERIFIED': 1}, 'verified': 1,
           'share_verified': 0.5, 'interval': [0.095, 0.905],
           'failed_gates': {'specificity': 1}}}
    """
    result = {}
    for arm in dict.fromkeys(unit["arm"] for unit in units):
        audits = [unit["audit"] for unit in units if unit["arm"] == arm]
        verified = sum(audit["status"] == "VERIFIED" for audit in audits)
        gates = collections.Counter(g for audit in audits for g in audit["failed_gates"])
        result[arm] = {
            "units": len(audits),
            "verdicts": dict(sorted(collections.Counter(a["status"] for a in audits).items())),
            "verified": verified,
            "share_verified": round(verified / len(audits), 3),
            "interval": [round(x, 3) for x in wilson(verified, len(audits))],
            "failed_gates": dict(sorted(gates.items())),
        }
    return result


@click.command()
@click.option("--sample", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--wiki", type=click.Path(exists=True, path_type=Path), default=WIKI)
@click.option("--stops", type=click.Path(path_type=Path), default=None, help="Optional stops dir.")
@click.option("--proposer", type=str, default=None, help="Filter records by proposer model.")
@click.option("--reviewer", type=str, default=None, help="Filter records by reviewer model.")
def main(
    sample: Path, wiki: Path, stops: Path | None, proposer: str | None, reviewer: str | None
) -> None:
    """Write each unit's first matching verdict and each arm's results into the sample file.

    Args:
        sample: The sample file that ``spd_splits.py sample`` wrote.
        wiki: The model's folder of experiments.
        stops: Optional folder of protocol stop notes for units that stopped before review.
        proposer: Optional proposer model filter.
        reviewer: Optional reviewer model filter.
    """
    data = json.loads(sample.read_text())
    for unit in data["units"]:
        found = records(wiki, unit)
        matched = _matching_verdicts(found, proposer, reviewer)
        if matched:
            unit["audit"] = matched[0] | {"records": len(matched)}
            continue
        stopped = stop_of(stops, unit) if stops is not None else None
        if stopped is None:
            raise click.ClickException(f"No record for {_unit_label(unit)}")
        unit["audit"] = stopped | {"records": 0}
    data["arms"] = arms(data["units"])
    sample.write_text(compact(data) + "\n")
    for arm, row in data["arms"].items():
        click.echo(f"{arm}: {row['verified']}/{row['units']} VERIFIED {row['interval']}")


def _collect_candidates(run: Path, verdicts: dict) -> tuple[list, list, list]:
    """Collect split REJECTED, split NEEDS_REVISION, and all alive down-projection units.

    Args:
        run: The run's export folder.
        verdicts: Latest neuron pole verdicts by (layer, neuron, pole).
    """
    from safetensors.torch import load_file
    from spd_splits import neuron_rows, site_file, site_sides

    split, needs, alive = [], [], []
    for layer in range(12):
        ids = json.loads(site_file(run, layer, "down", ".json").read_text())["subcomponents"]
        weights = load_file(str(site_file(run, layer, "down", ".safetensors")))
        for row in neuron_rows(ids, *site_sides(weights, "down")):
            alive += [(layer, p) for p in row["positions"]]
            for pole in ("positive", "negative"):
                standing = verdicts.get((layer, row["neuron"], pole))
                if row["split"] and standing == "REJECTED":
                    split.append((layer, row["pair"], pole))
                elif row["split"] and standing == "NEEDS_REVISION":
                    needs.append((layer, row["pair"], pole))
    return split, needs, alive


def build_sample(
    run: Path,
    per_arm: int,
    seed: int,
    include_needs_revision: bool,
    with_parents: bool,
    verdicts: dict,
) -> tuple[dict, str]:
    """Build the seeded audit sample record and summary message for run F.

    Args:
        run: The run's export folder.
        per_arm: The units in each arm.
        seed: The seed of the draw.
        include_needs_revision: Top up REJECTED splits with NEEDS_REVISION splits.
        with_parents: Include a matched arm of the split arm's parent neuron poles.
        verdicts: Latest neuron pole verdicts by (layer, neuron, pole).
    """
    import random

    from spd_splits import latent

    rng = random.Random(seed)
    split, needs, alive = _collect_candidates(run, verdicts)
    top_up = include_needs_revision and len(split) < per_arm
    chosen = (
        list(split) + rng.sample(needs, per_arm - len(split))
        if top_up
        else rng.sample(split, per_arm)
    )
    arm = "split" if include_needs_revision else "split_rejected"
    split_units = [
        latent(run, layer, rng.choice(pair), pole) | {"arm": arm} for layer, pair, pole in chosen
    ]
    parents = [
        {"layer": u["layer"], "parent": u["parent"], "pole": u["pole"],
         "unit": "neuron", "arm": "parent"}
        for u in (split_units if with_parents else [])
    ]  # fmt: skip
    rand_units = [
        latent(run, layer, pos, rng.choice(["positive", "negative"])) | {"arm": "random"}
        for layer, pos in rng.sample(alive, per_arm)
    ]
    units = [
        u | {"parent_standing": verdicts.get((u["layer"], u["parent"], u["pole"]))}
        for u in split_units + parents + rand_units
    ]
    candidates = {"split_rejected": len(split), "random": len(alive)}
    if include_needs_revision:
        candidates |= {"split": len(split) + len(needs), "split_needs_revision": len(needs)}
    record = {
        "preset": PRESET, "seed": seed, "per_arm": per_arm,
        "candidates": candidates, "units": units,
    }  # fmt: skip
    summary = f"{len(units)} ({len(split)} REJ, {len(needs)} NR, {len(alive)} alive)"
    return record, summary


if __name__ == "__main__":
    main()
