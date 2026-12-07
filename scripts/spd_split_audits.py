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


def records(wiki: Path, unit: dict) -> list[Path]:
    """The records of one sample unit, oldest first.

    Args:
        wiki: The model's folder of experiments.
        unit: A unit of the sample, with its layer and feature.
    """
    folder = wiki / f"L{unit['layer']}" / PRESET / f"F{unit['feature']}"
    return sorted(folder.glob("*.json"))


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
def main(sample: Path, wiki: Path) -> None:
    """Write each unit's first verdict and each arm's results into the sample file.

    Args:
        sample: The sample file that ``spd_splits.py sample`` wrote.
        wiki: The model's folder of experiments.
    """
    data = json.loads(sample.read_text())
    for unit in data["units"]:
        found = records(wiki, unit)
        if not found:
            raise click.ClickException(f"No record for L{unit['layer']} F{unit['feature']}")
        unit["audit"] = verdict_of(found[0]) | {"records": len(found)}
    data["arms"] = arms(data["units"])
    sample.write_text(compact(data) + "\n")
    for arm, row in data["arms"].items():
        click.echo(f"{arm}: {row['verified']}/{row['units']} VERIFIED {row['interval']}")


if __name__ == "__main__":
    main()
