"""The tables of papers/lora-units/README.md, from the registry's records (#5166).

The study has two arms of 20 units each, audited by the same agents and the same review:

* ``adapter``: the ``down_proj`` directions of the rank-1 LoRA, from scripts/lora_units.py.
  Their records carry the method ``rank-one-lora``.
* ``native``: random native poles of the same model, drawn with seeds 5166 to 5185.

A third arm, ``sparse``, holds the same 20 adapter directions with all but the top 32 entries
of ``|lora_A|`` set to zero (#7022). The two main arms keep the tests of #5166. The ``sparse``
arm is compared with the adapter arm and with the native arm.

Two more arms, ``gate-sparse`` and ``up-sparse``, hold the top 32 entries of the ``gate_proj``
and ``up_proj`` directions at the same poles (#7022). They read the MLP's input. They are
compared with the ``sparse`` arm and with the native arm. A unit whose scan stopped because it
is active on most tokens has no verdict. It counts in its arm with the status ``DEFAULT_ON``.

The arms ``seed-5167`` and ``seed-5168`` hold the whole ``down_proj`` directions of two more
adapters, trained with other seeds, at the same poles (#7022). They are compared with the
``sparse`` arm, whose audit is the closest to theirs, and with the two main arms.

It writes these rows to ``results.jsonl``:

* ``unit``: one per audited unit, with its verdict, its metrics and the gates it failed.
* ``arm``: for each arm, the verdict counts, the VERIFIED share with a Wilson interval and
  the mean metrics. The median detection score is there too, which no verdict uses.
* ``test``: Fisher's exact test of the VERIFIED share, adapters against natives. Also a
  seeded permutation test of the difference in mean specificity and in mean active share.
* ``gate``: for each arm and gate, how many units failed it.
* ``cut``: for each projection, the share of the squared norm that the top 32 entries keep.
* ``loading``: over the layers, how the adapters' ``|lora_A|`` sits on the VERIFIED neurons,
  from the ``loading`` rows of ``results.units.jsonl``.

    uv run python scripts/lora_units_stats.py --out papers/lora-units/results.jsonl
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openinterpretability.builder.pages.learned_baseline import fisher_exact, wilson  # noqa: E402
from openinterpretability.core.profiles import SuperpositionMember, superposition_id  # noqa: E402
from openinterpretability.core.records import evidence  # noqa: E402

MODEL_DIR = "Qwen--Qwen2.5-0.5B"
SEEDS = range(5166, 5186)  # the seeds of the native arm's random draws
ARMS = ("adapter", "native")
SPARSE = "sparse"  # the arm of the adapter directions cut to their top entries (#7022)
SPARSE_MARK = "all but the top"  # in the profile source of a sparse unit, from lora_units.py
INPUT_ARMS = {"gate_proj": "gate-sparse", "up_proj": "up-sparse"}  # by the adapter's module
SEED_ARMS = {5167: "seed-5167", 5168: "seed-5168"}  # by the adapter's training seed
SEED_MARK = "training seed "  # in the profile source of another seed's unit, from lora_units.py
ALL_ARMS = (*ARMS, SPARSE, *INPUT_ARMS.values(), *SEED_ARMS.values())
PAIRS = (
    ("adapter", "native"),
    ("adapter", SPARSE),
    (SPARSE, "native"),
    *((arm, other) for arm in INPUT_ARMS.values() for other in (SPARSE, "native")),
    *((arm, other) for arm in SEED_ARMS.values() for other in (SPARSE, *ARMS)),
    tuple(SEED_ARMS.values()),
)
PAPER = Path("papers/lora-units")
UNITS_INPUT = PAPER / "units-input"  # the unit files of INPUT_ARMS
# Each projection's folders of whole and cut unit files.
CUTS = {
    "down_proj": (PAPER / "units", PAPER / "units-sparse"),
    **{module: (UNITS_INPUT / module, UNITS_INPUT / f"{module}-sparse") for module in INPUT_ARMS},
}
METRICS = ("specificity", "sensitivity", "balanced_accuracy", "active_share")
DEFAULT_ON = "DEFAULT_ON"  # the status of a unit whose scan stopped, so it has no verdict
STATUSES = ("VERIFIED", "NEEDS_REVISION", "REJECTED", DEFAULT_ON)
PERMUTATIONS = 20_000
SEED = 5166


def arm_of(record: dict) -> str | None:
    """The study arm of one registry record, or None when it is not in the study.

    Args:
        record: One record, with ``submission`` and ``verdict``.

    Examples:
        >>> arm_of({"submission": {"superposition_profile": {"method": "rank-one-lora"}}})
        'adapter'
        >>> arm_of({"submission": {"provenance": {"selection": "random", "seed": 5170}}})
        'native'
        >>> source = "all but the top 32 entries of |lora_A| set to zero"
        >>> arm_of({"submission": {"superposition_profile": {"method": "rank-one-lora",
        ...                                                  "source": source}}})
        'sparse'
        >>> arm_of({"submission": {"superposition_profile": {"method": "rank-one-lora",
        ...                                                  "source": f"up_proj; {source}"}}})
        'up-sparse'
        >>> source = "down_proj lora_A; training seed 5168 (#7022)"
        >>> arm_of({"submission": {"superposition_profile": {"method": "rank-one-lora",
        ...                                                  "source": source}}})
        'seed-5168'
        >>> arm_of({"submission": {"provenance": {"selection": "random", "seed": 7}}}) is None
        True
    """
    submission = record["submission"]
    profile = submission.get("superposition_profile") or {}
    if profile.get("method") == "rank-one-lora":
        source = profile.get("source", "")
        module, sparse = source.split(" ")[0].rstrip(";"), SPARSE_MARK in source
        if module in INPUT_ARMS:
            return INPUT_ARMS[module] if sparse else None  # the dense ones were not audited
        if SEED_MARK in source:
            return SEED_ARMS[int(source.split(SEED_MARK)[1].split(" ")[0])]
        return SPARSE if sparse else "adapter"
    provenance = submission.get("provenance") or {}
    if provenance.get("selection") == "random" and provenance.get("seed") in SEEDS:
        return "native"
    return None


def detection_score(record: dict) -> float | None:
    """The balanced accuracy of the judge's detection task, or None when it has none.

    The judge reads held-out windows and says which ones the explanation calls active, so 0.5 is
    chance. The verdict does not use it.

    Args:
        record: One record. Its scores may be a reference to the evidence store.

    Examples:
        >>> detection_score({"verdict": {"explanation_scores":
        ...                              {"detection": {"balanced_accuracy": 0.62}}}})
        0.62
        >>> detection_score({"verdict": {}}) is None
        True
    """
    scores = record["verdict"].get("explanation_scores") or {}
    if evidence.is_ref(scores):
        scores = json.loads(evidence.get(scores[evidence.REF_KEY]))
    return (scores.get("detection") or {}).get("balanced_accuracy")


def unit_row(record: dict, arm: str, path: str) -> dict:
    """The ``unit`` row of one record.

    Args:
        record: The record.
        arm: Its arm, from :func:`arm_of`.
        path: The record's path, relative to the repo.
    """
    ident, verdict = record["submission"]["identifier"], record["verdict"]
    metrics = verdict["metrics"]
    return {
        "table": "unit",
        "arm": arm,
        "layer": ident["layer"],
        "unit": ident.get("superposition_id") or f"N{ident['neuron_idx']}-{ident['pole']}",
        "seed": (record["submission"].get("provenance") or {}).get("seed"),
        "status": verdict["status"],
        "confidence": verdict["confidence_score"],
        **{m: metrics.get(m) for m in METRICS},
        "detection": detection_score(record),
        "failed": sorted(g for g, ok in metrics["gates"].items() if not ok),
        "record": path,
    }


def input_arm_ids(units_input: Path) -> dict[str, str]:
    """The arm of each audited unit over the MLP's input, by the unit's id.

    A stop record has the unit's id and no profile, so its arm comes from the unit files.

    Args:
        units_input: The folder with one ``<module>-sparse`` folder of unit files per arm.
    """
    ids = {}
    for module, arm in INPUT_ARMS.items():
        for path in sorted((units_input / f"{module}-sparse").glob("*.json")):
            unit = json.loads(path.read_text())
            members = [SuperpositionMember(**m) for m in unit["members"]]
            ids[superposition_id(members, unit["site"])] = arm
    return ids


def stop_rows(wiki: Path, arms: dict[str, str]) -> list[dict]:
    """The ``unit`` rows of the study's units whose scan stopped as default-on.

    Args:
        wiki: The registry's directory.
        arms: The arm of each unit id, from :func:`input_arm_ids`.
    """
    rows = {}
    for path in sorted((wiki / "stops" / MODEL_DIR).glob("L*/*/*.json")):
        stop = json.loads(path.read_text())
        unit = stop["identifier"].get("superposition_id")
        # The registry holds other studies' stops, and a dead unit isn't a failed explanation.
        if unit not in arms or stop["outcome"] != "default_on":
            continue
        rows[unit] = {
            "table": "unit",
            "arm": arms[unit],
            "layer": stop["identifier"]["layer"],
            "unit": unit,
            "seed": None,
            "status": DEFAULT_ON,
            "confidence": None,
            **dict.fromkeys(METRICS),
            "active_share": stop["active_share"],
            "failed": [],
            "record": path.as_posix(),
        }
    return list(rows.values())


def collect(wiki: Path, units_input: Path = UNITS_INPUT) -> list[dict]:
    """The ``unit`` rows of the study: the newest record of each unit, and the stopped units.

    Args:
        wiki: The registry's directory.
        units_input: The folder of the unit files over the MLP's input.
    """
    newest: dict[tuple, tuple[str, dict]] = {}
    for path in sorted((wiki / "experiments" / MODEL_DIR).glob("L*/*/*.json")):
        record = json.loads(path.read_text())
        arm = arm_of(record)
        if arm is None:
            continue
        row = unit_row(record, arm, path.as_posix())
        newest[(arm, row["layer"], row["unit"])] = (path.name, row)  # names sort by time
    rows = [row for _, row in newest.values()]
    audited = {(row["arm"], row["unit"]) for row in rows}
    stops = stop_rows(wiki, input_arm_ids(units_input))
    rows += [row for row in stops if (row["arm"], row["unit"]) not in audited]
    return sorted(rows, key=lambda row: (row["arm"], row["layer"]))


def mean(values: list) -> float | None:
    """The mean of the values that are not None, rounded, or None when there are none.

    Args:
        values: The values.

    Examples:
        >>> mean([1, None, 2])
        1.5
        >>> mean([None]) is None
        True
    """
    kept = [v for v in values if v is not None]
    return round(statistics.fmean(kept), 4) if kept else None


def middle(values: list) -> float | None:
    """The median of the values that are not None, rounded, or None when there are none.

    Args:
        values: The values.

    Examples:
        >>> middle([0.5, None, 0.7, 0.9])
        0.7
        >>> middle([None]) is None
        True
    """
    kept = [v for v in values if v is not None]
    return round(statistics.median(kept), 4) if kept else None


def arm_row(units: list[dict], arm: str) -> dict:
    """The ``arm`` row: verdict counts, the VERIFIED share and its interval, mean metrics.

    Args:
        units: The ``unit`` rows of every arm.
        arm: The arm to summarise.
    """
    rows = [u for u in units if u["arm"] == arm]
    verified = sum(u["status"] == "VERIFIED" for u in rows)
    low, high = wilson(verified, len(rows))
    return {
        "table": "arm",
        "arm": arm,
        "units": len(rows),
        **{s.lower(): sum(u["status"] == s for u in rows) for s in STATUSES},
        "verified_share": round(verified / len(rows), 4),
        "verified_interval": [round(low, 4), round(high, 4)],
        **{f"mean_{m}": mean([u[m] for u in rows]) for m in METRICS},
        "median_detection": middle([u.get("detection") for u in rows]),
    }


def permutation_p(a: list[float], b: list[float], n: int = PERMUTATIONS, seed: int = SEED) -> float:
    """The two-sided permutation p-value of the difference in means of ``a`` and ``b``.

    Args:
        a: The first sample.
        b: The second sample.
        n: The number of random relabellings.
        seed: The seed of the relabellings.

    Examples:
        >>> permutation_p([0.0] * 8, [1.0] * 8, n=2000) < 0.01
        True
        >>> permutation_p([1.0, 2.0], [1.0, 2.0], n=200)
        1.0
    """
    observed = abs(statistics.fmean(a) - statistics.fmean(b))
    pooled, rng, extreme = a + b, random.Random(seed), 0
    for _ in range(n):
        rng.shuffle(pooled)
        diff = abs(statistics.fmean(pooled[: len(a)]) - statistics.fmean(pooled[len(a) :]))
        extreme += diff >= observed - 1e-12  # ties count as extreme
    return round((extreme + 1) / (n + 1), 6)  # the floor is 1/(n+1), so keep 6 places


def test_rows(units: list[dict], pair: tuple[str, str] = ARMS) -> list[dict]:
    """The ``test`` rows of two arms, on the VERIFIED share and two metrics.

    The difference is the first arm's mean minus the second arm's.

    Args:
        units: The ``unit`` rows.
        pair: The two arms to compare.
    """
    by = {arm: [u for u in units if u["arm"] == arm] for arm in pair}
    k = {arm: sum(u["status"] == "VERIFIED" for u in by[arm]) for arm in pair}
    first, second = pair
    fisher = fisher_exact(k[first], len(by[first]), k[second], len(by[second]))
    rows = [{"table": "test", "pair": list(pair), "test": "fisher_exact",
             "measure": "verified_share", "p": round(fisher, 6)}]  # fmt: skip
    for metric in ("specificity", "active_share"):
        a, b = ([u[metric] for u in by[arm] if u[metric] is not None] for arm in pair)
        rows.append({"table": "test", "pair": list(pair), "test": "permutation",
                     "measure": metric,
                     "difference": round(statistics.fmean(a) - statistics.fmean(b), 4),
                     "p": permutation_p(a, b)})  # fmt: skip
    return rows


def present(units: list[dict]) -> list[str]:
    """The study's arms that have a unit, in the order of ``ALL_ARMS``.

    Args:
        units: The ``unit`` rows.

    Examples:
        >>> present([{"arm": "sparse"}, {"arm": "adapter"}])
        ['adapter', 'sparse']
    """
    seen = {u["arm"] for u in units}
    return [arm for arm in ALL_ARMS if arm in seen]


def gate_rows(units: list[dict]) -> list[dict]:
    """The ``gate`` rows: for each arm and each gate that any unit failed, the failures.

    Args:
        units: The ``unit`` rows.

    Examples:
        >>> gate_rows([{"arm": "adapter", "failed": ["specificity"]},
        ...            {"arm": "native", "failed": []}])
        [{'table': 'gate', 'gate': 'specificity', 'adapter': 1, 'native': 0}]
    """
    gates = sorted({g for u in units for g in u["failed"]})
    arms = present(units)
    return [{"table": "gate", "gate": g,
             **{arm: sum(g in u["failed"] for u in units if u["arm"] == arm)
                for arm in arms}}
            for g in gates]  # fmt: skip


def cut_row(module: str, whole: Path, cut: Path) -> dict:
    """The ``cut`` row: how much of its direction each cut unit of a projection keeps.

    Args:
        module: The projection.
        whole: The folder of its whole units' files.
        cut: The folder of the same units' files, cut to their top entries.
    """
    kept, size, entries = [], 0, 0
    for path in sorted(cut.glob("*.json")):
        few = [m["weight"] for m in json.loads(path.read_text())["members"]]
        every = [m["weight"] for m in json.loads((whole / path.name).read_text())["members"]]
        kept.append(sum(w * w for w in few) / sum(w * w for w in every))
        size, entries = max(size, len(few)), max(entries, len(every))
    return {"table": "cut", "module": module, "units": len(kept), "kept_entries": size,
            "entries": entries, "median_share": round(statistics.median(kept), 4),
            "share_range": [round(min(kept), 4), round(max(kept), 4)]}  # fmt: skip


def sign_p(above: int, n: int) -> float:
    """The exact two-sided sign test p-value of ``above`` of ``n`` above the null's median.

    Args:
        above: How many values are above the median.
        n: How many values there are.

    Examples:
        >>> sign_p(5, 10)
        1.0
        >>> round(sign_p(10, 10), 4)
        0.002
    """
    tail = sum(math.comb(n, k) for k in range(min(above, n - above) + 1)) / 2**n
    return round(min(1.0, 2 * tail), 4)


def loading_row(loadings: list[dict]) -> dict:
    """The ``loading`` row: where the VERIFIED neurons sit in each layer's ``|lora_A|``.

    Args:
        loadings: The rows of results.units.jsonl.

    Examples:
        >>> rows = [{"table": "loading", "verified": 2, "median_percentile": m,
        ...          "share_of_norm": 0.1, "share_expected": 0.05} for m in (0.4, 0.7, 0.9)]
        >>> got = loading_row(rows)
        >>> got["median_of_medians"], got["layers_above"], got["norm_ratio"]
        (0.7, 2, 2.0)
    """
    rows = [r for r in loadings if r["table"] == "loading" and r["median_percentile"] is not None]
    medians = [r["median_percentile"] for r in rows]
    above = sum(m > 0.5 for m in medians)
    return {
        "table": "loading",
        "layers": len(rows),
        "verified": sum(r["verified"] for r in rows),
        "median_of_medians": round(statistics.median(medians), 4),
        "layers_above": above,
        "sign_p": sign_p(above, len(rows)),
        "norm_ratio": round(
            sum(r["share_of_norm"] for r in rows) / sum(r["share_expected"] for r in rows), 4
        ),  # fmt: skip
    }


@click.command()
@click.option("--wiki", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", default="papers/lora-units/results.jsonl", type=click.Path(path_type=Path))
def main(wiki: Path, out: Path) -> None:  # pragma: no cover - reads the registry
    """Write the study's rows, and print the arm and test rows.

    Args:
        wiki: The registry's directory.
        out: The JSONL file to write.
    """
    units = collect(wiki)
    loadings = [json.loads(line) for line in (out.parent / "results.units.jsonl").open()]
    arms = present(units)
    rows = units + [arm_row(units, arm) for arm in arms]
    pairs = [pair for pair in PAIRS if set(pair) <= set(arms)]
    rows += [row for pair in pairs for row in test_rows(units, pair)] + gate_rows(units)
    rows += [cut_row(module, *folders) for module, folders in CUTS.items()]
    rows.append(loading_row(loadings))
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for row in rows:
        if row["table"] != "unit":
            click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
