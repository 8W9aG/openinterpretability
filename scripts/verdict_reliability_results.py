"""Write the results of ``papers/verdict-reliability/`` from the stored analyses (#3682).

The paper runs no new measurement. Its input is the rows and reports of seven analyses in
``docs/analyses/``. They cover reruns of a review, reviews by other models, other scan
corpora, other sample seeds, a pooled scan and fresh readings on two corpora. This script
reads them and writes one results file with these tables:

* ``source``: for each source of change, the count of verdicts that change between pass and
  not pass, the count compared and a 95% interval. A scan source also has its rate weighted
  to the registry's first readings.
* ``variance``: the parts of balanced accuracy's variance (Sonnet reviews).
* ``reviewer_noise``: the rerun flip rate and noise share for each reviewer model.
* ``probes``: the rerun agreement and gate flip rates with 20 and with 30 probes.
* ``scale``: for each record and each other scan, the scale ratio and the new verdict.
* ``code_gates``: the gates that fail in the records that lose VERIFIED on code.
* ``fresh``: the verdicts of the two fresh readings of each unit.

    uv run python scripts/verdict_reliability_results.py
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import click

from openinterpretability.builder.pages.learned_baseline import wilson

ROOT = Path(__file__).resolve().parents[1]
ANALYSES = ROOT / "docs" / "analyses"
OUT = ROOT / "papers" / "verdict-reliability" / "results.jsonl"
VERIFIED = "VERIFIED"
# The registry's first readings of random poles on 2026-12-10, VERIFIED and not, for each
# model (docs/analyses/code-corpus-stability.md, Method). The scan sources weight their
# four cells of 10 records with these counts.
FIRST_READINGS = {
    "openai-community/gpt2": {True: 50, False: 215},
    "Qwen/Qwen2.5-0.5B": {True: 63, False: 96},
}
REVIEWERS = ("sonnet", "opus", "haiku")
# One reader's comparison of each unit's two fresh hypotheses, from the side-by-side table of
# docs/analyses/free-hypothesis-corpus.md. It is a judgement, so no file holds it.
DIFFERENT_IDEA = ("u01",)
PARTLY_SAME_IDEA = ("u03", "u10", "u11", "u12", "u14", "u15")
BOOTSTRAP_DRAWS = 10_000


def _jsonl(name: str) -> list[dict]:
    """Return the rows of one JSONL file in ``docs/analyses/``.

    Args:
        name: The file name.
    """
    with (ANALYSES / name).open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def _json(name: str) -> dict:
    """Return one JSON report in ``docs/analyses/``.

    Args:
        name: The file name.
    """
    return json.loads((ANALYSES / name).read_text(encoding="utf-8"))


def weighted_rate(changes: list[tuple[str, bool, bool]]) -> float:
    """Return the share of changed verdicts, with the cells weighted to the first readings.

    Each of the four cells, a model and VERIFIED or not, has the weight of its first readings
    in the registry. A cell's rate is the share of its records that changed. A cell with no
    records counts as no change, so its weight stays in the total.

    Args:
        changes: One item per record: its model, whether it was VERIFIED, and whether its
            VERIFIED-or-not changed.

    Returns:
        The weighted share.

    Examples:
        >>> rows = [("Qwen/Qwen2.5-0.5B", True, True), ("Qwen/Qwen2.5-0.5B", False, False)]
        >>> round(weighted_rate(rows), 4)
        0.1486
    """
    total, weighted = 0, 0.0
    for model, cells in FIRST_READINGS.items():
        for verified, count in cells.items():
            cell = [changed for m, v, changed in changes if m == model and v == verified]
            if cell:
                weighted += count * sum(cell) / len(cell)
            total += count
    return weighted / total


def _source(key: str, group: str, changed: int, n: int, unit: str, **extra) -> dict:
    """Return one ``source`` row with a Wilson interval, unless ``extra`` gives the interval.

    Args:
        key: The source's short name.
        group: What the source changes: ``scan``, ``test_prompts`` or ``reading``.
        changed: The number of verdicts that changed between pass and not pass.
        n: The number of records, pairs or units compared.
        unit: What ``n`` counts.
        **extra: More fields, such as ``ci``, ``interval`` or ``weighted``.
    """
    row = {
        "table": "source",
        "key": key,
        "group": group,
        "changed": changed,
        "n": n,
        "unit": unit,
        "rate": changed / n,
        "ci": list(wilson(changed, n)),
        "interval": "wilson",
    }
    row.update(extra)
    return row


def scan_changes(rows: list[dict], status_of) -> list[tuple[str, bool, bool]]:
    """Return, for each record, its model, whether it was VERIFIED and whether that changed.

    Args:
        rows: The records' rows.
        status_of: Returns the other scan's status of a row.

    Examples:
        >>> rows = [{"model": "m", "stored": "VERIFIED", "x": "NEEDS_REVISION"}]
        >>> scan_changes(rows, lambda r: r["x"])
        [('m', True, True)]
    """
    return [
        (
            r["model"],
            r["stored"] == VERIFIED,
            (r["stored"] == VERIFIED) != (status_of(r) == VERIFIED),
        )
        for r in rows
    ]


def code_changes(rows: list[dict], sample: list[dict]) -> list[tuple[str, bool, bool]]:
    """Return the code corpus's changes, with no change for a record that has no row.

    A pole that is default-on on code has no row. It can't be VERIFIED on code, so it
    changes only if it was VERIFIED.

    Args:
        rows: The rows of ``code-corpus-stability.jsonl``.
        sample: The rows of ``corpus-stability.jsonl``, which list all 40 records.

    Examples:
        >>> sample = [{"record": "a", "model": "m", "stored": "REJECTED"}]
        >>> code_changes([], sample)
        [('m', False, False)]
    """
    status = {r["record"]: r["other_corpus"]["status"] for r in rows}
    return scan_changes(sample, lambda r: status.get(r["record"], "default-on"))


def seed_changes(rows: list[dict]) -> list[tuple[str, bool, bool]]:
    """Return, for each record, whether its VERIFIED-or-not changed at any sample seed.

    Args:
        rows: The rows of ``scale-seed-stability.jsonl``, one per record and seed.

    Examples:
        >>> seeds = ((1, "VERIFIED"), (2, "REJECTED"))
        >>> rows = [{"record": "a", "model": "m", "stored": "VERIFIED", "sample_seed": s,
        ...          "other_corpus": {"status": st}} for s, st in seeds]
        >>> seed_changes(rows)
        [('m', True, True)]
    """
    found: dict[str, tuple[str, bool, bool]] = {}
    for row, (model, verified, changed) in zip(rows, scan_changes(rows, _other), strict=True):
        earlier = found.get(row["record"], (model, verified, False))[2]
        found[row["record"]] = (model, verified, earlier or changed)
    return list(found.values())


def _other(row: dict) -> str:
    """Return the other scan's status of a row of a corpus analysis.

    Args:
        row: One row of a corpus analysis, with an ``other_corpus`` field.
    """
    return row["other_corpus"]["status"]


def pair_flips(row: dict, arms: tuple[str, ...]) -> list[bool]:
    """Return, for each pair of arms of one submission, whether VERIFIED-or-not differs.

    Args:
        row: One submission's row, with an ``arms`` field.
        arms: The arms to pair.

    Examples:
        >>> row = {"arms": {"a": {"outcome": "VERIFIED"}, "b": {"outcome": "REJECTED"},
        ...                 "c": {"outcome": "VERIFIED"}}}
        >>> pair_flips(row, ("a", "b", "c"))
        [True, False, True]
    """
    calls = [row["arms"][arm]["outcome"] == VERIFIED for arm in arms]
    return [calls[i] != calls[j] for i in range(len(calls)) for j in range(i + 1, len(calls))]


def bootstrap(per_unit: list[list[bool]], draws: int = BOOTSTRAP_DRAWS) -> list[float]:
    """Return a 95% bootstrap interval of the share of True, resampling the units.

    Args:
        per_unit: The flags of each unit, such as its pairs' flips.
        draws: The number of resamples, drawn with seed 0.

    Examples:
        >>> bootstrap([[True], [True]], draws=10)
        [1.0, 1.0]
    """
    rng = random.Random(0)
    shares = []
    for _ in range(draws):
        picked = [rng.choice(per_unit) for _ in per_unit]
        flags = [flag for unit in picked for flag in unit]
        shares.append(sum(flags) / len(flags))
    shares.sort()
    return [shares[int(0.025 * draws)], shares[int(0.975 * draws) - 1]]


def scale_rows(sample: list[dict], seeds: list[dict], code: list[dict]) -> list[dict]:
    """Return one ``scale`` row for each record and other scan.

    Args:
        sample: The rows of ``corpus-stability.jsonl`` (fineweb-edu).
        seeds: The rows of ``scale-seed-stability.jsonl``.
        code: The rows of ``code-corpus-stability.jsonl``.
    """
    found = []
    named = [(r, "fineweb-edu") for r in sample] + [(r, "code") for r in code]
    named += [(r, f"seed {r['sample_seed']}") for r in seeds]
    for row, scan in named:
        found.append(
            {
                "table": "scale",
                "record": row["slug"],
                "model": row["model"],
                "scan": scan,
                "stored_verified": row["stored"] == VERIFIED,
                "ratio": row["other_scale"] / row["scale"],
                "verified": _other(row) == VERIFIED,
            }
        )
    return found


def scan_sources(sample: list[dict], seeds: list[dict], pooled: list[dict], code: list[dict]):
    """Return the ``source`` rows of the scan: seeds, a pooled scan and two corpora.

    Args:
        sample: The rows of ``corpus-stability.jsonl`` (fineweb-edu).
        seeds: The rows of ``scale-seed-stability.jsonl``.
        pooled: The rows of ``pooled-scale.jsonl``.
        code: The rows of ``code-corpus-stability.jsonl``.
    """
    found = []
    # fineweb-edu is also compared with the pooled pile-10k verdict, not only the stored one.
    by_pooled = {r["record"]: r["pooled"]["status"] for r in pooled}
    pooled_vs_fineweb = [
        (
            r["model"],
            r["stored"] == VERIFIED,
            (by_pooled[r["record"]] == VERIFIED) != (_other(r) == VERIFIED),
        )
        for r in sample
    ]
    # Every scan source counts records and weights them to the registry in the same way.
    for key, changes in (
        ("sample_seed", seed_changes(seeds)),
        ("pooled_scan", scan_changes(pooled, lambda r: r["pooled"]["status"])),
        ("fineweb_edu", scan_changes(sample, _other)),
        ("fineweb_edu_vs_pooled", pooled_vs_fineweb),
        ("code", code_changes(code, sample)),
    ):
        changed = sum(c for _, _, c in changes)
        found.append(
            _source(key, "scan", changed, len(changes), "records", weighted=weighted_rate(changes))
        )
    return found


def review_sources(models: dict, thirty: dict, crossover: list[dict]) -> list[dict]:
    """Return the ``source`` rows of new test prompts for the same explanation.

    Args:
        models: The report ``verdict-stability-models.json``.
        thirty: The report ``verdict-stability-30.json``.
        crossover: The rows of ``reviewer-crossover.jsonl``.
    """
    found = []
    # Three reviews of a submission give three pairs. The reports hold the bootstrap intervals.
    pairs = 3 * models["submissions"]
    for reviewer in REVIEWERS:
        rate = models[reviewer]["flip_rate"]
        found.append(
            _source(
                f"rerun_{reviewer}",
                "test_prompts",
                round(rate * pairs),
                pairs,
                "pairs",
                ci=models[reviewer]["flip_rate_ci"],
                interval="bootstrap",
            )
        )
    # With 30 probes, each submission has two reviews and so one pair.
    changed = round((1 - thirty["verified_pairwise"]) * thirty["submissions"])
    found.append(_source("rerun_30", "test_prompts", changed, thirty["submissions"], "pairs"))
    # The crossover pairs the three reviewer models, with one review each.
    per_unit = [pair_flips(r, REVIEWERS) for r in crossover]
    flips = sum(sum(u) for u in per_unit)
    found.append(
        _source(
            "other_reviewer",
            "test_prompts",
            flips,
            3 * len(per_unit),
            "pairs",
            ci=bootstrap(per_unit),
            interval="bootstrap",
        )
    )
    return found


def reading_sources(registry: list[dict], fresh: list[dict]) -> list[dict]:
    """Return the ``source`` rows of the registry's later reviews and of the fresh readings.

    A later review keeps the explanation and has new test prompts. A fresh reading has a new
    explanation and new test prompts.

    Args:
        registry: The rows of ``registry-stats.jsonl``.
        fresh: The rows of ``free-hypothesis-corpus.jsonl``.
    """
    found = []
    for row in registry:
        if row["table"] == "replications" and row["arm"] in ("same_reviewer", "other_reviewer"):
            found.append(
                _source(
                    f"later_{row['arm']}",
                    "test_prompts",
                    row["pairs"] - row["verified_agree"],
                    row["pairs"],
                    "pairs",
                )
            )
    differ = sum(
        (r["pile"]["outcome"] == VERIFIED) != (r["fineweb"]["outcome"] == VERIFIED) for r in fresh
    )
    found.append(_source("fresh_two_corpora", "reading", differ, len(fresh), "units"))
    return found


def idea(unit: str) -> str:
    """How far a unit's two fresh hypotheses share their idea: same, partly or different.

    Args:
        unit: The unit's name in ``free-hypothesis-corpus.jsonl``.

    Examples:
        >>> [idea(u) for u in ("u00", "u03", "u01")]
        ['same', 'partly', 'different']
    """
    if unit in DIFFERENT_IDEA:
        return "different"
    return "partly" if unit in PARTLY_SAME_IDEA else "same"


def detail_rows(stability, thirty, models, code, fresh):  # long-function: five small tables
    """Return the ``variance``, ``probes``, ``reviewer_noise``, ``code_gates`` and ``fresh`` rows.

    Args:
        stability: The report ``verdict-stability.json``.
        thirty: The report ``verdict-stability-30.json``.
        models: The report ``verdict-stability-models.json``.
        code: The rows of ``code-corpus-stability.jsonl``.
        fresh: The rows of ``free-hypothesis-corpus.jsonl``.
    """
    found = [
        {"table": "variance", "part": part, "share": share}
        for part, share in stability["variance"]["shares"].items()
    ]
    # A gate that never flips is left out of its row.
    for probes, report in ((20, stability), (30, thirty)):
        found.append(
            {
                "table": "probes",
                "probes": probes,
                "verified_agree": report["verified_pairwise"],
                "gate_flip_rate": {k: v for k, v in report["gate_flip_rate"].items() if v},
            }
        )
    for reviewer in REVIEWERS:
        found.append(
            {
                "table": "reviewer_noise",
                "reviewer": reviewer,
                **{
                    k: models[reviewer][k]
                    for k in ("flip_rate", "flip_rate_ci", "noise_share", "noise_share_ci")
                },
            }
        )
    # Only the records that lose VERIFIED on code say which gates the lower scale breaks.
    lost = [r for r in code if r["stored"] == VERIFIED and _other(r) != VERIFIED]
    gates = Counter(g for r in lost for g in r["other_corpus"]["failed_gates"])
    found.append({"table": "code_gates", "lost": len(lost), "gates": dict(sorted(gates.items()))})
    for r in fresh:
        found.append(
            {
                "table": "fresh",
                "unit": r["unit"],
                "model": r["model"],
                "stored": r["stored"],
                "pile": r["pile"]["outcome"],
                "fineweb": r["fineweb"]["outcome"],
                "idea": idea(r["unit"]),
            }
        )
    return found


def build() -> list[dict]:
    """Return every row of the paper's results, from the analyses in ``docs/analyses/``."""
    sample = _jsonl("corpus-stability.jsonl")
    seeds = _jsonl("scale-seed-stability.jsonl")
    code = _jsonl("code-corpus-stability.jsonl")
    fresh = _jsonl("free-hypothesis-corpus.jsonl")
    models = _json("verdict-stability-models.json")
    thirty = _json("verdict-stability-30.json")
    rows = scan_sources(sample, seeds, _jsonl("pooled-scale.jsonl"), code)
    rows += review_sources(models, thirty, _jsonl("reviewer-crossover.jsonl"))
    rows += reading_sources(_jsonl("registry-stats.jsonl"), fresh)
    rows += detail_rows(_json("verdict-stability.json"), thirty, models, code, fresh)
    return rows + scale_rows(sample, seeds, code)


@click.command()
@click.option("--out", type=click.Path(path_type=Path), default=OUT, show_default=True)
def main(out: Path) -> None:
    """Write the paper's results file.

    Args:
        out: The results file to write.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in build():
            handle.write(json.dumps(row) + "\n")
    click.echo(f"Wrote {out}")


if __name__ == "__main__":
    main()
