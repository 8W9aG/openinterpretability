"""Rival readings against rerun disagreement and probe failures (issue #4771).

Reads every record in ``wiki/experiments/``. Reports how complete the rival data is and
how often a rival wins. Tests if a rival's win predicts later readings that disagree, and
if probes that separate the readings fail more often. A *reading* is as in
``scripts/registry_stats.py``: same unit and explanation, a probe set of its own, no sister
study. ``_mark_reuse`` in ``builder/registry/tree.py`` finds the probe sets that are not new.

    uv run python scripts/rival_readings.py --out docs/analyses/rival-readings.jsonl
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import click

from openinterpretability.builder.pages.learned_baseline import fisher_exact, wilson
from openinterpretability.core.agent_names import canonical_agent

PROBE_KINDS = ("hard_negative", "positive_holdout")  # the probes that make a probe set
PERMUTATIONS = 10_000


def record_row(path: Path, root: Path, data: dict) -> dict | None:
    """The columns this analysis needs from one record, or None if it has no verdict.

    Args:
        path: The record's file.
        root: The folder of all records; the record's ID is its path below it.
        data: The record's JSON.

    Returns:
        The row, or None for a file with no submission or verdict.
    """
    sub, ver = data.get("submission"), data.get("verdict")
    if not sub or not ver:
        return None
    ident = sub["identifier"]
    # A probe that was not measured has no result, so it cannot pass or fail.
    probes = [
        {
            "kind": p["kind"],
            "prompt": p["prompt"],
            "expected": p["expected_active"],
            "rivals": p.get("rival_expected_active"),
            "passed": p["passed"],
        }
        for p in ver.get("adversarial_test_results", [])
        if p.get("measured", True) is not False
    ]
    return {
        "id": str(path.relative_to(root).with_suffix("")),
        "unit": str(path.parent.relative_to(root)),
        "kind": ident.get("kind", "mlp_neuron_pole"),
        "model": ident.get("model_name"),
        "selection": (sub.get("provenance") or {}).get("selection"),
        "sister": bool(sub.get("sister_of")),
        "explanation": sub["natural_language_explanation"],
        "timestamp": ver["timestamp"],
        "status": ver["status"],
        "reviewer": canonical_agent(ver.get("reviewer_agent_model") or ""),
        "proposer": canonical_agent(sub.get("submitting_agent_model") or ""),
        "rivals": ver.get("rivals"),
        "probes": probes,
    }


def load(root: Path) -> list[dict]:
    """Every record under ``root`` with a verdict, oldest first.

    Args:
        root: The folder of all records, such as ``wiki/experiments``.

    Returns:
        The rows of :func:`record_row`, sorted by verdict time and ID.
    """
    rows = []
    for path in sorted(root.rglob("*.json")):
        row = record_row(path, root, json.loads(path.read_text()))
        if row is not None:
            rows.append(row)
    return sorted(rows, key=lambda r: (r["timestamp"], r["id"]))


def mark_reuse(rows: list[dict]) -> None:
    """Set ``reuses`` on each row whose probe set an earlier row on its unit already used.

    The rule of ``builder/registry/tree.py``: the probe set is the hard negatives and positive
    holdouts, as (prompt, expected) pairs. ``rows`` must be oldest first.

    Args:
        rows: The rows of :func:`load`. Each gets a ``reuses`` key.
    """
    first: dict[tuple, str] = {}
    for r in rows:
        probes = frozenset(
            (p["prompt"], p["expected"]) for p in r["probes"] if p["kind"] in PROBE_KINDS
        )
        key = (r["unit"], probes)
        r["reuses"] = first.get(key) if probes else None
        if probes:
            first.setdefault(key, r["id"])


def margin(rivals: dict | None) -> float | None:
    """The hypothesis's balanced accuracy less the best rival's, or None if one is missing.

    Args:
        rivals: A verdict's ``rivals``: the readings, the hypothesis first.

    Returns:
        The difference in balanced accuracy; above 0 when the hypothesis leads.
    """
    if not rivals:
        return None
    hyp, *others = (r["balanced_accuracy"] for r in rivals["readings"])
    others = [o for o in others if o is not None]
    if hyp is None or not others:
        return None
    return round(hyp - max(others), 6)


def rival_won(rivals: dict) -> bool:
    """Whether a rival predicts the probes better than the hypothesis (ties go to it).

    Args:
        rivals: A verdict's ``rivals``.

    Returns:
        True when the survivor is not the hypothesis.
    """
    return rivals["survivor"] != 0


def separates(probe: dict) -> bool | None:
    """Whether a rival predicts the probe otherwise than the hypothesis; None unlabelled.

    Args:
        probe: A probe row of :func:`record_row`.

    Returns:
        True if a rival's label differs from the hypothesis's, False if none does,
        None if the probe has no rival labels.
    """
    if not probe["rivals"]:
        return None
    return any(label != probe["expected"] for label in probe["rivals"])


def quality(rows: list[dict]) -> dict:
    """How complete the rival data is, over the records with rivals.

    Args:
        rows: The rows of :func:`load`.

    Returns:
        One ``quality`` table row.
    """
    with_rivals = [r for r in rows if r["rivals"]]
    # A record meets the reviewer prompt's ask when max(3, n // 5) probes separate readings.
    labelled = unlabelled = enough = 0
    for r in with_rivals:
        probes = [p for p in r["probes"] if p["kind"] in PROBE_KINDS]
        flags = [separates(p) for p in probes]
        if flags and all(f is not None for f in flags):
            labelled += 1
        if any(rd["probes"] == 0 for rd in r["rivals"]["readings"][1:]):
            unlabelled += 1
        if sum(bool(f) for f in flags) >= max(3, len(probes) // 5):
            enough += 1
    return {
        "table": "quality",
        "records": len(rows),
        "with_rivals": len(with_rivals),
        "rivals_per_record": dict(
            sorted(Counter(len(r["rivals"]["readings"]) - 1 for r in with_rivals).items())
        ),
        "every_probe_labelled": labelled,
        "a_rival_unlabelled": unlabelled,
        "enough_separating": enough,
        "first": min((r["timestamp"] for r in with_rivals), default=None),
    }


def win_rates(rows: list[dict], key: str | None = None) -> list[dict]:
    """How often a rival wins, overall or by ``key``, with the margin and the verdicts.

    Args:
        rows: The rows of :func:`load`.
        key: The row column to group by, or None for one group of all records.

    Returns:
        One ``wins`` table row per group.
    """
    groups: dict = defaultdict(list)
    # The margin and the verdict show whether a rival's win only restates the verdict.
    for r in rows:
        if r["rivals"]:
            groups[r[key] if key else "all"].append(r)
    out = []
    for name, group in sorted(groups.items()):
        wins = sum(rival_won(r["rivals"]) for r in group)
        margins = [m for r in group if (m := margin(r["rivals"])) is not None]
        verified = Counter((rival_won(r["rivals"]), r["status"] == "VERIFIED") for r in group)
        p = fisher_exact(verified[True, True], wins, verified[False, True], len(group) - wins)
        out.append(
            {
                "table": "wins",
                "by": key or "all",
                "group": name,
                "records": len(group),
                "rival_won": wins,
                "share": round(wins / len(group), 4),
                "ci": [round(x, 4) for x in wilson(wins, len(group))],
                "median_margin": _stat(median, margins),
                "verified_when_rival_won": verified[True, True],
                "verified_when_hypothesis_won": verified[False, True],
                "p_verified_by_win": round(p, 4) if 0 < wins < len(group) else None,
            }
        )
    return out


def readings(rows: list[dict]) -> dict[tuple, list[dict]]:
    """Each hypothesis's readings, oldest first, by (unit, explanation).

    Args:
        rows: The rows, oldest first, after :func:`mark_reuse`.

    Returns:
        The readings of each hypothesis, by (unit, explanation).
    """
    groups: dict = defaultdict(list)
    for r in rows:
        if not r["sister"] and r["reuses"] is None:
            groups[r["unit"], r["explanation"]].append(r)
    return groups


def reruns(groups: dict[tuple, list[dict]], seed: int = 0) -> dict:
    """Compare later readings with the first, for hypotheses whose first reading has rivals.

    A hypothesis *disagrees* when any later reading has another status than the first
    (and, separately, another VERIFIED-or-not). Each hypothesis counts once, so the
    counts are independent.

    Args:
        groups: The readings of each hypothesis, from :func:`readings`.
        seed: The seed of the permutation test.

    Returns:
        One ``reruns`` table row.
    """
    hyps = [_hypothesis(g[0], g[1:]) for g in groups.values() if len(g) > 1 and g[0]["rivals"]]
    out = {
        "table": "reruns",
        "hypotheses": len(hyps),
        "later_readings": sum(len(g) - 1 for g in groups.values() if g[0]["rivals"]),
    }
    for measure in ("status", "verified"):
        out[measure] = _disagreement(hyps, measure, seed)

    # A rival mostly wins where the first verdict is not VERIFIED, so compare the later
    # readings within each first status, not across them.
    def later(status: str, won: bool) -> list:
        """One cell of the later-VERIFIED table.

        Args:
            status: The first reading's status.
            won: Whether a rival won the first reading.

        Returns:
            The mean later VERIFIED share, and the number of hypotheses.
        """
        shares = [h["later_verified"] for h in hyps if h["won"] == won and h["first"] == status]
        return [_stat(mean, shares), len(shares)]

    out["later_verified_share"] = {
        status: {"rival_won": later(status, True), "hypothesis_won": later(status, False)}
        for status in sorted({h["first"] for h in hyps})
    }
    return out


def _hypothesis(first: dict, later: list[dict]) -> dict:
    """One hypothesis: its first reading's rival result, and how its later readings differ.

    Args:
        first: The hypothesis's first reading.
        later: Its later readings.
    """
    return {
        "won": rival_won(first["rivals"]),
        "margin": margin(first["rivals"]),
        "status": any(r["status"] != first["status"] for r in later),
        "verified": any(
            (r["status"] == "VERIFIED") != (first["status"] == "VERIFIED") for r in later
        ),
        "later_verified": sum(r["status"] == "VERIFIED" for r in later) / len(later),
        "first": first["status"],
    }


def _disagreement(hyps: list[dict], measure: str, seed: int) -> dict:
    """How often ``measure`` disagrees when a rival won against when the hypothesis won.

    Args:
        hyps: The rows of :func:`_hypothesis`.
        measure: ``status`` or ``verified``: which disagreement to count.
        seed: The seed of the permutation test.
    """
    won = [h[measure] for h in hyps if h["won"]]
    lost = [h[measure] for h in hyps if not h["won"]]
    disagree = [h["margin"] for h in hyps if h[measure] and h["margin"] is not None]
    agree = [h["margin"] for h in hyps if not h[measure] and h["margin"] is not None]
    return {
        "rival_won": [sum(won), len(won)],
        "hypothesis_won": [sum(lost), len(lost)],
        "p": round(fisher_exact(sum(won), len(won), sum(lost), len(lost)), 4)
        if won and lost
        else None,
        "margin_disagree": _stat(median, disagree),
        "margin_agree": _stat(median, agree),
        "p_margin": _permutation(disagree, agree, seed),
    }


def probe_failures(rows: list[dict], kind: str) -> dict:
    """Failure rate of probes that separate the readings against the others.

    ``paired`` compares the two rates within each record that has both, so a record's
    difficulty cancels; its p is a two-sided sign test.

    Args:
        rows: The rows of :func:`load`.
        kind: A probe kind, or ``all``.

    Returns:
        One ``probes`` table row.
    """
    counts, above, below = Counter(), 0, 0
    # Pool the probes for the rates, and compare within each record for the paired test.
    for r in rows:
        if not r["rivals"]:
            continue
        within = Counter(
            (s, p["passed"])
            for p in r["probes"]
            if p["kind"] in PROBE_KINDS and kind in ("all", p["kind"])
            if (s := separates(p)) is not None
        )
        counts += within
        sep = within[True, False] + within[True, True]
        rest = within[False, False] + within[False, True]
        if sep and rest:
            diff = within[True, False] / sep - within[False, False] / rest
            above += diff > 0
            below += diff < 0
    sep_n = counts[True, False] + counts[True, True]
    rest_n = counts[False, False] + counts[False, True]
    return {
        "table": "probes",
        "kind": kind,
        "separating": sep_n,
        "separating_failed": counts[True, False],
        "other": rest_n,
        "other_failed": counts[False, False],
        "p": two_proportion(counts[True, False], sep_n, counts[False, False], rest_n),
        "paired": {
            "separating_worse": above,
            "separating_better": below,
            "p": sign_test(above, below),
        },
    }


def two_proportion(k1: int, n1: int, k2: int, n2: int) -> float | None:
    """Two-sided p of the pooled two-proportion z test (fast where Fisher's is not).

    Args:
        k1: Failures in the first group.
        n1: Size of the first group.
        k2: Failures in the second group.
        n2: Size of the second group.

    Returns:
        The p value, or None if a group is empty or no rate varies.
    """
    if not n1 or not n2:
        return None
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return None
    z = (k1 / n1 - k2 / n2) / se
    return round(math.erfc(abs(z) / math.sqrt(2)), 6)


def sign_test(k: int, m: int) -> float | None:
    """Two-sided exact sign test of ``k`` against ``m`` (ties dropped), or None with none.

    Args:
        k: Records where the first rate is higher.
        m: Records where the second rate is higher.

    Returns:
        The p value, or None if both counts are 0.
    """
    n = k + m
    if not n:
        return None
    tail = sum(math.comb(n, i) for i in range(min(k, m) + 1)) / 2**n
    return round(min(1.0, 2 * tail), 4)


def _permutation(a: list[float], b: list[float], seed: int) -> float | None:
    """Two-sided permutation p for a difference in means of ``a`` and ``b``.

    Args:
        a: The first sample.
        b: The second sample.
        seed: The seed of the shuffles.
    """
    if not a or not b:
        return None
    rng, pooled = random.Random(seed), a + b
    observed = abs(sum(a) / len(a) - sum(b) / len(b))
    hits = 0
    for _ in range(PERMUTATIONS):
        rng.shuffle(pooled)
        x, y = pooled[: len(a)], pooled[len(a) :]
        hits += abs(sum(x) / len(x) - sum(y) / len(y)) >= observed - 1e-12
    return round((hits + 1) / (PERMUTATIONS + 1), 4)


def _stat(how, values: list[float]) -> float | None:
    """``how`` of ``values``, rounded, or None with no values.

    Args:
        how: ``statistics.median`` or ``statistics.mean``.
        values: The numbers.
    """
    return round(how(values), 4) if values else None


def report(rows: list[dict]) -> list[dict]:
    """Every table of the analysis, as JSON rows.

    Args:
        rows: The rows of :func:`load`.

    Returns:
        The rows of every table, in the order that the page reads them.
    """
    mark_reuse(rows)
    # A follow-up's selection is "manual", so a unit is random when its first record is.
    first_selection: dict[str, str] = {}
    for r in rows:
        first_selection.setdefault(r["unit"], r["selection"])
    random_poles = [
        r for r in rows if r["kind"] == "mlp_neuron_pole" and first_selection[r["unit"]] == "random"
    ]
    out = [quality(rows)]
    for key in (None, "model", "kind", "reviewer", "proposer", "status"):
        out += win_rates(rows, key)
    out.append({**reruns(readings(rows)), "subset": "all"})
    out.append({**reruns(readings(random_poles)), "subset": "random_neuron_poles"})
    out += [probe_failures(rows, kind) for kind in ("all", *PROBE_KINDS)]
    return out


@click.command()
@click.option("--root", type=click.Path(path_type=Path), default=Path("wiki/experiments"))
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(root: Path, out: Path) -> None:
    """Write the tables to OUT as JSON lines and print them.

    Args:
        root: The folder of all records.
        out: The JSON-lines file to write.
    """
    rows = report(load(root))
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows:
        click.echo(json.dumps(r))


if __name__ == "__main__":
    main()
