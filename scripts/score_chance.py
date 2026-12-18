"""Why stored explanation scores are at or below chance (issue #3600).

``score-sanity.md`` (#3237) looked at the stored detection and fuzzing scores. On about a
quarter of them, the judge's recall is not above its false-positive rate. Such a score
can't tell a wrong explanation from a right one. This script finds why.

For each stored score of a neuron pole, it gives the score one cause:

* ``uniform``: the judge gave the same answer to every window (all yes or all no).
  Then recall equals the false-positive rate, whatever the windows hold.
* ``few_active``: the judge answered both ways, and fewer than ``FULL_ACTIVE`` active
  windows were judged. The record's held-out text had too few active windows.
* ``mixed``: the judge answered both ways on a full sample, and still did not beat chance.

It splits the share at chance by judge, protocol version, model, depth, pole, verdict and
month. It writes one row for each score to ``score-chance.jsonl.gz``. It also asks how
much of the ``mixed`` part sampling noise explains. And it asks how often a score at
chance stays at chance when the record is scored again (``rescore-pilot.jsonl``, #4102).
Write-up: ``docs/analyses/score-chance.md``.

    uv run python scripts/score_chance.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from score_sanity import dump  # noqa: E402  (a script beside this one)

KINDS = ("detection", "fuzzing")
CAUSES = ("uniform", "few_active", "mixed")
# A full sample: 5 bins × 5 windows for detection. Fuzzing marks fewer windows correctly,
# so its full count is lower; each kind's own full count is the most common one.
FULL_ACTIVE = {"detection": 25, "fuzzing": 13}
DRAWS = 200  # binomial draws per score in the noise check
SEED = 3600
MIN_GROUP = 20  # a group with fewer scores is pooled into "other"


def counts(pairs: Sequence[tuple[bool, bool]]) -> tuple[int, int, int, int]:
    """(true positives, active windows, false positives, inactive windows).

    Args:
        pairs: ``(answer, label)`` for each judged window of one score.
    """
    tp = sum(a and y for a, y in pairs)
    pos = sum(y for _, y in pairs)
    fp = sum(a and not y for a, y in pairs)
    return tp, pos, fp, len(pairs) - pos


def at_chance(pairs: Sequence[tuple[bool, bool]]) -> bool | None:
    """True when recall is not above the false-positive rate; None without both labels.

    Args:
        pairs: ``(answer, label)`` for each judged window of one score.
    """
    tp, pos, fp, neg = counts(pairs)
    if not pos or not neg:
        return None
    return tp / pos <= fp / neg


def cause(pairs: Sequence[tuple[bool, bool]], full: int) -> str:
    """The cause of a score's place at or below chance: one of ``CAUSES``.

    ``uniform`` comes first: with one answer for every window, the sample size does not
    matter. The cause is given for every score, so that each cause's share at chance can
    be compared with its share of all scores.

    Args:
        pairs: ``(answer, label)`` for each judged window of one score.
        full: The count of active windows in a full sample.
    """
    if len({a for a, _ in pairs}) == 1:
        return "uniform"
    return "few_active" if counts(pairs)[1] < full else "mixed"


def score_rows(wiki_dir: Path) -> list[dict]:
    """One row for each stored detection or fuzzing score of a neuron pole.

    Args:
        wiki_dir: The registry's wiki directory.
    """
    from openinterpretability.core.paths import experiments_dir
    from openinterpretability.core.schemas import AuditRecord

    rows = []
    for path in sorted(experiments_dir(wiki_dir).rglob("*.json")):
        record = AuditRecord.model_validate_json(path.read_text())
        scores = record.verdict.explanation_scores if record.verdict else None
        # Only neuron poles, as in score-sanity.md. Heads and features are left out.
        pole = record.submission.identifier.kind == "mlp_neuron_pole"
        if not pole or not scores or not scores.detection:
            continue
        unit = {"record": str(path.relative_to(wiki_dir.parent)), **unit_fields(record)}
        for kind in KINDS:
            windows = getattr(scores, f"{kind}_windows")
            pairs = [(w.judged, w.label) for w in windows if w.judged is not None]
            chance = at_chance(pairs)
            if chance is None:  # without both labels, recall or the FPR is not defined
                continue
            tp, pos, fp, neg = counts(pairs)
            rows.append(
                unit
                | {
                    "kind": kind,
                    "at_chance": chance,
                    "cause": cause(pairs, FULL_ACTIVE[kind]),
                    "answer": "yes" if fp == neg and tp == pos else "no" if not tp + fp else "both",
                    "active": pos,
                    "inactive": neg,
                    "recall": round(tp / pos, 4),
                    "false_positive_rate": round(fp / neg, 4),
                }
            )
    return rows


def unit_fields(record) -> dict:
    """The fields of a record that the splits use: judge, protocol, model, depth and more.

    Args:
        record: An ``AuditRecord`` with a verdict and explanation scores.
    """
    verdict, ident = record.verdict, record.submission.identifier
    return {
        "judge": verdict.explanation_scores.judge_model,
        "protocol": verdict.policy.protocol_version if verdict.policy else None,
        "model": ident.model_name,
        "depth": depth(ident.layer, record.submission.model_num_layers),
        "pole": ident.pole,
        "status": verdict.status,
        "month": verdict.timestamp.strftime("%Y-%m") if verdict.timestamp else None,
    }


def depth(layer: int, layers: int | None) -> str | None:
    """The third of the model that ``layer`` is in: early, middle or late.

    Args:
        layer: The layer index.
        layers: The model's layer count, or None when the record does not give it.
    """
    if not layers or layers < 2:
        return None
    return ("early", "middle", "late")[min(2, int(3 * layer / (layers - 1 + 1e-9)))]


def split(rows: Iterable[dict], key: str) -> dict[str, dict]:
    """For each value of ``key``: the scores, the share at chance and the causes at chance.

    Args:
        rows: Rows from :func:`score_rows` for one kind.
        key: The row field to split by.
    """
    return {k: summary(g) for k, g in split_rows(rows, key).items()}


def split_rows(rows: Iterable[dict], key: str) -> dict[str, list[dict]]:
    """The rows grouped by the value of ``key``, largest group first.

    Values with fewer than ``MIN_GROUP`` rows are pooled into ``other``.

    Args:
        rows: Rows from :func:`score_rows` for one kind.
        key: The row field to group by.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    small = [k for k, g in groups.items() if len(g) < MIN_GROUP]
    if len(small) > 1:
        groups["other"] = [r for k in small for r in groups.pop(k)]
    return dict(sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])))


def summary(rows: Sequence[dict]) -> dict:
    """The count of scores, the share at chance and the count at chance by cause.

    Args:
        rows: Rows from :func:`score_rows`.
    """
    chance = [r for r in rows if r["at_chance"]]
    return {
        "scores": len(rows),
        "at_chance": len(chance),
        "share": round(len(chance) / len(rows), 3) if rows else None,
        "causes": {c: sum(r["cause"] == c for r in chance) for c in CAUSES},
    }


def expected_from_noise(rows: Sequence[dict], rng: random.Random) -> dict:
    """The share of ``mixed`` scores that sampling alone puts at or below chance.

    Each judge's mean recall and false-positive rate over its ``mixed`` scores stand for
    a unit of average quality. For each ``mixed`` score, the windows are drawn again
    from those rates, with the score's own counts. The result is the share at chance that
    the sample size alone gives, if every explanation were of the judge's average quality.

    Args:
        rows: Rows from :func:`score_rows` for one kind.
        rng: The random source for the draws.
    """
    mixed = [r for r in rows if r["cause"] == "mixed"]
    by_judge: dict[str, list[dict]] = defaultdict(list)
    for row in mixed:
        by_judge[str(row["judge"])].append(row)
    hits = 0
    # One average quality for each judge, because the judges differ by more than the units.
    for group in by_judge.values():
        t = sum(r["recall"] for r in group) / len(group)
        f = sum(r["false_positive_rate"] for r in group) / len(group)
        for row in group:
            # The score's own counts of windows: the sample size is what the check tests.
            for _ in range(DRAWS):
                tp = sum(rng.random() < t for _ in range(row["active"]))
                fp = sum(rng.random() < f for _ in range(row["inactive"]))
                hits += tp / row["active"] <= fp / row["inactive"]
    observed = sum(r["at_chance"] for r in mixed)
    return {
        "scores": len(mixed),
        "observed_at_chance": observed,
        "observed_share": round(observed / len(mixed), 3) if mixed else None,
        "expected_share": round(hits / (DRAWS * len(mixed)), 3) if mixed else None,
    }


def repeat(rows: Sequence[dict], pilot: Path) -> dict:
    """How often a score at chance stays at chance when its record is scored again.

    ``rescore-pilot.jsonl`` (#4102) holds two Claude Haiku scores, with two seeds, of 200
    records. A balanced accuracy of 0.5 or less is at chance. The seeds are taken in order.

    Args:
        rows: Rows from :func:`score_rows`, both kinds.
        pilot: The path of ``rescore-pilot.jsonl``.
    """
    runs: dict[tuple[str, str], list[tuple[int, bool]]] = defaultdict(list)
    for line in pilot.read_text().splitlines():
        row = json.loads(line)
        for kind in KINDS:
            if row.get(kind) is not None:
                # Rounded: the pilot stores 0.5 as a sum of floats, such as 0.5000000001.
                runs[(row["record"], kind)].append((row.get("seed", 0), round(row[kind], 6) <= 0.5))
    seeds = {key: [chance for _, chance in sorted(v)] for key, v in runs.items()}
    stored = {(r["record"], r["kind"]): r for r in rows}
    out = {}
    # A record counts only with both seeds, so that "at chance again" has one meaning.
    for kind in KINDS:
        mine = {rec: v for (rec, k), v in seeds.items() if k == kind and len(v) == 2}
        first = [b for a, b in mine.values() if a]
        matched = [(stored[(rec, kind)], v) for rec, v in mine.items() if (rec, kind) in stored]
        out[kind] = {
            "records": len(mine),
            "seed_0_at_chance": len(first),
            "seed_1_also": sum(first),
            "seed_1_at_chance": sum(b for _, b in mine.values()),
            "stored_at_chance": {
                c: rescored([v for r, v in matched if r["at_chance"] and r["cause"] == c])
                for c in CAUSES
            },
            "stored_above_chance": rescored([v for r, v in matched if not r["at_chance"]]),
        }
    return out


def rescored(seeds: Sequence[Sequence[bool]]) -> dict:
    """How many records there are, and how many the rescore puts at chance.

    Args:
        seeds: For each record, whether each rescore seed is at chance.
    """
    return {
        "records": len(seeds),
        "both_seeds_at_chance": sum(all(v) for v in seeds),
        "one_seed_at_chance": sum(any(v) and not all(v) for v in seeds),
    }


SPLITS = ("judge", "protocol", "model", "depth", "pole", "status", "month", "cause", "answer")


def uniform_by_judge(rows: Sequence[dict]) -> dict[str, dict]:
    """For each judge: its scores, and how many of them answer all yes and all no.

    Args:
        rows: Rows from :func:`score_rows` for one kind.
    """
    out: dict[str, dict] = {}
    for judge, group in split_rows(rows, "judge").items():
        out[judge] = {
            "scores": len(group),
            "all_yes": sum(r["answer"] == "yes" for r in group),
            "all_no": sum(r["answer"] == "no" for r in group),
        }
    return out


def analyse(rows: Sequence[dict], pilot: Path | None) -> dict:
    """Every table of the write-up.

    Args:
        rows: Rows from :func:`score_rows`.
        pilot: The path of ``rescore-pilot.jsonl``, or None to leave the repeat check out.
    """
    rng = random.Random(SEED)
    result: dict = {}
    for kind in KINDS:
        mine = [r for r in rows if r["kind"] == kind]
        result[kind] = {
            "all": summary(mine),
            **{name: split(mine, name) for name in SPLITS},
            "uniform_by_judge": uniform_by_judge(mine),
            "noise": expected_from_noise(mine, rng),
        }
    if pilot is not None:
        result["repeat"] = repeat(rows, pilot)
    return result


def main() -> None:
    """Classify every stored score, and write the rows and the tables."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--wiki", type=Path, default=Path("wiki"))
    ap.add_argument("--pilot", type=Path, default=Path("docs/analyses/rescore-pilot.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("docs/analyses/score-chance.json"))
    ap.add_argument("--rows", type=Path, default=Path("docs/analyses/score-chance.jsonl.gz"))
    args = ap.parse_args()
    rows = score_rows(args.wiki)
    text = "".join(json.dumps(r) + "\n" for r in rows).encode()
    args.rows.write_bytes(gzip.compress(text, mtime=0))  # mtime 0: the same rows, the same bytes
    pilot = args.pilot if args.pilot.exists() else None
    result = {"records": len({r["record"] for r in rows}), **analyse(rows, pilot)}
    args.out.write_text(dump(result) + "\n")
    for kind in KINDS:
        print(kind, json.dumps(result[kind]["all"]), json.dumps(result[kind]["noise"]))
    print("repeat", json.dumps(result.get("repeat")))


if __name__ == "__main__":
    main()
