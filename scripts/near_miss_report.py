"""Compare failed hard negatives with the mined *near and weakly active* windows (#9208).

``audit`` shows the proposer corpus windows that are like the top examples. The unit fires on
them weakly or not at all (``openinterpretability/scans/near_misses.py``). The lists help only if
they show what the reviewer's probes later hit. This script checks that on stored records.
It takes the newest record of each neuron pole that scanned one corpus, and mines its lists as
``audit`` does. Then it embeds the record's hard negatives, and takes each one's cosine with
the nearest window of a list.

A hard negative fails when the unit fires on it. There are two controls:

* the hard negatives that passed, against the same list;
* the failed hard negatives against the weak list of another pole, drawn with a fixed seed.

It is a report, not a gate. Nothing is written in ``wiki/``::

    uv run python scripts/near_miss_report.py --corpus <week's corpus> \\
        --mined /tmp/mined.jsonl --out docs/analyses/near-misses.json
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

THRESHOLDS = (0.4, 0.5, 0.6)  # cosines at which a hard negative counts as close to a list
RESAMPLES = 2000  # bootstrap draws of the poles
SEED = 0


def newest_records(wiki_dir: Path, model: str, corpus_sha: str) -> dict[str, Path]:
    """The newest detector record of each neuron pole of ``model`` that scanned the corpus.

    Args:
        wiki_dir: The wiki folder.
        model: The model's folder name, for example ``EleutherAI--pythia-70m``.
        corpus_sha: The corpus file's SHA-256.

    Returns:
        Each record's path by its pole's folder, sorted.
    """
    root = wiki_dir / "experiments"
    newest = {}
    for path in sorted(root.glob(f"{model}/L*/N*/*.json")):  # names sort by time
        text = path.read_text()
        if corpus_sha not in text:
            continue
        submission = json.loads(text)["submission"]
        if submission["provenance"]["corpus_sha256"] == corpus_sha and (
            submission.get("claim", "detector") == "detector"
        ):
            newest[str(path.parent.relative_to(root))] = path
    return newest


def hard_negatives(record: dict) -> list[dict]:
    """The record's measured hard negatives, each with its text and whether it failed.

    Args:
        record: The audit record, as JSON.
    """
    return [
        {"text": probe["prompt"], "failed": not probe["passed"]}
        for probe in record["verdict"]["adversarial_test_results"]
        if probe["kind"] == "hard_negative" and probe["activation"] is not None
    ]


def partners(slugs: list[str], seed: int = SEED) -> dict[str, str]:
    """Another pole for each pole: the next one in a shuffled ring, so never itself.

    Args:
        slugs: The poles. There must be at least two.
        seed: The shuffle's seed.
    """
    ring = sorted(slugs)
    random.Random(seed).shuffle(ring)
    return dict(zip(ring, ring[1:] + ring[:1], strict=True))


def closeness(poles: list[dict], embed: Callable) -> list[dict]:
    """Each pole's hard negatives, with the cosine to the nearest window of three lists.

    Args:
        poles: The poles with a weak list. Each has ``slug``, ``weak``, ``inactive`` (texts)
            and ``probes`` (:func:`hard_negatives`).
        embed: Gives the unit-length vector of each text of a list.

    Returns:
        For each pole, its ``slug`` and a row for each probe: ``failed``, and the cosine with
        its own ``weak`` and ``inactive`` lists and with an ``other`` pole's weak list.
        ``inactive`` is None when that list is empty.
    """
    texts = sorted({t for p in poles for t in [*p["weak"], *p["inactive"]]}
                   | {probe["text"] for p in poles for probe in p["probes"]})  # fmt: skip
    vectors = dict(zip(texts, embed(texts), strict=True))
    by_slug = {p["slug"]: p for p in poles}
    other = partners(list(by_slug))

    def near(text: str, windows: list[str]) -> float | None:
        """The cosine of ``text`` with the nearest of ``windows``, or None without any.

        Args:
            text: A hard negative.
            windows: The texts of one list.
        """
        return max((round(float(vectors[text] @ vectors[w]), 4) for w in windows), default=None)

    return [
        {"slug": p["slug"], "probes": [
            {"failed": probe["failed"],
             "weak": near(probe["text"], p["weak"]),
             "inactive": near(probe["text"], p["inactive"]),
             "other": near(probe["text"], by_slug[other[p["slug"]]]["weak"])}
            for probe in p["probes"]]}
        for p in poles
    ]  # fmt: skip


def rates(poles: list[dict]) -> dict[str, float]:
    """The share of probes close to a list at each threshold, and the mean cosine.

    Args:
        poles: The rows of :func:`closeness`.

    Returns:
        ``<failed|passed>.<list>.<mean|threshold>`` to its value. A group with no probes is
        left out.
    """
    out = {}
    for group, failed in (("failed", True), ("passed", False)):
        for name in ("weak", "inactive", "other"):
            found = [q[name] for p in poles for q in p["probes"]
                     if q["failed"] is failed and q[name] is not None]  # fmt: skip
            if not found:
                continue
            out[f"{group}.{name}.mean"] = sum(found) / len(found)
            for line in THRESHOLDS:
                out[f"{group}.{name}.{line}"] = sum(c >= line for c in found) / len(found)
    return out


def contrasts(poles: list[dict]) -> dict[str, float]:
    """How much closer failed probes are to their pole's weak list than each control is.

    Args:
        poles: The rows of :func:`closeness`.

    Returns:
        ``vs_passed.<measure>`` and ``vs_other.<measure>``, as differences of :func:`rates`.
    """
    found = rates(poles)
    out = {}
    for measure in ("mean", *map(str, THRESHOLDS)):
        own = found.get(f"failed.weak.{measure}")
        for name, key in (("vs_passed", "passed.weak"), ("vs_other", "failed.other")):
            control = found.get(f"{key}.{measure}")
            if own is not None and control is not None:
                out[f"{name}.{measure}"] = own - control
    return out


def summary(poles: list[dict], resamples: int = RESAMPLES) -> dict:
    """The rates, and each contrast with a 95% interval from a bootstrap over the poles.

    Args:
        poles: The rows of :func:`closeness`.
        resamples: The number of bootstrap draws.
    """
    rng = random.Random(SEED)
    draws = [contrasts(rng.choices(poles, k=len(poles))) for _ in range(resamples)]
    intervals = {}
    for name, value in contrasts(poles).items():
        drawn = sorted(d[name] for d in draws if name in d)
        low, high = drawn[int(0.025 * len(drawn))], drawn[int(0.975 * len(drawn))]
        intervals[name] = [round(v, 4) for v in (value, low, high)]
    probes = [q for p in poles for q in p["probes"]]
    return {
        "poles": len(poles),
        "failed": sum(q["failed"] for q in probes),
        "passed": sum(not q["failed"] for q in probes),
        "rates": {name: round(value, 4) for name, value in rates(poles).items()},
        "contrasts": intervals,
    }


def mine_record(runner, record, texts: list[str]) -> dict[str, list[str]]:
    """The texts of the two lists that ``audit`` would show for ``record``'s scan.

    Args:
        runner: The loaded model.
        record: The ``AuditRecord``.
        texts: The documents that its scan read.
    """
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.scans.near_misses import mine

    submission = record.submission
    found = mine(runner, submission_unit(submission), submission.top_examples, texts)
    return {"weak": [m.example.text for m in found.weak],
            "inactive": [m.example.text for m in found.inactive]}  # fmt: skip


def mine_all(records: dict[str, Path], corpus: Path, device: str, mined: Path) -> list[dict]:
    """Mine each record's lists, and add each pole to ``mined`` as it ends.

    A pole that ``mined`` already holds is not mined again, so a stopped run goes on.

    Args:
        records: :func:`newest_records`.
        corpus: The corpus that they scanned.
        device: Where the model runs.
        mined: The JSONL file of the poles' lists and probes.

    Returns:
        The rows of ``mined`` for ``records``.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.scans.evidence import ScanRequest
    from openinterpretability.scans.near_misses import scanned_texts

    lines = mined.read_text().splitlines() if mined.exists() else []
    rows = {row["record"]: row for row in map(json.loads, lines)}
    runner, texts = None, {}
    for n, (slug, path) in enumerate(records.items(), 1):
        if str(path) in rows:
            continue
        record = AuditRecord.model_validate_json(path.read_text())
        model, sample = record.submission.identifier.model_name, record.submission.provenance
        runner = runner or _load_runner(model, device, "float32", None)
        taken = sample.corpus_sample
        key = (taken.max_tokens, taken.seed) if taken else (None, 0)
        if key not in texts:
            request = ScanRequest(
                model_name=model, corpus=corpus, max_tokens=key[0], sample_seed=key[1]
            )
            texts[key] = scanned_texts(runner, request)
        row = {"slug": slug, "record": str(path), **mine_record(runner, record, texts[key]),
               "probes": hard_negatives(json.loads(path.read_text()))}  # fmt: skip
        rows[str(path)] = row
        with mined.open("a") as out:
            out.write(json.dumps(row) + "\n")
        click.echo(f"{n}/{len(records)} {slug}", err=True)
    return [rows[str(path)] for path in records.values()]


@click.command()
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("wiki"))
@click.option("--model", default="EleutherAI--pythia-70m", show_default=True)
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--mined", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
def main(wiki_dir, model, corpus, mined, out, device):
    """Mine the near misses of stored records, and compare them with the records' probes.

    Args:
        wiki_dir: The wiki folder.
        model: The model's folder name in the wiki.
        corpus: The corpus file that the records scanned.
        mined: The JSONL file of the mined lists. A stopped run goes on from it.
        out: The JSON file for the result.
        device: Where the model runs.
    """
    from openinterpretability.crossmodel.concept_map import EMBEDDER
    from openinterpretability.harness.explanation_scores import embed

    sha = hashlib.sha256(corpus.read_bytes()).hexdigest()
    poles = mine_all(newest_records(wiki_dir, model, sha), corpus, device, mined)
    listed = [p for p in poles if p["weak"] and p["probes"]]
    rows = closeness(listed, lambda texts: embed(EMBEDDER, texts))
    result = {
        "model": model, "corpus_sha256": sha, "embedder": EMBEDDER, "mined_poles": len(poles),
        "poles_with_inactive": sum(bool(p["inactive"]) for p in poles),
        "poles_with_weak": sum(bool(p["weak"]) for p in poles),
        **summary(rows),
        "rows": rows,
    }  # fmt: skip
    out.write_text(json.dumps(result) + "\n")
    click.echo(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
