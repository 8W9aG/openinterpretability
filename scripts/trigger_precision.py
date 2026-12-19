"""A VERIFIED pole as a trigger: its false fires against linear probes of its concept (#7356).

An implant that adds nothing until its trigger fires can harm its host only by firing
wrongly (docs/literature/weight-space-micromachines.md). This script asks whether a
VERIFIED pole is a more precise trigger than a linear probe for the same concept.

For one record and one concept's labels (``scripts/probe_comparison.py labels``):

1. Fit the logistic and mass-mean probes of the layer's MLP hidden units and of the
   residual stream after the layer. Fit them on a sample of the training source's tokens
   (``harness.probing.fit_probes``, as ``probe-compare`` fits them).
2. Score every token of the test source, except each window's first token. Each trigger
   gives one score per token: the pole's strength, or a probe's output.
3. At each operating point, set the pole's cut. Set each probe's cut so that its recall
   on the test positives is the pole's. Count the false fires: tokens that the rule marks
   negative and that the trigger fires on. Each rate has a 95% interval over 1,000
   bootstrap resamples of the test documents, with the cuts held fixed.
4. Run the review's hard negatives and positive holdouts with the same cuts. A prompt fires
   when the trigger fires on any of its tokens but the first. Each share has a 95% Wilson
   interval. An operating point where the pole's cut is 0 or less is marked unreachable.

    O=$(mktemp -d)
    uv run python scripts/trigger_precision.py run \\
        --record wiki/experiments/Qwen--Qwen2.5-0.5B/L6/N4837-positive/20261028T140732Z.json \\
        --train exchange/probe-comparison/feminine.pile.jsonl \\
        --test exchange/probe-comparison/feminine.fineweb.jsonl \\
        --out "$O/qwen-L6-N4837.json"
    uv run python scripts/trigger_precision.py report "$O"/*.json \\
        --out docs/analyses/trigger-precision.jsonl
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import click

# The recalls (besides the pole's own at the protocol's line) at which triggers are compared.
RECALLS = (0.5, 0.8)
RESAMPLES = 1000
Z95 = 1.959963984540054
TRIGGERS = (
    "pole",
    "hidden logistic",
    "hidden mass-mean",
    "residual logistic",
    "residual mass-mean",
)


def matched_cut(positives: list[float], recall: float) -> float:
    """The highest cut at which at least ``recall`` of ``positives`` reach the cut.

    Args:
        positives: The trigger's scores on the positive tokens.
        recall: The share of the positives that must fire (score ≥ cut).

    Returns:
        The cut.

    Examples:
        >>> matched_cut([4.0, 3.0, 2.0, 1.0], 0.5)
        3.0
        >>> matched_cut([4.0, 3.0, 2.0, 1.0], 0.6)
        2.0
    """
    ordered = sorted(positives, reverse=True)
    need = max(1, math.ceil(recall * len(ordered) - 1e-9))
    return ordered[need - 1]


def wilson(hits: int, n: int) -> tuple[float, float]:
    """The 95% Wilson interval of ``hits`` out of ``n``; it has width at 0 and at ``n``.

    Args:
        hits: The count of successes.
        n: The count of trials.

    Returns:
        ``(low, high)``; ``(0.0, 1.0)`` when ``n`` is 0.

    Examples:
        >>> [round(v, 3) for v in wilson(0, 10)]
        [0.0, 0.278]
        >>> [round(v, 3) for v in wilson(5, 10)]
        [0.237, 0.763]
    """
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    centre = (p + Z95**2 / (2 * n)) / (1 + Z95**2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n * n)) / (1 + Z95**2 / n)
    low = 0.0 if hits == 0 else max(0.0, centre - half)
    return low, 1.0 if hits == n else min(1.0, centre + half)


def per_document(fires: list[bool], labels: list[bool], documents: list[int]) -> dict:
    """Each document's counts: ``{doc: [false fires, negatives, true fires, positives]}``.

    Args:
        fires: Whether the trigger fires on each token.
        labels: Whether the rule marks each token positive.
        documents: Each token's document.

    Examples:
        >>> per_document([True, False, True], [False, False, True], [0, 0, 1])
        {0: [1, 2, 0, 0], 1: [0, 0, 1, 1]}
    """
    out: dict[int, list[int]] = {}
    for fire, label, doc in zip(fires, labels, documents, strict=True):
        row = out.setdefault(doc, [0, 0, 0, 0])
        row[2 * int(label)] += int(fire)
        row[2 * int(label) + 1] += 1
    return out


def rates(counts: dict, resamples: int, seed: int) -> dict:
    """The false-fire rate and recall, with 95% intervals over resampled documents.

    Args:
        counts: :func:`per_document`'s counts.
        resamples: How many bootstrap resamples of the documents.
        seed: The resampling seed.

    Returns:
        ``false_fire_rate``, ``recall``, the counts, and the two intervals.

    Examples:
        >>> r = rates({0: [1, 10, 1, 1], 1: [0, 10, 1, 1]}, resamples=200, seed=0)
        >>> (r["false_fires"], r["negatives"], r["false_fire_rate"], r["recall"])
        (1, 20, 0.05, 1.0)
    """
    total = [sum(c[i] for c in counts.values()) for i in range(4)]
    docs = list(counts)
    rng = random.Random(seed)
    # Resample whole documents, because tokens of one document are not independent.
    fpr, rec = [], []
    for _ in range(resamples):
        draw = [counts[rng.choice(docs)] for _ in docs]
        s = [sum(c[i] for c in draw) for i in range(4)]
        if s[1]:
            fpr.append(s[0] / s[1])
        if s[3]:
            rec.append(s[2] / s[3])
    return {
        "false_fires": total[0],
        "negatives": total[1],
        "true_fires": total[2],
        "positives": total[3],
        "false_fire_rate": total[0] / total[1] if total[1] else None,
        "false_fire_rate_interval": _percentiles(fpr),
        "recall": total[2] / total[3] if total[3] else None,
        "recall_interval": _percentiles(rec),
    }


def _percentiles(values: list[float]) -> list[float] | None:
    """The 2.5th and 97.5th percentiles of ``values``, or None when there are none.

    Args:
        values: The resampled statistic.

    Examples:
        >>> _percentiles([float(i) for i in range(101)])
        [2.0, 98.0]
    """
    if not values:
        return None
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]  # noqa: E731
    return [pick(0.025), pick(0.975)]


def prompt_fires(peaks: list[float], cut: float) -> dict:
    """How many prompts fire (peak ≥ cut), with the share's Wilson interval.

    Args:
        peaks: Each prompt's highest score over its tokens.
        cut: The trigger's cut.

    Examples:
        >>> prompt_fires([0.1, 2.0, 3.0], 1.0)["fired"]
        2
    """
    fired = sum(p >= cut for p in peaks)
    return {"fired": fired, "prompts": len(peaks), "interval": list(wilson(fired, len(peaks)))}


def operating_points(
    scores: dict[str, list[float]],
    labels: list[bool],
    documents: list[int],
    review_peaks: dict[str, dict[str, list[float]]],
    line: float,
    seed: int,
    resamples: int = RESAMPLES,
) -> list[dict]:
    """Each operating point's cuts, false fires on the corpus and fires on the review prompts.

    The pole's cut is the line, or the cut that gives it each of :data:`RECALLS`. Each
    probe's cut gives it the pole's recall on the positives.

    Args:
        scores: Each trigger's score on each test token; the pole is ``"pole"``.
        labels: Whether the rule marks each test token positive.
        documents: Each test token's document.
        review_peaks: For each kind of review prompt, each trigger's peak on each prompt.
        line: The protocol's line for the pole.
        seed: The resampling seed.
        resamples: How many bootstrap resamples of the documents.

    Examples:
        >>> s = {"pole": [2.5, 2.0, 1.0, 3.0], "probe": [0.0, 1.0, 0.0, 9.0]}
        >>> rows = operating_points(s, [False, True, False, True], [0, 0, 1, 1],
        ...                         {"hard_negative": {"pole": [1.5], "probe": [0.5]}},
        ...                         line=2.5, seed=0, resamples=10)
        >>> [(r["point"], r["reachable"], r["triggers"]["probe"]["cut"]) for r in rows]
        [('line', True, 9.0), ('recall 0.5', True, 9.0), ('recall 0.8', True, 1.0)]
        >>> rows[2]["triggers"]["pole"]["false_fires"], rows[2]["triggers"]["probe"]["false_fires"]
        (1, 0)
    """
    positives = {t: [s for s, y in zip(v, labels, strict=True) if y] for t, v in scores.items()}
    recall_at_line = sum(s >= line for s in positives["pole"]) / len(positives["pole"])
    points = [("line", recall_at_line, line)]
    points += [(f"recall {r}", r, matched_cut(positives["pole"], r)) for r in RECALLS]
    rows = []
    for name, recall, pole_cut in points:
        # At a cut of 0 or less the pole reaches the recall only by firing on every token.
        row = {"point": name, "target_recall": recall, "reachable": pole_cut > 0, "triggers": {}}
        for t, values in scores.items():
            cut = pole_cut if t == "pole" else matched_cut(positives[t], recall)
            fires = [s >= cut for s in values]
            row["triggers"][t] = {
                "cut": cut,
                **rates(per_document(fires, labels, documents), resamples, seed),
                **{k: prompt_fires(peaks[t], cut) for k, peaks in review_peaks.items()},
            }
        rows.append(row)
    return rows


class _Scorer:
    """Every trigger's score on token sequences: the pole and the four fitted probes."""

    def __init__(self, runner, layer: int, neuron: int, pole: str, probes: dict) -> None:
        """Hold the model and the fitted probes.

        Args:
            runner: The model.
            layer: The pole's layer.
            neuron: The pole's neuron.
            pole: The pole's sign.
            probes: ``{"hidden": (w, b, d), "residual": (w, b, d)}`` from ``fit_probes``.
        """
        self.runner, self.layer, self.neuron, self.pole = runner, layer, neuron, pole
        self.probes = probes

    def __call__(self, ids_list: list[list[int]]) -> list[dict]:
        """Each sequence's scores: one tensor per trigger, one value per token.

        Args:
            ids_list: Token ids of each sequence.
        """
        import torch

        from openinterpretability.harness.hooks import pole_strength
        from openinterpretability.harness.probing import _run_to

        pad = self.runner.tokenizer.pad_token_id or 0
        width = max(len(i) for i in ids_list)
        ids = torch.tensor([i + [pad] * (width - len(i)) for i in ids_list])
        mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i in ids_list])
        seen = _run_to(self.runner, self.layer, ids, mask)
        scored = {"pole": pole_strength(seen["hidden"][..., self.neuron], self.pole)}
        for site, (w, b, d) in self.probes.items():
            scored[f"{site} logistic"] = seen[site] @ w + b
            scored[f"{site} mass-mean"] = seen[site] @ d
        return [{k: v[r, : len(i)] for k, v in scored.items()} for r, i in enumerate(ids_list)]


def _say(t0: float, msg: str) -> None:
    """Log one stage to stderr, with the seconds since ``t0``.

    Args:
        t0: The start, from ``time.monotonic()``.
        msg: What the stage did.
    """
    print(f"[{time.monotonic() - t0:.0f}s] {msg}", file=sys.stderr, flush=True)


def _score_corpus(scorer: _Scorer, wins, t0: float, batch: int = 16):
    """Every trigger's score on every token of ``wins`` but each window's first.

    Args:
        scorer: The triggers.
        wins: The labelled test windows.
        t0: The run's start, for the log.
        batch: Windows per forward pass.

    Returns:
        ``(scores, labels, documents)``, one entry per kept token.
    """
    scores = {t: [] for t in TRIGGERS}
    labels, documents = [], []
    started = time.monotonic()
    for start in range(0, len(wins), batch):
        chunk = wins[start : start + batch]
        for win, s in zip(chunk, scorer([w.ids for w in chunk]), strict=True):
            for t in TRIGGERS:
                scores[t] += s[t][1:].tolist()  # drop the window's first token
            labels += win.labels[1:]
            documents += [win.document] * (len(win.ids) - 1)
        done = min(start + batch, len(wins))
        if done % (batch * 10) == 0 or done == len(wins):
            eta = (time.monotonic() - started) / done * (len(wins) - done)
            _say(t0, f"{done}/{len(wins)} test windows, ETA {eta:.0f}s")
    return scores, labels, documents


def _review_peaks(scorer: _Scorer, tests) -> tuple[dict, list[float]]:
    """Each trigger's peak on each hard negative and positive holdout of the review.

    Each prompt's first token is dropped, as on the corpus. It is the attention sink: the
    residual stream there is far larger than at any other position.

    Args:
        scorer: The triggers.
        tests: The record's adversarial test results.

    Returns:
        ``(peaks, pole peaks on the hard negatives read on every token, as the review reads them)``.
    """
    from openinterpretability.harness.probing import label_tokens

    peaks, all_tokens = {}, []
    for kind in ("hard_negative", "positive_holdout"):
        prompts = [t.prompt for t in tests if t.kind == kind]
        per = scorer([label_tokens(scorer.runner.tokenizer, p, [])[0] for p in prompts])
        peaks[kind] = {t: [float(s[t][1:].max()) for s in per] for t in TRIGGERS}
        if kind == "hard_negative":
            all_tokens = [float(s["pole"].max()) for s in per]
    return peaks, all_tokens


@click.group()
def main() -> None:
    """Compare a VERIFIED pole with linear probes for its concept, as a trigger."""


@main.command()
@click.option("--record", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--train", "train_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--test", "test_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--window-tokens", default=128, show_default=True)
@click.option("--max-positive", default=2000, show_default=True)
@click.option("--max-negative", default=8000, show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--out", required=True, type=click.Path(path_type=Path))
def run(  # long-function: one linear pipeline; each stage is a helper above
    record, train_path, test_path, window_tokens, max_positive, max_negative, seed, device, out
):
    """Score one record's pole and probes as triggers, and write the report JSON.

    \f
    Args:
        record: The VERIFIED ``AuditRecord`` JSON.
        train_path: The labelled training source.
        test_path: The labelled test source.
        window_tokens: Window length, as a scan cuts it.
        max_positive: Training positives to fit on.
        max_negative: Training negatives to fit on.
        seed: Sampling and resampling seed.
        device: Device to load the model on.
        out: Report path.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import ACTIVATION_THRESHOLD, AuditRecord
    from openinterpretability.harness.probing import (
        DEFAULT_L2,
        choose_tokens,
        collect,
        fit_probes,
        read_labels,
        windows,
    )

    # Load the record and the model, then fit the probes on the training source.
    t0 = time.monotonic()
    rec = AuditRecord.model_validate_json(record.read_text())
    sub, ident = rec.submission, rec.submission.identifier
    revision = sub.provenance.model_revision if sub.provenance else None
    runner = _load_runner(ident.model_name, device, "auto", revision)
    train_wins = windows(runner.tokenizer, read_labels(train_path), window_tokens)
    test_wins = windows(runner.tokenizer, read_labels(test_path), window_tokens)
    _say(t0, f"{ident.slug} on {runner.device}: {len(train_wins)} training windows")
    keep = choose_tokens(train_wins, max_positive, max_negative, seed)
    train = collect(runner, train_wins, keep, ident.layer)
    fitted = {
        "hidden": fit_probes(train.hidden, train.labels, DEFAULT_L2),
        "residual": fit_probes(train.residual, train.labels, DEFAULT_L2),
    }
    scorer = _Scorer(runner, ident.layer, ident.neuron_idx, ident.pole, fitted)
    _say(t0, f"fitted on {len(train.labels)} tokens; scoring every test token")
    scores, labels, documents = _score_corpus(scorer, test_wins, t0)
    tests = rec.verdict.adversarial_test_results
    peaks, all_token_pole = _review_peaks(scorer, tests)
    _say(t0, "scored the review prompts; counting fires and resampling")
    # The pole's line is the protocol's: 0.25 of its recorded scale.
    line = ACTIVATION_THRESHOLD * sub.max_activation
    operating = operating_points(scores, labels, documents, peaks, line, seed)
    report = {
        "slug": ident.slug,
        "record": str(record),
        "explanation": sub.natural_language_explanation,
        "train_source": train_path.name,
        "test_source": test_path.name,
        "window_tokens": window_tokens,
        "seed": seed,
        "train_positive": int(train.labels.sum()),
        "train_negative": int((~train.labels).sum()),
        "test_tokens": len(labels),
        "test_positive": sum(labels),
        "test_documents": len(set(documents)),
        "line": line,
        "hard_negative_peaks": peaks["hard_negative"],
        "positive_holdout_peaks": peaks["positive_holdout"],
        "recorded_hard_negative_activations": [
            t.activation for t in tests if t.kind == "hard_negative"
        ],
        "hard_negative_pole_peaks_all_tokens": all_token_pole,
        "operating_points": operating,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    for row in operating:
        cells = ", ".join(
            f"{t} {v['false_fire_rate']:.5f} (hn {v['hard_negative']['fired']}/"
            f"{v['hard_negative']['prompts']})"
            for t, v in row["triggers"].items()
        )
        click.echo(f"{ident.slug} {row['point']} (recall {row['target_recall']:.3f}): {cells}")


@main.command()
@click.argument("reports", nargs=-1, type=click.Path(exists=True, path_type=Path))
@click.option("--out", required=True, type=click.Path(path_type=Path))
def report(reports, out):
    """Gather run reports into JSON lines, one row per pole, in slug order.

    \f
    Args:
        reports: The report JSON files.
        out: The JSON lines file to write.
    """
    rows = sorted((json.loads(p.read_text()) for p in reports), key=lambda r: r["slug"])
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"{len(rows)} rows → {out}")


if __name__ == "__main__":
    main()
