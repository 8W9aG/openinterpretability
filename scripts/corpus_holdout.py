"""Do VERIFIED explanations hold on another genre of text? (issue #3206, Bolukbasi et al., 2021).

The registry scores an explanation on held-out windows from the scan's own corpus. An
explanation can fit that corpus and fail on another genre. This scores a sample of
VERIFIED explanations on source code, and compares the result with their scores at home.

* ``sample`` draws VERIFIED records from the #4102 rescore pilot. Those records have home
  scores from one judge (Claude Haiku 5.5), two seeds, and the window settings used here.
* ``emit`` writes one judge task per record (``score --emit-task``) on the other corpus,
  under ``exchange/corpus-holdout/``. The activation threshold is the record's own.
* One ``explanation-judge`` subagent answers each prompt (outside this script).
* ``collect`` scores the answered tasks and writes one row per record.
* ``report`` writes the JSON. It reads only files in git: the sample, the rows and the
  pilot's rows.

    uv run python scripts/corpus_holdout.py sample
    uv run python scripts/corpus_holdout.py emit --corpus exchange/corpus-holdout/github-code.jsonl
    uv run python scripts/corpus_holdout.py collect --judge claude-haiku-5-5
    uv run python scripts/corpus_holdout.py report

Each of ``emit``, ``collect`` and ``report`` takes ``--genre code|maths|mixed`` (#8574).
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent))
from rescore_pilot import KINDS, MAX_WINDOWS, PER_QUANTILE, quotas, summarise  # noqa: E402
from score_backfill import CLI, seed_of, sha256  # noqa: E402

WORK = Path("exchange/corpus-holdout")
PILOT_SAMPLE = Path("docs/analyses/rescore-pilot-sample.jsonl")
PILOT_ROWS = Path("docs/analyses/rescore-pilot.jsonl")
SAMPLE = Path("docs/analyses/corpus-holdout-sample.jsonl")
ROWS = Path("docs/analyses/corpus-holdout.jsonl")
REPORT = Path("docs/analyses/corpus-holdout.json")
GENRES = ("code", "maths", "mixed")  # "code" keeps the files of #3206
SIZE = 30
BOOTSTRAP = 2000
CHANCE_BAND = 0.55  # a balanced accuracy at or below this is near chance (0.5)


def read_jsonl(path: Path) -> list[dict]:
    """One dict per non-blank line of ``path``.

    Args:
        path: A JSON Lines file.
    """
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def home_scores(pilot_rows: list[dict]) -> dict[str, dict[str, list[float]]]:
    """Each record's pilot scores, by kind, one per answered seed in seed order.

    Args:
        pilot_rows: The rescore pilot's rows, one per record and seed.
    """
    out: dict[str, dict[str, list[float]]] = {}
    for row in sorted(pilot_rows, key=lambda r: r["seed"]):
        for kind in KINDS:
            if row[kind] is not None:
                out.setdefault(row["record"], {}).setdefault(kind, []).append(row[kind])
    return out


def draw(pilot: list[dict], home: dict, size: int = SIZE, seed: int = 0) -> list[dict]:
    """``size`` VERIFIED pilot records with two detection seeds, split over models.

    Args:
        pilot: The rescore pilot's sample, one row per record.
        home: The home scores, from :func:`home_scores`.
        size: How many records to draw.
        seed: The seed of the draw.
    """
    pool = [r for r in pilot if r["status"] == "VERIFIED"
            and len(home.get(r["record"], {}).get("detection", [])) == 2]  # fmt: skip
    rng, out = random.Random(seed), []
    for model, n in sorted(quotas(pool, size).items()):
        out += rng.sample([r for r in pool if r["model"] == model], n)
    return out


def bootstrap_mean(xs: list[float], seed: int = 0) -> dict:
    """The mean of ``xs`` with a 95% bootstrap interval.

    Args:
        xs: The values. There must be at least one.
        seed: The seed of the resampling.
    """
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(BOOTSTRAP))
    return {"mean": sum(xs) / len(xs), "ci": [means[int(0.025 * BOOTSTRAP)],
                                             means[int(0.975 * BOOTSTRAP) - 1]]}  # fmt: skip


def kind_report(sample: list[dict], rows: dict[str, dict], home: dict, kind: str) -> dict:
    """Home against the other corpus for one kind, over records scored on both.

    Args:
        sample: The sampled records.
        rows: The rows on the other corpus, by record path.
        home: The home scores, from :func:`home_scores`.
        kind: ``detection`` or ``fuzzing``.
    """
    paired, noise = [], []
    for row in sample:
        seeds = home.get(row["record"], {}).get(kind, [])
        found = rows.get(row["record"], {})
        # With no active window the judge sees only inactive texts, so the score has no
        # true-positive rate and is not a balanced accuracy. Leave the record out.
        away = found.get(kind) if found.get("active_windows") else None
        if len(seeds) == 2:
            noise.append(abs(seeds[0] - seeds[1]))
        if seeds and away is not None:
            paired.append((sum(seeds) / len(seeds), away))
    if not paired:
        return {"records": 0}
    # One seed's SD is sigma. Two seeds' difference has variance 2 sigma^2. The mean of
    # two seeds minus one new seed has variance 1.5 sigma^2. The floor is 2 SD of that.
    seed_sd = (sum(d * d for d in noise) / len(noise) / 2) ** 0.5 if noise else None
    floor = 2 * 1.5**0.5 * seed_sd if seed_sd is not None else None
    diffs = [away - at_home for at_home, away in paired]
    return {
        "records": len(paired),
        "home": bootstrap_mean([h for h, _ in paired]),
        "away": bootstrap_mean([a for _, a in paired]),
        "away_minus_home": bootstrap_mean(diffs),
        "seed_sd": seed_sd,
        "drop_floor": floor,
        "dropped_beyond_noise": sum(d < -floor for d in diffs) if floor is not None else None,
        "rose_beyond_noise": sum(d > floor for d in diffs) if floor is not None else None,
        "home_near_chance": sum(h <= CHANCE_BAND for h, _ in paired),
        "away_near_chance": sum(a <= CHANCE_BAND for _, a in paired),
    }  # fmt: skip


def genre_files(genre: str) -> tuple[Path, Path, Path]:
    """The work folder, the rows file and the report of one genre.

    The code genre keeps the paths of the first run (#3206). Another genre adds its name.

    Args:
        genre: One of :data:`GENRES`.
    """
    if genre == "code":
        return WORK, ROWS, REPORT
    return WORK / genre, ROWS.with_name(f"corpus-holdout-{genre}.jsonl"), REPORT.with_name(
        f"corpus-holdout-{genre}.json")  # fmt: skip


def task_dir(record: str, genre: str = "code") -> Path:
    """``exchange/corpus-holdout/[<genre>/]<pole slug>/<experiment id>/``.

    Args:
        record: The record's path, under ``wiki/experiments/``.
        genre: One of :data:`GENRES`.
    """
    path = Path(record)
    return genre_files(genre)[0] / path.relative_to("wiki/experiments").parent / path.stem


genre_option = click.option("--genre", type=click.Choice(GENRES), default="code",
                            show_default=True, help="The genre of the other corpus.")  # fmt: skip


@click.group()
def main() -> None:
    """Score VERIFIED explanations on another genre of text."""


@main.command()
def sample() -> None:
    """Draw the records and save the list."""
    home = home_scores(read_jsonl(PILOT_ROWS))
    chosen = draw(read_jsonl(PILOT_SAMPLE), home)
    SAMPLE.write_text("".join(json.dumps(r) + "\n" for r in chosen))
    click.echo(f"{len(chosen)} records written to {SAMPLE}")


@main.command()
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
@genre_option
def emit(corpus: Path, genre: str) -> None:
    """Write each sampled record's task on ``corpus``, skipping those already written.

    Args:
        corpus: The other corpus, as JSON Lines.
        genre: The corpus's genre.
    """
    chosen = read_jsonl(SAMPLE)
    for n, row in enumerate(chosen, 1):
        out = task_dir(row["record"], genre)
        if (out / "score.task.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        args = ["score", "--audit-file", row["record"], "--corpus", str(corpus),
                "--seed", str(seed_of(row["record"])), "--device", "auto",
                "--per-quantile", str(PER_QUANTILE), "--max-windows", str(MAX_WINDOWS),
                "--embedding-model", "", "--emit-task", str(out / "score.task.json")]  # fmt: skip
        done = subprocess.run([*CLI, *args], capture_output=True, text=True)
        status = "ok" if done.returncode == 0 else f"failed: {done.stderr.strip()[-200:]}"
        click.echo(f"{n}/{len(chosen)} {row['record']}: {status}", err=True)


@main.command()
@click.option("--judge", required=True, help="The model that answered, e.g. claude-haiku-5-5.")
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
@genre_option
def collect(judge: str, corpus: Path, genre: str) -> None:
    """Score every answered task, and write one row per record.

    Args:
        judge: The model that answered the prompts.
        corpus: The other corpus, as JSON Lines. Each row records its SHA-256.
        genre: The corpus's genre.
    """
    rows = []
    for row in read_jsonl(SAMPLE):
        out = task_dir(row["record"], genre)
        task = out / "score.task.json"
        if not task.exists():
            continue
        # A pole with too few active windows has no fuzzing prompt, so no answer is due.
        answers = [out / f"score.{kind}.json" for kind in KINDS
                   if (out / f"score.{kind}.prompt.md").exists()]  # fmt: skip
        scores = out / "scores.json"
        if answers and all(a.exists() for a in answers) and not scores.exists():
            args = ["score", "--task", str(task), "--judge-model", f"external/{judge}",
                    "--embedding-model", "", "--out", str(scores)]  # fmt: skip
            done = subprocess.run([*CLI, *args], capture_output=True, text=True)
            if done.returncode != 0:
                click.echo(f"failed {out}: {done.stderr.strip()[-200:]}", err=True)
        found = json.loads(scores.read_text()) if scores.exists() else None
        rows.append({**{key: row[key] for key in ("record", "slug", "model")},
                     "corpus_sha256": sha256(corpus), **summarise(found, task)})  # fmt: skip
    rows_file = genre_files(genre)[1]
    rows_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    click.echo(f"Wrote {len(rows)} rows to {rows_file}", err=True)


@main.command()
@genre_option
def report(genre: str) -> None:
    """Compare each record's score on the other corpus with its score at home.

    Args:
        genre: The genre of the other corpus.
    """
    _, rows_file, report_file = genre_files(genre)
    sample_rows = read_jsonl(SAMPLE)
    rows = {r["record"]: r for r in read_jsonl(rows_file)}
    home = home_scores(read_jsonl(PILOT_ROWS))
    result = {
        "sample": len(sample_rows), "rows": len(rows),
        "corpus_sha256": sorted({r["corpus_sha256"] for r in rows.values()}),
        "no_active_windows": sum(not r["active_windows"] for r in rows.values()),
        "active_windows": sorted(r["active_windows"] or 0 for r in rows.values()),
        **{kind: kind_report(sample_rows, rows, home, kind) for kind in KINDS},
    }  # fmt: skip
    report_file.write_text(json.dumps(result, indent=1) + "\n")
    for kind in KINDS:
        k = result[kind]
        if k["records"]:
            click.echo(f"{kind}: {k['records']} records, home {k['home']['mean']:.3f}, "
                       f"away {k['away']['mean']:.3f}, diff {k['away_minus_home']}")  # fmt: skip


if __name__ == "__main__":
    main()
