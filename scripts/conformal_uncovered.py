"""A conformal line from only the windows that the explanation does not cover (#6552).

``papers/conformal-line/`` calibrates each pole's line on every corpus window. A window that
the explanation covers is one where the pole is meant to fire, so it can raise the line. This
script measures how far the line moves when those windows are left out, on a sample of poles.

It has two steps, because a judge subagent labels the windows between them::

    uv run python scripts/conformal_uncovered.py emit --out exchange/conformal-uncovered
    # answer each *.prompt.md with the explanation-judge subagent
    uv run python scripts/conformal_uncovered.py read --out exchange/conformal-uncovered \\
        --judge-model claude-haiku-5-5 --rows papers/conformal-line/uncovered.jsonl

``emit`` draws :data:`PER_MODEL` poles of each model from the paper's ``results.jsonl``. It
cuts and splits the windows as ``conformal_line.py`` does, and reads each pole's peaks on all
its calibration and held-out windows. It writes a detection prompt for each
:data:`CHUNK` of the first :data:`LABELLED` calibration windows, and the peaks to
``state.json``. ``read`` reads the judge's answers and writes one row for each pole. A row keeps the
0-based numbers of the labelled windows that the judge marked, in ``covered_windows``.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_SPEC = importlib.util.spec_from_file_location(
    "conformal_line", Path(__file__).with_name("conformal_line.py")
)
cl = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cl)

PER_MODEL = 5  # poles drawn from each model
LABELLED = 200  # calibration windows that the judge labels for each pole
CHUNK = 100  # windows in one judge prompt
PAPER_DAY = "20261125"  # the paper's records are older than this day (2026-11-24 run)


def sample_slugs(rows: list[dict], per_model: int = PER_MODEL, seed: int = cl.SEED) -> list[str]:
    """A seeded draw of ``per_model`` pole slugs from each model's rows.

    Args:
        rows: The paper's ``results.jsonl`` rows.
        per_model: How many poles to draw from each model.
        seed: The draw's seed.

    Returns:
        The drawn slugs, sorted.

    Examples:
        >>> rows = [{"table": "pole", "model": m, "slug": f"{m}/{i}"} for m in "ab"
        ...         for i in range(4)]
        >>> picked = sample_slugs(rows + [{"table": "model"}], per_model=2)
        >>> len(picked), sorted({s[0] for s in picked})
        (4, ['a', 'b'])
    """
    by_model: dict[str, list[str]] = {}
    for row in rows:
        if row["table"] == "pole":
            by_model.setdefault(row["model"], []).append(row["slug"])
    rng = random.Random(seed)
    picked = []
    for model in sorted(by_model):
        picked += rng.sample(sorted(by_model[model]), min(per_model, len(by_model[model])))
    return sorted(picked)


def paper_record(wiki_dir: Path, slug: str, before: str = PAPER_DAY) -> Path:
    """The newest record of ``slug`` older than ``before``: the one the paper read.

    Args:
        wiki_dir: The wiki folder.
        slug: The pole's slug, for example ``EleutherAI--pythia-70m/L0/N1-positive``.
        before: A day as ``YYYYMMDD``. Record names start with their time.

    Returns:
        The record's path.

    Raises:
        FileNotFoundError: When the pole has no record before that day.
    """
    paths = [p for p in sorted((wiki_dir / "experiments" / slug).glob("*.json"))
             if p.name < before]  # fmt: skip
    if not paths:
        raise FileNotFoundError(f"{slug}: no record before {before}")
    return paths[-1]


def covered(numbers: list[int], count: int) -> list[bool]:
    """Which windows the judge says the explanation covers, from its 1-based numbers.

    Args:
        numbers: The judge's ``active`` list.
        count: How many windows the prompt held.

    Returns:
        One flag for each window.

    Raises:
        ValueError: When a number is outside ``1..count``.

    Examples:
        >>> covered([1, 3], 3)
        [True, False, True]
    """
    from openinterpretability.agents.judge import answered

    return answered(numbers, count, "detection")


def compare(record: dict, cal: list[float], held: list[float], flags: list[bool]) -> dict:
    """One pole's row: the line from all labelled windows and from the uncovered ones.

    Args:
        record: The pole's record.
        cal: Its peaks on the labelled calibration windows.
        held: Its peaks on the held-out windows.
        flags: For each labelled window, whether the explanation covers it.

    Returns:
        For each α in ``ALPHAS``, both lines with their held-out coverage and the probe
        gates, under ``all`` and ``uncovered``. Also how many windows are covered, and
        how many of those are above the ``all`` line.
    """
    uncovered = [p for p, f in zip(cal, flags, strict=True) if not f]
    row = {"labelled": len(cal), "covered": sum(flags)}
    for alpha in cl.ALPHAS:
        both = {}
        for name, peaks in (("all", cal), ("uncovered", uncovered)):
            line = cl.conformal_line(peaks, alpha)
            both[name] = cl.probe_rates(record, line) | {
                "line": line,
                "cover": sum(p < line for p in held) / len(held),
            }
        both["covered_above"] = sum(
            f and p >= both["all"]["line"] for p, f in zip(cal, flags, strict=True)
        )
        row[f"a{alpha}"] = both
    return row


def _prompt_name(slug: str, chunk: int) -> str:
    """The prompt's file stem for one chunk of one pole.

    Args:
        slug: The pole's slug.
        chunk: The chunk's number, from 0.

    Returns:
        The stem, with no folder.

    Examples:
        >>> _prompt_name("EleutherAI--pythia-70m/L0/N1-positive", 1)
        'EleutherAI--pythia-70m__L0__N1-positive.1'
    """
    return f"{slug.replace('/', '__')}.{chunk}"


def _write_prompts(out: Path, slug: str, explanation: str, windows: list[str]) -> None:
    """Write one detection prompt for each :data:`CHUNK` of the first :data:`LABELLED` windows.

    Args:
        out: The folder for the prompts.
        slug: The pole's slug.
        explanation: The pole's explanation.
        windows: Its calibration windows, in the order that ``state.json`` keeps their peaks.
    """
    from openinterpretability.agents.judge import DetectionAnswer, ExplanationJudge, TaskWindow

    for chunk, start in enumerate(range(0, LABELLED, CHUNK)):
        texts = [TaskWindow(text=t, tokens=[t]) for t in windows[start : start + CHUNK]]
        stem = out / _prompt_name(slug, chunk)  # a suffix of its own: with_suffix drops ".0"
        prompt = ExplanationJudge.detection_prompt(explanation, texts)
        Path(f"{stem}.prompt.md").write_text(
            ExplanationJudge.render_prompt(DetectionAnswer, prompt, f"{stem}.json")
        )


@click.group()
def main():  # pragma: no cover - a click group
    """A conformal line from the windows the explanation doesn't cover (#6552)."""


@main.command()
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("wiki"))
@click.option(
    "--corpus", type=click.Path(dir_okay=False, path_type=Path), default=Path("corpus.jsonl")
)
@click.option(
    "--results",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("papers/conformal-line/results.jsonl"),
)
@click.option("--device", default="auto", show_default=True)
@click.option("--model", "models", multiple=True, help="Only these model slugs; keep the rest.")
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), required=True)
def emit(wiki_dir, corpus, results, device, models, out):  # pragma: no cover - loads models
    """Measure the sample's peaks and write the judge prompts.

    Args:
        wiki_dir: The wiki folder.
        corpus: The JSONL corpus that the windows come from.
        results: The paper's rows, which name the poles.
        device: Where each model runs.
        models: Only these model slugs. The other poles in ``state.json`` stay.
        out: The folder for the prompts and ``state.json``.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.explanation_scores import cut_windows

    rows = [json.loads(line) for line in results.read_text().splitlines()]
    paper = {r["slug"]: r for r in rows if r["table"] == "pole"}
    docs = [json.loads(line)["text"] for line in corpus.read_text().splitlines()]
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / "state.json"
    state = json.loads(state_file.read_text()) if models and state_file.exists() else []
    state = [p for p in state if p["slug"].split("/")[0] not in models]
    slugs = sample_slugs(rows)
    for model_slug in sorted({s.split("/")[0] for s in slugs}):
        if models and model_slug not in models:
            continue
        picked = [s for s in slugs if s.startswith(model_slug + "/")]
        paths = [paper_record(wiki_dir, s) for s in picked]
        records = [json.loads(p.read_text()) for p in paths]
        model = records[0]["submission"]["identifier"]["model_name"]
        click.echo(f"{model}: {picked}", err=True)
        runner = _load_runner(model, device, "float32", None)
        windows = cut_windows(runner, docs, cl.WINDOW_TOKENS)[: cl.WINDOWS * 4]
        cal, held = cl.split(windows)
        cal, held = cal[: cl.WINDOWS // 2], held[: cl.WINDOWS // 2]
        peaks_cal = cl.window_peaks(runner, cal, records)
        peaks_held = cl.window_peaks(runner, held, records)
        for slug, path, record, pc, ph in zip(
            picked, paths, records, peaks_cal, peaks_held, strict=True
        ):
            _write_prompts(out, slug, record["submission"]["natural_language_explanation"], cal)
            state.append({"slug": slug, "record": str(path), "cal": pc, "held": ph,
                          "paper_line": paper[slug]["a0.05"]["line"],
                          "line_1000": cl.conformal_line(pc, 0.05)})  # fmt: skip
        state_file.write_text(json.dumps(sorted(state, key=lambda p: p["slug"])))
    click.echo(f"{len(state)} poles, {len(state) * LABELLED // CHUNK} prompts → {out}")


@main.command()
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--judge-model", required=True, help="The model ID that the judges reported.")
@click.option("--rows", type=click.Path(dir_okay=False, path_type=Path), required=True)
def read(out, judge_model, rows):  # pragma: no cover - reads the judges' files
    """Read the judges' answers and write a row for each pole.

    Args:
        out: The folder that ``emit`` wrote.
        judge_model: The judges' model ID, written in each row.
        rows: The JSONL file for the rows.
    """
    state = json.loads((out / "state.json").read_text())
    lines = []
    for pole in state:
        flags: list[bool] = []
        for chunk in range(LABELLED // CHUNK):
            answer = json.loads((out / f"{_prompt_name(pole['slug'], chunk)}.json").read_text())
            flags += covered(answer["active"], CHUNK)
        record = json.loads(Path(pole["record"]).read_text())
        row = compare(record, pole["cal"][:LABELLED], pole["held"], flags)
        lines.append({"slug": pole["slug"], "record": pole["record"], "judge": judge_model,
                      "paper_line": pole["paper_line"], "line_1000": pole["line_1000"],
                      "own_line": cl.record_line(record),
                      "covered_windows": [i for i, f in enumerate(flags) if f]} | row)  # fmt: skip
    rows.write_text("".join(json.dumps(r) + "\n" for r in lines))
    click.echo(f"wrote {len(lines)} rows → {rows}")


if __name__ == "__main__":
    main()
