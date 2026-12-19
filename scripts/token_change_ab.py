"""Run and read the #7334 A/B of the proposer's TokenChange evidence.

Each unit is scanned once with ``audit --token-change``. That gives two proposer prompts
that differ only in the TokenChange paragraph:

- *on*: the prompt as ``audit`` writes it.
- *off*: the same prompt with the TokenChange paragraph cut out.

Each arm then runs the steps of a draw with no driving session. The proposer and the
reviewer answer in ``open-interpretability ask`` sessions. The reviewer gets one token
check, and the judge scores the explanation. There is no mock review in either arm. Each
record goes to the arm's folder only (``review --wiki-dir ''``), so none is in the
registry. ``summarise`` reads the records and writes one JSON summary. Reported, not gated.

Usage:
    uv run python scripts/token_change_ab.py run --root <scratch folder> \\
        --corpus exchange/weekly/EleutherAI--pythia-70m-2026-W51.jsonl
    uv run python scripts/token_change_ab.py summarise --root <scratch folder> \\
        --out docs/analyses/token-change-ab.json
"""

from __future__ import annotations

import json
import math
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click

ARMS = ("on", "off")
MODEL = "EleutherAI/pythia-70m"
SEED = 7334  # the issue's number
UNITS = 10
# The arm row's numbers whose paired difference (on minus off) the summary reports.
METRICS = (
    "specificity",
    "sensitivity",
    "detection",
    "fuzzing",
    "token_change_cited",
    "token_change_new",
)
CHANGE_PARAGRAPH = "Tokens whose mean logit changes most when this"  # format_token_change
MODEL_LINE = re.compile(r"^model: (external/\S+)$", re.MULTILINE)
CLI = ["uv", "run", "open-interpretability"]


def draw_units(taken: set[tuple[int, int]], layers: int, neurons: int) -> list[tuple[int, int]]:
    """Draw ``UNITS`` (layer, neuron) pairs uniformly with ``random.Random(SEED)``.

    Args:
        taken: The (layer, neuron) pairs to leave out: those with a positive-pole record or stop.
        layers: The model's layers.
        neurons: The MLP neurons in each layer.

    Returns:
        The pairs in the order drawn, with no repeat and none from ``taken``.

    >>> draw_units(set(), 6, 2048)[:3]
    [(0, 151), (4, 497), (5, 1548)]
    >>> (0, 151) in draw_units({(0, 151)}, 6, 2048)
    False
    """
    rng, drawn = random.Random(SEED), []
    while len(drawn) < UNITS:
        unit = (rng.randrange(layers), rng.randrange(neurons))
        if unit not in taken and unit not in drawn:
            drawn.append(unit)
    return drawn


def studied_units(wiki: Path, slug: str) -> set[tuple[int, int]]:
    """The (layer, neuron) pairs whose positive pole has a record or a stop.

    Args:
        wiki: The registry root.
        slug: The model's folder name, such as ``EleutherAI--pythia-70m``.
    """
    found = set()
    for top in ("experiments", "stops"):
        for folder in (wiki / top / slug).glob("L*/N*-positive"):
            found.add((int(folder.parent.name[1:]), int(folder.name[1:].split("-")[0])))
    return found


def cut_token_change(prompt: str) -> str:
    """Return ``prompt`` without its TokenChange paragraph.

    Args:
        prompt: A proposer prompt that ``audit --token-change`` wrote.

    Raises:
        ValueError: The prompt has no TokenChange paragraph, or more than one.

    >>> cut_token_change("a\\nTokens whose mean logit changes most when this pole x\\nb\\n")
    'a\\nb\\n'
    >>> cut_token_change("a\\n")
    Traceback (most recent call last):
    ValueError: expected one TokenChange paragraph, found 0
    """
    lines = prompt.splitlines(keepends=True)
    kept = [line for line in lines if not line.startswith(CHANGE_PARAGRAPH)]
    if (cut := len(lines) - len(kept)) != 1:
        raise ValueError(f"expected one TokenChange paragraph, found {cut}")
    return "".join(kept)


def asked_model(output: str) -> str:
    """The model that ``ask`` printed.

    Args:
        output: The standard output of ``open-interpretability ask``.

    Raises:
        ValueError: The output names no model.

    >>> asked_model("x\\nmodel: external/deepseek-flash\\n")
    'external/deepseek-flash'
    """
    if (found := MODEL_LINE.search(output)) is None:
        raise ValueError("ask printed no model")
    return found.group(1)


def sh(args: list[str]) -> str:
    """Run ``args`` and return its standard output.

    Args:
        args: The command and its arguments.

    Raises:
        subprocess.CalledProcessError: The command failed.
    """
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def run_arm(unit_dir: Path, arm: str, corpus: Path, run=sh) -> None:
    """Run one arm of one unit, from the proposer to the record, skipping finished steps.

    Args:
        unit_dir: The unit's folder, which holds ``ev.json`` and ``ev.prompt.md``.
        arm: ``on`` or ``off``.
        corpus: The scan's corpus, for the judge's held-out windows.
        run: Runs one command and returns its standard output.
    """
    folder, evidence = unit_dir / arm, unit_dir / "ev.json"
    folder.mkdir(exist_ok=True)
    prompt, hypothesis = folder / "ev.prompt.md", folder / "ev.hypothesis.json"
    text = (unit_dir / "ev.prompt.md").read_text()
    text = text if arm == "on" else cut_token_change(text)
    prompt.write_text(text.replace(str(unit_dir / "ev.hypothesis.json"), str(hypothesis)))
    models = folder / "models.json"
    known = json.loads(models.read_text()) if models.exists() else {}
    if "proposer" not in known:
        known["proposer"] = asked_model(
            run([*CLI, "ask", "--provider", "deepseek", "--agent", "neuron-proposer", str(prompt)])
        )
        models.write_text(json.dumps(known))
    submission, probes = folder / "submission.json", folder / "review.probes.json"
    run([*CLI, "audit", "--evidence", str(evidence), "--hypothesis", str(hypothesis),
         "--agent-model", known["proposer"], "--out", str(submission)])  # fmt: skip
    if "reviewer" not in known:
        review_prompt = folder / "review.prompt.md"
        run([*CLI, "review", "--audit-file", str(submission), "--emit-prompt", str(review_prompt)])
        ask = [*CLI, "ask", "--provider", "haiku", "--agent", "neuron-reviewer"]
        known["reviewer"] = asked_model(run([*ask, str(review_prompt)]))
        run([*CLI, "review", "--audit-file", str(submission), "--check-probes", str(probes)])
        if (check := folder / "review.check.prompt.md").exists():
            run([*ask, str(check)])
        models.write_text(json.dumps(known))
    scores = folder / "score.scores.json"
    run([*CLI, "score", "--audit-file", str(submission), "--corpus", str(corpus),
         "--judge-model", "typesafe/jev-latest", "--out", str(scores)])  # fmt: skip
    run([*CLI, "review", "--audit-file", str(submission), "--probes", str(probes),
         "--agent-model", known["reviewer"], "--explanation-scores", str(scores),
         "--wiki-dir", "", "--out", str(folder / "record.json")])  # fmt: skip


def run_unit(root: Path, layer: int, neuron: int, corpus: Path, run=sh) -> None:
    """Scan one unit once, then run both arms on that scan, side by side.

    Args:
        root: The A/B's folder.
        layer: The unit's layer.
        neuron: The unit's neuron.
        corpus: The scan's corpus.
        run: Runs one command and returns its standard output.
    """
    unit_dir = root / f"L{layer}-N{neuron}"
    unit_dir.mkdir(parents=True, exist_ok=True)
    if not (unit_dir / "ev.prompt.md").exists():
        run([*CLI, "audit", "--model", MODEL, "--layer", str(layer), "--neuron", str(neuron),
             "--pole", "positive", "--window-tokens", "1024", "--corpus", str(corpus),
             "--token-change", "--evidence-out", str(unit_dir / "ev.json")])  # fmt: skip
    if not (unit_dir / "ev.prompt.md").exists():
        return  # the scan stopped (never fires or default-on): a stop, not a pair
    with ThreadPoolExecutor(len(ARMS)) as pool:
        for done in [pool.submit(run_arm, unit_dir, arm, corpus, run) for arm in ARMS]:
            done.result()


def mcnemar_exact(b: int, c: int) -> float:
    """The two-sided exact McNemar p-value for ``b`` and ``c`` discordant pairs.

    Args:
        b: The pairs that only the *on* arm verified.
        c: The pairs that only the *off* arm verified.

    >>> mcnemar_exact(0, 0)
    1.0
    >>> round(mcnemar_exact(0, 6), 4)
    0.0312
    """
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


def cited(text: str, tokens: list[str]) -> list[str]:
    """The tokens that ``text`` names as a word, ignoring case and the leading space.

    A token of fewer than 3 letters is left out, because it matches too many words.

    Args:
        text: The claim and its output effect.
        tokens: Decoded tokens.

    >>> cited("It promotes ' Ltd' and Company names.", [" Ltd", "Company", "arnings", "£"])
    ['Ltd', 'Company']
    """
    words = set(re.findall(r"\w+", text.lower()))
    found = [t.strip() for t in tokens]
    return [t for t in found if len(t) >= 3 and t.isalpha() and t.lower() in words]


def lens_tokens(evidence: dict) -> list[str]:
    """The promoted tokens of both lenses, stripped, that the proposer sees in either arm.

    Args:
        evidence: The scan's evidence as JSON.

    >>> lens_tokens({"vocabulary_lens": {"logit_promoted": [" A"], "jacobian_promoted": ["B"]}})
    ['A', 'B']
    """
    lens = evidence.get("vocabulary_lens") or {}
    found = lens.get("logit_promoted", []) + lens.get("jacobian_promoted", [])
    return sorted({t.strip() for t in found})


def arm_row(record: dict, evidence: dict) -> dict:
    """The numbers of one arm's record that the summary reports.

    ``token_change_cited`` counts the TokenChange promoted tokens that the claim or its
    output effect names. ``token_change_new`` counts those that neither lens promotes, so
    only the TokenChange paragraph shows them.

    Args:
        record: An audit record as JSON.
        evidence: The scan's evidence as JSON, with its ``token_change``.
    """
    verdict, submission = record["verdict"], record["submission"]
    metrics = verdict["metrics"]
    scores = verdict.get("explanation_scores") or {}
    claim = submission["natural_language_explanation"]
    # The output effect counts too: it is where a proposer puts what the pole promotes.
    text = f"{claim}\n{submission.get('output_effect') or ''}"
    named = cited(text, (evidence.get("token_change") or {}).get("promoted", []))
    lens = set(lens_tokens(evidence))
    return {
        "status": verdict["status"],
        "specificity": metrics.get("specificity"),
        "sensitivity": metrics.get("sensitivity"),
        "failed_gates": sorted(g for g, ok in metrics.get("gates", {}).items() if not ok),
        "detection": (scores.get("detection") or {}).get("balanced_accuracy"),
        "fuzzing": (scores.get("fuzzing") or {}).get("balanced_accuracy"),
        "token_change_cited": len(named),
        "token_change_new": sum(t not in lens for t in named),
        "claim": claim,
        "output_effect": submission.get("output_effect"),
    }


def summarise_rows(rows: list[dict]) -> dict:
    """VERIFIED per arm, McNemar's p and the mean paired differences (on minus off).

    Args:
        rows: One row per unit, with an ``on`` and an ``off`` arm row.

    >>> on, off = {"status": "VERIFIED"}, {"status": "REJECTED"}
    >>> summarise_rows([{"on": on, "off": off}])["verified"]
    {'on': 1, 'off': 0}
    """
    verified = {arm: sum(r[arm]["status"] == "VERIFIED" for r in rows) for arm in ARMS}
    passed = [{arm: r[arm]["status"] == "VERIFIED" for arm in ARMS} for r in rows]
    b = sum(p["on"] and not p["off"] for p in passed)
    c = sum(p["off"] and not p["on"] for p in passed)
    differences = {}
    for metric in METRICS:
        pairs = [(r["on"].get(metric), r["off"].get(metric)) for r in rows]
        pairs = [(a, z) for a, z in pairs if a is not None and z is not None]
        mean = sum(a - z for a, z in pairs) / len(pairs) if pairs else None
        differences[metric] = None if mean is None else round(mean, 4)
    return {
        "pairs": len(rows),
        "verified": verified,
        "discordant": {"on_only": b, "off_only": c},
        "mcnemar_p": round(mcnemar_exact(b, c), 4),
        "mean_difference": differences,
    }


@click.group()
def cli() -> None:
    """Run and read the TokenChange A/B (#7334)."""


@cli.command()
@click.option("--root", type=click.Path(path_type=Path), required=True)
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--wiki", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--parallel", type=int, default=3, show_default=True)
def run(root: Path, corpus: Path, wiki: Path, parallel: int) -> None:
    """Draw the units, then run both arms of each, ``parallel`` units at a time.

    Args:
        root: The A/B's folder.
        corpus: The scan's corpus.
        wiki: The registry root, to leave studied units out.
        parallel: Units at a time.
    """
    units = draw_units(studied_units(wiki, MODEL.replace("/", "--")), 6, 2048)
    with ThreadPoolExecutor(parallel) as pool:
        jobs = {pool.submit(run_unit, root, lay, n, corpus): (lay, n) for lay, n in units}
        for job, (lay, n) in jobs.items():
            try:
                job.result()
                click.echo(f"L{lay}-N{n}: done")
            except subprocess.CalledProcessError as exc:
                click.echo(f"L{lay}-N{n}: failed: {exc.cmd}\n{exc.stderr[-2000:]}", err=True)


@cli.command()
@click.option("--root", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def summarise(root: Path, out: Path) -> None:
    """Write the summary and one row per unit with both arms' records.

    Args:
        root: The A/B's folder.
        out: The JSON file to write.
    """
    rows, stops = [], []
    for unit_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        records = [unit_dir / arm / "record.json" for arm in ARMS]
        if not (unit_dir / "ev.prompt.md").exists():
            stops.append(unit_dir.name)
        elif all(r.exists() for r in records):
            evidence = json.loads((unit_dir / "ev.json").read_text())
            arms = {
                arm: arm_row(json.loads(r.read_text()), evidence)
                for arm, r in zip(ARMS, records, strict=True)
            }
            rows.append({"unit": unit_dir.name, **arms})
    summary = summarise_rows(rows) | {"stops": stops}
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli()
