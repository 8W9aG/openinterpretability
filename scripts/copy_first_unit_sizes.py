"""Does the copy-the-first-unit failure persist in larger Pythia models (issue #5555)?

``scripts/copy_first_unit.py`` found that pythia-70m copies the first clause's unit because the
right unit is weak, not missing. This script asks whether pythia-160m and pythia-410m copy
too. It runs the measures that do not name a head of pythia-70m, on each model of
:data:`MODELS`, in float32 on the CPU:

1. ``answer``: the top token at the answer position of each prompt of
   :data:`copy_first_unit.PROMPTS`, with the right and copied units' ranks.
2. ``single``: the second clause alone, zero-shot and few-shot, as in ``copy_first_unit.py``.
3. ``layers``: the right and copied units' ranks under the logit lens at the answer position,
   after each layer.
4. ``family``: every prompt of the copy family's template (``copy_family.candidates``) whose
   right and copied units are one token each. A prompt is a **copy** when its top token is
   the copied unit, and **right** when its top token is the right unit. The counts are kept
   apart for prompts whose units differ (where a copy is wrong) and are the same. The rows
   also give the right unit's rank on pythia-70m's 855 wrong copies
   (``docs/analyses/copy-family.jsonl``).

The rows go to ``--out``, one per model and prompt, and one family row per model::

    uv run python scripts/copy_first_unit_sizes.py --out papers/copy-first-unit/sizes.jsonl
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).parent))

from copy_family import candidates, single
from copy_first_unit import PROMPTS, answer, last_logits, lens, rank, residuals, token
from copy_first_unit import single as single_clause

MODELS = ("EleutherAI/pythia-70m", "EleutherAI/pythia-160m", "EleutherAI/pythia-410m")
FAMILY = Path("docs/analyses/copy-family.jsonl")  # pythia-70m's copies (#5232)


@torch.no_grad()
def layers(runner, prompt: str, right: int, copied: int) -> list[dict]:
    """Measure 3: the right and copied units' ranks at the answer position, after each layer.

    Args:
        runner: Loaded model runner to run on ``prompt``.
        prompt: Input prompt text.
        right: Token ID of the right answer.
        copied: Token ID of the first clause's unit.
    """
    states = residuals(runner, prompt)[:, -1]
    out = []
    for layer, state in enumerate(states):
        logits = lens(runner, state)
        out.append({"layer": layer, "right_rank": rank(logits, right),
                    "copied_rank": rank(logits, copied)})  # fmt: skip
    return out


def summary(rows: list[dict]) -> dict:
    """Counts of copies and right answers, for prompts with different and the same units.

    Args:
        rows: Measured family rows, each with ``differ``, ``copy``, ``right`` and
            ``right_rank``.
    """
    out = {}
    for name, differ in (("different_units", True), ("same_unit", False)):
        part = [r for r in rows if r["differ"] == differ]
        out[name] = {"prompts": len(part), "copies": sum(r["copy"] for r in part),
                     "right": sum(r["right"] for r in part)}  # fmt: skip
    seventy = [r for r in rows if r["seventy_wrong_copy"]]
    ranks = [r["right_rank"] for r in seventy]
    out["seventy_wrong_copies"] = {
        "prompts": len(seventy),
        "still_copied": sum(r["copy"] for r in seventy),
        "now_right": sum(r["right"] for r in seventy),
        "median_right_rank": statistics.median(ranks) if ranks else None,
    }
    return out


@torch.no_grad()
def family(runner, wrong_copies: set[str]) -> list[dict]:
    """Measure 4: the top token of every family prompt whose units are one token each.

    Args:
        runner: Loaded model runner for the target model.
        wrong_copies: Prompts that pythia-70m answers with a wrong copy.
    """
    out = []
    cands = candidates()
    for i, c in enumerate(cands):
        copied, right = (single(runner.tokenizer, c[k]) for k in ("copied", "right"))
        if copied is None or right is None:
            continue
        logits = last_logits(runner, c["prompt"])
        top = int(logits.argmax())
        out.append({"differ": copied != right, "copy": top == copied, "right": top == right,
                    "right_rank": rank(logits, right),
                    "seventy_wrong_copy": c["prompt"] in wrong_copies})  # fmt: skip
        if (i + 1) % 400 == 0:
            click.echo(f"  family {i + 1}/{len(cands)}")
    return out


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--model", "models", multiple=True, default=MODELS, show_default=True)
def main(out: Path, models: tuple[str, ...]) -> None:
    """Measure each model on the nine prompts and the family, and write the rows.

    Args:
        out: Output JSONL path.
        models: Hugging Face model identifiers to measure.
    """
    from openinterpretability.cli import _load_runner

    lines = FAMILY.read_text(encoding="utf-8").splitlines()[1:]
    wrong_copies = {r["prompt"] for r in map(json.loads, lines) if r["kind"] == "wrong_copy"}
    rows = []
    for n, model in enumerate(models, 1):
        click.echo(f"model {n}/{len(models)}: {model}")
        runner = _load_runner(model, "cpu", "float32")
        for case in PROMPTS:
            prompt, right, copied, *_ = case
            r, c = token(runner, right), token(runner, copied)
            row = {"table": "prompt", "model": model, "prompt": prompt, "right": right,
                   "copied": copied, "wrong": right != copied,
                   "answer": answer(runner, last_logits(runner, prompt), r, c),
                   "single": single_clause(runner, case),
                   "layers": layers(runner, prompt, r, c)}  # fmt: skip
            rows.append(row)
            click.echo(f"  {prompt!r}: {row['answer']['top']!r}, "
                       f"right rank {row['answer']['right_rank']}")  # fmt: skip
        rows.append({"table": "family", "model": model, **summary(family(runner, wrong_copies))})
        click.echo(f"  family: {json.dumps(rows[-1])}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    click.echo(f"wrote {len(rows)} rows → {out}")


if __name__ == "__main__":
    main()
