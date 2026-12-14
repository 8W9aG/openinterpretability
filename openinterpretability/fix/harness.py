"""Run arms A–F and P on a family from the command line, as ``scripts/fix_arms.py`` does.

Each fit is written as a draft patch, checked at zero strength, and measured on the family's
splits. The interference report of #5230 can run on each draft (#7006).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from openinterpretability.fix.arms import LAMBDAS, RANKS, STEPS, fit_trained
from openinterpretability.fix.closed_form import fit_closed_form
from openinterpretability.fix.family import (
    SHOTS,
    Family,
    Fit,
    Layout,
    checked,
    draft,
    evaluate,
    few_shot,
)
from openinterpretability.fix.removal import cloze_old_first, placebo, removal_tests


def report(model_name: str, path: Path, out: Path, corpus: Path, tokens: int, wiki_dir: Path,
           device: str) -> dict:  # fmt: skip
    """Run ``open-interpretability interference --patch`` on the draft, and return its summary.

    Args:
        model_name: The base model.
        path: The draft file.
        out: Where the report's rows go.
        corpus: The corpus of the report's sample.
        tokens: Corpus tokens in the sample.
        wiki_dir: The registry that the report reads.
        device: The model's device.

    Returns:
        The report's summary.
    """
    from openinterpretability.cli import cli

    evidence = out.with_suffix(".summary.json")
    cli.main(["interference", "--model", model_name, "--patch", str(path), "--out", str(out),
              "--evidence-out", str(evidence), "--corpus", str(corpus), "--tokens", str(tokens),
              "--wiki-dir", str(wiki_dir), "--device", device],
             standalone_mode=False)  # fmt: skip
    return json.loads(evidence.read_text(encoding="utf-8"))


@dataclass
class Run:
    """What every fit of one run shares."""

    runner: object
    model_name: str
    family: Family
    out: Path
    corpus: Path
    tokens: int
    wiki_dir: Path
    device: str
    with_report: bool = True


def record(run: Run, fit: Fit) -> dict:
    """Write ``fit``'s draft, check it, measure it and report its interference.

    Args:
        run: The run.
        fit: The fit.

    Returns:
        The fit's row of ``fits.jsonl``.
    """
    from openinterpretability.patches.apply import applied

    model = run.runner.model
    revision = getattr(model.config, "_commit_hash", None) or "main"
    path = run.out / "drafts" / f"{fit.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = draft(fit, f"{run.model_name}@{revision}", run.family)
    path.write_text(json.dumps(body, indent=1) + "\n",
                    encoding="utf-8")  # fmt: skip
    _, ops = checked(path, model)
    with applied(model, ops):
        found = evaluate(model, run.runner.tokenizer, run.family)
    targets = [t for t, _, _ in fit.ops]
    removal = removal_tests(model, run.runner.tokenizer, run.family, ops, targets)
    row = {"table": "fit", "arm": fit.arm, **fit.settings, "draft": str(path),
           "params": sum(a.numel() + b.numel() for _, a, b in fit.ops),
           "targets": targets, **found, "removal": removal,
           "loss": [round(fit.losses[0], 4), round(fit.losses[-1], 4)] if fit.losses
           else None}  # fmt: skip
    if run.with_report:
        reports = run.out / "reports" / f"{fit.name}.jsonl"
        reports.parent.mkdir(parents=True, exist_ok=True)
        row["interference"] = report(run.model_name, path, reports, run.corpus, run.tokens,
                                     run.wiki_dir, run.device)  # fmt: skip
    return row


def prompt_row(run: Run, shots: int = SHOTS) -> dict:
    """Arm E's row: the learning measures with a few-shot prefix. It has no patch.

    Args:
        run: The run.
        shots: The examples in the prefix.

    Returns:
        E's row of ``fits.jsonl``.
    """
    prefix = few_shot(run.family, shots)
    model, tokenizer = run.runner.model, run.runner.tokenizer
    found = evaluate(model, tokenizer, run.family, prefix)
    # E changes no weight, so it has no direction to remove: only the cloze test applies.
    cloze = cloze_old_first(model, tokenizer, run.family.heldout, prefix)
    return {"table": "fit", "arm": "E", "shots": shots, "prefix": prefix, "draft": None,
            "params": 0, **found, "removal": {"cloze_old_first": cloze}}  # fmt: skip


def fits(run: Run, arms: str, layout: Layout, batches: list[torch.Tensor],
         lambdas=LAMBDAS, ranks=RANKS, steps: int = STEPS):  # fmt: skip
    """Each fit of ``arms``, as a row, in order: A–D and P over λ and rank, E, then F.

    F's ranks are ``ranks`` and the edit as solved, which is not cut to a low rank.

    Args:
        run: The run.
        arms: The arms to fit, such as ``ABCDEF``.
        layout: Where the arms act.
        batches: Corpus windows, for arm F's second moment.
        lambdas: The λ sweep.
        ranks: The rank sweep.
        steps: The optimiser steps of each trained fit.

    Yields:
        Each fit's row of ``fits.jsonl``.
    """
    for arm in (a for a in arms if a in "ABCDP"):
        # P is B's sites and recipe, fitted on the placebo's units.
        trained, family = ("B", placebo(run.family)) if arm == "P" else (arm, run.family)
        for lam in lambdas:
            for rank in ranks:
                fit = fit_trained(run.runner, trained, family, layout, lam, rank, steps)
                fit.arm = arm
                yield record(run, fit)
    if "E" in arms:
        yield prompt_row(run)
    if "F" in arms:
        for variant in ("memit", "alphaedit"):
            for rank in (*ranks, None):
                fit = fit_closed_form(run.runner, run.family, layout, batches, rank, variant)
                yield record(run, fit)
