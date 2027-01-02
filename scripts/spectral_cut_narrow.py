"""Spectral edits of a narrow fine-tune: DG-Hard, smooth shrinkage and WiSE-FT (#16312).

The script fine-tunes ``--base`` on SST-2 with the settings of ``sequential_tuning.py``. It
splits the weight change by its singular values, and applies one edit of the change at a time
to the base model. :func:`plan` lists the edits. For each edit, it runs the keep test of
``spectral_cut_keep.py``. It also measures SST-2 accuracy and loss, ARC-Easy accuracy, and
the corpus KL from the base model and from the fine-tune.

``--train-only`` writes the fine-tuned weights to ``--cache`` and stops. A later call reads
them, so a stopped sweep does not train again. A sweep skips each edit that ``--out`` holds.

    uv run python scripts/spectral_cut_narrow.py --seed 0 --device mps --cache <dir> \\
        --out papers/spectral-cut-narrow/seed0.jsonl
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sequential_tuning import (  # noqa: E402
    ACCUMULATE,
    BASE,
    BATCH,
    EPOCHS,
    LR,
    TRAIN,
    progress,
    task_data,
)
from spectral_cut_math import (  # noqa: E402
    dg_hard_threshold,
    is_matrix_in_scope,
    optimal_shrinkage,
)

THRESHOLDS = (0.5, 0.75, 1.5, 2.0, 4.0)  # multiples of the DG-Hard threshold
# The stronger cuts, added after the first sweep (#16312). Version 2 of Abro and Tahir (2026)
# reports cuts that keep about 15% of each matrix's energy, its squared norm.
STRONG_THRESHOLDS = (8.0, 16.0)
ENERGIES = (0.15, 0.25)
ALPHAS = (0.25, 0.5, 0.75, 0.9)  # the WiSE-FT steps
DRAWS = (0, 1, 2)  # the seeds of the norm-matched random cuts
STAGE = 1  # SST-2 comes first, so its pairs have the order of sequential_seeds.py


@dataclass(frozen=True)
class Edit:
    """One edit of the fine-tune's weight change: its kind, and the kind's one parameter."""

    kind: str
    value: float | None = None

    @property
    def name(self) -> str:
        """The edit's name in the results, such as ``wise_ft:0.5``."""
        return self.kind if self.value is None else f"{self.kind}:{self.value:g}"


def plan() -> list[Edit]:
    """Every edit, in the order that the sweep runs them.

    Examples:
        >>> [e.name for e in plan()][:4]
        ['fine_tune', 'dg_hard', 'shrinkage', 'bulk']
    """
    return [
        *(Edit(kind) for kind in ("fine_tune", "dg_hard", "shrinkage", "bulk")),
        *(Edit("random_matched", draw) for draw in DRAWS),
        *(Edit("wise_ft", alpha) for alpha in ALPHAS),
        *(Edit("threshold", multiple) for multiple in THRESHOLDS),
        *(Edit("energy", share) for share in ENERGIES),
        Edit("energy_rest", ENERGIES[0]),
        *(Edit("threshold", multiple) for multiple in STRONG_THRESHOLDS),
    ]


def leading(s: torch.Tensor, share: float) -> torch.Tensor:
    """The fewest leading directions that hold ``share`` of the energy, as a mask.

    Args:
        s: The singular values, largest first.
        share: The share of the sum of the squared singular values, between 0 and 1.

    Examples:
        >>> leading(torch.tensor([3.0, 2.0, 1.0]), 0.7).tolist()
        [True, True, False]
    """
    energy = s.double() ** 2
    before = energy.cumsum(0) - energy  # the energy of the directions ahead of each one
    return before < share * energy.sum()


def edited_values(
    edit: Edit, s: torch.Tensor, rows: int, cols: int, generator: torch.Generator
) -> torch.Tensor:
    """The singular values of one matrix's change after a spectral ``edit``.

    Args:
        edit: A spectral edit. ``fine_tune`` and ``wise_ft`` need no singular values.
        s: The change's singular values, largest first.
        rows: The matrix's rows.
        cols: The matrix's columns.
        generator: The source of the random cut's directions.

    Returns:
        The new singular values. A dropped direction has the value 0.

    Raises:
        ValueError: ``edit`` is not a spectral edit.
    """
    if edit.kind == "shrinkage":
        return optimal_shrinkage(s, rows, cols)
    _, _, cut, kept = dg_hard_threshold(s, rows, cols)
    if edit.kind == "dg_hard":
        return s * kept
    if edit.kind == "bulk":
        return s * ~kept
    if edit.kind == "threshold":
        return s * (s > edit.value * cut)
    if edit.kind in ("energy", "energy_rest"):
        lead = leading(s, edit.value)
        return s * (lead if edit.kind == "energy" else ~lead)
    if edit.kind == "random_matched":
        chosen = torch.zeros_like(kept)
        chosen[torch.randperm(len(s), generator=generator)[: int(kept.sum())]] = True
        drawn = s * chosen
        norm = float(drawn.norm())
        return drawn * (float((s * kept).norm()) / norm) if norm > 0 else drawn
    raise ValueError(f"{edit.kind} is not a spectral edit")


def factorise(delta: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, ...]]:
    """The thin SVD ``(u, s, vh)`` of each weight matrix's change that is in scope.

    Args:
        delta: The fine-tune's change of each weight.
    """
    return {
        name: tuple(torch.linalg.svd(change, full_matrices=False))
        for name, change in delta.items()
        if is_matrix_in_scope(change)
    }


def changes(edit: Edit, delta: dict[str, torch.Tensor], factors: dict):
    """Yield ``(name, change)`` for each weight under ``edit``, in name order.

    A spectral edit keeps the full change of a weight that is not in scope, as DG-Hard does.
    One generator serves the whole model, so each matrix gets its own random directions.

    Args:
        edit: The edit.
        delta: The fine-tune's change of each weight.
        factors: The SVDs, from :func:`factorise`.
    """
    seed = int(edit.value) if edit.kind == "random_matched" else 0
    generator = torch.Generator().manual_seed(seed)
    for name in sorted(delta):
        if edit.kind == "wise_ft":
            yield name, edit.value * delta[name]
        elif edit.kind == "fine_tune" or name not in factors:
            yield name, delta[name]
        else:
            u, s, vh = factors[name]
            yield name, (u * edited_values(edit, s, *delta[name].shape, generator)) @ vh


@torch.no_grad()
def apply_edit(
    model, base: dict[str, torch.Tensor], edit: Edit, delta: dict, factors: dict
) -> dict:
    """Set ``model`` to the base weights plus the edited change, and check that it took.

    Each weight is written from the base model's saved copy, so no error builds up over the
    edits. The weights are then read back and compared with what was written.

    Args:
        model: The model, changed in place.
        base: The base model's weights, on the CPU.
        edit: The edit.
        delta: The fine-tune's change of each weight.
        factors: The SVDs, from :func:`factorise`.

    Returns:
        ``change_norm``, the Frobenius norm of the edited change.

    Raises:
        RuntimeError: A weight on the device differs from the weight written to it.
    """
    params, square = dict(model.named_parameters()), 0.0
    for name, change in changes(edit, delta, factors):
        square += float((change.double() ** 2).sum())
        target = base[name] + change
        params[name].copy_(target.to(params[name].dtype))
        if not torch.equal(params[name].cpu().float(), target):
            raise RuntimeError(f"{edit.name}: {name} did not take the edit")
    return {"change_norm": round(square**0.5, 4)}


def matrix_rows(factors: dict) -> list[dict]:
    """One ``matrix`` row for each SVD: the kept ranks and the norms of both estimators.

    Args:
        factors: The SVDs, from :func:`factorise`.
    """
    rows = []
    for name, (u, s, vh) in sorted(factors.items()):
        shape = (u.shape[0], vh.shape[1])
        _, _, cut, kept = dg_hard_threshold(s, *shape)
        shrunk = optimal_shrinkage(s, *shape)
        rows.append({
            "table": "matrix", "name": name, "shape": list(shape), "rank": len(s),
            "threshold": float(cut), "max_sv": float(s[0]),
            "kept_hard": int(kept.sum()), "kept_shrinkage": int((shrunk > 0).sum()),
            "norm": float(s.double().norm()), "norm_hard": float((s * kept).double().norm()),
            "norm_shrinkage": float(shrunk.double().norm()),
        })  # fmt: skip
    return rows


@torch.no_grad()
def sst2_accuracy(model, tokenizer, pairs: list[tuple[str, str]], batch: int = 32) -> dict:
    """How often the right label's first token beats the other label's, over ``pairs``.

    Args:
        model: The model.
        tokenizer: Its tokenizer.
        pairs: ``(prompt, label)`` pairs, from ``tuning.pair``.
        batch: The prompts of one forward pass.

    Returns:
        ``sst2_correct`` and ``sst2_items``.
    """
    labels = [tokenizer.encode(w, add_special_tokens=False)[0] for w in ("negative", "positive")]
    device = next(model.parameters()).device
    rows = sorted(
        (tokenizer.encode(prompt, add_special_tokens=False), label == "positive")
        for prompt, label in pairs
    )
    rows.sort(key=lambda row: len(row[0]))  # prompts of one length share a pass
    correct = 0
    for start in range(0, len(rows), batch):
        part = rows[start : start + batch]
        ends = torch.tensor([len(ids) - 1 for ids, _ in part])
        ids = torch.zeros(len(part), int(ends.max()) + 1, dtype=torch.long)
        for i, (row, _) in enumerate(part):
            ids[i, : len(row)] = torch.tensor(row)
        mask = torch.arange(ids.shape[1])[None] <= ends[:, None]
        logits = model(input_ids=ids.to(device), attention_mask=mask.long().to(device)).logits
        scores = logits.float().cpu()[torch.arange(len(part)), ends][:, labels]
        truth = torch.tensor([positive for _, positive in part])
        correct += int(((scores[:, 1] > scores[:, 0]) == truth).sum())
    return {"sst2_correct": correct, "sst2_items": len(rows)}


def done_edits(lines: list[dict]) -> set[str]:
    """The names of the edits that ``lines`` holds a summary of.

    Args:
        lines: The rows of a results file.
    """
    return {row["condition"] for row in lines if row["table"] == "summary"}


def remaining(lines: list[dict], only: tuple[str, ...] = ()) -> list[Edit]:
    """The edits that a sweep still has to run, in the order of :func:`plan`.

    Args:
        lines: The rows of the results file so far.
        only: The names of the edits to run, or every edit when empty.

    Raises:
        ValueError: ``only`` holds a name that the plan does not.
    """
    unknown = set(only) - {edit.name for edit in plan()}
    if unknown:
        raise ValueError(f"not in the plan: {sorted(unknown)}")
    done = done_edits(lines)
    return [e for e in plan() if e.name not in done and (not only or e.name in only)]


def fine_tuned(
    base_name: str, seed: int, device: str, cache: Path, started: float
) -> dict:  # pragma: no cover - trains a model
    """The fine-tuned weights for ``seed``, from ``cache`` or from a new training run.

    Args:
        base_name: The base model.
        seed: The seed of the training pairs and of their order.
        device: The device to train on.
        cache: The folder of the weights.
        started: When the run started, for progress lines.

    Returns:
        ``weights``, and the training ``losses``.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.interference.tuning import train_stage

    path = cache / f"sst2-seed{seed}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    torch.manual_seed(seed)
    runner = _load_runner(base_name, device, "float32", None)
    losses = train_stage(
        runner.model, runner.tokenizer, task_data(TRAIN, seed)["sst2"]["train"], device=device,
        epochs=EPOCHS, lr=LR, batch=BATCH, accumulate=ACCUMULATE, seed=1_000 * seed + STAGE,
        progress=lambda m: progress(f"seed {seed}: {m}", started),
    )  # fmt: skip
    weights = {n: p.detach().float().cpu() for n, p in runner.model.named_parameters()}
    if not all(bool(w.isfinite().all()) for w in weights.values()):
        raise RuntimeError(f"seed {seed}: the fine-tune gave a weight that is not finite")
    cache.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save({"weights": weights, "losses": losses}, partial)
    partial.replace(path)
    return {"weights": weights, "losses": losses}


@click.command()
@click.option("--base", "base_name", default=BASE, show_default=True)
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--corpus", default="corpus.jsonl", show_default=True)
@click.option("--cache", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="mps", show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option("--train-only", is_flag=True, help="Write the fine-tuned weights and stop.")
@click.option("--only", multiple=True, help="Run only this edit, such as fine_tune. Repeatable.")
@click.option("--limit", type=int, default=None, help="Only the first N poles: a timing test.")
def main(  # long-function: one ordered sweep
         base_name: str, wiki_dir: Path, corpus: str, cache: Path, out: Path, device: str,
         seed: int, train_only: bool, only: tuple[str, ...],
         limit: int | None) -> None:  # pragma: no cover  # fmt: skip
    """Fine-tune the base model on SST-2, then measure every edit of the weight change.

    Args:
        base_name: The base model.
        wiki_dir: The registry that holds the VERIFIED records.
        corpus: The corpus of the keep test's sample.
        cache: The folder of the fine-tuned weights, outside git.
        out: The JSON Lines file, written after each edit.
        device: The device of the models.
        seed: The training seed.
        train_only: Stop after training.
        only: The names of the edits to run, or every edit when empty.
        limit: Read only this many poles, or every pole when None.
    """
    import spectral_cut_keep as keep
    from random_delta_keep import (
        base_rows,
        cached_readings,
        first_position_activations,
        probe_activations,
    )
    from weight_average_keep import KL_TOKENS

    from openinterpretability.cli import _load_runner
    from openinterpretability.interference.tuning import (
        ARC,
        TASKS,
        arc_accuracy,
        heldout_loss,
        load_rows,
        pair,
    )

    started = time.monotonic()
    tuned = fine_tuned(base_name, seed, device, cache, started)
    progress(f"seed {seed}: training loss {tuned['losses'][0]:.3f} to {tuned['losses'][-1]:.3f}",
             started)  # fmt: skip
    if train_only:
        return
    runner = _load_runner(base_name, device, "float32", None)
    model = runner.model
    base = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}
    delta = {n: tuned["weights"][n] - base[n] for n in base}
    factors = factorise(delta)
    progress(f"{len(factors)} SVDs", started)

    records = keep.load_model_verified_records(wiki_dir, base_name)[:limit]
    batches = keep.sample_windows(runner.tokenizer, corpus=corpus)
    columns = keep.fast_base_columns(runner, batches, records)
    probes = probe_activations(runner, records)
    firsts = (
        first_position_activations(runner, records) if keep.needs_first_position(records) else {}
    )
    on_base = {r.submission.identifier.slug: cached_readings(runner, r, probes, firsts)
               for r in records}  # fmt: skip
    task = [pair(TASKS[0], row) for row in load_rows(TASKS[0], "heldout")]
    arc = load_rows(ARC, "heldout")

    def behaviour() -> dict:
        """The task and general scores of the model as it is now."""
        correct, items = arc_accuracy(model, runner.tokenizer, arc, device)
        loss = heldout_loss(model, runner.tokenizer, task, device, 32)
        return {**sst2_accuracy(model, runner.tokenizer, task), "arc_correct": correct,
                "arc_items": items,
                "sst2_loss": round(loss, 5)}  # fmt: skip

    kl_batch = batches[0][: KL_TOKENS // batches[0].shape[-1]]
    base_logp = keep.batched_log_probs(model, kl_batch)
    lines = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    if not lines:
        lines = [{"table": "run", "base": base_name, "seed": seed, "train_pairs": TRAIN,
                  "epochs": EPOCHS, "lr": LR, "loss_first": tuned["losses"][0],
                  "loss_last": tuned["losses"][-1], **behaviour()},
                 *matrix_rows(factors), *base_rows(records, on_base, base_name)]  # fmt: skip
        keep._write_jsonl(out, lines)
    progress(f"base: {sum(r['passes'] for r in on_base.values())}/{len(records)} pass", started)

    apply_edit(model, base, Edit("fine_tune"), delta, factors)
    tuned_logp = keep.batched_log_probs(model, kl_batch)
    todo = remaining(lines, only)
    for i, edit in enumerate(todo, 1):
        norm = apply_edit(model, base, edit, delta, factors)["change_norm"]
        fields = {"model": base_name, "condition": edit.name, "seed": seed}
        rows, logp = keep._evaluate_loaded_model(
            runner, batches, records, columns, on_base, fields, kl_batch, norm
        )
        kl = keep.kl_metrics(base_logp, tuned_logp, logp)
        rows[0].update({k.replace("instruct", "tuned"): v for k, v in kl.items()}, **behaviour(),
                       median_pearson=keep.median_pearson(rows))  # fmt: skip
        lines += rows
        keep._write_jsonl(out, lines)
        minutes = (time.monotonic() - started) / 60
        progress(f"seed {seed}: {i}/{len(todo)} {edit.name}: {rows[0]['keeps']}/"
                 f"{rows[0]['reproduced_on_base']} keep, SST-2 {rows[0]['sst2_correct']}, "
                 f"ETA {minutes / i * (len(todo) - i):.0f} min", started)  # fmt: skip


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
