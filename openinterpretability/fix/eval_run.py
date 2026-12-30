"""End-to-end evaluation-mode fix pipeline (#5238).

Scores a baseline, groups failures into families by route overlap, and fits one patch
per family on its own ``PatchStore`` branch. Merges branches in traffic order, compares
against a joint patch, builds the family × item matrix, and stops on a plateau.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from openinterpretability.fix.arms import fit_trained
from openinterpretability.fix.benchmark.eval_rounds import advance, answer_loss, select_best
from openinterpretability.fix.evaluation import (
    DEFAULT_DELTA,
    DEFAULT_PATIENCE,
    GENERICITY_RANK,
    EvalFamily,
    EvalItem,
    check_plateau,
    group_families,
    hidden_cosine_check,
    load_evaluation,
    score_evaluation,
    score_item,
)
from openinterpretability.fix.family import Family, Item, Layout
from openinterpretability.patches.apply import applied
from openinterpretability.patches.graph import Graph
from openinterpretability.patches.history import conflicts, merge, replay
from openinterpretability.patches.schema import Op, Patch
from openinterpretability.patches.store import PatchStore

FitCallback = Callable[[object, str, EvalFamily, Sequence[EvalItem], int, int], Patch]


@dataclass
class _RoundState:
    """Outputs of one evaluation-fix round."""

    families: list[dict]
    threshold: float
    merged_id: str | None
    joint_id: str | None
    conflicts: list[dict]
    cosines: list[dict]
    matrix: dict[str, dict[str, bool]]
    row: dict
    remaining: list[EvalItem]


def _default_fit_family(runner, base: str, family: EvalFamily, retain_items: Sequence[EvalItem],
                        rank: int, steps: int) -> Patch:  # fmt: skip
    """Fit one low-rank MLP patch for ``family`` using ``fix.arms.fit_trained``.

    Args:
        runner: Loaded model runner.
        base: Patch base string ``<model>@<revision>``.
        family: Failure family to fix.
        retain_items: Evaluation right items kept in the retain set.
        rank: Low-rank edit rank.
        steps: Optimiser steps.
    """
    if family.fit_proxies:
        train = [Item(p.prompt, p.answer, p.wrong or p.answer) for p in family.fit_proxies]
        genericity = GENERICITY_RANK[1]
    else:
        train = [Item(i.prompt, i.answer, i.wrong or i.answer) for i in family.items]
        genericity = GENERICITY_RANK[0]
    retain = [Item(i.prompt, i.answer, i.answer) for i in retain_items]
    retain += [Item(p.prompt, p.answer, p.answer) for p in family.hard_negatives]
    n_layers = len(Graph(runner.model).layers)
    layout = Layout(copy_heads=(), fact_layers=tuple(range(max(0, n_layers - 2), n_layers)))
    fit = fit_trained(runner, "B", Family(train=train, heldout=[], retain=retain),
                      layout, lam=0.1, rank=rank, steps=steps, objective=answer_loss)  # fmt: skip
    ops = [
        Op(
            op_id=f"{family.family_id}-{idx}",
            type="lowrank_add",
            targets=[target],
            params={"A": a.tolist(), "B": b.tolist()},
        )
        for idx, (target, a, b) in enumerate(fit.ops)
    ]
    return Patch(
        base=base,
        ops=ops,
        message={
            "family_id": family.family_id,
            "kind": family.kind,
            "overfit": family.overfit,
            "genericity": genericity,
        },
    ).sealed()


def _item_matrix(
    model,
    tokenizer,
    items: Sequence[EvalItem],
    scorer: str,
    patch_ops: dict[str, list[tuple[str, Op]]],
) -> dict[str, dict[str, bool]]:
    """Build the ``patch × item`` boolean matrix showing which items each patch gets right.

    Args:
        model: Base model.
        tokenizer: Matching tokenizer.
        items: Every evaluation item.
        scorer: Scoring mode.
        patch_ops: Mapping from patch label to replayed ops.
    """
    matrix: dict[str, dict[str, bool]] = {}
    for label, ops in patch_ops.items():
        with applied(model, ops):
            matrix[label] = {
                item.item_id: score_item(model, tokenizer, item, scorer).right for item in items
            }
    return matrix


def _move_branch(store: PatchStore, name: str, patch_id: str) -> None:
    """Create or update branch ``name`` in ``store`` to point at ``patch_id``.

    Args:
        store: Patch store holding the branches.
        name: Branch name to create or update.
        patch_id: Sealed patch content hash.
    """
    store.move(name, patch_id, create=name not in store.branches())


def _merge_branches(store: PatchStore, branch_tips: Sequence[tuple[str, str]],
                    model, tokenizer, retain_prompts: Sequence[str],
                    seed: int) -> tuple[str | None, list[dict], list[dict]]:  # fmt: skip
    """Merge per-family branches in traffic order, recording conflicts and cosine flags.

    Args:
        store: Patch store holding all family patches.
        branch_tips: ``(family_id, patch_id)`` pairs in lowest-traffic-first order.
        model: Base model.
        tokenizer: Matching tokenizer.
        retain_prompts: Retain prompts for pairwise cosine interference checks.
        seed: Random seed for cosine null draws.
    """
    if not branch_tips:
        return None, [], []
    conflict_rows: list[dict] = []
    cosine_rows: list[dict] = []
    for i, (fa, pa) in enumerate(branch_tips):
        ops_a = replay(pa, store.get)
        for fb, pb in branch_tips[i + 1 :]:
            for c in conflicts(pa, pb, store.get):
                conflict_rows.append({"pair": [fa, fb], "kind": c.kind, "where": c.where})
            cos = hidden_cosine_check(model, tokenizer, retain_prompts, ops_a,
                                      replay(pb, store.get), seed=seed)  # fmt: skip
            cosine_rows.append({"pair": [fa, fb], **cos})
    if len(branch_tips) == 1:
        tip = branch_tips[0][1]
        _move_branch(store, "merged", tip)
        return tip, conflict_rows, cosine_rows
    current = branch_tips[0][1]
    for fam_id, nxt in branch_tips[1:]:
        merged = merge(
            [current, nxt], [], {"resolution": "additive", "merged_family": fam_id}, store.get
        )
        store.write(merged, sign=False)
        current = merged.id
    _move_branch(store, "merged", current)
    return current, conflict_rows, cosine_rows


def _family_dict(fam: EvalFamily, patch_id: str | None) -> dict:
    """Serialize one :class:`EvalFamily` for ``families.json``.

    Args:
        fam: Failure family.
        patch_id: Sealed patch id for ``fam``, or None.
    """
    return {
        "family_id": fam.family_id,
        "items": [i.item_id for i in fam.items],
        "fit_proxies": len(fam.fit_proxies),
        "heldout_proxies": len(fam.heldout_proxies),
        "hard_negatives": len(fam.hard_negatives),
        "route": list(fam.route),
        "kind": fam.kind,
        "singleton": fam.singleton,
        "overfit": fam.overfit,
        "traffic": fam.traffic,
        "branch": f"family/{fam.family_id}",
        "patch_id": patch_id,
    }


def _joint_family(wrong: Sequence[EvalItem], families: Sequence[EvalFamily]) -> EvalFamily:
    """Combine all current failures and proxies into one joint comparison family.

    Args:
        wrong: Current failing evaluation items.
        families: Grouped failure families for this round.
    """
    return EvalFamily(
        family_id="joint",
        items=tuple(wrong),
        fit_proxies=tuple(p for f in families for p in f.fit_proxies),
        heldout_proxies=tuple(p for f in families for p in f.heldout_proxies),
        hard_negatives=tuple(p for f in families for p in f.hard_negatives),
        route=tuple(sorted({u for f in families for u in f.route})),
        kind="joint",
        singleton=False,
        overfit=all(f.overfit for f in families),
        traffic=0.0,
    )


def _score_round(
    round_idx: int,
    model,
    tokenizer,
    items: Sequence[EvalItem],
    families: Sequence[EvalFamily],
    joint_fam: EvalFamily,
    use_scorer: str,
    patch_ops: dict[str, list[tuple[str, Op]]],
    matrix: dict[str, dict[str, bool]],
) -> tuple[dict, list[EvalItem]]:
    """Compute merged/joint accuracy, held-out proxy generalisation, and remaining failures.

    Args:
        round_idx: Zero-based round index.
        model: Base model.
        tokenizer: Matching tokenizer.
        items: Every evaluation item.
        families: Grouped failure families for this round.
        joint_fam: Combined joint family for proxy extraction.
        use_scorer: Scoring mode.
        patch_ops: Mapping from patch label to replayed ops.
        matrix: Patch × item transfer matrix.
    """
    merged_scores, joint_scores = matrix["merged"], matrix["joint"]
    merged_acc = sum(merged_scores.values()) / len(items)
    joint_acc = sum(joint_scores.values()) / len(items)
    # Judge generalisation on held-out proxies and generic items, not overfit items.
    heldout = [
        EvalItem(f"hp-{i}", p.prompt, p.answer, p.wrong, p.route, options=p.options)
        for i, p in enumerate(joint_fam.heldout_proxies)
    ]
    if heldout:
        with applied(model, patch_ops["merged"]):
            hp_score = score_evaluation(model, tokenizer, heldout, use_scorer)["accuracy"]
    else:
        hp_score = merged_acc
    generic_orig = [i.item_id for f in families if not f.overfit for i in f.items]
    orig_gen = (
        sum(merged_scores[i] for i in generic_orig) / len(generic_orig)
        if generic_orig
        else merged_acc
    )
    row = {
        "round": round_idx,
        "merged_accuracy": round(merged_acc, 4),
        "joint_accuracy": round(joint_acc, 4),
        "merged_minus_joint": round(merged_acc - joint_acc, 4),
        "fixed_items": round(merged_acc, 4),
        "heldout_proxies": round(hp_score, 4),
        "generalisation": round((hp_score + orig_gen) / 2.0, 4),
    }
    remaining = [item for item in items if not merged_scores[item.item_id]]
    return row, remaining


def _run_round(
    round_idx: int,
    runner,
    base: str,
    store: PatchStore,
    items: Sequence[EvalItem],
    wrong: Sequence[EvalItem],
    retain_items: Sequence[EvalItem],
    use_scorer: str,
    rank: int,
    steps: int,
    seed: int,
    fitter: FitCallback,
) -> _RoundState:
    """Run one group-fit-merge-matrix round over ``wrong``.

    Args:
        round_idx: Zero-based round index.
        runner: Loaded model runner.
        base: Patch base string ``<model>@<revision>``.
        store: Patch store for family, merged, and joint branches.
        items: Every evaluation item.
        wrong: Current failing items.
        retain_items: Baseline-right items kept as the retain set.
        use_scorer: Scoring mode.
        rank: Low-rank edit rank.
        steps: Optimiser steps.
        seed: Random seed.
        fitter: Family patch fitter callback.
    """
    model, tokenizer = runner.model, runner.tokenizer
    # Group remaining failures by route overlap and fit one branch per family.
    families, threshold = group_families(wrong, seed=seed + round_idx)
    branch_tips: list[tuple[str, str]] = []
    patch_ops: dict[str, list[tuple[str, Op]]] = {}
    fam_rows: list[dict] = []
    for fam in families:
        patch = fitter(runner, base, fam, retain_items, rank, steps)
        store.write(patch, sign=False)
        _move_branch(store, f"family/{fam.family_id}", patch.id)
        branch_tips.append((fam.family_id, patch.id))
        patch_ops[fam.family_id] = replay(patch.id, store.get)
        fam_rows.append(_family_dict(fam, patch.id))
    merged_id, conflict_rows, cosine_rows = _merge_branches(
        store, branch_tips, model, tokenizer, [i.prompt for i in retain_items], seed + round_idx
    )
    patch_ops["merged"] = replay(merged_id, store.get)
    joint_fam = _joint_family(wrong, families)
    joint_patch = fitter(runner, base, joint_fam, retain_items, rank, steps)
    store.write(joint_patch, sign=False)
    _move_branch(store, "joint", joint_patch.id)
    patch_ops["joint"] = replay(joint_patch.id, store.get)
    matrix = _item_matrix(model, tokenizer, items, use_scorer, patch_ops)
    row, remaining = _score_round(
        round_idx, model, tokenizer, items, families, joint_fam, use_scorer, patch_ops, matrix
    )
    return _RoundState(
        fam_rows,
        threshold,
        merged_id,
        joint_patch.id,
        conflict_rows,
        cosine_rows,
        matrix,
        row,
        remaining,
    )


def _write_summary(
    out: Path,
    model_name: str,
    use_scorer: str,
    baseline: dict,
    last: _RoundState | None,
    history: list[dict],
    plateau: dict,
) -> dict:
    """Write ``families.json``, ``matrix.json``, and ``summary.json`` and return the summary.

    Args:
        out: Output directory.
        model_name: Base model name.
        use_scorer: Scoring mode.
        baseline: Baseline score dict.
        last: Final round state, or None when zero rounds ran.
        history: List of per-round metric dicts.
        plateau: Plateau verdict dict from :func:`check_plateau`.
    """
    families = last.families if last else []
    # Count generic families apart from overfit singletons (Decision 5).
    generic_count = sum(1 for f in families if not f["overfit"])
    overfit_count = sum(1 for f in families if f["overfit"])
    threshold = last.threshold if last else 0.0
    families_doc = {
        "overlap_threshold": threshold,
        "families": families,
        "generic_families": generic_count,
        "overfit_singletons": overfit_count,
    }
    (out / "families.json").write_text(json.dumps(families_doc, indent=2) + "\n", encoding="utf-8")
    matrix = last.matrix if last else {}
    (out / "matrix.json").write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    summary = {
        "model": model_name,
        "scorer": use_scorer,
        "baseline": {
            "accuracy": baseline["accuracy"],
            "ci95": baseline["ci95"],
            "right": len(baseline["right"]),
            "wrong": len(baseline["wrong"]),
            "borderline": len(baseline["borderline"]),
        },
        "overlap_threshold": threshold,
        "families": len(families),
        "generic_families": generic_count,
        "overfit_singletons": overfit_count,
        "merged_patch": last.merged_id if last else None,
        "joint_patch": last.joint_id if last else None,
        "conflicts": last.conflicts if last else [],
        "cosine_checks": last.cosines if last else [],
        "rounds": history,
        "plateau": plateau,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_evaluation_fix(
    runner,
    model_name: str,
    eval_path: Path,
    out: Path,
    scorer: str | None = None,
    rank: int = 1,
    steps: int = 40,
    patience: int = DEFAULT_PATIENCE,
    delta: float = DEFAULT_DELTA,
    max_rounds: int = 3,
    seed: int = 0,
    fit_fn: FitCallback | None = None,
    windows=None,
) -> dict:
    """Run evaluation-mode fixing end to end and write all outputs to ``out``.

    Args:
        runner: Loaded model runner.
        model_name: Base model name.
        eval_path: Path to the JSONL evaluation file.
        out: Output directory for JSON reports and the patch store.
        scorer: Optional scorer override.
        rank: Low-rank edit rank.
        steps: Optimiser steps.
        patience: Consecutive non-improving rounds before stopping.
        delta: Minimum generalisation gain that counts as improvement.
        max_rounds: Maximum rounds to run.
        seed: Random seed.
        windows: Token windows for KL. Defaults to a small fixed prose sample.
        fit_fn: Optional custom family fitter callback.

    Returns:
        Summary dictionary written to ``out/summary.json``.
    """
    items, file_scorer = load_evaluation(eval_path)
    use_scorer = scorer or file_scorer
    out.mkdir(parents=True, exist_ok=True)
    # Keep baseline-right items as the retain set so fixes do not break them.
    revision = getattr(runner.model.config, "_commit_hash", None) or "main"
    base = f"{model_name}@{revision}"
    store = PatchStore(out / "branches", base)
    fitter = fit_fn or _default_fit_family
    baseline = score_evaluation(runner.model, runner.tokenizer, items, use_scorer)
    (out / "baseline.json").write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    by_id = {item.item_id: item for item in items}
    retain_items = [by_id[i] for i in baseline["right"]]
    remaining = [by_id[i] for i in baseline["wrong"]]
    history: list[dict] = []
    states: list[_RoundState] = []
    for round_idx in range(max_rounds):
        if not remaining:
            break
        last = advance(states, windows, _run_round, round_idx, runner, base, store, items,
                       remaining, retain_items, use_scorer, rank, steps, seed, fitter)  # fmt: skip
        states.append(last)
        history.append(last.row)
        remaining = last.remaining
        if check_plateau(history, patience=patience, delta=delta)["stopped"]:
            break
    plateau = check_plateau(history, patience=patience, delta=delta)
    last = select_best(states, store)
    return _write_summary(out, model_name, use_scorer, baseline, last, history, plateau)
