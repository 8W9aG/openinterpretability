"""Test whether neuron 671 of layer 1 alone accounts for the K = 15 prune gap (#7164).

In ``papers/wrapper-prune/``, Table 3's write and input-row sets at K = 15 differ by one
neuron: L1 N671 against L12 N765. Yet the paper's set loses 60 explanations and the
variant's loses 28, with held-out KL 0.402 against 0.200.

This script runs the keep test and held-out KL on L1 N671, L12 N765 and random layer-1
neurons. It tests each neuron alone and with the 14 shared neurons. It also measures
pairwise and leave-one-out KL across the 14 shared neurons.

    uv run python scripts/wrapper_prune_single.py --base Qwen/Qwen2.5-0.5B \\
        --results papers/wrapper-prune/results.jsonl --device mps --seeds 3 \\
        --out papers/wrapper-prune/results-l1-n671.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_delta_keep import (  # noqa: E402
    base_columns,
    base_rows,
    cached_readings,
    changed,
    deltas,
    first_position_activations,
    probe_activations,
    run_condition,
)
from wrapper_prune import base_logprobs, mean_kl, pruned_change, random_like  # noqa: E402
from wrapper_prune_stats import variant_rows  # noqa: E402

from openinterpretability.builder.registry.tree import build_tree  # noqa: E402
from openinterpretability.core.errata import load_errata  # noqa: E402
from openinterpretability.core.paths import experiments_dir  # noqa: E402
from openinterpretability.core.schemas import AuditRecord  # noqa: E402
from openinterpretability.interference.keep import SAMPLE_TOKENS, sample_windows  # noqa: E402

TARGET_K = 15  # the prune size where the write and input sets differ by one neuron
INTERACTION_FLOOR = 0.05  # minimum excess held-out KL to run partner keep tests


def paper_k15_sets(rows: list[dict]) -> tuple[list[tuple[int, int]], tuple[int, int],
                                              tuple[int, int]]:  # fmt: skip
    """Return the shared 14 neurons, the write-only neuron and the input-only neuron at K = 15.

    Args:
        rows: The rows of ``papers/wrapper-prune/results.jsonl``.

    Returns:
        ``(shared, write_only, input_only)``, each neuron as ``(layer, index)``.

    Raises:
        ValueError: When the two K = 15 sets do not differ by one neuron each.
    """
    write_rows = variant_rows(rows, unit="write", loss="base", rank="gradient")
    input_rows = variant_rows(rows, unit="input", loss="base", rank="gradient")
    w_sum = next(r for r in write_rows if r["table"] == "summary" and r["condition"] == "top"
                 and r["k"] == TARGET_K)  # fmt: skip
    i_sum = next(r for r in input_rows if r["table"] == "summary" and r["condition"] == "top"
                 and r["k"] == TARGET_K)  # fmt: skip
    w_set = {tuple(n) for n in w_sum["neurons"]}
    i_set = {tuple(n) for n in i_sum["neurons"]}
    w_only = sorted(w_set - i_set)
    i_only = sorted(i_set - w_set)
    if len(w_only) != 1 or len(i_only) != 1:
        raise ValueError(f"Expected 1 differing neuron each, got {w_only} and {i_only}")
    return sorted(w_set & i_set), w_only[0], i_only[0]


def paper_reproducing_slugs(rows: list[dict]) -> list[str]:
    """Return the sorted slugs of the poles that reproduced on the base model in the paper.

    Args:
        rows: The rows of ``papers/wrapper-prune/results.jsonl``.

    Returns:
        Sorted pole slugs from the paper's own run.
    """
    own = variant_rows(rows, unit="write", loss="base", rank="gradient")
    return sorted({r["slug"] for r in own if r["table"] == "pole" and r["base_passes"]})


def load_paper_records(wiki_dir: Path, base_name: str, slugs: list[str]) -> list:
    """Load the standing VERIFIED records for ``slugs`` with errata applied.

    Reading only the directories of ``slugs`` avoids parsing thousands of unrelated
    records while keeping the exact standing logic of ``interference.keep.verified_records``.

    Args:
        wiki_dir: The registry root that holds ``experiments/`` and errata.
        base_name: The base model name, such as ``Qwen/Qwen2.5-0.5B``.
        slugs: Pole slugs whose experiment folders to load.

    Returns:
        Standing VERIFIED :class:`AuditRecord` instances for ``slugs``.
    """
    exp_root = experiments_dir(wiki_dir)
    raw = []
    # Parse only the requested pole folders so startup stays under a minute.
    for slug in slugs:
        folder = exp_root / slug
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.json")):
            raw.append(AuditRecord.model_validate_json(path.read_bytes()))
    raw.sort(key=lambda r: (r.verdict.timestamp, r.submission.identifier.slug))
    wanted = set(slugs)
    out = []
    for node in build_tree(raw, load_errata(wiki_dir)):
        if node.name != base_name:
            continue
        for layer in node.layers:
            for unit in layer.units:
                for standing in unit.standings.values():
                    rec = standing.lead.record
                    if (
                        unit.is_neuron
                        and standing.verified
                        and rec.submission.identifier.slug in wanted
                    ):
                        out.append(rec)
    return out


def single_plan(
    shared: list[tuple[int, int]],
    target: tuple[int, int],
    rival: tuple[int, int],
    layer_width: int,
    seeds: int,
) -> list[tuple[str, int | None, list[tuple[int, int]]]]:
    """Build the list of prune conditions to test: ``(condition, seed, neurons)``.

    Args:
        shared: The 14 neurons present in both K = 15 sets.
        target: The paper-only neuron, ``(1, 671)``.
        rival: The input-only neuron, ``(12, 765)``.
        layer_width: Number of MLP neurons in ``target``'s layer.
        seeds: Number of random neurons to draw from ``target``'s layer.

    Returns:
        Ordered list of ``(condition, seed, neurons)`` tuples.
    """
    layer = target[0]
    excluded = sorted({target, *(n for n in shared if n[0] == layer)})
    # Draw one neuron from target's layer per seed, avoiding target and any shared neuron there.
    random_draws = []
    for seed in range(seeds):
        picked = random_like(excluded, {layer: layer_width}, seed)
        random_draws.append((seed, picked[0]))
    plan: list[tuple[str, int | None, list[tuple[int, int]]]] = [
        ("none", None, []),
        ("target_alone", None, [target]),
        ("rival_alone", None, [rival]),
        ("shared14", None, sorted(shared)),
        ("shared14_plus_target", None, sorted([*shared, target])),
        ("shared14_plus_rival", None, sorted([*shared, rival])),
    ]
    for seed, rand_neuron in random_draws:
        plan.append(("layer_random_alone", seed, [rand_neuron]))
        plan.append(("shared14_plus_layer_random", seed, sorted([*shared, rand_neuron])))
    return plan


def resume_state(rows: list[dict]) -> tuple[dict[str, dict], set[tuple[str, int | None]],
                                           set[tuple[int, int]], list[dict]]:  # fmt: skip
    """Extract already-computed base readings, conditions, profiles and KL rows for resume.

    Args:
        rows: Existing rows loaded from ``--out``.

    Returns:
        ``(on_base, done_conditions, done_profiles, kl_rows)``.
    """
    on_base = {r["slug"]: r["readings"] for r in rows if r.get("table") == "base"}
    done_conds = {(r["condition"], r["seed"]) for r in rows if r.get("table") == "summary"}
    done_profiles = {
        (int(r["layer"]), int(r["neuron"])) for r in rows if r.get("table") == "neuron_profile"
    }
    kl_rows = [r for r in rows if r.get("table") == "kl_interaction"]
    return on_base, done_conds, done_profiles, kl_rows


def _interaction_row(
    target: tuple[int, int],
    partner: tuple[int, int],
    kls: dict[str, tuple[float, float]],
) -> dict:
    """Format one ``kl_interaction`` row from its measured ``(score_kl, held_kl)`` pairs.

    Args:
        target: Paper-only neuron ``(layer, index)``.
        partner: Shared-14 partner ``(layer, index)``.
        kls: Mapping with keys ``none``, ``target``, ``partner``, ``pair``, ``full15``, ``loo``.

    Returns:
        One ``kl_interaction`` dictionary with rounded KL values and pairwise excesses.
    """
    base_s, base_h = kls["none"]
    tgt_s, tgt_h = kls["target"]
    p_s, p_h = kls["partner"]
    pair_s, pair_h = kls["pair"]
    full_s, full_h = kls["full15"]
    loo_s, loo_h = kls["loo"]
    # Four-point interaction contrast: pair rise minus the sum of both single-neuron rises.
    excess_h = (pair_h - base_h) - ((tgt_h - base_h) + (p_h - base_h))
    excess_s = (pair_s - base_s) - ((tgt_s - base_s) + (p_s - base_s))
    return {
        "table": "kl_interaction",
        "target": list(target),
        "partner": list(partner),
        "none_score_kl": round(base_s, 6),
        "none_held_kl": round(base_h, 6),
        "target_score_kl": round(tgt_s, 6),
        "target_held_kl": round(tgt_h, 6),
        "partner_score_kl": round(p_s, 6),
        "partner_held_kl": round(p_h, 6),
        "pair_score_kl": round(pair_s, 6),
        "pair_held_kl": round(pair_h, 6),
        "pair_excess_score_kl": round(excess_s, 6),
        "pair_excess_held_kl": round(excess_h, 6),
        "full15_score_kl": round(full_s, 6),
        "full15_held_kl": round(full_h, 6),
        "loo_score_kl": round(loo_s, 6),
        "loo_held_kl": round(loo_h, 6),
    }


def pairwise_kl_diagnostics(
    model,
    delta: dict,
    shared: list[tuple[int, int]],
    target: tuple[int, int],
    windows: list[torch.Tensor],
    base_lp: list[torch.Tensor],
    held_windows: list[torch.Tensor],
    held_lp: list[torch.Tensor],
    device: str,
) -> list[dict]:
    """Measure single, pairwise and leave-one-out KL for each neuron in ``shared`` with ``target``.

    Args:
        model: Base model modified in place inside ``changed``.
        delta: Instruct minus base weights.
        shared: The 14 shared neurons.
        target: The paper-only neuron, ``(1, 671)``.
        windows: Scoring corpus windows.
        base_lp: Base log-probabilities on ``windows``.
        held_windows: Held-out corpus windows.
        held_lp: Base log-probabilities on ``held_windows``.
        device: Torch device name.

    Returns:
        List of ``kl_interaction`` rows, one per neuron in ``shared``.
    """

    def _kls(neurons: list[tuple[int, int]]) -> tuple[float, float]:
        """Return ``(score_kl, held_kl)`` when ``neurons`` are write-pruned.

        Args:
            neurons: Neurons whose write columns to zero.

        Returns:
            ``(score_kl, held_kl)`` tuple.
        """
        with changed(model, pruned_change(delta, model, neurons, "write")):
            s_kl = mean_kl(model, windows, base_lp, device)
            h_kl = mean_kl(model, held_windows, held_lp, device)
        return s_kl, h_kl

    fixed = {
        "none": _kls([]),
        "target": _kls([target]),
        "full15": _kls(full_set := sorted([*shared, target])),
    }
    out = []
    # Measure each partner alone, paired with target, and dropped from the 15-neuron set.
    for partner in shared:
        kls = {
            **fixed,
            "partner": _kls([partner]),
            "pair": _kls(sorted([target, partner])),
            "loo": _kls([n for n in full_set if n != partner]),
        }
        out.append(_interaction_row(target, partner, kls))
    return out


def top_interaction_partner(
    rows: list[dict], floor: float = INTERACTION_FLOOR
) -> tuple[int, int] | None:
    """Return the partner with the largest excess held-out KL if it meets ``floor``.

    Args:
        rows: Output of :func:`pairwise_kl_diagnostics`.
        floor: Minimum ``pair_excess_held_kl`` required to return a partner.

    Returns:
        ``(layer, neuron)`` of the strongest partner, or ``None``.
    """
    if not rows:
        return None
    best = max(rows, key=lambda r: r["pair_excess_held_kl"])
    if best["pair_excess_held_kl"] < floor:
        return None
    return int(best["partner"][0]), int(best["partner"][1])


def neuron_profile(
    runner, delta: dict, batches: list[torch.Tensor], neuron: tuple[int, int]
) -> dict:
    """Record basic weight and corpus activation statistics for ``neuron`` on the instruct model.

    Args:
        runner: Loaded base model runner.
        delta: Instruct minus base weights.
        batches: Corpus windows from ``sample_windows``.
        neuron: ``(layer, index)`` to profile.

    Returns:
        A ``neuron_profile`` row with norms, activation quantiles and position-0 share.
    """
    layer_idx, idx = neuron
    with changed(runner.model, delta):
        w = runner.model.model.layers[layer_idx].mlp.down_proj.weight.detach().float()
        col_norm = float(w[:, idx].norm().cpu())
        med_norm = float(w.norm(dim=0).median().cpu())
        acts = []
        pos0 = []
        # Record MLP hidden activations across the corpus sample to check for position-0 spikes.
        for batch in batches:
            got = runner.layer_activations({"input_ids": batch}, [layer_idx])[layer_idx]
            vals = got[:, :, idx].detach().float().cpu()
            pos0.append(vals[:, 0])
            acts.append(vals[:, 1:].reshape(-1))
    all_pos0 = torch.cat(pos0)
    all_rest = torch.cat(acts)
    return {
        "table": "neuron_profile",
        "layer": layer_idx,
        "neuron": idx,
        "column_norm": round(col_norm, 4),
        "layer_median_norm": round(med_norm, 4),
        "pos0_mean": round(float(all_pos0.mean()), 4),
        "pos0_abs_max": round(float(all_pos0.abs().max()), 4),
        "rest_mean": round(float(all_rest.mean()), 4),
        "rest_abs_max": round(float(all_rest.abs().max()), 4),
        "rest_q99_abs": round(float(torch.quantile(all_rest.abs(), 0.99)), 4),
    }


def _write_rows(out: Path, lines: list[dict]) -> None:
    """Write ``lines`` as JSONL to ``out``.

    Args:
        out: Output file path.
        lines: JSON-serialisable rows.
    """
    out.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")


@click.command()
@click.option("--base", "base_name", required=True, help="The base model, e.g. Qwen/Qwen2.5-0.5B.")
@click.option("--results", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True, help="The paper's results.jsonl.")  # fmt: skip
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
@click.option("--seeds", default=3, show_default=True, help="Random layer-1 neurons to compare.")
@click.option("--resume", is_flag=True, help="Reuse completed rows in --out.")
def main(  # long-function: one run loads both models once and runs every condition in order.
    base_name: str,
    results: Path,
    wiki_dir: Path,
    out: Path,
    device: str,
    seeds: int,
    resume: bool,
) -> None:
    """Prune L1 N671 alone and with the 14 shared K = 15 neurons, and compare with controls.

    Args:
        base_name: The base model name. Its instruct twin is ``<base_name>-Instruct``.
        results: Path to ``papers/wrapper-prune/results.jsonl``.
        wiki_dir: Registry folder holding ``experiments/`` and errata.
        out: Output JSONL file, rewritten after each condition.
        device: Torch device, such as ``mps`` or ``cuda``.
        seeds: Number of random layer-1 neurons to draw as controls.
        resume: When True, reuse completed rows already in ``out``.
    """
    from openinterpretability.cli import _load_runner

    paper_rows = [
        json.loads(line) for line in results.read_text(encoding="utf-8").splitlines() if line
    ]
    shared, target, rival = paper_k15_sets(paper_rows)
    slugs = paper_reproducing_slugs(paper_rows)
    records = load_paper_records(wiki_dir, base_name, slugs)
    click.echo(f"Loaded {len(records)}/{len(slugs)} paper poles", err=True)

    lines: list[dict] = []
    if resume and out.exists():
        lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    on_base, done_conds, done_profiles, diag = resume_state(lines)

    runner = _load_runner(base_name, device, "float32", None)
    other = _load_runner(f"{base_name}-Instruct", "cpu", "float32", None)
    delta = deltas(runner.model, other.model)
    del other

    batches = sample_windows(runner.tokenizer)
    held = sample_windows(runner.tokenizer, 2 * SAMPLE_TOKENS)[len(batches) :]
    windows = [row.unsqueeze(0) for b in batches for row in b]
    held_windows = [row.unsqueeze(0) for b in held for row in b]

    base = base_columns(runner, batches, records)
    if len(on_base) < len(records):
        cache = probe_activations(runner, records)
        firsts = first_position_activations(runner, records)
        on_base = {
            r.submission.identifier.slug: cached_readings(runner, r, cache, firsts) for r in records
        }
        lines = base_rows(records, on_base, base_name)
    score_lp = base_logprobs(runner.model, windows, device)
    held_lp = base_logprobs(runner.model, held_windows, device)

    def _run_cond(condition: str, seed: int | None, neurons: list[tuple[int, int]]) -> None:
        """Run the keep test and held-out KL for one prune condition and save ``out``.

        Args:
            condition: Condition label.
            seed: Random seed, or ``None``.
            neurons: Neurons whose write columns to zero.
        """
        if (condition, seed) in done_conds:
            return
        fields = {"model": base_name, "condition": condition, "k": len(neurons), "seed": seed,
                  "sample_tokens": SAMPLE_TOKENS}  # fmt: skip
        change = pruned_change(delta, runner.model, neurons, "write")
        rows = run_condition(runner, batches, records, base, on_base, change, fields)
        with changed(runner.model, change):
            rows[0]["held_kl"] = round(mean_kl(runner.model, held_windows, held_lp, device), 6)
            rows[0]["score_kl"] = round(mean_kl(runner.model, windows, score_lp, device), 6)
        rows[0]["neurons"] = [list(n) for n in neurons]
        lines.extend(rows)
        done_conds.add((condition, seed))
        click.echo(json.dumps({k: v for k, v in rows[0].items()
                               if k not in ("flipped", "neurons")}), err=True)  # fmt: skip
        _write_rows(out, lines)

    # Profile target and rival, and run pairwise KL diagnostics before slower keep-test controls.
    for unit in (target, rival):
        if unit not in done_profiles:
            lines.append(neuron_profile(runner, delta, batches, unit))
            done_profiles.add(unit)
    if not diag:
        diag = pairwise_kl_diagnostics(
            runner.model, delta, shared, target, windows, score_lp, held_windows, held_lp, device
        )
        lines.extend(diag)
        _write_rows(out, lines)
        click.echo(f"Wrote {len(diag)} pairwise KL interaction rows", err=True)

    layer_width = runner.model.model.layers[target[0]].mlp.down_proj.weight.shape[1]
    for condition, seed, neurons in single_plan(shared, target, rival, layer_width, seeds):
        _run_cond(condition, seed, neurons)

    partner = top_interaction_partner(diag)
    if partner is not None:
        if partner not in done_profiles:
            lines.append(neuron_profile(runner, delta, batches, partner))
            done_profiles.add(partner)
        _run_cond("partner_alone", None, [partner])
        _run_cond("partner_plus_target", None, sorted([partner, target]))
        _run_cond(
            "shared14_minus_partner_plus_target",
            None,
            sorted([n for n in shared if n != partner] + [target]),
        )


if __name__ == "__main__":
    main()
