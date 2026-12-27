"""Experiment 3 (norm-matched and 5% weight-triage ablation) for reasoning-core study (#15322)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import click
import numpy as np
import torch
from reasoning_core_helpers import (
    ABLATION_MODELS,
    FACTUAL_PROMPTS,
    REASONING_PROMPTS,
    SEED,
    _fit_logistic,
    _predict_logistic,
    compute_layer_weight_stats,
    load_coded_verified_neurons,
    match_by_norm,
)


def _load_runner(model_name: str):
    """Load a ``NeuronHookRunner`` on MPS when available.

    Args:
        model_name: Hugging Face model identifier.
    """
    from openinterpretability.cli import _load_runner as cli_load_runner

    device = "mps" if torch.backends.mps.is_available() else "auto"
    return cli_load_runner(model_name, device, "float32")


def _load_corpus_texts(corpus_path: Path) -> list[str]:
    """Load raw text strings from a JSONL corpus file.

    Args:
        corpus_path: Path to the JSONL corpus file.
    """
    texts = []
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            texts.append(json.loads(line)["text"])
    return texts


def _eval_prompt_battery(  # long-function: scores accuracy, log-prob, and entropy per prompt
    runner, prompts: tuple[tuple[str, str, str], ...], interventions=None
) -> dict[str, Any]:
    """Evaluate a prompt battery for accuracy, mean target log-prob, and mean entropy.

    Args:
        runner: Active ``NeuronHookRunner``.
        prompts: Sequence of ``(prompt, expected_target, sub_type)`` tuples.
        interventions: Optional per-layer hook dict for mean ablation.
    """
    from openinterpretability.explain import logits_with

    correct = 0
    log_probs: list[float] = []
    entropies: list[float] = []
    per_prompt: list[dict[str, Any]] = []
    # Score every prompt on the first token of its expected continuation.
    for prompt, expected, sub_type in prompts:
        target_ids = runner.tokenizer.encode(expected, add_special_tokens=False)
        target_id = target_ids[0]
        logits = logits_with(runner, prompt, interventions, -1).float()
        probs = torch.softmax(logits, dim=-1)
        log_p = torch.log_softmax(logits, dim=-1)
        top_id = int(logits.argmax())
        is_right = top_id == target_id
        correct += int(is_right)
        lp = float(log_p[target_id])
        ent = float(-(probs * log_p).sum())
        log_probs.append(lp)
        entropies.append(ent)
        per_prompt.append(
            {
                "prompt": prompt,
                "expected": expected,
                "sub_type": sub_type,
                "target_id": target_id,
                "top_id": top_id,
                "correct": is_right,
                "target_log_prob": lp,
                "entropy": ent,
            }
        )
    return {
        "n": len(prompts),
        "correct": correct,
        "accuracy": correct / len(prompts),
        "mean_log_prob": float(np.mean(log_probs)),
        "mean_entropy": float(np.mean(entropies)),
        "per_prompt": per_prompt,
    }


def _score_benchmark_with_hooks(runner, benchmark, items, interventions) -> dict[str, Any]:
    """Score a capability benchmark with optional neuron-ablation hooks.

    Args:
        runner: Active ``NeuronHookRunner``.
        benchmark: ``CapabilityBenchmark`` definition.
        items: List of benchmark ``Question`` items.
        interventions: Optional per-layer hook dict, or None for baseline.
    """
    from openinterpretability.capability.run import score_items

    if interventions is None:
        results = score_items(runner.model, runner.tokenizer, benchmark, items)
    else:
        with runner.hooks(interventions=interventions):
            results = score_items(runner.model, runner.tokenizer, benchmark, items)
    right = results.count("1")
    return {"right": right, "items": len(results), "accuracy": right / len(results)}


def run_ablate(  # long-function: runs norm-matched, random, and 5% triage arms
    wiki_dir: Path, codebook_jsonl: Path, corpus_path: Path, out: Path | None = None
) -> list[dict[str, Any]]:
    """Run Experiment 3: norm-matched family ablation and full-model weight-triage ablation.

    Args:
        wiki_dir: Path to the ``wiki/`` archive.
        codebook_jsonl: Path to ``codes-v0.1.jsonl``.
        corpus_path: Path to ``corpus.jsonl`` for mean activations.
        out: Optional JSONL output path for streaming per-model rows.
    """
    from openinterpretability.capability.definitions import ARC_EASY, LAMBADA
    from openinterpretability.capability.run import read_items
    from openinterpretability.explain import unit_means

    by_model = load_coded_verified_neurons(wiki_dir, codebook_jsonl)
    corpus_texts = _load_corpus_texts(corpus_path)

    arc_all = read_items(ARC_EASY)
    lambada_all = read_items(LAMBADA)
    arc_idx = sorted(random.Random(SEED).sample(range(len(arc_all)), 500))
    arc_items = [arc_all[i] for i in arc_idx]
    lambada_idx = sorted(random.Random(SEED).sample(range(len(lambada_all)), 500))
    lambada_items = [lambada_all[i] for i in lambada_idx]
    arc_sub_items = arc_items

    rows: list[dict[str, Any]] = []

    for model_name in ABLATION_MODELS:
        click.echo(f"[ablate] {model_name}", err=True)
        runner = _load_runner(model_name)
        means = unit_means(runner, model_name, corpus_texts, 20_000)
        wstats = compute_layer_weight_stats(runner)
        n_layers = runner.n_layers

        units = by_model.get(model_name, [])
        for u in units:
            u["out_norm"] = float(wstats[u["layer"]]["out_norm"][u["neuron"]])

        encyc_all = [u for u in units if u["family"] == "encyclopedic"]
        core_all = [u for u in units if u["family"] == "reasoning_core"]
        matched_core, matched_encyc = match_by_norm(core_all, encyc_all)
        n_match = len(matched_core)

        # Build 3 random controls matched by layer distribution and nearest norm
        verified_keys = {(u["layer"], u["neuron"], u["pole"]) for u in units}
        random_sets: list[list[tuple[int, int, str]]] = []
        for s_idx in range(3):
            rng = random.Random(SEED + s_idx)
            r_units: list[tuple[int, int, str]] = []
            used = set(verified_keys)
            for ref in matched_core:
                la = ref["layer"]
                d_mlp = len(wstats[la]["out_norm"])
                cands = [i for i in range(d_mlp) if (la, i, ref["pole"]) not in used]
                sample_cands = rng.sample(cands, min(64, len(cands)))
                best = min(
                    sample_cands,
                    key=lambda i: abs(float(wstats[la]["out_norm"][i]) - ref["out_norm"]),
                )
                key = (la, best, ref["pole"])
                used.add(key)
                r_units.append(key)
            random_sets.append(r_units)

        arms: list[tuple[str, list[tuple[int, int, str]] | None]] = [
            ("baseline", None),
            (
                "ablate_encyclopedic",
                [(u["layer"], u["neuron"], u["pole"]) for u in matched_encyc],
            ),
            (
                "ablate_reasoning_core",
                [(u["layer"], u["neuron"], u["pole"]) for u in matched_core],
            ),
        ]
        for s_idx, r_units in enumerate(random_sets):
            arms.append((f"ablate_random_{s_idx}", r_units))

        arm_results: dict[str, dict[str, Any]] = {}
        for arm_name, unit_list in arms:
            click.echo(f"  [{model_name}] arm={arm_name}", err=True)
            interventions = None
            if unit_list is not None:
                interventions = _fast_mean_ablation(unit_list, means)
            ev_f = _eval_prompt_battery(runner, FACTUAL_PROMPTS, interventions)
            ev_r = _eval_prompt_battery(runner, REASONING_PROMPTS, interventions)
            arc_res = _score_benchmark_with_hooks(runner, ARC_EASY, arc_items, interventions)
            lam_res = _score_benchmark_with_hooks(runner, LAMBADA, lambada_items, interventions)
            arm_results[arm_name] = {
                "n_units": 0 if unit_list is None else len(unit_list),
                "factual_acc": ev_f["accuracy"],
                "factual_log_prob": ev_f["mean_log_prob"],
                "factual_entropy": ev_f["mean_entropy"],
                "reasoning_acc": ev_r["accuracy"],
                "reasoning_log_prob": ev_r["mean_log_prob"],
                "reasoning_entropy": ev_r["mean_entropy"],
                "arc_easy_acc": arc_res["accuracy"],
                "arc_easy_right": arc_res["right"],
                "lambada_acc": lam_res["accuracy"],
                "lambada_right": lam_res["right"],
            }

        # Full-model weight-triage ablation (top-5% predicted encyclopedic vs reasoning-core)
        train_x = []
        train_y = []
        for u in encyc_all + core_all:
            la, idx = u["layer"], u["neuron"]
            ws = wstats[la]
            train_x.append(
                [
                    math.log(max(float(ws["out_norm"][idx]), 1e-12)),
                    math.log(max(float(ws["vocab_kurtosis"][idx]), 1e-12)),
                    float(ws["vocab_skew"][idx]),
                    float(ws["unembed_span_share"][idx]),
                    la / max(1, n_layers - 1),
                ]
            )
            train_y.append(1 if u["family"] == "reasoning_core" else 0)
        w_clf, m_clf, s_clf = _fit_logistic(
            np.asarray(train_x, dtype=np.float64), np.asarray(train_y, dtype=np.int64), l2=1.0
        )

        all_neurons: list[tuple[int, int]] = []
        all_feats: list[list[float]] = []
        for la in range(n_layers):
            ws = wstats[la]
            d_mlp = len(ws["out_norm"])
            rel_l = la / max(1, n_layers - 1)
            for idx in range(d_mlp):
                all_neurons.append((la, idx))
                all_feats.append(
                    [
                        math.log(max(float(ws["out_norm"][idx]), 1e-12)),
                        math.log(max(float(ws["vocab_kurtosis"][idx]), 1e-12)),
                        float(ws["vocab_skew"][idx]),
                        float(ws["unembed_span_share"][idx]),
                        rel_l,
                    ]
                )
        probs_core = _predict_logistic(np.asarray(all_feats, dtype=np.float64), w_clf, m_clf, s_clf)
        k_carve = max(1, int(0.05 * len(all_neurons)))
        order = np.argsort(probs_core)
        top_encyc_idx = order[:k_carve]
        top_core_idx = order[-k_carve:]
        rand_carve_idx = random.Random(SEED).sample(range(len(all_neurons)), k_carve)

        triage_results: dict[str, dict[str, Any]] = {}
        for tname, idxs in (
            ("triage_encyclopedic_5pct", top_encyc_idx),
            ("triage_reasoning_core_5pct", top_core_idx),
            ("triage_random_5pct", rand_carve_idx),
        ):
            click.echo(f"  [{model_name}] triage={tname} ({len(idxs)} neurons)", err=True)
            # Ablate both poles of each selected neuron
            u_list = []
            for i in idxs:
                la, n_idx = all_neurons[int(i)]
                u_list.append((la, n_idx, "positive"))
                u_list.append((la, n_idx, "negative"))
            interventions = _fast_mean_ablation(u_list, means)
            ev_f = _eval_prompt_battery(runner, FACTUAL_PROMPTS, interventions)
            ev_r = _eval_prompt_battery(runner, REASONING_PROMPTS, interventions)
            arc_sub = _score_benchmark_with_hooks(runner, ARC_EASY, arc_sub_items, interventions)
            triage_results[tname] = {
                "n_neurons": len(idxs),
                "factual_acc": ev_f["accuracy"],
                "factual_log_prob": ev_f["mean_log_prob"],
                "factual_entropy": ev_f["mean_entropy"],
                "reasoning_acc": ev_r["accuracy"],
                "reasoning_log_prob": ev_r["mean_log_prob"],
                "reasoning_entropy": ev_r["mean_entropy"],
                "arc_easy_500_acc": arc_sub["accuracy"],
            }
        # Baseline on arc_sub_items is identical to arm_results["baseline"]["arc_easy_acc"]
        triage_results["baseline_arc_500_acc"] = {
            "arc_easy_500_acc": arm_results["baseline"]["arc_easy_acc"]
        }

        del runner
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        row = {
            "experiment": "ablation",
            "model": model_name,
            "n_matched": n_match,
            "arc_n": len(arc_items),
            "lambada_n": len(lambada_items),
            "encyclopedic_mean_norm": float(np.mean([u["out_norm"] for u in matched_encyc])),
            "reasoning_core_mean_norm": float(np.mean([u["out_norm"] for u in matched_core])),
            "arms": arm_results,
            "triage_5pct": triage_results,
        }
        rows.append(row)
        if out is not None:
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
    return rows


def _fast_mean_ablation(  # long-function: vectorized per-layer mean-ablation hooks
    units: list[tuple[int, int, str]], means
) -> dict[int, Any]:
    """Build vectorized mean-ablation hooks matching ``openinterpretability.explain.mean_ablation``.

    Args:
        units: List of ``(layer, neuron_idx, pole)`` tuples to mean-ablate.
        means: ``Means`` object containing per-layer neuron mean activations.
    """
    # Group poles by layer so each layer runs at most two vectorized GPU index ops.
    by_layer: dict[int, tuple[list[int], list[int]]] = {}
    for layer, idx, pole in units:
        pos_list, neg_list = by_layer.setdefault(layer, ([], []))
        if pole == "positive":
            pos_list.append(idx)
        else:
            neg_list.append(idx)

    hooks: dict[int, Any] = {}
    for layer, (pos_list, neg_list) in by_layer.items():
        layer_mean = means.neurons[layer]
        pos_t = torch.tensor(pos_list, dtype=torch.long) if pos_list else None
        neg_t = torch.tensor(neg_list, dtype=torch.long) if neg_list else None

        def _make_hook(lm: torch.Tensor, pt: torch.Tensor | None, nt: torch.Tensor | None):
            """Bind layer mean and pole index tensors into a forward hook.

            Args:
                lm: Layer corpus mean activation tensor.
                pt: Positive-pole neuron indices, or None.
                nt: Negative-pole neuron indices, or None.
            """

            def intervene(act: torch.Tensor) -> torch.Tensor:
                """Replace active listed poles after token 0 with corpus means.

                Args:
                    act: Layer activation tensor of shape ``[batch, seq, d_mlp]``.
                """
                # Leave token 0 untouched to match attribution's first-token exclusion.
                if act.shape[1] <= 1:
                    return act
                out = act.clone()
                lm_dev = lm.to(device=act.device, dtype=act.dtype)
                if pt is not None:
                    p_dev = pt.to(act.device)
                    sub = out[:, 1:, p_dev]
                    out[:, 1:, p_dev] = torch.where(sub > 0, lm_dev[p_dev], sub)
                if nt is not None:
                    n_dev = nt.to(act.device)
                    sub = out[:, 1:, n_dev]
                    out[:, 1:, n_dev] = torch.where(sub < 0, lm_dev[n_dev], sub)
                return out

            return intervene

        # Bind each layer's hook with its own tensors so loop variables do not alias.
        hooks[layer] = _make_hook(layer_mean, pos_t, neg_t)
    return hooks
