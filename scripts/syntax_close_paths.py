"""Find what reads the signal of GPT-2's L2 N676+ that round brackets are still open.

The numbers behind *Where the model reads L2 N676+* and *Closing too many* in
papers/syntax-positive-controls/README.md. Each item is a written call with ``depth``
round brackets open, followed by the model's most probable closing token, as in
``syntax_followups.py``. At depths 3 to 5, that token leaves brackets open, and the model
gives a high probability to one more closer. With L2 N676+ ablated, it does not.

- ``close_positions``: ablate the pole at every token, at the closer only, or before it.
- ``close_paths``: patch one later component (an attention head or an MLP) at a time.
  Noising puts the component's output from the ablated run into the clean run. Denoising
  puts the clean output into the ablated run. Both patch every position.
- ``close_done``: read the round-depth poles after the model closes every bracket. Then
  ablate each pole, to find what keeps the probability of one more closer up.
- ``close_via_l3h5``: noise L3H5, and hold one later component at its clean output.
- ``close_balance``: scale the push (L2 N676+) or the brake (L2 N1195+).
- ``close_l8_neurons``: rank L8 neurons by attribution, then patch the top ones exactly.

The measure is the log-odds of a closer: the log of P(a token that starts with ``)``)
over P(any other token).

    P=papers/syntax-positive-controls
    uv run python scripts/syntax_close_paths.py --results $P/results.followups.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import torch
from syntax_close_paths_helpers import (
    POLE,
    READER,
    TARGET_LAYER,
    ablate_at,
    chain_items,
    components,
    hold_neuron,
    log_odds,
    mean_log_odds,
    noise_reader,
    patch,
    record,
    run_cached,
    scale_pole,
)
from syntax_followups import counts_for
from syntax_probes import ROUND_DEPTH_POLES, _rounded, ablate_poles

from openinterpretability.cli import _load, resolve_device
from openinterpretability.harness.attention_kernels import exact_attention_grads
from openinterpretability.harness.hooks import pole_strength

__all__ = [
    "BRAKE",
    "CHAIN_DEPTHS",
    "EXACT_NEURONS",
    "MODEL",
    "POLE",
    "READER",
    "SCALES",
    "TARGET_LAYER",
    "TOP_COMPONENTS",
    "WRITES",
    "ablate_at",
    "attribution_of",
    "balance_rows",
    "chain_items",
    "component_shares",
    "components",
    "done_rows",
    "hold_neuron",
    "log_odds",
    "main",
    "mean_log_odds",
    "neuron_rows",
    "noise_reader",
    "patch",
    "path_rows",
    "position_rows",
    "record",
    "run_cached",
    "scale_pole",
    "via_reader_rows",
]

MODEL = "openai-community/gpt2"
CHAIN_DEPTHS = (3, 4, 5)  # the depths at which the first closer leaves brackets open
WRITES = (
    "close_positions",
    "close_paths",
    "close_done",
    "close_via_l3h5",
    "close_balance",
    "close_l8_neurons",
)
EXACT_NEURONS = 10  # neurons checked by exact patching, after attribution
SCALES = (0.5, 1.5, 2.0)  # factors for the pole strengths in the balance test
BRAKE = ROUND_DEPTH_POLES[1]  # L2 N1195+
TOP_COMPONENTS = 12


def position_rows(runner, items: dict[int, list[torch.Tensor]]) -> list[dict]:
    """Return the mean log-odds of a closer with the pole ablated at each set of positions.

    Args:
        runner: The model runner.
        items: Prompt tensors grouped by bracket depth.
    """
    rows = []
    layer = POLE[0]
    for depth, found in items.items():
        row = {"kind": "close_positions", "depth": depth, "items": len(found)}
        row["clean"] = sum(log_odds(runner, ids) for ids in found) / len(found)
        for positions in ("all", "last", "before"):
            changes = {layer: ablate_at(positions)}
            row[positions] = sum(log_odds(runner, ids, interventions=changes) for ids in found)
            row[positions] /= len(found)
        rows.append(_rounded(row))
    return rows


def component_shares(runner, found, clean_runs, ablated_runs, clean, ablated) -> list[dict]:
    """Return each component's noising and denoising share of the ablation's effect.

    Args:
        runner: The model runner.
        found: Prompt token id tensors for one depth.
        clean_runs: Cached clean component outputs per prompt.
        ablated_runs: Cached ablated component outputs per prompt.
        clean: Mean clean log-odds over ``found``.
        ablated: Mean ablated log-odds over ``found``.
    """
    width, gap = runner.head_dim(0), clean - ablated
    changes = {POLE[0]: ablate_at("all")}
    shares = []
    for kind, layer, head in components(runner):
        noised = mean_log_odds(
            runner, found, [patch(a, kind, layer, head, width) for a in ablated_runs]
        )
        restored = [
            patch(c, kind, layer, head, width) | {"interventions": changes} for c in clean_runs
        ]
        denoised = mean_log_odds(runner, found, restored)
        name = f"L{layer}H{head}" if kind == "head" else f"L{layer} MLP"
        shares.append(
            {
                "component": name,
                "noise": (clean - noised) / gap,
                "denoise": (denoised - ablated) / gap,
            }
        )
    shares.sort(key=lambda s: -max(s["noise"], s["denoise"]))
    return shares


def path_rows(runner, items: dict[int, list[torch.Tensor]]) -> list[dict]:
    """Return each component's share of the ablation's effect, by noising and denoising.

    ``noise`` is the drop in log-odds when the component alone takes its ablated output,
    over the drop when the pole is ablated. ``denoise`` is the recovery when the
    component alone takes its clean output in the ablated run, over the same drop.

    Args:
        runner: The model runner.
        items: Prompt tensors grouped by bracket depth.
    """
    rows = []
    for depth, found in items.items():
        clean_runs = [run_cached(runner, ids, False) for ids in found]
        ablated_runs = [run_cached(runner, ids, True) for ids in found]
        clean = mean_log_odds(runner, found, [{}] * len(found))
        changes = {"interventions": {POLE[0]: ablate_at("all")}}
        ablated = mean_log_odds(runner, found, [changes] * len(found))
        shares = component_shares(runner, found, clean_runs, ablated_runs, clean, ablated)
        row = {"kind": "close_paths", "depth": depth, "items": len(found), "clean": clean}
        row |= {"ablated": ablated, "top": shares[:TOP_COMPONENTS], "all": shares}
        rows.append(_rounded(row))
    return rows


def done_rows(runner, items: dict[int, list[torch.Tensor]]) -> list[dict]:
    """Return the poles' strength once every bracket is closed, and each pole's effect.

    ``strength`` is each round-depth pole's mean strength at the last closer. ``ablated``
    is the mean log-odds of one more closer with that pole ablated at every token.

    Args:
        runner: The model runner.
        items: Closed prompt tensors grouped by bracket depth.
    """
    rows = []
    layers = sorted({layer for layer, _, _ in ROUND_DEPTH_POLES})
    for depth, found in items.items():
        strengths = {f"L{lay} N{n}+": 0.0 for lay, n, _ in ROUND_DEPTH_POLES}
        for ids in found:
            _, cache = runner.run_with_cache(ids.unsqueeze(0), layers)
            for lay, n, pole in ROUND_DEPTH_POLES:
                value = float(pole_strength(cache[lay][0, -1, n], pole))
                strengths[f"L{lay} N{n}+"] += value / len(found)
        row = {
            "kind": "close_done",
            "depth": depth,
            "items": len(found),
            "clean": sum(log_odds(runner, ids) for ids in found) / len(found),
            "strength": strengths,
            "ablated": {},
        }
        for lay, n, pole in ROUND_DEPTH_POLES:
            changes = ablate_poles(((lay, n, pole),))
            mean = sum(log_odds(runner, ids, interventions=changes) for ids in found) / len(found)
            row["ablated"][f"L{lay} N{n}+"] = mean
        rows.append(_rounded(row))
    return rows


def via_reader_rows(runner, items: dict[int, list[torch.Tensor]]) -> list[dict]:
    """Return the share of L3H5's effect that flows through each later component.

    Noising L3H5 alone (its output from the ablated run) lowers the log-odds by a drop.
    Holding one later component at its clean output at the same time leaves a smaller
    drop. The share is the part of the drop that the held component removes.

    Args:
        runner: The model runner.
        items: Prompt tensors grouped by bracket depth.
    """
    width, layer = runner.head_dim(0), READER[1]
    rows = []
    for depth, found in items.items():
        clean_runs = [run_cached(runner, ids, False) for ids in found]
        ablated_runs = [run_cached(runner, ids, True) for ids in found]
        clean = mean_log_odds(runner, found, [{}] * len(found))
        drop = clean - noise_reader(runner, found, ablated_runs)
        shares = []
        for kind, at, h in components(runner):
            if at < layer or (kind == "head" and at == layer):
                continue  # only components that run after the reader can carry it
            held = [patch(c, kind, at, h, width) for c in clean_runs]
            after = clean - noise_reader(runner, found, ablated_runs, held)
            name = f"L{at}H{h}" if kind == "head" else f"L{at} MLP"
            shares.append({"component": name, "share": (drop - after) / drop})
        shares.sort(key=lambda x: -x["share"])
        row = {"kind": "close_via_l3h5", "depth": depth, "items": len(found), "drop": drop}
        rows.append(_rounded(row | {"top": shares[:TOP_COMPONENTS]}))
    return rows


def balance_rows(runner, open_items: dict, closed_items: dict) -> list[dict]:
    """Return the log-odds of a closer with the push or the brake scaled.

    The push is L2 N676+ and the brake is L2 N1195+. ``open`` is after the first closer,
    with brackets still open: the model should close more. ``closed`` is after every
    bracket is closed: the model should not.

    Args:
        runner: The model runner.
        open_items: Open-state prompt tensors grouped by depth.
        closed_items: Closed-state prompt tensors grouped by depth.
    """
    rows = []
    for depth in CHAIN_DEPTHS:
        row = {"kind": "close_balance", "depth": depth}
        for state, items in (("open", open_items[depth]), ("closed", closed_items[depth])):
            row[state] = {"model": sum(log_odds(runner, ids) for ids in items) / len(items)}
            for name, pole in (("push", POLE), ("brake", BRAKE)):
                for factor in SCALES:
                    changes = {pole[0]: scale_pole(pole, factor)}
                    value = sum(log_odds(runner, ids, interventions=changes) for ids in items)
                    row[state][f"{name} x{factor}"] = value / len(items)
        rows.append(_rounded(row))
    return rows


def attribution_of(runner, found, ablated_runs) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Return each L8 neuron's attribution, and each item's clean L8 activations.

    Take the run with L3H5 noised. For each neuron, multiply the gradient of the log-odds
    by the change of its activation from that run to the clean run. Sum over positions.

    Args:
        runner: The model runner.
        found: Prompt token id tensors for one depth.
        ablated_runs: Cached ablated component outputs per prompt.
    """
    width = runner.head_dim(0)
    _, layer, head = READER
    attribution = torch.zeros(runner.mlp_width(TARGET_LAYER))
    clean_acts = []
    for ids, a in zip(found, ablated_runs, strict=True):
        _, cache = runner.run_with_cache(ids.unsqueeze(0), [TARGET_LAYER])
        clean_acts.append(cache[TARGET_LAYER][0].float().cpu())
        store: dict = {}

        def keep(act: torch.Tensor, store=store) -> torch.Tensor:
            """Clone ``act`` with gradients enabled and save it in ``store``.

            Args:
                act: Layer 8 MLP activations tensor.
                store: Dict holding the cloned tensor for gradient lookup.
            """
            store["act"] = act.detach().clone().requires_grad_(True)
            return store["act"]

        hooks = patch(a, "head", layer, head, width)
        with (
            torch.enable_grad(),
            runner.hooks(interventions={TARGET_LAYER: keep}, **hooks),
            exact_attention_grads(runner.device),
        ):
            probs = runner.forward(runner.encode(ids.unsqueeze(0)))[0, -1].float().softmax(-1)
            mask = (counts_for(runner, len(probs)) > 0).to(probs.device)
            p = probs[mask].sum().clamp(1e-12, 1 - 1e-12)
            torch.log(p / (1 - p)).backward()
        act = store["act"]
        change = clean_acts[-1] - act.detach()[0].float().cpu()
        attribution += (act.grad[0].float().cpu() * change).sum(0) / len(found)
    return attribution, clean_acts


def neuron_rows(runner, items: dict[int, list[torch.Tensor]]) -> list[dict]:
    """Return the L8 neurons that carry L3H5's effect, by attribution, then exact patching.

    Take the top ``EXACT_NEURONS`` neurons by attribution (see :func:`attribution_of`),
    and L8 N689. Hold each at its clean activation, one at a time, while L3H5 is noised.
    ``share`` is the part of the drop that holding the neuron removes.

    Args:
        runner: The model runner.
        items: Prompt tensors grouped by bracket depth.
    """
    poles_of_interest = {n for lay, n, _ in ROUND_DEPTH_POLES if lay == TARGET_LAYER}
    rows = []
    for depth, found in items.items():
        ablated_runs = [run_cached(runner, ids, True) for ids in found]
        attribution, clean_acts = attribution_of(runner, found, ablated_runs)
        clean = mean_log_odds(runner, found, [{}] * len(found))
        drop = clean - noise_reader(runner, found, ablated_runs)
        top = [int(i) for i in attribution.abs().topk(EXACT_NEURONS).indices]
        checked = []
        for n in dict.fromkeys([*top, *poles_of_interest]):
            held = [hold_neuron(c, n) for c in clean_acts]
            share = (drop - (clean - noise_reader(runner, found, ablated_runs, held))) / drop
            checked.append(
                {"neuron": n, "attribution": float(attribution[n]) / drop, "share": share}
            )
        checked.sort(key=lambda x: -x["share"])
        ranks = {f"N{n}": int((attribution > attribution[n]).sum()) for n in poles_of_interest}
        row = {"kind": "close_l8_neurons", "depth": depth, "items": len(found), "drop": drop}
        row |= {"attribution_total": float(attribution.sum()) / drop, "checked": checked}
        rows.append(_rounded(row | {"pole_ranks": ranks}))
    return rows


@click.command()
@click.option("--results", type=click.Path(path_type=Path), required=True)
@click.option("--device", default="cpu")
def main(results, device):
    """Replace this script's rows of ``results``, and keep the others.

    Args:
        results: Output JSONL file path to update.
        device: Compute device string.
    """
    runner = _load(MODEL, resolve_device(device), torch.float32, None, None)
    with torch.no_grad():
        still_open = {d: chain_items(runner, d, closed=False) for d in CHAIN_DEPTHS}
        all_closed = {d: chain_items(runner, d, closed=True) for d in (1, 2, *CHAIN_DEPTHS)}
        rows = [
            *position_rows(runner, still_open),
            *path_rows(runner, still_open),
            *done_rows(runner, all_closed),
            *via_reader_rows(runner, still_open),
            *balance_rows(runner, still_open, all_closed),
            *neuron_rows(runner, still_open),
        ]
    lines = results.read_text(encoding="utf-8").splitlines() if results.exists() else []
    kept = [line for line in lines if json.loads(line)["kind"] not in WRITES]
    results.write_text("".join(f"{line}\n" for line in [*kept, *map(json.dumps, rows)]))


if __name__ == "__main__":
    main()
