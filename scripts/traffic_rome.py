"""Score ROME edits of pythia-70m with the traffic map, and compare with their flips (#6963).

``papers/traffic-map/`` tested the map with Gaussian noise at one site. A ROME edit
(Meng et al., 2022) is a rank-one change ΔW = Λuᵀ of a whole layer's output matrix. It
changes many sites at once, in one direction. This script scores each edit of
``papers/rome-keep/`` in two ways. The scores use the base model's gradients G_p = ∂R_p/∂W.
R_p is the reading of one VERIFIED pole, as a share of the pole's scale:

* ``norm``: the map's own score for a change of random direction,
  Σ_j traffic(j) · ‖Λ‖ · |u_j| over the layer's neuron sites j.
* ``aligned``: the first-order move of the readings under this edit,
  Σ_p use_p · |Λᵀ G_p u|.

It then reads each edit's flipped poles from ``papers/rome-keep/results.jsonl``. The edits
are made again here with the code of ``scripts/rome_keep.py``. Each edit's norm is checked
against the one that file records.

    uv run python scripts/traffic_rome.py --device cuda --out papers/traffic-map/results.rome.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rome_keep as rk  # noqa: E402
from random_delta_keep import (  # noqa: E402
    base_columns,
    first_position_activations,
    probe_texts,
    settle_cached,
)
from traffic_map import MODEL, peak_score, pole_use  # noqa: E402

from openinterpretability.core.schemas import ReviewPolicy  # noqa: E402
from openinterpretability.harness.attention_kernels import exact_attention_grads  # noqa: E402
from openinterpretability.interference.keep import sample_windows, verified_records  # noqa: E402

NORM_TOLERANCE = 1e-2  # relative: the edit made again must have the recorded norm


def norm_score(lam: torch.Tensor, u: torch.Tensor, traffic: torch.Tensor) -> float:
    """The map's score for the edit Λuᵀ: Σ_j traffic(j) · ‖Λ‖ · |u_j|.

    Args:
        lam: Λ, ``[d_model]``.
        u: u, ``[neurons]``.
        traffic: The traffic of each neuron site of the layer, ``[neurons]``.

    Examples:
        >>> lam, u = torch.tensor([3.0, 4.0]), torch.tensor([1.0, -2.0])
        >>> norm_score(lam, u, torch.tensor([1.0, 0.5]))
        10.0
    """
    return float(lam.norm() * (traffic * u.abs()).sum())


def aligned_move(lam: torch.Tensor, u: torch.Tensor, grad: torch.Tensor) -> float:
    """The first-order change of one reading under the edit: ``Λᵀ G u``.

    Args:
        lam: Λ, ``[d_model]``.
        u: u, ``[neurons]``.
        grad: The gradient of the reading with respect to the output matrix,
            ``[d_model, neurons]``.

    Examples:
        >>> g = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        >>> aligned_move(torch.tensor([1.0, 1.0]), torch.tensor([1.0, -1.0]), g)
        -1.0
    """
    return float(lam @ grad @ u)


def flips_by_edit(rows: list[dict]) -> dict[tuple[str, int], set[str]]:
    """Each edit's flipped poles, by ``(condition, fact)``, from the rome-keep rows.

    Args:
        rows: The rows of ``papers/rome-keep/results.jsonl``.
    """
    return {(r["condition"], r["fact"]): set(r["flipped"]) for r in rows
            if r.get("table") == "summary"}  # fmt: skip


def layer_traffic(rows: list[dict], layer: int) -> torch.Tensor:
    """The traffic of each neuron site of ``layer``, from the map's ``site`` rows.

    Args:
        rows: The rows of ``papers/traffic-map/results.jsonl``.
        layer: The layer.
    """
    sites = sorted(
        (r["index"], r["traffic"])
        for r in rows
        if r.get("table") == "site" and r["kind"] == "mlp" and r["layer"] == layer
    )
    return torch.tensor([t for _, t in sites])


def make_edits(model, tokenizer, recorded: dict) -> dict:
    """Make the ROME edits and the random rank-one edits again, as ``(Λ, u)`` pairs.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        recorded: The norm of each edit that ``rome-keep`` recorded, by ``(condition, fact)``.

    Raises:
        click.ClickException: An edit made again has not the recorded norm.
    """
    cov = rk.second_moment(model, sample_windows(tokenizer, rk.COV_TOKENS), rk.LAYER)
    ctx_windows = sample_windows(tokenizer, rk.COV_TOKENS)[-3:]
    layer = rk.down(model, rk.LAYER)
    edits = {}
    for i, fact in enumerate(rk.FACTS):
        contexts = rk.contexts(tokenizer, ctx_windows, fact[0])
        key, value = rk.fit_value(model, tokenizer, contexts, fact, rk.LAYER)
        lam, u = rk.rome_update(layer.weight.detach(), layer.bias.detach(), cov, key, value)
        for kind, (a, b) in (("rome", (lam, u)), ("random", rk.random_rank_one(lam, u, i))):
            norm = float(a.norm() * b.norm())
            if abs(norm - recorded[kind, i]) > NORM_TOLERANCE * recorded[kind, i]:
                raise click.ClickException(
                    f"{kind} edit {i}: norm {norm}, recorded {recorded[kind, i]}"
                )
            edits[kind, i] = (a.detach().cpu().double(), b.detach().cpu().double())
    return edits


def pole_rows(model, tokenizer, records, firsts, use, edits, flips) -> list[dict]:
    """One row for each pole above the edit layer and each edit: its first-order move.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        records: The VERIFIED records of the tested poles.
        firsts: The first positions of the base model.
        use: Each pole's share of active tokens, by slug.
        edits: The ``(Λ, u)`` pairs, by ``(condition, fact)``.
        flips: Each edit's flipped poles, by ``(condition, fact)``.
    """
    weight = rk.down(model, rk.LAYER).weight
    weight.requires_grad_(True)
    torch.set_grad_enabled(True)
    rows = []
    for record in records:
        ident = record.submission.identifier
        if ident.layer <= rk.LAYER:  # the edit writes after these poles read
            continue
        policy = record.verdict.policy or ReviewPolicy()
        unit, scale = settle_cached(record, None, policy, firsts)
        ids_list = [tokenizer(t)["input_ids"] for t in probe_texts(record)]
        with exact_attention_grads(next(model.parameters()).device):
            score = peak_score(
                model, ids_list, ident.layer, ident.neuron_idx, ident.pole, unit.skip_first
            )
            weight.grad = None
            (score / scale).backward()
        grad = weight.grad.detach().cpu().double()
        for (kind, i), (a, b) in edits.items():
            rows.append({"table": "rome_pole", "condition": kind, "fact": i,
                         "slug": ident.slug, "layer": ident.layer, "use": use[ident.slug],
                         "move": abs(aligned_move(a, b, grad)),
                         "flipped": ident.slug in flips[kind, i]})  # fmt: skip
    return rows


def edit_rows(edits, poles, recorded, flips, traffic) -> list[dict]:
    """One row for each edit, with both scores.

    Args:
        edits: The ``(Λ, u)`` pairs, by ``(condition, fact)``.
        poles: The rows of :func:`pole_rows`.
        recorded: The norm of each edit, by ``(condition, fact)``.
        flips: Each edit's flipped poles, by ``(condition, fact)``.
        traffic: The traffic of each neuron site of the edit layer.
    """
    aligned = dict.fromkeys(edits, 0.0)
    for r in poles:
        aligned[r["condition"], r["fact"]] += r["use"] * r["move"]
    return [{"table": "rome_edit", "condition": kind, "fact": i, "edit_layer": rk.LAYER,
             "change_norm": recorded[kind, i], "lam_norm": float(a.norm()),
             "u_norm": float(b.norm()), "norm_score": norm_score(a, b, traffic),
             "aligned_score": aligned[kind, i], "flips": len(flips[kind, i])}
            for (kind, i), (a, b) in edits.items()]  # fmt: skip


@click.command()
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
@click.option("--keep", default="papers/rome-keep/results.jsonl",
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--map", "map_path", default="papers/traffic-map/results.jsonl",
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
def main(wiki_dir, out, device, keep, map_path) -> None:
    """Make the ROME edits again, score each with the map, and write one row per edit and pole.

    Args:
        wiki_dir: The registry that holds the VERIFIED records.
        out: The JSONL file to write.
        device: The device of the model.
        keep: The rome-keep results, which hold each edit's flips and norm.
        map_path: The traffic map's results, which hold the sites' traffic.
    """
    from openinterpretability.cli import _load_runner

    keep_rows = [json.loads(line) for line in keep.read_text().splitlines()]
    map_rows = [json.loads(line) for line in map_path.read_text().splitlines()]
    flips = flips_by_edit(keep_rows)
    recorded = {(r["condition"], r["fact"]): r["change_norm"]
                for r in keep_rows if r["table"] == "summary"}  # fmt: skip
    tested = {r["slug"] for r in keep_rows if r["table"] == "base"}  # the paper's poles
    records = [r for r in verified_records(wiki_dir, MODEL)
               if r.submission.identifier.slug in tested]  # fmt: skip
    if len(records) != len(tested):
        raise click.ClickException(f"{len(records)} records for {len(tested)} tested poles")
    runner = _load_runner(MODEL, device, "float32", None)
    model, tokenizer = runner.model, runner.tokenizer
    for p in model.parameters():
        p.requires_grad_(False)
    use = pole_use(records, base_columns(runner, sample_windows(tokenizer), records))
    edits = make_edits(model, tokenizer, recorded)
    firsts = first_position_activations(runner, records)
    poles = pole_rows(model, tokenizer, records, firsts, use, edits, flips)
    traffic = layer_traffic(map_rows, rk.LAYER).double()
    rows = edit_rows(edits, poles, recorded, flips, traffic)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows + poles))
    for r in rows:
        click.echo(json.dumps(r), err=True)


if __name__ == "__main__":
    main()
