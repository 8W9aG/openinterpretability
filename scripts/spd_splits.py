"""Find out if an SPD with more subcomponents than neurons splits GPT-2's neurons (#6048).

Run F of ``papers/spd-input-projections/`` starts each projection from ``k = 4`` copies of
each neuron (``scripts/train_spd.py --init split``). Subcomponent ``i * k + j`` is copy ``j``
of neuron ``i``. The copies share the neuron's direction on the neuron side, and split its
weights on the other side. So a neuron *splits* when two or more of its copies stay alive
and their weight sides move apart. Copies that stay alive with the same weight side are
redundant, not split.

``measure`` reads each site's alive subcomponents from the run's export
(``layer_<n>[.up].json`` and ``.safetensors``). For each neuron it gives its alive copies.
It also gives the lowest cosine between the weight sides of two alive copies, and each
copy's cosine with its neuron. It compares the split share of neurons by their latest verdict in
the registry. On held-out text it also reads each alive copy's causal importance from the
run's gate. It gives the overlap of the tokens on which two copies are important.

``sample`` draws the audit sample from the down projections. One arm is split subcomponents
whose parent pole is REJECTED. The other arm is alive subcomponents at random. Each unit is a
latent of the ``gpt2-spd-split4`` preset.

    uv run python scripts/spd_splits.py measure --run exchange/gpt2-spd-both-split4-50k \\
        --out docs/analyses/spd-splits.json
    uv run python scripts/spd_splits.py sample --run exchange/gpt2-spd-both-split4-50k \\
        --per-arm 15 --seed 0 --out docs/analyses/spd-split-audits.json
"""

from __future__ import annotations

import collections
import json
import math
import random
from pathlib import Path

import click
import torch

COPIES = 4  # k = C / d_mlp of run F
# A neuron splits when two alive copies' weight sides have a cosine below this. The copies
# start at a cosine of about 1 (1% noise). Below 0.5, the two copies are more than 60
# degrees apart. Then most of each copy's weight side is not in the other's direction.
SPLIT_BELOW = 0.5
BINS = [i / 10 for i in range(-10, 11)]  # the cosine histogram's bin edges
SITES = ("up", "down")
STANDINGS = ("VERIFIED", "REJECTED", "NEEDS_REVISION", "unstudied")
HELD_OUT_ROWS = 64  # 64 held-out pieces of 128 tokens, as in spd_compare.py
PRESET = "gpt2-spd-split4"
WIKI = Path("wiki/experiments/openai-community--gpt2")


def site_file(run: Path, layer: int, site: str, suffix: str) -> Path:
    """The export's file of one site: ``layer_<n>.up<suffix>`` or ``layer_<n><suffix>``.

    Args:
        run: The run's export folder.
        layer: The layer.
        site: ``up`` for the input projection, ``down`` for the down projection.
        suffix: ``.json`` or ``.safetensors``.
    """
    return run / f"layer_{layer}{'.up' if site == 'up' else ''}{suffix}"


def site_sides(weights: dict, site: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The weight sides ``[alive, d_model]`` and neuron sides ``[alive, d_mlp]`` of a site.

    The export stores each alive subcomponent as a latent pair: its latent, then its
    negation. So the even latents are the subcomponents. On the input projection the
    neurons are the outputs (``W_dec``). On the down projection they are the inputs
    (``W_enc``).

    Args:
        weights: The site's exported tensors.
        site: ``up`` or ``down``.
    """
    if site == "up":
        return weights["W_enc"][:, 0::2].T, weights["W_dec"][0::2]
    return weights["W_dec"][0::2], weights["W_enc"][:, 0::2].T


def copy_groups(ids: list[int]) -> dict[int, list[int]]:
    """The positions of the alive copies of each neuron, from the alive subcomponent ids.

    Args:
        ids: The alive subcomponents, in the export's order.

    >>> copy_groups([0, 1, 5, 8])
    {0: [0, 1], 1: [2], 2: [3]}
    """
    groups: dict[int, list[int]] = collections.defaultdict(list)
    for position, subcomponent in enumerate(ids):
        groups[subcomponent // COPIES].append(position)
    return dict(groups)


def lowest_pair(unit: torch.Tensor, positions: list[int]) -> tuple[float, int, int]:
    """The lowest cosine between two of ``positions``' rows of ``unit``, and the two rows.

    A neuron with one alive copy has no pair.

    Args:
        unit: Rows of norm 1.
        positions: Two or more row positions.
    """
    cos = unit[positions] @ unit[positions].T
    cos.fill_diagonal_(2.0)  # never the lowest: no row pairs with itself
    flat = int(cos.argmin())
    a, b = divmod(flat, len(positions))
    return float(cos[a, b]), positions[a], positions[b]


def neuron_rows(ids: list[int], weight: torch.Tensor, neuron: torch.Tensor) -> list[dict]:
    """One row per neuron of a site: its alive copies, its lowest pair, and if it splits.

    Args:
        ids: The alive subcomponents, in the export's order.
        weight: Their weight sides, one row each.
        neuron: Their neuron sides, one row each. Its width is the count of neurons.
    """
    unit = torch.nn.functional.normalize(weight, dim=1)
    parents = torch.tensor([i // COPIES for i in ids])
    own = torch.nn.functional.normalize(neuron, dim=1)[torch.arange(len(ids)), parents].abs()
    groups = copy_groups(ids)
    rows = []
    for n in range(neuron.shape[1]):
        positions = groups.get(n, [])
        row = {"neuron": n, "alive": len(positions), "positions": positions}
        if positions:
            row["own_cosine"] = round(float(own[positions].min()), 4)
        if len(positions) >= 2:
            low, a, b = lowest_pair(unit, positions)
            row |= {"lowest": round(low, 4), "pair": [a, b]}
        row["split"] = row.get("lowest", 1.0) < SPLIT_BELOW
        rows.append(row)
    return rows


def histogram(values: list[float]) -> list[int]:
    """The count of ``values`` in each bin of :data:`BINS`; 1.0 goes in the last bin.

    Args:
        values: Values from -1 to 1.

    >>> histogram([-1.0, 0.05, 1.0])[:1], sum(histogram([-1.0, 0.05, 1.0]))
    ([1], 3)
    """
    counts = [0] * (len(BINS) - 1)
    for value in values:
        counts[min(int((value + 1.0) * 10), len(counts) - 1)] += 1
    return counts


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson 95% interval of ``hits / n``; ``(0.0, 1.0)`` when ``n`` is 0.

    Args:
        hits: The count of successes.
        n: The count of trials.
        z: The normal quantile of the interval.

    >>> wilson(0, 0)
    (0.0, 1.0)
    >>> [round(x, 3) for x in wilson(5, 10)]
    [0.237, 0.763]
    """
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def latest_verdicts(wiki: Path) -> dict[tuple[int, int, str], str]:
    """The latest verdict of each GPT-2 neuron pole in the registry, by (layer, neuron, pole).

    Args:
        wiki: The folder of GPT-2's experiment records.
    """
    latest: dict[tuple[int, int, str], tuple[str, str]] = {}
    for path in wiki.glob("L*/N*/*.json"):
        layer, unit = int(path.parts[-3][1:]), path.parts[-2][1:]
        neuron, pole = unit.split("-")
        verdict = json.loads(path.read_text())["verdict"]
        key = (layer, int(neuron), pole)
        if key not in latest or verdict["timestamp"] > latest[key][0]:
            latest[key] = (verdict["timestamp"], verdict["status"])
    return {key: status for key, (_, status) in latest.items()}


def neuron_standing(verdicts: dict, layer: int, neuron: int) -> str:
    """A neuron's standing: VERIFIED if a pole is, else REJECTED, else NEEDS_REVISION.

    Args:
        verdicts: The latest verdicts, from :func:`latest_verdicts`.
        layer: The neuron's layer.
        neuron: The neuron.

    >>> neuron_standing({(0, 1, "negative"): "REJECTED"}, 0, 1)
    'REJECTED'
    >>> neuron_standing({}, 0, 1)
    'unstudied'
    """
    statuses = {verdicts.get((layer, neuron, pole)) for pole in ("positive", "negative")}
    for status in STANDINGS[:3]:
        if status in statuses:
            return status
    return "unstudied"


def by_standing(rows: dict, verdicts: dict) -> dict:
    """The split share of each standing's neurons on each site type, with its interval.

    Args:
        rows: Each site's neuron rows, by (layer, site), for all 12 layers.
        verdicts: The latest verdicts, from :func:`latest_verdicts`.
    """
    out: dict = {}
    for site in SITES:
        counts = {s: [0, 0] for s in STANDINGS}
        for layer in range(12):
            for row in rows[(layer, site)]:
                tally = counts[neuron_standing(verdicts, layer, row["neuron"])]
                tally[0] += row["split"]
                tally[1] += 1
        out[site] = {}
        for standing, (hits, n) in counts.items():
            low, high = wilson(hits, n)
            share = hits / n if n else 0.0
            cell = {"n": n, "split": hits, "share": round(share, 4)}
            out[site][standing] = cell | {"low": round(low, 4), "high": round(high, 4)}
    return out


def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    """The Jaccard overlap of two boolean token masks; 1.0 when neither is ever set.

    Args:
        a: The first mask.
        b: The second mask.

    >>> jaccard(torch.tensor([True, False]), torch.tensor([True, True]))
    0.5
    """
    union = int((a | b).sum())
    return 1.0 if union == 0 else int((a & b).sum()) / union


def importance(x: torch.Tensor, weights: dict) -> torch.Tensor:
    """Each alive subcomponent's causal importance on each token of ``x``, in [0, 1].

    The export's layer gate reads the raw input (its centring is in ``ci_in_b``). The two
    latents of a pair share one importance, so the even columns are the subcomponents.

    Args:
        x: The site's input, ``[tokens, d_in]``.
        weights: The site's exported tensors.
    """
    from openinterpretability.harness.dictionaries import layer_gate_logits

    gate = (weights[name] for name in ("ci_in_w", "ci_in_b", "ci_out_w", "ci_out_b"))
    w_in, b_in, w_out, b_out = gate
    logits = layer_gate_logits(x, w_in, b_in, w_out[:, 0::2], b_out[0::2])
    return logits.clamp(0.0, 1.0)


def coactivation(rows: list[dict], important: torch.Tensor) -> dict:
    """The overlap of the tokens on which a neuron's two most different copies are important.

    Args:
        rows: The site's neuron rows.
        important: ``[tokens, alive]``: is each subcomponent active (importance above 0, as
            ``spd_compare.py`` counts it) on each token.
    """
    split, kept = [], []
    for row in rows:
        if "pair" in row:
            a, b = row["pair"]
            (split if row["split"] else kept).append(jaccard(important[:, a], important[:, b]))

    def median(values: list[float]) -> float | None:
        """The middle value of ``values``, or None when there is none.

        Args:
            values: The overlaps.
        """
        return round(sorted(values)[len(values) // 2], 4) if values else None

    return {
        "split_pairs": len(split), "split_jaccard_median": median(split),
        "split_jaccard_hist": histogram([2 * v - 1 for v in split]),
        "kept_pairs": len(kept), "kept_jaccard_median": median(kept),
    }  # fmt: skip


def held_out_inputs(scan_corpus: Path) -> dict[tuple[int, str], torch.Tensor]:
    """Each site's input on the held-out pieces of ``spd_compare.py``, without position 0.

    The input projection reads the MLP's input; the down projection reads its hidden
    activations.

    Args:
        scan_corpus: The scan corpus, whose documents the run left out of training.
    """
    from types import SimpleNamespace

    from spd_model import projection
    from train_spd import pieces

    from openinterpretability.cli import _load_runner

    runner = _load_runner("openai-community/gpt2", "cpu", "float32", None)
    # The same seed and piece length as the training run, so these pieces are held out.
    cfg = SimpleNamespace(scan_corpus=scan_corpus, seq_len=128, seed=0)
    _, valid, _ = pieces(runner.tokenizer, cfg)
    seen: dict[tuple[int, str], torch.Tensor] = {}
    # A hook on each projection keeps the input that the projection reads.
    hooks = [
        projection(runner, layer, site).register_forward_hook(
            lambda _m, args, _o, key=(layer, site): seen.__setitem__(key, args[0].detach())
        )
        for layer in range(runner.n_layers)
        for site in SITES
    ]
    # spd_compare.py's pieces: the first 8 are the run's own evaluation pieces.
    with torch.no_grad():
        runner.model(input_ids=torch.tensor(valid[8 : 8 + HELD_OUT_ROWS]))
    for hook in hooks:
        hook.remove()
    return {key: x[:, 1:].flatten(0, 1).float() for key, x in seen.items()}


def compact(value, depth: int = 2, indent: int = 0) -> str:
    """``value`` as JSON with one line per key down to ``depth``, and each deeper value inline.

    Args:
        value: A JSON value.
        depth: The levels that get one line per key or item.
        indent: The current indent.

    >>> print(compact({"a": {"b": [1, 2]}, "c": 3}, depth=1))
    {
     "a": {"b": [1, 2]},
     "c": 3
    }
    """
    if depth == 0 or not isinstance(value, dict | list) or not value:
        return json.dumps(value)
    pad = " " * (indent + 1)
    if isinstance(value, dict):
        items = [
            f"{pad}{json.dumps(k)}: {compact(v, depth - 1, indent + 1)}" for k, v in value.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"
    items = [f"{pad}{compact(v, depth - 1, indent + 1)}" for v in value]
    return "[\n" + ",\n".join(items) + "\n" + " " * indent + "]"


@click.group()
def cli() -> None:
    """Measure and sample run F's splits."""


@cli.command()
@click.option("--run", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--scan-corpus", type=click.Path(exists=True, path_type=Path), default="corpus.jsonl")
@click.option("--out", type=click.Path(path_type=Path), required=True)
def measure(run: Path, scan_corpus: Path, out: Path) -> None:
    """Write each site's splits, the split share by standing, and the co-activation.

    Args:
        run: The run's export folder.
        scan_corpus: The scan corpus, which the run left out of training.
        out: The JSON file to write.
    """
    from safetensors.torch import load_file

    inputs = held_out_inputs(scan_corpus)
    rows, sites = {}, {}
    for layer in range(12):
        for site in SITES:
            ids = json.loads(site_file(run, layer, site, ".json").read_text())["subcomponents"]
            weights = load_file(str(site_file(run, layer, site, ".safetensors")))
            rows[(layer, site)] = neuron_rows(ids, *site_sides(weights, site))
            important = importance(inputs[(layer, site)], weights) > 0
            here = rows[(layer, site)]
            lows = [r["lowest"] for r in here if "lowest" in r]
            own = sorted(r["own_cosine"] for r in here if "own_cosine" in r)
            sites[f"{layer}{'.up' if site == 'up' else ''}"] = {
                "neurons": len(here), "alive": len(ids),
                "neurons_alive": sum(r["alive"] > 0 for r in here),
                "two_or_more": len(lows), "split": sum(r["split"] for r in here),
                "lowest_hist": histogram(lows), "own_cosine_median": own[len(own) // 2],
                "coactivation": coactivation(here, important),
            }  # fmt: skip
            click.echo(
                f"L{layer} {site}: {json.dumps(sites[list(sites)[-1]] | {'lowest_hist': '…'})}"
            )
    result = {
        "copies": COPIES, "split_below": SPLIT_BELOW, "bins": BINS,
        "tokens": next(iter(inputs.values())).shape[0], "sites": sites,
        "standing": by_standing(rows, latest_verdicts(WIKI)),
    }  # fmt: skip
    out.write_text(compact(result) + "\n")
    click.echo(f"Wrote {out}")


def latent(run: Path, layer: int, position: int, pole: str) -> dict:
    """The preset's latent of one down-projection subcomponent, for one parent pole.

    A subcomponent's latent pair is ``2m`` (its positive part) and ``2m + 1`` (its negative
    part). For the positive pole, the latent that reads it has the sign of the subcomponent's
    neuron-side weight on the parent. For the negative pole, it has the other sign.

    Args:
        run: The run's export folder.
        layer: The layer.
        position: The subcomponent's position in the layer's alive list.
        pole: The parent's pole, ``positive`` or ``negative``.
    """
    from safetensors import safe_open

    ids = json.loads(site_file(run, layer, "down", ".json").read_text())["subcomponents"]
    parent = ids[position] // COPIES
    with safe_open(str(site_file(run, layer, "down", ".safetensors")), "pt") as weights:
        sign = float(weights.get_slice("W_enc")[parent, 2 * position])
    same = (sign > 0) == (pole == "positive")
    return {"layer": layer, "feature": 2 * position + (0 if same else 1),
            "subcomponent": ids[position], "parent": parent, "pole": pole}  # fmt: skip


@cli.command()
@click.option("--run", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--per-arm", type=int, default=15, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def sample(run: Path, per_arm: int, seed: int, out: Path) -> None:
    """Draw the audit sample: split children of REJECTED poles, and alive ones at random.

    Args:
        run: The run's export folder.
        per_arm: The units in each arm.
        seed: The seed of the draw.
        out: The JSON file to write.
    """
    from safetensors.torch import load_file

    verdicts = latest_verdicts(WIKI)
    rng = random.Random(seed)
    split, alive = [], []
    for layer in range(12):
        ids = json.loads(site_file(run, layer, "down", ".json").read_text())["subcomponents"]
        weights = load_file(str(site_file(run, layer, "down", ".safetensors")))
        for row in neuron_rows(ids, *site_sides(weights, "down")):
            alive += [(layer, p) for p in row["positions"]]
            for pole in ("positive", "negative"):
                if row["split"] and verdicts.get((layer, row["neuron"], pole)) == "REJECTED":
                    split.append((layer, row["pair"], pole))
    chosen = rng.sample(split, per_arm)
    units = [latent(run, layer, rng.choice(pair), pole) | {"arm": "split_rejected"}
             for layer, pair, pole in chosen]  # fmt: skip
    for layer, position in rng.sample(alive, per_arm):
        pole = rng.choice(["positive", "negative"])
        units.append(latent(run, layer, position, pole) | {"arm": "random"})
    for unit in units:
        unit["parent_standing"] = verdicts.get((unit["layer"], unit["parent"], unit["pole"]))
    candidates = {"split_rejected": len(split), "random": len(alive)}
    record = {"preset": PRESET, "seed": seed, "per_arm": per_arm, "candidates": candidates,
              "units": units}  # fmt: skip
    out.write_text(compact(record) + "\n")
    click.echo(f"Wrote {out}: {len(units)} units from {len(split)} split and {len(alive)} alive")


if __name__ == "__main__":
    cli()
