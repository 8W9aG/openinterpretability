"""How many of a transcoder's latents are neurons in disguise? (issues #3608, #3218).

Shabalin and Piotrowski (arXiv 2610.24521) call a transcoder feature a *neuron feature*
when its encoder and its decoder both align with one MLP neuron. This script measures that
for one transcoder preset. The default is Dunefsky et al.'s GPT-2 small transcoders. The
other preset in use is our Qwen2.5-0.5B skip transcoders. The vectors are those of
:mod:`openinterpretability.harness.readouts.crossref`:

* a latent reads with its encoder (``latent_reads``, the MLP's input norm folded in) and
  writes with its decoder (``latent_writes``).
* a neuron reads with each of its input channels (``mlp_reads``, the norm folded in):
  ``in`` for GPT-2, ``gate`` and ``up`` for a gated MLP. It writes its down-projection
  column.

A latent and a neuron pole score the smaller of their read cosine and their write cosine.
Each cosine is oriented as crossref orients it (:func:`~openinterpretability.harness.
crossref.orientation`), so + means the latent reads what drives the pole and writes what
the pole writes. A gated neuron's read cosine is the larger of its two channels'. A
latent's score is its best pole's. The unsigned score uses |cos| on each side with no
pole.

    uv run python scripts/neuron_features.py --out docs/analyses/neuron-features.jsonl
    uv run python scripts/neuron_features.py --dictionary qwen2.5-0.5b-transcoders \\
        --out docs/analyses/neuron-features-qwen.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import torch

from openinterpretability.harness.dictionaries import DICTIONARIES, load_spec
from openinterpretability.harness.readouts.crossref import (
    _unit,
    latent_reads,
    latent_writes,
    orientation,
)
from openinterpretability.harness.readouts.wiring import _matrix, mlp_reads

AUDITS = Path("docs/analyses/transcoder-baseline.jsonl")
DICTIONARY = "gpt2-small-transcoders"
THRESHOLDS = (0.6, 0.7, 0.9)
CHUNK = 2048
CHANCE_DRAWS = 4096  # random read and write pairs, for each layer's chance score
POLES = ("positive", "negative")


def pole_reads(cos: dict[str, torch.Tensor], pole: str) -> torch.Tensor:
    """The read cosine toward ``pole``: the best oriented cosine over the channels.

    Args:
        cos: Each channel's cosines, all of one shape.
        pole: "positive" or "negative".
    """
    return torch.stack([orientation(c, pole) * v for c, v in cos.items()]).amax(0)


def scores(
    reads: torch.Tensor,
    writes: torch.Tensor,
    n_in: dict[str, torch.Tensor],
    n_out: torch.Tensor,
):
    """Each latent's best oriented score, its neuron and pole, and its best unsigned score.

    Args:
        reads: The latents' unit reads, ``[n, d]``.
        writes: The latents' unit writes, ``[n, d]``.
        n_in: Each input channel's unit neuron reads, ``[width, d]``.
        n_out: The neurons' unit writes, ``[width, d]``.
    """
    best, neuron, pole, unsigned = [], [], [], []
    for start in range(0, reads.shape[0], CHUNK):
        r = {c: reads[start : start + CHUNK] @ rows.T for c, rows in n_in.items()}  # [c, width]
        w = writes[start : start + CHUNK] @ n_out.T
        both = torch.stack([torch.minimum(pole_reads(r, p), orientation("out", p) * w)
                            for p in POLES])  # [2, c, width]  # fmt: skip
        width = w.shape[1]
        top = both.permute(1, 0, 2).reshape(w.shape[0], -1).max(dim=-1)
        best.append(top.values)
        neuron.append(top.indices % width)
        pole.append(top.indices // width)
        r_abs = torch.stack([v.abs() for v in r.values()]).amax(0)
        unsigned.append(torch.minimum(r_abs, w.abs()).amax(dim=-1))
    return torch.cat(best), torch.cat(neuron), torch.cat(pole), torch.cat(unsigned)


def vectors(runner, spec, layer: int, d):
    """The unit latent reads and writes, and the unit neuron reads and writes, of ``layer``.

    Args:
        runner: The model's hook runner.
        spec: The dictionary's preset.
        layer: The layer.
        d: The layer's dictionary.
    """
    reads = _unit(latent_reads(runner, spec, layer, d))
    writes = _unit(latent_writes(runner, layer, d))
    n_in = {c: _unit(rows) for c, rows in mlp_reads(runner, layer).items()}
    n_out = _unit(_matrix(runner.down_proj(layer)).T)
    return reads, writes, n_in, n_out


def chance(n_in: dict[str, torch.Tensor], n_out: torch.Tensor, centre: bool, seed: int) -> float:
    """The 99th percentile of the score of random read and write pairs.

    Args:
        n_in: Each input channel's unit neuron reads.
        n_out: The neurons' unit writes.
        centre: Centre the random reads, as LayerNorm centres a latent's read.
        seed: The random generator's seed.
    """
    g = torch.Generator().manual_seed(seed)
    r, w = (torch.randn(CHANCE_DRAWS, n_out.shape[1], generator=g) for _ in range(2))
    if centre:
        r = r - r.mean(-1, keepdim=True)
    return float(scores(_unit(r), _unit(w), n_in, n_out)[0].quantile(0.99))


def layer_scores(runner, layer: int, name: str = DICTIONARY):
    """The four tensors of :func:`scores` for every latent of ``layer``'s transcoder.

    Also the chance score (:func:`chance`), and the share at 0.7 of each input channel
    alone.

    Args:
        runner: The model's hook runner.
        layer: The layer.
        name: The dictionary preset.
    """
    spec = DICTIONARIES[name]
    d = load_spec(spec, layer, runner.device)
    reads, writes, n_in, n_out = (
        v.cpu() if isinstance(v, torch.Tensor) else {c: x.cpu() for c, x in v.items()}
        for v in vectors(runner, spec, layer, d)
    )
    centre = isinstance(runner.mlp_norm(layer), torch.nn.LayerNorm)
    by_channel = {}
    if len(n_in) > 1:
        for c, rows in n_in.items():
            alone = scores(reads, writes, {c: rows}, n_out)[0]
            by_channel[f"{c}_share_0.7"] = round(float((alone >= 0.7).float().mean()), 4)
    found = scores(reads, writes, n_in, n_out)
    return (*found, chance(n_in, n_out, centre, 3608 + layer), by_channel)


def shares(values: torch.Tensor) -> dict[str, float]:
    """The share of ``values`` at or above each threshold.

    Args:
        values: The scores.
    """
    return {f"share_{t}": round(float((values >= t).float().mean()), 4) for t in THRESHOLDS}


def audited_latents(name: str) -> list[dict]:
    """The live latents of the learned-basis baseline, for the GPT-2 preset only.

    Args:
        name: The dictionary preset.
    """
    if name != DICTIONARY:
        return []
    audits = [json.loads(line) for line in AUDITS.open()]
    return [a for a in audits if a["arm"] == "latent" and a["outcome"] == "live"]


def load_runner(model_name: str):
    """A hook runner for ``model_name`` in float32 on the CPU.

    Args:
        model_name: The Hugging Face model.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from openinterpretability.harness.hooks import NeuronHookRunner

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).eval()
    return NeuronHookRunner(model, AutoTokenizer.from_pretrained(model_name))


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--dictionary", "name", default=DICTIONARY, show_default=True,
              type=click.Choice(sorted(DICTIONARIES)), help="The transcoder preset.")  # fmt: skip
def main(out: Path, name: str) -> None:
    """Score the audited latents and every latent of each layer, and write the rows.

    Args:
        out: The JSON Lines file to write.
        name: The dictionary preset.
    """
    runner = load_runner(DICTIONARIES[name].model_name)
    audited = audited_latents(name)
    rows = []
    for layer in DICTIONARIES[name].layers:
        best, neuron, pole, unsigned, chance_99, by_channel = layer_scores(runner, layer, name)
        rows.append({"kind": "layer", "layer": layer, "latents": len(best),
                     "chance_99": round(chance_99, 4),
                     "median_score": round(float(best.median()), 4), **shares(best),
                     **{f"unsigned_{k}": v for k, v in shares(unsigned).items()},
                     **by_channel})  # fmt: skip
        for a in audited:
            at, feature = a["unit"].split("/")
            if int(at[1:]) != layer:
                continue
            f = int(feature[1:])
            rows.append({
                "kind": "latent", "unit": a["unit"], "verdict": a["verdict"],
                "score": round(float(best[f]), 4), "unsigned": round(float(unsigned[f]), 4),
                "neuron": int(neuron[f]), "pole": POLES[int(pole[f])],
            })  # fmt: skip
        click.echo(json.dumps(rows[-1]), err=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
