"""How much of a VERIFIED pole's effect lies below the firing line? Ablation by band (#7327).

The review counts a pole as active at a token when its part reaches ``LINE`` of the pole's
max. The part is the positive part, or the magnitude of the negative part. Each token goes
in a band by ``part / max``: below 0.05, 0.05 to ``LINE``, ``LINE`` to 0.5, and 0.5 or more.
One band at a time, the script ablates the pole at the tokens in the band, in two ways:

- *band-zero* sets the part to 0. The four band effects add up to the pole's zero ablation.
- *band-mean* sets the part to the band's mean over the fit windows: the ablation of
  Tigges et al. (2026) and Burian (2026), applied to one pole.

On held-out test windows, it measures the next-token KL from the clean model and the change
in loss. It also measures the whole-pole mean ablation (``pole_effects.single_pole``).
The max is the pole's largest part over the fit windows and ``MAX_WINDOWS`` more, for
VERIFIED and random poles alike. A VERIFIED pole is measured again with its record's
``max_activation`` when that differs by more than ``RECORD_TOLERANCE``. The random poles are
as many per layer as the VERIFIED ones, with a nonzero max. No LLM is called.

    uv run python scripts/band_ablation.py run --device cuda --layer 0 \\
        --out docs/analyses/band-ablation.jsonl
    uv run python scripts/band_ablation.py summary docs/analyses/band-ablation.jsonl

The summary statistics are in ``scripts/band_ablation_summary.py``.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openinterpretability.core.schemas import ACTIVATION_THRESHOLD as LINE  # noqa: E402

MODEL = "EleutherAI/pythia-70m"
EDGES = (0.05, LINE, 0.5)  # band edges as a share of the pole's max
BANDS = ("<0.05", f"0.05-{LINE}", f"{LINE}-0.5", ">=0.5")
BELOW = 2  # the first BELOW bands lie below LINE
TOKENS = 128  # tokens per window
FIT_WINDOWS = 64  # windows that fit the band means
TEST_WINDOWS = 128  # windows that measure the effects
MAX_WINDOWS = 512  # windows that measure each pole's max
BATCH = 32
SEED = 0
BOOTSTRAP = 2000  # resamples of each interval (band_ablation_summary.py)


def pole_part(act: torch.Tensor, pole: str) -> torch.Tensor:
    """The pole's part of ``act``: the positive part, or the magnitude of the negative part.

    Args:
        act: Activations of any shape.
        pole: ``"positive"`` or ``"negative"``.

    Examples:
        >>> pole_part(torch.tensor([2.0, -1.0]), "negative").tolist()
        [0.0, 1.0]
    """
    return act.clamp(min=0) if pole == "positive" else (-act).clamp(min=0)


def bands_of(part: torch.Tensor, maxv: torch.Tensor) -> torch.Tensor:
    """The band index (0 to 3) of each value of ``part``, by its share of ``maxv``.

    A share equal to an edge goes in the band above it. A pole with a max of zero puts
    every token in band 0.

    Args:
        part: Pole parts, with the neurons on the last axis.
        maxv: Each neuron's max part, broadcast against ``part``.

    Examples:
        >>> bands_of(torch.tensor([0.0, 0.05, 0.3, 1.0, 0.2]), torch.tensor(1.0)).tolist()
        [0, 1, 2, 3, 1]
        >>> bands_of(torch.tensor([0.0]), torch.tensor(0.0)).tolist()
        [0]
    """
    share = torch.where(maxv > 0, part / maxv.clamp(min=1e-30), torch.zeros_like(part))
    return torch.bucketize(share, torch.tensor(EDGES, device=part.device), right=True)


def layer_max(runner, ids: torch.Tensor, layer: int, batch: int) -> dict[str, torch.Tensor]:
    """Each neuron's max positive part and max negative magnitude over ``ids``.

    Args:
        runner: The model's hook runner.
        ids: Token windows, ``[windows, tokens]``.
        layer: The MLP layer.
        batch: Windows per forward pass.

    Returns:
        ``{"positive": tensor[width], "negative": tensor[width]}`` on the CPU.
    """
    out = {"positive": None, "negative": None}
    for chunk in ids.split(batch):
        act = runner.layer_activations(chunk, [layer])[layer].float().flatten(0, -2)
        for pole in out:
            top = pole_part(act, pole).amax(0).cpu()
            out[pole] = top if out[pole] is None else torch.maximum(out[pole], top)
    return out


def band_stats(act: torch.Tensor, pole: str, maxv: torch.Tensor):
    """Each band's summed part and token count, for each neuron of one batch.

    Args:
        act: Activations, ``[positions, width]``.
        pole: ``"positive"`` or ``"negative"``.
        maxv: Each neuron's max part, ``[width]``.

    Returns:
        ``(sums, counts)``, each ``[len(BANDS), width]``.

    Examples:
        >>> s, c = band_stats(torch.tensor([[0.1], [0.9], [1.0]]), "positive", torch.tensor([1.0]))
        >>> c[:, 0].tolist(), [round(x, 2) for x in s[:, 0].tolist()]
        ([0.0, 1.0, 0.0, 2.0], [0.0, 0.1, 0.0, 1.9])
    """
    part = pole_part(act, pole)
    band = bands_of(part, maxv.to(act.device))
    onehot = torch.nn.functional.one_hot(band, len(BANDS)).to(part.dtype)  # [pos, width, bands]
    sums = (onehot * part.unsqueeze(-1)).sum(0).T
    counts = onehot.sum(0).T
    return sums, counts


def layer_band_means(runner, ids, layer: int, pole: str, maxv: torch.Tensor, batch: int):
    """Each band's mean part for every neuron of ``layer``, and its token count.

    Args:
        runner: The model's hook runner.
        ids: The fit windows.
        layer: The MLP layer.
        pole: ``"positive"`` or ``"negative"``.
        maxv: Each neuron's max part, ``[width]``.
        batch: Windows per forward pass.

    Returns:
        ``(means, counts)``, each ``[len(BANDS), width]`` on the CPU. An empty band's mean is 0.
    """
    sums = counts = None
    for chunk in ids.split(batch):
        act = runner.layer_activations(chunk, [layer])[layer].float().flatten(0, -2)
        s, c = band_stats(act, pole, maxv)
        sums, counts = (s, c) if sums is None else (sums + s, counts + c)
    return (sums / counts.clamp(min=1)).cpu(), counts.cpu()


def band_ablation(idx: int, pole: str, band: int, maxv: float, mean: float):
    """An intervention that gives the pole's part its band mean at each token in ``band``.

    Args:
        idx: The neuron.
        pole: ``"positive"`` or ``"negative"``.
        band: The band index.
        maxv: The pole's max part.
        mean: The band's mean part over the fit windows.

    Examples:
        >>> fn = band_ablation(0, "positive", 1, 1.0, 0.1)
        >>> out = fn(torch.tensor([[0.2, 5.0], [0.6, 5.0], [-0.3, 5.0]]))
        >>> [round(x, 2) for x in out[:, 0].tolist()]
        [0.1, 0.6, -0.3]
        >>> fn = band_ablation(0, "negative", 3, 1.0, 0.8)
        >>> [round(x, 2) for x in fn(torch.tensor([[-0.9], [-0.1], [0.4]]))[:, 0].tolist()]
        [-0.8, -0.1, 0.4]
    """
    sign = 1.0 if pole == "positive" else -1.0

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """Replace the pole's part of neuron ``idx`` with ``mean`` at tokens in ``band``.

        Args:
            act: The layer's activations, with the neurons on the last axis.
        """
        out = act.clone()
        column = act[..., idx]
        part = pole_part(column, pole)
        hit = bands_of(part, torch.tensor(maxv, device=act.device)) == band
        new = torch.where(hit, torch.full_like(part, mean), part)
        out[..., idx] = column - sign * part + sign * new
        return out

    return intervene


def clean_reference(runner, ids: torch.Tensor, batch: int) -> list[torch.Tensor]:
    """The clean model's next-token log-probabilities, one tensor per batch of ``ids``.

    Args:
        runner: The model's hook runner.
        ids: The test windows.
        batch: Windows per forward pass.
    """
    return [
        torch.log_softmax(runner.run_with_interventions({"input_ids": c.to(runner.device)})[:, :-1]
                          .float(), -1)
        for c in ids.split(batch)
    ]  # fmt: skip


def kl_and_loss(logits: torch.Tensor, ref: torch.Tensor, target: torch.Tensor):
    """The summed KL from the clean model, and the summed loss, of one batch's logits.

    The KL is ``sum p (log p - log q)``, term by term. A position whose logits did not
    change gives exactly zero, so float32 rounding adds no false effect there.

    Args:
        logits: ``[windows, tokens, vocab]`` float32 logits.
        ref: The clean log-probabilities at the same positions.
        target: ``[windows, tokens]`` next-token IDs.

    Returns:
        ``(kl, loss)``, each summed over the tokens.

    Examples:
        >>> lg = torch.tensor([[[0.0, 1.0], [2.0, 0.0]]])
        >>> kl, loss = kl_and_loss(lg, torch.log_softmax(lg, -1), torch.tensor([[1, 0]]))
        >>> kl, round(loss, 4)
        (0.0, 0.4402)
    """
    logq = torch.log_softmax(logits, -1)
    kl = torch.nn.functional.kl_div(logq, ref, reduction="sum", log_target=True).item()
    loss = -logq.gather(-1, target[..., None]).sum().item()
    return kl, loss


@torch.no_grad()
def effect(runner, ids: torch.Tensor, batch: int, clean: list[tuple], interventions):
    """The mean next-token KL from the clean model, and the mean loss, under ``interventions``.

    Args:
        runner: The model's hook runner.
        ids: The test windows.
        batch: Windows per forward pass.
        clean: :func:`clean_reference` of ``ids``.
        interventions: ``{layer: intervention}``, or None for the clean model.

    Returns:
        ``(kl, loss)``, each a mean per predicted token, in nats.
    """
    kl = loss = 0.0
    for chunk, ref in zip(ids.split(batch), clean, strict=True):
        chunk = chunk.to(runner.device)
        logits = runner.run_with_interventions({"input_ids": chunk}, interventions)[:, :-1]
        k, l_ = kl_and_loss(logits.float(), ref, chunk[:, 1:])
        kl, loss = kl + k, loss + l_
    tokens = ids[:, 1:].numel()
    return kl / tokens, loss / tokens


def draw_random(exclude: set, count: int, maxes: dict[str, torch.Tensor], seed: int) -> list:
    """``count`` poles of one layer with a nonzero max, none of them in ``exclude``.

    Args:
        exclude: The layer's VERIFIED poles, ``{(idx, pole)}``.
        count: The number of poles to draw, or fewer when the layer has fewer.
        maxes: :func:`layer_max` of the layer.
        seed: The draw's seed.

    Returns:
        The drawn ``(idx, pole)`` pairs, sorted.

    Examples:
        >>> m = {"positive": torch.tensor([1.0, 0.0, 2.0]),
        ...      "negative": torch.tensor([0.0, 0.0, 1.0])}
        >>> draw_random({(0, "positive")}, 5, m, 0)
        [(2, 'negative'), (2, 'positive')]
    """
    others = [(i, p) for p, values in maxes.items() for i, v in enumerate(values.tolist())
              if v > 0 and (i, p) not in exclude]  # fmt: skip
    others.sort()
    return sorted(random.Random(seed).sample(others, min(count, len(others))))


def split_windows(docs: list[list[int]], tokens: int, test: int, seed: int):
    """Cut documents into windows, and split them by document into test and other windows.

    Each document gives every whole run of ``tokens`` tokens, without overlap. The documents
    are shuffled with ``seed``. Their windows go to the test set until it has ``test``, and
    every later document's windows go to the other set. So no document is in both.

    Args:
        docs: Each document's token IDs.
        tokens: Tokens per window.
        test: Test windows wanted.
        seed: The shuffle's seed.

    Returns:
        ``(test, other)``, each a ``[windows, tokens]`` tensor.

    Raises:
        ValueError: When the documents give no other window after the test set.

    Examples:
        >>> t, o = split_windows([[1, 2, 3, 4, 5], [6, 7], [8, 9, 10]], 2, 1, 0)
        >>> t.shape[0] + o.shape[0], t.shape[1], t.shape[0] >= 1
        (4, 2, True)
    """
    order = list(range(len(docs)))
    random.Random(seed).shuffle(order)
    held: list[list[int]] = []
    other: list[list[int]] = []
    for d in order:
        cut = [docs[d][i : i + tokens] for i in range(0, len(docs[d]) - tokens + 1, tokens)]
        (held if len(held) < test else other).extend(cut)
    if not other:
        raise ValueError("the documents give no window after the test set")
    return torch.tensor(held), torch.tensor(other)


def record_maxes(wiki_dir: Path, cache: Path | None = None) -> dict[tuple, float]:
    """The record's ``max_activation`` of each VERIFIED pole of ``MODEL``.

    Building the registry's standings takes minutes, so a run can keep them in ``cache``.

    Args:
        wiki_dir: The registry folder.
        cache: A JSON file that holds the result of an earlier call, or None.

    Returns:
        ``{(layer, idx, pole): max}`` from each standing's lead record.
    """
    if cache is not None and cache.exists():
        return {tuple(k): v for k, v in json.loads(cache.read_text())}
    from openinterpretability.coverage import verified_standings

    out = {}
    for layer, idx, pole, standing in verified_standings(MODEL, wiki_dir):
        out[(layer, idx, pole)] = abs(float(standing.lead.record.submission.max_activation))
    if cache is not None:
        cache.write_text(json.dumps(sorted([list(k), v] for k, v in out.items())))
    return out


RECORD_TOLERANCE = 0.01  # a record max within 1% of the measured max gives the same bands


def pole_row(runner, test, clean, layer, idx, pole, maxv, means, counts):  # pragma: no cover
    """The band-mean and band-zero effects of one pole, with its max and band token counts.

    Args:
        runner: The model's hook runner.
        test: The test windows.
        clean: ``(reference, clean_loss)``: :func:`clean_reference` of ``test``, and its loss.
        layer: The MLP layer.
        idx: The neuron.
        pole: ``"positive"`` or ``"negative"``.
        maxv: The pole's max part.
        means: The pole's band means, one per band.
        counts: The pole's fit-token count in each band.
    """
    reference, loss0 = clean
    row = {"max": maxv, "tokens": [int(c) for c in counts]}
    for name, values in (("", means), ("_zero", [0.0] * len(BANDS))):
        kl, dloss = [], []
        for band in range(len(BANDS)):
            fn = band_ablation(idx, pole, band, maxv, values[band])
            k, loss = effect(runner, test, BATCH, reference, {layer: fn})
            kl.append(k)
            dloss.append(loss - loss0)
        row |= {f"kl{name}": kl, f"dloss{name}": dloss}
    return row


def layer_rows(runner, windows, clean, layer, chosen, maxes, record):  # pragma: no cover
    """The rows of the chosen poles of one layer.

    Args:
        runner: The model's hook runner.
        windows: ``(fit, test)`` token windows.
        clean: ``(reference, clean_loss)`` of the test windows.
        layer: The MLP layer.
        chosen: ``[(set, (idx, pole))]``: the poles to measure, each with its set.
        maxes: :func:`layer_max` of the layer.
        record: :func:`record_maxes`.
    """
    from openinterpretability.coverage import pole_means
    from openinterpretability.scans.pole_effects import single_pole

    fit, test = windows
    bands = {pole: layer_band_means(runner, fit, layer, pole, maxes[pole], BATCH)
             for pole in ("positive", "negative")}  # fmt: skip
    means = pole_means(runner, fit, layer, BATCH)
    rows = []
    for kind, (idx, pole) in chosen:
        maxv = float(maxes[pole][idx])
        band_mean, band_count = (t[:, idx].tolist() for t in bands[pole])
        row = {"set": kind, "layer": layer, "neuron": idx, "pole": pole}
        row |= pole_row(runner, test, clean, layer, idx, pole, maxv, band_mean, band_count)
        kl_full, loss_full = effect(runner, test, BATCH, clean[0],
                                    {layer: single_pole(means, idx, pole)})  # fmt: skip
        row |= {"kl_full": kl_full, "dloss_full": loss_full - clean[1]}
        if kind == "verified":
            rmax = record[(layer, idx, pole)]
            row["max_record"] = rmax
            if abs(rmax - maxv) > RECORD_TOLERANCE * maxv:
                rmean, rcount = layer_band_means(
                    runner, fit, layer, pole, torch.full_like(maxes[pole], rmax), BATCH
                )
                alt = pole_row(runner, test, clean, layer, idx, pole, rmax,
                               rmean[:, idx].tolist(), rcount[:, idx].tolist())  # fmt: skip
                row["record"] = {k: v for k, v in alt.items() if k != "max"}
        rows.append(row)
    return rows


@click.group()
def cli():
    """Band ablation of pythia-70m's VERIFIED poles (#7327)."""


@cli.command()
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("wiki"))
@click.option(
    "--corpus", type=click.Path(dir_okay=False, path_type=Path), default=Path("corpus.jsonl")
)
@click.option("--device", default="auto", show_default=True)
@click.option("--layer", "layers", type=int, multiple=True, help="Only these layers.")
@click.option("--limit", type=int, default=None, help="At most this many VERIFIED poles a layer.")
@click.option("--shard", type=int, default=0, show_default=True, help="This shard's index.")
@click.option("--shards", type=int, default=1, show_default=True, help="Shards per layer.")
@click.option(
    "--poles-cache", type=click.Path(dir_okay=False, path_type=Path), default=None,
    help="A JSON file that keeps the VERIFIED poles and record maxes between runs.",
)  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def run(
    wiki_dir, corpus, device, layers, limit, shard, shards, poles_cache, out
):  # pragma: no cover - loads a model
    """Measure every VERIFIED pole and as many random poles, and write one row per pole.

    Args:
        wiki_dir: The registry folder.
        corpus: The JSONL corpus that the windows come from.
        device: Where the model runs.
        layers: Only these layers, or every layer with a VERIFIED pole.
        limit: At most this many VERIFIED poles per layer, for a quick run.
        shard: Measure only the poles at this index, modulo ``shards``.
        shards: The number of shards that split each layer's poles.
        poles_cache: A JSON file for :func:`record_maxes`, or None.
        out: The JSONL file for the rows.
    """
    from openinterpretability.cli import _load_runner

    texts = [json.loads(line)["text"] for line in corpus.read_text().splitlines()]
    runner = _load_runner(MODEL, device, "float32", None)
    docs = [runner.tokenizer(t)["input_ids"] for t in texts]
    test, other = split_windows(docs, TOKENS, TEST_WINDOWS, SEED)
    test = test[:TEST_WINDOWS]
    other = other[torch.randperm(len(other), generator=torch.Generator().manual_seed(SEED))]
    fit, sample = other[:FIT_WINDOWS], other[FIT_WINDOWS : FIT_WINDOWS + MAX_WINDOWS]
    click.echo(f"windows: {len(test)} test, {len(fit)} fit, {len(sample)} max sample", err=True)
    reference = clean_reference(runner, test, BATCH)
    clean = (reference, effect(runner, test, BATCH, reference, None)[1])
    record = record_maxes(wiki_dir, poles_cache)
    verified: dict[int, set] = {}
    for layer, idx, pole in record:
        verified.setdefault(layer, set()).add((idx, pole))
    rows = []
    for layer in sorted(verified):
        if layers and layer not in layers:
            continue
        maxes = layer_max(runner, torch.cat([fit, sample]), layer, BATCH)
        ver = sorted(verified[layer])[:limit] if limit else sorted(verified[layer])
        chosen = [("verified", p) for p in ver]
        chosen += [
            ("random", p) for p in draw_random(verified[layer], len(ver), maxes, SEED + layer)
        ]
        chosen = chosen[shard::shards]
        click.echo(f"L{layer}: {len(chosen)} poles", err=True)
        rows += layer_rows(runner, (fit, test), clean, layer, chosen, maxes, record)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))  # each layer as it ends
    click.echo(f"wrote {len(rows)} rows → {out}")


@cli.command()
@click.argument("rows_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def summary(rows_path):
    """Print the summary rows of a run as JSON lines.

    Args:
        rows_path: The run's JSONL file.
    """
    from band_ablation_summary import summarise

    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    for row in summarise(rows):
        click.echo(json.dumps(row))


if __name__ == "__main__":
    cli()
