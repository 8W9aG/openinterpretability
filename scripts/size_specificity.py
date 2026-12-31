"""Activation sparsity of every MLP neuron pole, by model size (#4226, measure 2).

The numbers behind papers/size-specificity/README.md. For each model, a first pass over the
fit windows finds each pole's maximum. A second pass over the held-out windows counts the
segments in which the pole's peak reaches ``ACTIVE_LINE`` of that maximum. That is the
review's activity line (docs/PROTOCOL.md §1). Fit and held-out windows come from different
documents. Every pole is counted, so the result is a census of the model, not a sample.

The first token of each window is left out, because some neurons fire on it as a sink.
``scripts/size_specificity_records.py`` reads measures 1 and 3 from the recorded experiments.

    uv run python scripts/size_specificity.py --model EleutherAI/pythia-160m \\
        --out papers/size-specificity/results.jsonl
"""

from __future__ import annotations

import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).parent))

from default_on_poles_helpers import cut_windows, split_windows, write_row

from openinterpretability.cli import _load, resolve_device
from openinterpretability.core.schemas import ReviewPolicy
from openinterpretability.corpora.corpus import DEFAULT_SAMPLE_SEED, sample_tokens

ACTIVE_LINE = ReviewPolicy().activation_threshold  # share of a pole's maximum that is active
DEFAULT_ON = ReviewPolicy().max_active_share  # token share at which a pole is default-on (§1)
POLES = (("positive", 1.0), ("negative", -1.0))
BANDS = 4  # relative-depth bands: layer / layers in [0, 0.25), [0.25, 0.5), ...
FIT_WINDOWS = 400
TEST_WINDOWS = 800
SPLIT_SEED = 0
SEGMENT = 32  # tokens in a held-out segment, as in the explanation score's windows
BATCH = 16
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
MAX_TOKENS = 10_000_000  # more than the corpus holds, so every document is read
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


def band(layer: int, layers: int) -> int:
    """Return the relative-depth band of ``layer``.

    Args:
        layer: Layer index.
        layers: Number of layers in the model.

    Returns:
        The band, from 0 (first quarter of the layers) to ``BANDS - 1``.

    Examples:
        >>> [band(layer, 6) for layer in range(6)]
        [0, 0, 1, 2, 2, 3]
        >>> [band(layer, 4) for layer in range(4)]
        [0, 1, 2, 3]
    """
    return min(BANDS - 1, layer * BANDS // layers)


def peaks(act: torch.Tensor, segment: int) -> dict[str, torch.Tensor]:
    """Return each segment's peak for each pole, the window's first token left out.

    Each window is cut into segments of ``segment`` tokens. A segment keeps the context of
    the tokens before it in the window.

    Args:
        act: MLP activations, ``[windows, seq, width]``. ``seq`` is a multiple of ``segment``.
        segment: Tokens in one segment.

    Returns:
        ``{pole: [windows × seq / segment, width]}`` in float32 on the activation's device.

    Examples:
        >>> a = torch.tensor([[[9.0, -9.0], [1.0, -2.0], [3.0, 0.5], [-1.0, -4.0]]])
        >>> p = peaks(a, 2)
        >>> p["positive"].tolist(), p["negative"].tolist()
        ([[1.0, -2.0], [3.0, 0.5]], [[-1.0, 2.0], [1.0, 4.0]])
    """
    n, seq, width = act.shape
    first = torch.zeros(seq, dtype=torch.bool, device=act.device)
    first[0] = True
    out = {}
    for pole, sign in POLES:
        signed = (sign * act.float()).masked_fill(first[None, :, None], float("-inf"))
        out[pole] = signed.reshape(n, seq // segment, segment, width).amax(2).reshape(-1, width)
    return out


def token_counts(act: torch.Tensor, line: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return how many non-first tokens of the batch are active, for each pole.

    Args:
        act: MLP activations, ``[windows, seq, width]``.
        line: ``{pole: [width]}``, each pole's activity line.

    Returns:
        ``{pole: [width]}`` counts.

    Examples:
        >>> a = torch.tensor([[[9.0], [1.0], [-3.0]]])
        >>> line = {"positive": torch.tensor([0.5]), "negative": torch.tensor([0.5])}
        >>> {k: v.tolist() for k, v in token_counts(a, line).items()}
        {'positive': [1.0], 'negative': [1.0]}
    """
    rest = act[:, 1:].float()
    return {pole: ((sign * rest) >= line[pole]).float().sum((0, 1)) for pole, sign in POLES}


def lines(maxima: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return each pole's activity line. A dead pole (maximum 0 or less) gets ``inf``.

    Args:
        maxima: ``{pole: [width]}``, each pole's maximum on the fit windows.

    Returns:
        ``{pole: [width]}``, the line ``ACTIVE_LINE × maximum``, or ``inf`` for a dead pole.

    Examples:
        >>> lines({"positive": torch.tensor([4.0, 0.0])})["positive"].tolist()
        [1.0, inf]
    """
    return {
        pole: torch.where(m > 0, ACTIVE_LINE * m, torch.full_like(m, float("inf")))
        for pole, m in maxima.items()
    }


def capture(runner, ids: torch.Tensor) -> dict[int, torch.Tensor]:
    """Run one batch and return every layer's MLP activations.

    Args:
        runner: Loaded model runner.
        ids: Token IDs, ``[windows, seq]``.

    Returns:
        ``{layer: [windows, seq, width]}`` on the runner's device.
    """
    acts: dict[int, torch.Tensor] = {}
    hooks = {
        layer: (lambda a, layer=layer: acts.__setitem__(layer, a))
        for layer in range(runner.n_layers)
    }
    with torch.no_grad(), runner.hooks(hooks, None, None):
        runner.forward({"input_ids": ids.to(runner.device)})
    return acts


def fit_maxima(runner, ids: torch.Tensor) -> dict[int, dict[str, torch.Tensor]]:
    """Return each pole's maximum over the fit windows, first tokens left out.

    Args:
        runner: Loaded model runner.
        ids: Fit windows, ``[windows, seq]``.

    Returns:
        ``{layer: {pole: [width]}}`` on the runner's device.
    """
    best: dict[int, dict[str, torch.Tensor]] = {}
    for batch in ids.split(BATCH):
        for layer, act in capture(runner, batch).items():
            for pole, peak in peaks(act, SEGMENT).items():
                top = peak.amax(0)
                old = best.setdefault(layer, {}).get(pole)
                best[layer][pole] = top if old is None else torch.maximum(old, top)
    return best


def held_out(runner, ids: torch.Tensor, maxima) -> tuple[dict, dict]:
    """Return which held-out windows each pole is active on, and its active token counts.

    Args:
        runner: Loaded model runner.
        ids: Held-out windows, ``[windows, seq]``.
        maxima: ``{layer: {pole: [width]}}`` from :func:`fit_maxima`.

    Returns:
        ``(active, tokens)``: ``{(layer, pole): [segments, width]}`` booleans on the CPU, and
        ``{(layer, pole): [width]}`` active token counts.
    """
    line = {layer: lines(m) for layer, m in maxima.items()}
    active: dict = {}
    tokens: dict = {}
    for batch in ids.split(BATCH):
        for layer, act in capture(runner, batch).items():
            for pole, count in token_counts(act, line[layer]).items():
                tokens[layer, pole] = tokens.get((layer, pole), 0) + count.cpu()
            for pole, peak in peaks(act, SEGMENT).items():
                active.setdefault((layer, pole), []).append((peak >= line[layer][pole]).cpu())
    return {k: torch.cat(v) for k, v in active.items()}, tokens


def bootstrap_mean(by_doc: torch.Tensor, windows: torch.Tensor, poles: int) -> list[float]:
    """Return a 95% interval for the mean active share, resampling held-out documents.

    Segments of one document share its topic, so documents, not segments, are resampled.

    Args:
        by_doc: Active poles summed over each document's windows, ``[docs]``.
        windows: Each document's number of segments, ``[docs]``.
        poles: Number of poles in the group.

    Returns:
        ``[low, high]``, the 2.5% and 97.5% quantiles.

    Examples:
        >>> bootstrap_mean(torch.tensor([2.0, 2.0]), torch.tensor([1.0, 1.0]), 4)
        [0.5, 0.5]
    """
    gen = torch.Generator().manual_seed(BOOTSTRAP_SEED)
    pick = torch.randint(len(by_doc), (BOOTSTRAP, len(by_doc)), generator=gen)
    share = by_doc[pick].sum(1) / (windows[pick].sum(1) * poles)
    low, high = torch.quantile(share.double(), torch.tensor([0.025, 0.975], dtype=torch.float64))
    return [round(low.item(), 5), round(high.item(), 5)]


def group_row(
    active: torch.Tensor, per_token: torch.Tensor, live: torch.Tensor, docs: torch.Tensor
) -> dict:
    """Return the statistics of one group of poles.

    Args:
        active: ``[segments, poles]`` booleans: the pole is active on the held-out segment.
        per_token: ``[poles]``, the share of held-out tokens on which the pole is active.
        live: ``[poles]`` booleans: the pole fired on the fit windows.
        docs: ``[segments]``, each held-out segment's document.

    Returns:
        The counts, the mean token share, and the mean and quantiles of the segment share, over
        live poles that are not default-on. Then the mean's 95% interval, and the same means
        with the default-on poles kept.
    """
    # Segments of one document share its topic, so the interval resamples documents.
    default_on = per_token >= DEFAULT_ON
    _, doc_index = torch.unique(docs, return_inverse=True)
    windows = torch.zeros(int(doc_index.max()) + 1).index_add_(0, doc_index, torch.ones(len(docs)))
    row: dict = {
        "poles": int(live.numel()),
        "dead": int((~live).sum()),
        "default_on": int((default_on & live).sum()),
    }
    # The main means leave default-on poles out. The second set keeps them, for comparison.
    for name, keep in (("", live & ~default_on), ("with_default_on_", live)):
        a = active[:, keep].float()
        share = a.mean(0)
        by_doc = torch.zeros(len(windows)).index_add_(0, doc_index, a.sum(1))
        row[f"{name}counted"] = int(keep.sum())
        row[f"{name}token_mean"] = round(per_token[keep].mean().item(), 5) if keep.any() else None
        row[f"{name}mean"] = round(share.mean().item(), 5) if keep.any() else None
        row[f"{name}mean_ci"] = (
            bootstrap_mean(by_doc, windows, int(keep.sum())) if keep.any() else None
        )
        if not name:
            q = torch.tensor(QUANTILES, dtype=torch.float64)
            row["quantiles"] = (
                [round(v, 5) for v in torch.quantile(share.double(), q).tolist()]
                if keep.any()
                else None
            )
    return row


def model_rows(active: dict, tokens: dict, maxima: dict, docs: torch.Tensor, seen: int):
    """Yield one row per pole for the whole model, and one per pole and band that has layers.

    Args:
        active: ``{(layer, pole): [segments, width]}`` from :func:`held_out`.
        tokens: ``{(layer, pole): [width]}`` active token counts from :func:`held_out`.
        maxima: ``{layer: {pole: [width]}}`` from :func:`fit_maxima`.
        docs: ``[segments]``, each held-out segment's document.
        seen: Number of held-out tokens that were counted (first tokens left out).

    Yields:
        Rows with ``pole``, ``band`` (``None`` for the whole model) and :func:`group_row`.
    """
    n_layers = len(maxima)
    for pole, _ in POLES:
        for chosen in [None, *range(BANDS)]:
            layers = [la for la in range(n_layers) if chosen in (None, band(la, n_layers))]
            if not layers:  # a model with fewer layers than bands
                continue
            share = torch.cat([tokens[la, pole] for la in layers]) / seen
            live = torch.cat([maxima[la][pole].cpu() > 0 for la in layers])
            a = torch.cat([active[la, pole] for la in layers], 1)
            yield {"pole": pole, "band": chosen, **group_row(a, share, live, docs)}


def load_windows(tokenizer, corpus: Path):
    """Return the fit windows, the held-out windows, their documents and the sample's hash.

    Args:
        tokenizer: The model's tokenizer.
        corpus: Path to the JSONL corpus file.

    Returns:
        ``(fit, test, test_docs, sample_sha)``.
    """
    # Imported here because cli_evidence expects openinterpretability.cli to load first.
    from openinterpretability.cli.auditing.cli_evidence import read_corpus

    texts, *_ = read_corpus(corpus)
    texts, sample = sample_tokens(tokenizer, texts, MAX_TOKENS, DEFAULT_SAMPLE_SEED)
    ids, docs = cut_windows(tokenizer, texts)
    fit, test = split_windows(docs, FIT_WINDOWS, TEST_WINDOWS, SPLIT_SEED)
    return ids[fit], ids[test], docs[test], sample.sha256[:12]


@click.command()
@click.option("--model", "model_name", required=True)
@click.option("--dtype", type=click.Choice(sorted(DTYPES)), default="bfloat16", show_default=True)
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--device", default="auto", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(model_name, dtype, corpus, device, out):
    """Write one model's activation sparsity rows to ``--out``.

    Args:
        model_name: Hugging Face model ID.
        dtype: Weight precision.
        corpus: Path to the JSONL corpus file.
        device: Compute device name or ``"auto"``.
        out: Output JSONL path to append rows to.
    """
    runner = _load(model_name, resolve_device(device), DTYPES[dtype], None, None)
    # Pass 1 finds each pole's maximum on the fit windows. Pass 2 counts the held-out ones.
    fit, test, docs, sample = load_windows(runner.tokenizer, corpus)
    maxima = fit_maxima(runner, fit)
    active, tokens = held_out(runner, test, maxima)
    head = {
        "table": "sparsity",
        "model": model_name,
        "revision": runner.model_revision,
        "dtype": dtype,
        "sample": sample,
        "layers": runner.n_layers,
        "width": int(maxima[0]["positive"].numel()),
        "fit_windows": len(fit),
        "test_windows": len(test),
        "segment": SEGMENT,
        "test_docs": int(docs.unique().numel()),
    }
    # The first token of each window is not counted, so it is not in the token total.
    seen = test.shape[0] * (test.shape[1] - 1)
    docs = docs.repeat_interleave(test.shape[1] // SEGMENT)
    for row in model_rows(active, tokens, maxima, docs, seen):
        write_row(out, {**head, **row})
    click.echo(f"{model_name}: done", err=True)


if __name__ == "__main__":
    main()
