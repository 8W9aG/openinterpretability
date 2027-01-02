"""Two commands: a scan's per-token data, and the scan cache.

The commands are ``open-interpretability activations`` and ``open-interpretability scan-cache``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import click

from openinterpretability.cli import cli, with_model_options
from openinterpretability.cli.auditing.cli_evidence import (
    open_scan_cache,
    read_corpus,
    scan_cache_option,
)
from openinterpretability.core.schemas import ACTIVATION_THRESHOLD
from openinterpretability.corpora.corpus import DEFAULT_SAMPLE_SEED, DEFAULT_SAMPLE_TOKENS

if TYPE_CHECKING:
    import torch

COLUMNS = ("doc", "window_start", "index", "token_id", "token", "strength", "context")


def _tsv(value) -> str:
    """Escape backslashes, tabs and line breaks in ``value`` for one TSV field.

    Args:
        value: Field value to format as text.
    """
    text = str(value)
    for raw, escaped in (("\\", "\\\\"), ("\t", "\\t"), ("\n", "\\n"), ("\r", "\\r")):
        text = text.replace(raw, escaped)
    return text


@cli.command()
@click.option("--model", "model_name", required=True, help="Hugging Face repo.")
@click.option("--layer", type=int, required=True)
@click.option("--neuron", type=int, required=True)
@click.option("--pole", type=click.Choice(["positive", "negative"]), default="positive")
@click.option(
    "--corpus",
    type=click.Path(exists=True, path_type=Path),
    help="The audit's corpus (same sample and windows options), so its cached scan is reused.",
)
@click.option("--max-tokens", default=DEFAULT_SAMPLE_TOKENS, show_default=True, type=int)
@click.option("--sample-seed", default=DEFAULT_SAMPLE_SEED, show_default=True, type=int)
@click.option("--window-tokens", type=click.IntRange(2))
@click.option("--stride", type=click.IntRange(1))
@click.option(
    "--top",
    default=50,
    show_default=True,
    type=click.IntRange(0),
    help="The strongest N tokens, strongest first. 0: every matching token in corpus order.",
)
@click.option("--token", "tokens", multiple=True, help="Only this token (exact text; repeat).")
@click.option("--min-strength", type=float, help="Only tokens at least this strong.")
@click.option("--context", default=12, show_default=True, help="Tokens of left context shown.")
@click.option("--format", "fmt", type=click.Choice(["tsv", "jsonl"]), default="tsv")
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), help="Default: stdout.")
@scan_cache_option
@with_model_options
def activations(
    model_name,
    layer,
    neuron,
    pole,
    corpus,
    max_tokens,
    sample_seed,
    window_tokens,
    stride,
    top,
    tokens,
    min_strength,
    context,
    fmt,
    out,
    use_scan_cache,
    device,
    dtype,
):
    """Per-token pole strengths of one neuron over the scan corpus.

    Reads the layer's cached scan when there is one, else scans and caches the layer.
    An audit of any neuron in the layer, with the same corpus options, stores that scan.
    Each token counts once, as in the audit's histogram. Use this rather than writing
    a scan loop: for example every occurrence of a token with --token ' the' --top 0.

    \f
    Args:
        model_name: Hugging Face model identifier.
        layer: Zero-based MLP layer index.
        neuron: Zero-based neuron index in ``layer``.
        pole: Activation pole to inspect (``positive`` or ``negative``).
        corpus: Corpus file path, or ``None`` for the built-in corpus.
        max_tokens: Token budget for sampling the corpus, or ``0`` for all.
        sample_seed: Random seed for corpus token sampling.
        window_tokens: Window size for splitting long documents, or ``None``.
        stride: Window step size when ``window_tokens`` is set.
        top: Maximum strongest tokens to print, or ``0`` for all matches.
        tokens: Exact token strings to filter for, or empty for all.
        min_strength: Minimum pole strength threshold, or ``None``.
        context: Number of left-context tokens to decode per row.
        fmt: Output format (``tsv`` or ``jsonl``).
        out: Output file path, or ``None`` for standard output.
        use_scan_cache: Read from and write to the layer scan cache.
        device: Compute device name.
        dtype: Torch dtype string for model weights.

    Raises:
        click.UsageError: ``stride`` has no ``window_tokens``, or is larger than it.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--model", "toy", "--layer", "0", "--neuron", "1", "--stride", "8"]
        >>> CliRunner().invoke(activations, args).output.splitlines()[-1]
        "Error: --stride needs --window-tokens, and can't exceed it."
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.scan import cut_pieces

    if stride is not None and (window_tokens is None or stride > window_tokens):
        raise click.UsageError("--stride needs --window-tokens, and can't exceed it.")
    runner = _load_runner(model_name, device, dtype)
    tokenizer = runner.tokenizer
    texts, *_ = read_corpus(corpus)
    if max_tokens:
        from openinterpretability.corpora.corpus import sample_tokens

        texts, _ = sample_tokens(tokenizer, texts, max_tokens, sample_seed)
    pieces = list(cut_pieces(tokenizer, texts, window_tokens, stride))
    scan = _neuron_strengths(runner, pieces, layer, neuron, pole, open_scan_cache(use_scan_cache))
    rows = _select(scan, tokenizer, min_strength, tokens, top)
    windowed = window_tokens is not None
    lines = [_format(scan, pieces, row, tokenizer, context, windowed, fmt) for row in rows.tolist()]
    if fmt == "tsv":
        lines.insert(0, "\t".join(COLUMNS))
    text = "\n".join(lines) + "\n"
    if out is None:
        click.echo(text, nl=False)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(text.encode())
        click.echo(f"Wrote {len(rows):,} tokens to {out}", err=True)


@dataclass
class _Strengths:
    """Every scanned token: its id, pole strength, whether it counts, piece and index."""

    ids: torch.Tensor
    values: torch.Tensor
    counted: torch.Tensor
    piece_of: list[int]
    index: list[int]


def _neuron_strengths(runner, pieces, layer: int, neuron: int, pole, cache) -> _Strengths:
    """Scan ``pieces`` at ``layer`` and collect pole strengths for ``neuron``.

    Args:
        runner: Loaded model runner.
        pieces: Tokenized corpus pieces to scan.
        layer: Zero-based MLP layer index.
        neuron: Zero-based neuron index in ``layer``.
        pole: Activation pole to extract (``positive`` or ``negative``).
        cache: Open layer scan cache, or ``None``.
    """
    import torch

    from openinterpretability.harness.hooks import pole_strength
    from openinterpretability.harness.scan import scan_chunks

    ids, strengths, counted, piece_of, index = [], [], [], [], []
    next_piece = 0
    for chunk in scan_chunks(runner, pieces, layer, cache=cache):
        ids.append(chunk.ids)
        strengths.append(pole_strength(chunk.acts[:, neuron].float(), pole))
        counted.append(chunk.counted)
        for n in chunk.lengths:  # chunks hold consecutive pieces
            piece_of.extend([next_piece] * n)
            index.extend(range(n))
            next_piece += 1
    if cache is not None and cache.last is not None:
        verb = "Replayed" if cache.replayed else "Cached"
        click.echo(f"{verb} layer {layer}'s scan: {cache.last}", err=True)
    return _Strengths(torch.cat(ids), torch.cat(strengths), torch.cat(counted), piece_of, index)


def _select(scan: _Strengths, tokenizer, min_strength, tokens, top: int) -> torch.Tensor:
    """The rows to print, after reporting the scan's size, peak and active count.

    Args:
        scan: Collected per-token strengths across the scanned pieces.
        tokenizer: Tokenizer that decodes token IDs when filtering ``tokens``.
        min_strength: Minimum pole strength threshold, or ``None``.
        tokens: Exact token strings to keep, or empty for all.
        top: Maximum rows to return, or ``0`` for all matching rows.
    """
    import torch

    ids_t, values = scan.ids, scan.values
    keep = scan.counted.clone()
    peak = float(values[keep].max()) if keep.any() else 0.0
    active = int((values[keep] >= ACTIVATION_THRESHOLD * peak).sum()) if peak > 0 else 0
    click.echo(
        f"{int(keep.sum()):,} tokens; max {peak:.4g}; {active:,} at or above "
        f"{ACTIVATION_THRESHOLD:g} × max (the protocol's active threshold)",
        err=True,
    )
    if min_strength is not None:
        keep &= values >= min_strength
    if tokens:
        seen = ids_t[keep].unique().tolist()
        wanted = [i for i in seen if tokenizer.decode([i]) in set(tokens)]
        keep &= torch.isin(ids_t, torch.tensor(wanted))
    rows = keep.nonzero().flatten()
    if top:
        rows = rows[values[rows].argsort(descending=True, stable=True)[:top]]
    return rows


def _format(scan: _Strengths, pieces, row: int, tokenizer, context, windowed, fmt) -> str:
    """Format one scanned token row as TSV or JSONL.

    Args:
        scan: Collected per-token strengths across the scanned pieces.
        pieces: Tokenized corpus pieces indexed by ``scan.piece_of``.
        row: Row index into ``scan`` to format.
        tokenizer: Tokenizer that decodes the token and its left context.
        context: Maximum left-context tokens to decode.
        windowed: Include the piece's window start offset instead of ``0``.
        fmt: Output format (``tsv`` or ``jsonl``).
    """
    ids_t, index = scan.ids, scan.index
    piece = pieces[scan.piece_of[row]]
    first = row - index[row]
    left = ids_t[max(first, row - context) : row].tolist()
    record = {
        "doc": piece.doc,
        "window_start": piece.start if windowed else 0,
        "index": index[row],
        "token_id": int(ids_t[row]),
        "token": tokenizer.decode([int(ids_t[row])]),
        "strength": round(float(scan.values[row]), 5),
        "context": tokenizer.decode(left) if left else "",
    }
    if fmt == "jsonl":
        return json.dumps(record, ensure_ascii=False)
    return "\t".join(_tsv(record[c]) for c in COLUMNS)


@cli.command("scan-cache")
@click.option("--clear", is_flag=True, help="Delete every cached layer scan.")
def scan_cache(clear):
    """List (or clear) the cached layer scans that audits and `activations` replay.

    \b
    Location: $OPENINTERPRETABILITY_SCAN_CACHE (\"off\" disables it), else
    $XDG_CACHE_HOME/openinterpretability/scans or ~/.cache/openinterpretability/scans.
    Size cap: $OPENINTERPRETABILITY_SCAN_CACHE_GB (default 40); least recently used go first.

    \f
    Args:
        clear: Delete every cached layer scan instead of listing them.

    Examples:
        >>> from click.testing import CliRunner
        >>> env = {"OPENINTERPRETABILITY_SCAN_CACHE": "off"}
        >>> CliRunner().invoke(scan_cache, env=env).output.strip()
        'The scan cache is off ($OPENINTERPRETABILITY_SCAN_CACHE).'
    """
    from openinterpretability.harness.layer_cache import LayerCache

    cache = LayerCache.default()
    if cache is None:
        click.echo("The scan cache is off ($OPENINTERPRETABILITY_SCAN_CACHE).")
        return
    if clear:
        click.echo(f"Deleted {cache.clear()} cached scans from {cache.root}")
        return
    entries = cache.entries()
    total = sum(e.size for e in entries)
    click.echo(
        f"{cache.root}: {len(entries)} scans, {total / 1e9:.1f} of {cache.max_bytes / 1e9:.0f} GB"
    )
    for entry in reversed(entries):  # most recently used first
        f = entry.meta["fields"]
        click.echo(
            f"  {f['model']} L{f['layer']}  {entry.meta['rows']:,} tokens  "
            f"{entry.size / 1e9:.2f} GB  {f['dtype']} on {f['device']}  "
            f"pieces {f['pieces_sha256'][:12]}  {entry.path.name}"
        )
