"""What one side of a layer's activations says, beyond token identity.

The numbers behind the "Other decoding targets" section of
papers/default-on-poles/README.md. ``scripts/default_on_decode.py`` predicts token identity.
This script keeps its ridge readout and its random-feature null, and predicts two others:

* ``next-token``: the model's own log-probabilities of the 200 commonest tokens, and the
  entropy of its distribution, on the corpus sample's windows.
* ``concepts``: human labels of `openinterpretability/corpora/concepts.py`, for each token of each
  document.
* ``mirror``: the next-token distribution again, against a mirrored control (#3195). The
  mirror keeps each neuron's learned direction, turned round about its median: the
  negative side of ``2 * median - h``. Its low tail is where ``h`` is high.

Token identity explains much of each target, so each row also has a lookup baseline that
reads only the current token. ``concepts`` also scores the ambiguous tokens: the token
types that have the label and do not have it, in the fit documents.

    uv run python scripts/default_on_targets.py next-token --out default-on-targets.jsonl
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).parent))

from default_on_decode import ridge
from default_on_poles import GPT2, WINDOW_TOKENS, load_split, write_row
from default_on_targets_helpers import (
    NextTokenTargets as NextTokenTargets,
)
from default_on_targets_helpers import (
    auroc,
    bootstrap_interval,
    mirror_row,
    next_token_row,
    next_token_targets,
    read_sides,
    token_lookup,
)
from default_on_targets_helpers import (
    mirrored_negative_side as mirrored_negative_side,
)
from default_on_targets_helpers import (
    resample_groups as resample_groups,
)

from openinterpretability.cli import _load, resolve_device
from openinterpretability.corpora.concepts import CONCEPT_PRESETS
from openinterpretability.corpora.concepts import load_split as load_concept_split
from openinterpretability.corpora.corpus import DEFAULT_SAMPLE_SEED, DEFAULT_SAMPLE_TOKENS

CONCEPT_LAYERS = (0, 3, 6, 9, 11)
CONCEPT_DATASETS = ("ud-upos", "ud-deprel", "conll2003-ner", "ag_news", "language-identification")
CONCEPT_MAX_CHARS = 600  # about one window, so that truncation loses few labels
MAX_FIT_TOKENS = 40_000
MAX_TEST_TOKENS = 30_000
FIT_SHARE = 0.6
MAX_LABELS = 20
MIN_POSITIVES = 100  # tokens with the label, in the fit rows and in the test rows
MIN_AMBIGUOUS = 50  # test tokens on each side of an ambiguous-token score
SPLIT_SEED = 0


@dataclass
class TokenRows:
    """A set of documents as padded windows, with the labels of the tokens that it keeps."""

    ids: torch.Tensor  # [documents, WINDOW_TOKENS]
    keep: torch.Tensor  # [documents × (WINDOW_TOKENS − 1)]: not a pad and not a first token
    y: torch.Tensor  # [kept tokens, labels]
    tokens: torch.Tensor  # [kept tokens]
    groups: torch.Tensor  # [kept tokens]: the document of each


def label_tokens(offsets, spans, labels: list[str]) -> torch.Tensor:
    """Return ``[tokens, labels]``: 1 where a token's characters overlap a span of the label.

    Args:
        offsets: Character ``(start, end)`` pairs per token.
        spans: Labeled character spans in the document.
        labels: Ordered list of kept label names.
    """
    index = {label: i for i, label in enumerate(labels)}
    y = torch.zeros(len(offsets), len(labels))
    for span in spans:
        if span.label not in index:
            continue
        for position, (start, end) in enumerate(offsets):
            if start < span.end and end > span.start:
                y[position, index[span.label]] = 1
    return y


def token_rows(tokenizer, docs, labels: list[str], max_tokens: int) -> TokenRows:
    """Return ``docs`` up to ``max_tokens`` kept tokens. Each is cut to one window.

    Args:
        tokenizer: Tokenizer that encodes documents and character offsets.
        docs: Sequence of ``(text, spans)`` document pairs.
        labels: Ordered list of target label names.
        max_tokens: Maximum non-initial tokens to keep.
    """
    ids, keep, ys, tokens, groups = [], [], [], [], []
    pad = tokenizer.eos_token_id
    kept = 0
    for doc, (text, spans) in enumerate(docs):
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=WINDOW_TOKENS,
            return_offsets_mapping=True,
        )
        row = encoded["input_ids"]
        if len(row) < 2:
            continue
        ids.append(row + [pad] * (WINDOW_TOKENS - len(row)))
        keep.append([i < len(row) for i in range(1, WINDOW_TOKENS)])
        ys.append(label_tokens(encoded["offset_mapping"], spans, labels)[1:])
        tokens.extend(row[1:])
        groups.extend([doc] * (len(row) - 1))
        kept += len(row) - 1
        if kept >= max_tokens:
            break
    return TokenRows(
        torch.tensor(ids),
        torch.tensor(keep).reshape(-1),
        torch.cat(ys),
        torch.tensor(tokens),
        torch.tensor(groups),
    )


def ambiguous_rows(fit: TokenRows, test: TokenRows, column: int) -> torch.Tensor:
    """Return a mask of test tokens whose type has the label, and lacks it, in the fit rows.

    Args:
        fit: Fit-split token rows and labels.
        test: Test-split token rows and labels.
        column: Label column index to check.
    """
    vocab = int(max(fit.tokens.max(), test.tokens.max())) + 1
    positive = fit.y[:, column].bool()
    with_label = fit.tokens[positive].bincount(minlength=vocab) > 0
    without_label = fit.tokens[~positive].bincount(minlength=vocab) > 0
    return (with_label & without_label)[test.tokens]


def _concept_scores(prediction, y, masks) -> tuple[list[float], list[float | None]]:
    """Return each label's AUROC on all rows, and on its ambiguous rows if they are enough.

    Args:
        prediction: Predicted label scores on test rows.
        y: Ground-truth binary label matrix on test rows.
        masks: Ambiguous-row boolean masks, one per label.
    """
    overall, ambiguous = [], []
    for column, mask in enumerate(masks):
        overall.append(auroc(prediction[:, column], y[:, column]))
        positives = int(y[mask, column].sum())
        enough = min(positives, int(mask.sum()) - positives) >= MIN_AMBIGUOUS
        ambiguous.append(auroc(prediction[mask, column], y[mask, column]) if enough else None)
    return overall, ambiguous


def _mean(values) -> float | None:
    """Return the mean of the values that are not ``None``, or ``None`` if there are none.

    Args:
        values: Sequence of optional floats.
    """
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def concept_row(  # long-function: two closures, each documented
    runner, fit: TokenRows, test: TokenRows, labels, layer: int
) -> dict:
    """Return each side's AUROC for each label, against the lookup and the null.

    Args:
        runner: Loaded model runner.
        fit: Fit-split token rows and labels.
        test: Test-split token rows and labels.
        labels: Ordered list of target label names.
        layer: Transformer layer index to decode from.
    """
    sides = read_sides(runner, fit.ids, test.ids, layer, fit.keep, test.keep)
    masks = [ambiguous_rows(fit, test, column) for column in range(len(labels))]
    predictions = {name: ridge(a, fit.y, b) for name, (a, b) in sides.items()}
    predictions["token_lookup"] = token_lookup(fit.tokens, fit.y, test.tokens)
    row = {"part": "targets_concept", "layer": layer, "labels": labels}
    row["positives"] = test.y.sum(0).int().tolist()
    for name, prediction in predictions.items():
        overall, ambiguous = _concept_scores(prediction, test.y, masks)
        row[name] = {"auroc": overall, "auroc_ambiguous": ambiguous}

    def margin(side: str, use_ambiguous: bool):
        """Return a bootstrap AUROC metric for ``side`` minus ``null_0``.

        Args:
            side: Side name whose prediction leads.
            use_ambiguous: If true, evaluate only on ambiguous token rows.
        """

        def metric(rows: torch.Tensor) -> float:
            """Return mean AUROC difference across labels on ``rows``.

            Args:
                rows: One bootstrap draw of test-row indices.
            """
            y, values = test.y[rows], []
            for column, mask in enumerate(masks):
                chosen = mask[rows] if use_ambiguous else torch.ones(len(rows)).bool()
                if use_ambiguous and row[side]["auroc_ambiguous"][column] is None:
                    continue
                labelled = y[chosen, column]
                real = auroc(predictions[side][rows][chosen, column], labelled)
                null = auroc(predictions["null_0"][rows][chosen, column], labelled)
                values.append(real - null)
            return _mean(values) or 0.0

        return metric

    for side in ("negative", "positive"):
        for use_ambiguous, key in ((False, "all"), (True, "ambiguous")):
            row[f"{side}_minus_null_{key}_interval"] = bootstrap_interval(
                margin(side, use_ambiguous), test.groups
            )
    return row


def concept_rows(tokenizer, dataset: str) -> tuple[TokenRows, TokenRows, list[str], dict]:
    """Return fit rows, test rows, the labels that have enough tokens, and the data's source.

    Args:
        tokenizer: Tokenizer that encodes documents and character offsets.
        dataset: Concept dataset preset name.
    """
    loaded = load_concept_split(dataset, max_chars=CONCEPT_MAX_CHARS)
    labels = [label for label, _ in loaded.counts().most_common(MAX_LABELS)]
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    order = torch.randperm(len(loaded.docs), generator=generator).tolist()
    docs = [loaded.docs[i] for i in order]
    cut = int(len(docs) * FIT_SHARE)
    fit = token_rows(tokenizer, docs[:cut], labels, MAX_FIT_TOKENS)
    test = token_rows(tokenizer, docs[cut:], labels, MAX_TEST_TOKENS)
    enough = (fit.y.sum(0) >= MIN_POSITIVES) & (test.y.sum(0) >= MIN_POSITIVES)
    fit.y, test.y = fit.y[:, enough], test.y[:, enough]
    kept = [label for label, keep in zip(labels, enough.tolist(), strict=True) if keep]
    source = {
        "dataset": dataset,
        "hub": loaded.dataset,
        "revision": loaded.revision,
        "license": loaded.license,
        "fit_tokens": len(fit.tokens),
        "test_tokens": len(test.tokens),
    }
    return fit, test, kept, source


@click.group()
def cli():
    """Decode one side of the activations against targets other than token identity."""


@cli.command("next-token")
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--device", default="auto", show_default=True)
@click.option("--layers", type=int, multiple=True, help="Default: every layer.")
@click.option("--out", type=click.Path(path_type=Path), required=True)
def next_token(corpus, device, layers, out):
    """Append each layer's next-token distribution row to ``--out``.

    Args:
        corpus: Path to the JSONL corpus file.
        device: Compute device name or ``"auto"``.
        layers: Layer indices to read; every layer if empty.
        out: Output JSONL path to append rows to.
    """
    runner = _load(GPT2, resolve_device(device), torch.float32, None, None)
    split = load_split(runner.tokenizer, corpus, DEFAULT_SAMPLE_TOKENS, DEFAULT_SAMPLE_SEED)
    targets = next_token_targets(runner, split)
    for layer in layers or range(runner.n_layers):
        row = next_token_row(runner, split, targets, layer)
        write_row(out, {"model": GPT2, "sample": split.sample, **row})
        click.echo(f"next-token layer {layer} done", err=True)


@cli.command()
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--device", default="auto", show_default=True)
@click.option("--layers", type=int, multiple=True, help="Default: every layer.")
@click.option("--out", type=click.Path(path_type=Path), required=True)
def mirror(corpus, device, layers, out):
    """Append each layer's mirrored-control row to ``--out`` (#3195).

    Args:
        corpus: The scan corpus that the sample comes from.
        device: Where GPT-2 runs.
        layers: The layers to read; every layer if none.
        out: The JSONL file to append to.
    """
    runner = _load(GPT2, resolve_device(device), torch.float32, None, None)
    split = load_split(runner.tokenizer, corpus, DEFAULT_SAMPLE_TOKENS, DEFAULT_SAMPLE_SEED)
    targets = next_token_targets(runner, split)
    for layer in layers or range(runner.n_layers):
        row = mirror_row(runner, split, targets, layer)
        write_row(out, {"model": GPT2, "sample": split.sample, **row})
        click.echo(f"mirror layer {layer} done", err=True)


@cli.command()
@click.option("--dataset", "datasets", multiple=True, type=click.Choice(sorted(CONCEPT_PRESETS)))
@click.option("--device", default="auto", show_default=True)
@click.option("--layers", type=int, multiple=True, default=CONCEPT_LAYERS, show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def concepts(datasets, device, layers, out):
    """Append each dataset and layer's concept row to ``--out``.

    Args:
        datasets: Concept dataset names; every default preset if empty.
        device: Compute device name or ``"auto"``.
        layers: Layer indices to evaluate.
        out: Output JSONL path to append rows to.
    """
    runner = _load(GPT2, resolve_device(device), torch.float32, None, None)
    for dataset in datasets or CONCEPT_DATASETS:
        fit, test, labels, source = concept_rows(runner.tokenizer, dataset)
        click.echo(f"{dataset}: {labels}, {source}", err=True)
        for layer in layers:
            row = concept_row(runner, fit, test, labels, layer)
            write_row(out, {"model": GPT2, **source, **row})
            click.echo(f"{dataset} layer {layer} done", err=True)


if __name__ == "__main__":
    cli()
