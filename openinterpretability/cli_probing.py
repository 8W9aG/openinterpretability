"""``open-interpretability probe-compare``: a verified pole against linear probes for its concept.

See :mod:`openinterpretability.harness.scoring.probing` for the probes and
:mod:`openinterpretability.core.analysis.probing` for what is reported.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import cli, with_model_options
from openinterpretability.core.analysis.probing import (
    BOOTSTRAP_RESAMPLES,
    RANDOM_DIRECTIONS,
    THIN_POSITIVES,
)


@cli.command("probe-compare")
@click.option("--record", required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--train",
    "train_path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help='Labelled JSON lines, {"text": ..., "spans": [[start, end], ...]}: where the '
    "concept holds, marked by a rule that never sees the model.",
)
@click.option(
    "--test",
    "test_path",
    type=click.Path(exists=True, path_type=Path),
    help="The same from another source, to test on. Default: held-out documents of --train.",
)
@click.option("--concept", required=True, help="What the spans mark, as their rule states it.")
@click.option("--test-share", default=0.3, show_default=True, type=click.FloatRange(0, 1))
@click.option("--window-tokens", default=128, show_default=True, type=click.IntRange(2))
@click.option("--max-positive", default=2000, show_default=True, type=click.IntRange(1))
@click.option("--max-negative", default=8000, show_default=True, type=click.IntRange(1))
@click.option("--seed", default=0, show_default=True, type=int)
@click.option(
    "--resamples",
    default=BOOTSTRAP_RESAMPLES,
    show_default=True,
    type=click.IntRange(1),
    help="Bootstrap resamples of the held-out documents, for each score's interval.",
)
@click.option(
    "--intervene",
    is_flag=True,
    help="Also steer with and project out each residual direction (mass-mean, logistic, "
    "the pole's write) at the layer, and measure a readout at the last block.",
)
@click.option(
    "--random-directions",
    "n_random",
    default=RANDOM_DIRECTIONS,
    show_default=True,
    type=click.IntRange(0),
    help="With --intervene: how many random unit directions of each kind (seeds 0 to N-1) "
    "to steer and project at the same size, as the control for general damage. One kind "
    "is uniform on the sphere; the other is drawn from the activations' covariance.",
)
@click.option(
    "--random-init",
    "random_init",
    type=int,
    default=None,
    metavar="SEED",
    help="Probe a copy of the model with fresh weights from SEED (from_config), not the "
    "trained weights. Its scores are the floor that any rich feature map reaches (#3559).",
)
@click.option(
    "--keep-embedding",
    is_flag=True,
    help="With --random-init: keep the trained embedding (token table, any learned "
    "position table and the output head) and draw only the blocks fresh (#9025).",
)
@click.option("--out", required=True, type=click.Path(path_type=Path), help="Report JSON.")
@with_model_options
def probe_compare(
    record,
    train_path,
    test_path,
    concept,
    test_share,
    window_tokens,
    max_positive,
    max_negative,
    seed,
    resamples,
    intervene,
    n_random,
    random_init,
    keep_embedding,
    out,
    device,
    dtype,
):
    """Compare a neuron pole with linear probes for its concept.

    The probes are logistic, mass-mean and k-sparse. They read the layer's MLP hidden
    activations and the residual stream after the layer.

    Reported, not gated: it shows whether the concept lives in the neuron or is only
    partly carried by it. With --intervene, it also runs the manipulation and termination
    tests on the residual directions. With --random-init, every probe and the pole index
    read a copy of the model with fresh weights, on the same tokens. With --keep-embedding
    too, that copy keeps the trained embedding.

    \f
    Args:
        record: Path to the verified ``AuditRecord`` JSON file.
        train_path: Path to the labelled JSONL training dataset.
        test_path: Optional held-out JSONL test dataset path.
        concept: Name of the concept that the dataset spans mark.
        test_share: Fraction of training documents held out when ``test_path`` is None.
        window_tokens: Token length of each evaluation window.
        max_positive: Maximum positive token examples used for probing.
        max_negative: Maximum negative token examples used for probing.
        seed: Random seed for document splits and bootstrap resampling.
        resamples: Number of bootstrap resamples for score intervals.
        intervene: Run steering and projection interventions on residual directions.
        n_random: Number of random unit directions of each kind to test under ``--intervene``.
        random_init: Optional seed to probe a freshly initialized model copy.
        keep_embedding: Keep the trained embedding in the fresh copy.
        out: Output path for the ``ProbeComparison`` JSON report.
        device: Device string for loading the model.
        dtype: Floating-point dtype name for loading the model.

    Raises:
        click.ClickException: The record is no neuron pole with a recorded scale, or the
            labelled data has too few examples.
    """
    from openinterpretability.core.analysis.probing import ProbeComparison
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.harness.scoring.probing import compare

    sub = AuditRecord.model_validate_json(record.read_text()).submission
    if sub.identifier.kind != "mlp_neuron_pole" or sub.max_activation is None:
        raise click.ClickException("probe-compare needs a neuron pole with a recorded scale.")
    runner = _runner(sub, device, dtype, random_init, keep_embedding)
    train_wins, test_wins = _split(runner, train_path, test_path, test_share, window_tokens, seed)
    try:
        scores = compare(
            runner,
            sub,
            train_wins,
            test_wins,
            max_positive=max_positive,
            max_negative=max_negative,
            seed=seed,
            intervene=intervene,
            resamples=resamples,
            n_random=n_random,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    report = ProbeComparison(
        concept=concept,
        labels=str(train_path) + (f" → {test_path}" if test_path else ""),
        split="source" if test_path else "document",
        train_source=train_path.name,
        test_source=(test_path or train_path).name,
        window_tokens=window_tokens,
        random_init_seed=random_init,
        random_init_keep_embedding=keep_embedding,
        **scores,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2) + "\n")
    _echo_summary(report, out)


def _runner(sub, device: str, dtype: str, random_init: int | None, keep_embedding: bool):
    """The record's model at its revision, or a copy with fresh weights from ``random_init``.

    Args:
        sub: The record's submission. It names the model and its revision.
        device: The device to load the model on.
        dtype: The dtype of the trained weights. Fresh weights are always float32.
        random_init: The seed of the fresh weights, or None for the trained weights.
        keep_embedding: Keep the trained embedding in the fresh copy.

    Raises:
        click.UsageError: ``keep_embedding`` without ``random_init``.
    """
    if keep_embedding and random_init is None:
        raise click.UsageError("--keep-embedding needs --random-init.")
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.runtime.random_init import random_init_runner

    revision = sub.provenance.model_revision if sub.provenance else None
    runner = _load_runner(sub.identifier.model_name, device, dtype, revision)
    if random_init is None:
        return runner
    return random_init_runner(
        sub.identifier.model_name,
        runner.tokenizer,
        random_init,
        runner.device,
        revision,
        embedding_from=runner.model if keep_embedding else None,
    )


def _split(runner, train_path: Path, test_path, test_share: float, window_tokens: int, seed):
    """(training windows, test windows): a held-out source, or a split by document.

    Args:
        runner: Model runner providing the tokenizer for text windows.
        train_path: Path to the labelled JSONL training file.
        test_path: Optional path to a separate JSONL test file.
        test_share: Fraction of training documents held out when ``test_path`` is None.
        window_tokens: Token length of each window.
        seed: Random seed for splitting documents.
    """
    from openinterpretability.harness.scoring.probing import read_labels, split_documents, windows

    train_wins = windows(runner.tokenizer, read_labels(train_path), window_tokens)
    if test_path is None:
        return split_documents(train_wins, test_share, seed)
    return train_wins, windows(runner.tokenizer, read_labels(test_path), window_tokens)


def _echo_summary(report, out: Path) -> None:
    """Print a compact summary of ``report`` and its output path.

    Args:
        report: Computed ``ProbeComparison`` report to summarize.
        out: Output file path where the report JSON was written.
    """
    n, dense = report.neuron, report.sites[0].logistic
    ci = n.balanced_accuracy_interval
    arm = "" if report.random_init_seed is None else f" (random init {report.random_init_seed}"
    if arm:
        arm += ", trained embedding)" if report.random_init_keep_embedding else ")"
    click.echo(
        f"{report.slug}{arm}: neuron BA {n.balanced_accuracy:.3f} [{ci.low:.3f}, {ci.high:.3f}]"
        f" (line {n.balanced_accuracy_at_line:.3f}, rank {n.rank})"
        f" vs hidden probe {dense.balanced_accuracy:.3f},"
        f" residual {report.sites[1].logistic.balanced_accuracy:.3f};"
        f" cos {report.sites[0].logistic_cosine:+.2f}; k needed {report.neurons_needed} → {out}"
    )
    # Below THIN_POSITIVES held-out positives one miss moves recall a lot (#3537).
    if report.thin:
        click.echo(
            f"  thin: {report.test_positive} held-out positives, fewer than {THIN_POSITIVES};"
            " read the intervals, not the points"
        )
    for d in report.causal.directions if report.causal else []:
        name = d.direction if d.seed is None else f"{d.direction} {d.seed}"
        click.echo(
            f"  {name}: termination gap {d.termination_gap:+.2f}"
            f" (KL {d.termination_kl:.3f}), raise {d.raise_shift:+.2f},"
            f" lower {d.lower_shift:+.2f}"
        )
        if d.small is not None and d.predicted is not None:  # the directions that aren't random
            click.echo(
                f"    cos to gradient {d.cosine_to_gradient:+.2f}; first order: raise"
                f" {d.predicted.raise_shift:+.2f}, lower {d.predicted.lower_shift:+.2f};"
                f" small step: raise {d.small.raise_shift:+.2f}, lower {d.small.lower_shift:+.2f}"
            )
