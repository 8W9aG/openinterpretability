"""Does the input-Fisher relation of ``papers/fisher-keep/`` replicate (#6139)?

The paper found a relation on Qwen2.5-0.5B, after its plan. A neuron's input-weight
Fisher percentile in its layer goes with a larger activation change 1 - r. This is so
when the percentile of the neuron's activation RMS is taken out. Issue #6139 registered
the test before this run. The primary statistic is a partial Spearman rho. It relates the
input true Fisher (``model`` labels) to 1 - r, with the RMS percentile taken out. The
null shuffles 1 - r within each layer 10,000 times. The relation replicates when the
observed rho is above the null mean and p < 0.05 (:func:`verdict`).

Each ``--set`` is one test:

* ``1.5b-random``: a random sample of :data:`PER_LAYER` neurons in each layer of
  Qwen2.5-1.5B. The Fisher and the RMS are read on web text, as in the paper.
* ``0.5b-random``: the same on Qwen2.5-0.5B.
* ``0.5b-probes``: the paper's VERIFIED poles of Qwen2.5-0.5B. The Fisher and the RMS
  are read on each pole's own probes. 1 - r and the keep outcome are the stored rows of
  ``docs/analyses/base-instruct-0.5b.jsonl``.

For the random sets, 1 - r is measured as in ``scripts/base_instruct.py``. r is the
Pearson r of the neuron's activation in the base and the instruct model. Both read one
sample of ``corpus.jsonl``, with each window's first token left out. Each run replaces the rows of
its set in ``--out`` and keeps the rows of the other sets. The script writes no record.

    uv run python scripts/fisher_replicate.py --set 1.5b-random --device cpu \\
        --cache fisher-1.5b.pt --out papers/fisher-keep/results.replication.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fisher_keep import CHAT, PAIRS, PLAIN, add_fisher, load_poles, statistic  # noqa: E402

from openinterpretability.interference.fisher import (  # noqa: E402
    PERMUTATIONS,
    SEED,
    stratified_null,
)

SETS = {  # each set: the base model, and whether its units are the paper's VERIFIED poles
    "1.5b-random": ("Qwen/Qwen2.5-1.5B", False),
    "0.5b-random": ("Qwen/Qwen2.5-0.5B", False),
    "0.5b-probes": ("Qwen/Qwen2.5-0.5B", True),
}
PER_LAYER = 100  # the neurons sampled in each layer, as the plan on #6139 registered
SAMPLE_SEED = 6139  # the seed of the neuron sample
PRIMARY = ("one_minus_r", "partial_spearman", "model", "input")  # the registered test
ALPHA = 0.05  # the registered level of the primary test
# Windows in one Fisher chunk. The cache keeps each chunk, so a stopped run goes on from
# the last chunk. Chunk k samples its labels with seed SEED + k.
FISHER_CHUNK = 12


def sample_neurons(n_layers: int, width: int, per_layer: int = PER_LAYER,
                   seed: int = SAMPLE_SEED) -> dict[int, list[int]]:  # fmt: skip
    """A random sample of ``per_layer`` neurons in each layer.

    Args:
        n_layers: The layers of the model.
        width: The neurons in each layer.
        per_layer: The neurons to sample in each layer.
        seed: The seed of the sample.

    Returns:
        ``{layer: sorted neuron indices}``.

    Examples:
        >>> s = sample_neurons(2, 10, 3)
        >>> sorted(s), [len(v) for v in s.values()], s == sample_neurons(2, 10, 3)
        ([0, 1], [3, 3], True)
    """
    generator = torch.Generator().manual_seed(seed)
    return {
        layer: sorted(torch.randperm(width, generator=generator)[:per_layer].tolist())
        for layer in range(n_layers)
    }


@torch.no_grad()
def sampled_columns(runner, batches, neurons: dict[int, list[int]]) -> dict[int, torch.Tensor]:
    """The activations of the sampled neurons over every window, in one pass of the model.

    The activation is the input of the down projection, as in ``keep.layer_columns``.
    Each window's first token is left out.

    Args:
        runner: The model's ``NeuronHookRunner``.
        batches: Token-id tensors ``[batch, tokens]`` from ``keep.sample_windows``.
        neurons: ``{layer: neuron indices}`` from :func:`sample_neurons`.

    Returns:
        ``{layer: float32 CPU tensor [tokens, len(neurons[layer])]}``.
    """
    parts: dict[int, list[torch.Tensor]] = {layer: [] for layer in neurons}

    def reader(layer):
        """A hook that keeps ``layer``'s sampled columns.

        Args:
            layer: The layer that the hook reads.

        Returns:
            The forward pre-hook.
        """
        index = neurons[layer]

        def hook(_module, args):
            """Keep the sampled columns of the down projection's input.

            Args:
                _module: The down projection, not used.
                args: The down projection's inputs. The first is the activation.
            """
            acts = args[0][:, 1:, index].float().cpu()
            parts[layer].append(acts.reshape(-1, len(index)))

        return hook

    handles = [runner.down_proj(layer).register_forward_pre_hook(reader(layer))
               for layer in neurons]  # fmt: skip
    try:
        for batch in batches:
            runner.model(batch.to(runner.device))
    finally:
        for handle in handles:
            handle.remove()
    return {layer: torch.cat(p) for layer, p in parts.items()}


def neuron_units(neurons: dict[int, list[int]], base: dict, instruct: dict) -> list[dict]:
    """One row for each sampled neuron, with its r between the two models.

    Args:
        neurons: ``{layer: neuron indices}``.
        base: The base model's columns from :func:`sampled_columns`.
        instruct: The instruct model's columns, in the same order.

    Returns:
        One dict for each neuron whose r is defined. A neuron that is constant in
        either model has no r, and is left out.
    """
    from openinterpretability.interference.keep import pearson

    out = []
    for layer, index in neurons.items():
        for j, neuron in enumerate(index):
            r = pearson(base[layer][:, j], instruct[layer][:, j])
            if r is not None:
                out.append({"layer": layer, "neuron": neuron, "pearson": r})
    return out


OUTCOMES = {  # each outcome: its statistic, and how a unit's row gives it
    "one_minus_r": ("spearman", lambda u: 1 - u["pearson"]),
    "keeps": ("auc", lambda u: u.get("keeps")),
}


def tests(units: list[dict], test_set: str) -> list[dict]:
    """Each Fisher percentile against each outcome that the units have, with its null.

    For 1 - r, each Fisher gets a Spearman rho and a partial rho with the RMS percentile
    taken out. The RMS gets a plain rho. For the keep outcome, each gets an AUC.

    Args:
        units: Rows after ``fisher_keep.add_fisher``.
        test_set: The set's name, put on each row.

    Returns:
        One ``test`` row for each test. The primary test's row also holds its verdict.
    """
    out = []
    for name, (kind, read) in OUTCOMES.items():
        have = [u for u in units if read(u) is not None]
        if not have:
            continue
        ys, strata = [read(u) for u in have], [u["layer"] for u in have]
        control = [u["percentile"]["rms"] for u in have]
        for label, w in PAIRS:
            scores = [u["percentile"][label] if label == "rms" else u["percentile"][label][w]
                      for u in have]  # fmt: skip
            kinds = [kind] + (["partial_spearman"] if kind == "spearman" and label != "rms" else [])
            for k in kinds:
                res = stratified_null(statistic(k, scores, control), ys, strata)
                row = {"table": "test", "set": test_set, "outcome": name, "statistic": k,
                       "fisher": label, "weights": w, "n": len(have),
                       "observed": round(res["observed"], 4),
                       "null_mean": round(res["null_mean"], 4),
                       "null_95": [round(v, 4) for v in central(res["null"])],
                       "p": round(res["p"], 4)}  # fmt: skip
                if (name, k, label, w) == PRIMARY:
                    row["verdict"] = verdict(row)
                out.append(row)
    return out


def central(null: list[float]) -> tuple[float, float]:
    """The central 95% of a null: its 2.5th and its 97.5th percentile.

    Args:
        null: The null values, at least one.

    Returns:
        The two bounds, each a value of ``null``.

    Examples:
        >>> central([float(v) for v in range(201)])
        (5.0, 195.0)
    """
    s = sorted(null)
    return s[round(0.025 * (len(s) - 1))], s[round(0.975 * (len(s) - 1))]


def verdict(row: dict) -> str:
    """The registered reading of the primary test.

    Args:
        row: A ``test`` row.

    Returns:
        ``replicates`` when the observed value is above the null mean at p < :data:`ALPHA`,
        ``contradicts`` when it is below at that level, and ``does not replicate`` else.

    Examples:
        >>> verdict({"observed": 0.2, "null_mean": 0.0, "p": 0.01})
        'replicates'
        >>> verdict({"observed": -0.2, "null_mean": 0.0, "p": 0.01})
        'contradicts'
        >>> verdict({"observed": 0.2, "null_mean": 0.0, "p": 0.05})
        'does not replicate'
    """
    if row["p"] >= ALPHA:
        return "does not replicate"
    return "replicates" if row["observed"] > row["null_mean"] else "contradicts"


def probe_rows(tokenizer, record) -> list[torch.Tensor]:
    """The token ids of a record's probes, one row for each probe of two tokens or more.

    The probes are the hard negatives and positive holdouts, as ``keep.readings`` reads
    them. A probe of one token has no next token, so it gives no Fisher.

    Args:
        tokenizer: The model's tokenizer.
        record: The pole's standing VERIFIED record.

    Returns:
        One 1-D tensor of token ids for each probe.
    """
    rows = []
    for r in record.verdict.adversarial_test_results:
        if r.kind in ("hard_negative", "positive_holdout"):
            ids = tokenizer(r.prompt)["input_ids"]
            if len(ids) >= 2:
                rows.append(torch.tensor(ids))
    return rows


def combine(parts: list[tuple[dict, int]]) -> dict:
    """The Fisher of all windows, from the Fisher of each chunk of windows.

    Args:
        parts: ``(Fisher, windows)`` for each chunk. Each Fisher is a mean over its windows,
            as ``diagonal_fisher`` gives it.

    Returns:
        The mean over all windows, in the form of ``diagonal_fisher``.

    Examples:
        >>> one = {"model": {"input": torch.tensor([[1.0]])}}
        >>> two = {"model": {"input": torch.tensor([[4.0]])}}
        >>> combine([(one, 1), (two, 2)])["model"]["input"].item()
        3.0
    """
    total = sum(n for _, n in parts)
    first = parts[0][0]
    return {
        label: {side: sum(f[label][side] * n for f, n in parts) / total for side in first[label]}
        for label in first
    }


def random_units(  # long-function: one stage after another, each saved to the cache
    base_name: str, device: str, corpus: str, cache: Path | None
) -> list[dict]:
    """The sampled neurons of ``base_name``, with r, the Fisher and the RMS on web text.

    Args:
        base_name: The base model. Its instruct model is ``<base_name>-Instruct``.
        device: The device of the models.
        corpus: The corpus of the sample.
        cache: The file that holds the measures, or ``None`` for no cache.

    Returns:
        One row for each neuron, after ``fisher_keep.add_fisher``.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.interference.fisher import (
        activation_rms,
        diagonal_fisher,
        fisher_windows,
    )
    from openinterpretability.interference.keep import sample_windows

    saved = torch.load(cache) if cache and cache.exists() else {}

    def keep(key, value):
        """Put one stage's result in ``saved``, and save the cache.

        Args:
            key: The stage's key.
            value: The stage's result.
        """
        saved[key] = value
        if cache:
            torch.save(saved, cache)

    if "units" not in saved:
        base = _load_runner(base_name, device, "float32", None)
        neurons = sample_neurons(base.n_layers, base.mlp_width(0))
        batches = sample_windows(base.tokenizer, corpus=corpus)
        rows = fisher_windows(batches)
        parts = saved.get("fisher_parts", [])
        for start in range(len(parts) * FISHER_CHUNK, len(rows), FISHER_CHUNK):
            chunk = rows[start : start + FISHER_CHUNK]
            seed = SEED + start // FISHER_CHUNK
            keep("fisher_parts", [*parts, (diagonal_fisher(base, chunk, seed), len(chunk))])
            parts = saved["fisher_parts"]
            print(f"Fisher: {start + len(chunk)}/{len(rows)} windows", file=sys.stderr)
        if "rms" not in saved:
            keep("rms", activation_rms(base, rows))
        if "base_cols" not in saved:
            keep("base_cols", sampled_columns(base, batches, neurons))
        del base
        instruct = _load_runner(f"{base_name}-Instruct", device, "float32", None)
        units = neuron_units(neurons, saved.pop("base_cols"),
                             sampled_columns(instruct, batches, neurons))  # fmt: skip
        saved["fisher"], saved["rows"] = combine(saved.pop("fisher_parts")), len(rows)
        keep("units", units)
    units = saved["units"]
    add_fisher(units, saved["fisher"], saved["rms"])
    return units


def probe_units(base_name: str, device: str, wiki_dir: Path, cache: Path | None) -> list[dict]:
    """The paper's poles, each with the Fisher and the RMS read on its own probes.

    Args:
        base_name: The base model.
        device: The device of the model.
        wiki_dir: The registry wiki that holds the poles' records.
        cache: The file that holds each pole's measures, or ``None`` for no cache.

    Returns:
        One row for each pole with a record, after ``fisher_keep.add_fisher``.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.interference.fisher import activation_rms, diagonal_fisher
    from openinterpretability.interference.keep import verified_records

    poles = load_poles(PLAIN, CHAT)
    records = {r.submission.identifier.slug: r for r in verified_records(wiki_dir, base_name)}
    saved = torch.load(cache) if cache and cache.exists() else {}
    runner = None
    out = []
    for i, p in enumerate(poles):
        if p["slug"] not in records:
            continue  # the pole's record no longer stands VERIFIED
        if p["slug"] not in saved:
            runner = runner or _load_runner(base_name, device, "float32", None)
            rows = probe_rows(runner.tokenizer, records[p["slug"]])
            saved[p["slug"]] = {
                "fisher": diagonal_fisher(runner, rows),
                "rms": activation_rms(runner, rows),
                "probes": len(rows),
            }
            if cache and i % 20 == 0:
                torch.save(saved, cache)
            print(f"{i + 1}/{len(poles)} {p['slug']}", file=sys.stderr)
        measured = saved[p["slug"]]
        add_fisher([p], measured["fisher"], measured["rms"])
        p["probes"] = measured["probes"]
        out.append(p)
    if cache:
        torch.save(saved, cache)
    return out


@click.command()
@click.option("--set", "test_set", type=click.Choice(sorted(SETS)), required=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option(
    "--cache",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Save the measures here, and read them from here if it exists.",
)
@click.option("--device", default="cpu", show_default=True)
@click.option("--corpus", default="corpus.jsonl", show_default=True)
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
def main(test_set: str, out: Path, cache: Path | None, device: str, corpus: str,
         wiki_dir: Path) -> None:  # fmt: skip
    """Measure one set, test it, and replace that set's rows in ``out``.

    Args:
        test_set: The set, a key of :data:`SETS`.
        out: The JSON Lines file to update.
        cache: The file that holds the measures, or ``None`` for no cache.
        device: The device of the models.
        corpus: The corpus of the web-text sample.
        wiki_dir: The registry wiki, for the probe set.
    """
    base_name, probes = SETS[test_set]
    if probes:
        units = probe_units(base_name, device, wiki_dir, cache)
    else:
        units = random_units(base_name, device, corpus, cache)
    results = tests(units, test_set)
    primary = next(r for r in results if "verdict" in r)
    summary = {"table": "summary", "set": test_set, "base": base_name, "units": len(units),
               "per_layer": None if probes else PER_LAYER,
               "sample_seed": None if probes else SAMPLE_SEED, "permutations": PERMUTATIONS,
               "seed": SEED, "verdict": primary["verdict"]}  # fmt: skip
    kept = []
    if out.exists():
        kept = [r for r in map(json.loads, out.read_text().splitlines()) if r["set"] != test_set]
    rows = [*kept, summary, *results, *({"table": "unit", "set": test_set, **u} for u in units)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in results:
        click.echo(f"{r['outcome']:12} {r['fisher']:5} {r['weights']:10} {r['statistic']:16} "
                   f"{r['observed']:+.3f} null {r['null_mean']:+.3f} p={r['p']:.4f}")  # fmt: skip
    click.echo(f"{test_set}: {primary['verdict']}")


if __name__ == "__main__":
    main()
