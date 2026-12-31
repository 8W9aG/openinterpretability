"""Issue 8852: does TWERA rank a unit's wiring closer to the activations reading?

The question is whether it does so better than raw virtual weights do.

The weights reading of a unit's wiring is raw virtual weights ``V_ij``
(:func:`~openinterpretability.harness.wiring.weight_wiring`). Ameisen et al. (2025) weight
each virtual weight by co-activation on the data. This is target-weighted expected
residual attribution:

    TWERA_ij = E[a_j · a_i] / E[a_j] · V_ij

Here ``i`` is the source, ``j`` is the target and ``a`` is an activation. This script
ranks a unit's upstream and downstream MLP neurons three ways, and keeps every neuron:

* *raw*: the weights reading, with ``k`` set to keep every edge.
* *activations*: the activations reading (attribution patching at the unit's peaks, on
  the review's should-fire prompts), taken as ``wiring-backfill`` takes it.
* *TWERA*: the raw weight times a co-activation factor, from one pass over windows of the
  scan corpus. Upstream, the target is the unit's pole strength (``≥ 0``), and the
  source is the earlier neuron's signed activation. Downstream, the source is the
  unit's pole strength. A later neuron's activation is signed. So each of its poles is a
  target (``a_j^±``, with weight ``±V_ij``). The pole of larger ``|TWERA|`` is kept.

For each unit and direction, the top :data:`K` by ``|raw|`` and by ``|TWERA|`` are
compared with the top :data:`K` by ``|activations|``. The comparison gives the overlap,
the Spearman correlation over the union of the two lists, and the Spearman correlation
over every neuron. The null is the raw ranking
with the co-activation factors shuffled across the unit's neurons (:data:`SHUFFLES`
seeded shuffles, averaged).

Run:

    uv run python scripts/twera_wiring.py --corpus corpus.jsonl \\
        --out docs/analyses/twera-wiring.jsonl --summary docs/analyses/twera-wiring.json
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from twera_stats import (  # noqa: E402, F401  (a sibling script; re-exported for the tests)
    DIRECTIONS,
    MEASURES,
    SEED,
    SHUFFLES,
    K,
    Key,
    agreement,
    bootstrap,
    compare,
    factors_of,
    overlap,
    shuffled,
    spearman,
    summarise,
    top_keys,
    twera_downstream,
    twera_upstream,
)

PER_MODEL = 30  # the poles sampled from each model
MODELS = ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen2.5-0.5B")
WINDOW = 128  # tokens in one corpus window; its first position is skipped (protocol 0.8)
TOKENS = 100_000  # the corpus tokens of the co-activation pass, before position 0 is skipped
ALL = 10**9  # a ``k`` that keeps every edge
POLE = re.compile(r"^L(?P<layer>\d+)/N(?P<neuron>\d+)-(?P<pole>positive|negative)$")

# -- the sample -------------------------------------------------------------------------------


def parse_pole(unit: str) -> tuple[int, int, str]:
    """The layer, the neuron and the pole of a unit's path, such as ``L1/N7-negative``.

    Args:
        unit: The unit part of a slug.

    Examples:
        >>> parse_pole("L1/N7-negative")
        (1, 7, 'negative')
    """
    found = POLE.match(unit)
    if found is None:
        raise ValueError(f"not a neuron pole: {unit}")
    return int(found["layer"]), int(found["neuron"]), found["pole"]


def sample_paths(
    wiki: Path, backfilled: set[str], models: Sequence[str], per_model: int, seed: int
) -> list[Path]:
    """A seeded sample of each model's VERIFIED neuron poles that have an activations reading.

    One record per pole: the newest. A record has the reading when its verdict has wiring,
    or when ``backfilled`` names its slug.

    Args:
        wiki: The registry root.
        backfilled: Slugs with an activations reading in ``docs/analyses/wiring.jsonl``.
        models: The models to sample, by Hugging Face name.
        per_model: The poles to take from each model.
        seed: The draw's seed.
    """
    picked = []
    for model in models:
        root = wiki / "experiments" / model.replace("/", "--")
        newest: dict[str, Path] = {}
        for path in sorted(root.glob("L*/N*/*.json")):
            newest[str(path.parent.relative_to(root))] = path  # names sort by time
        eligible = []
        for unit, path in sorted(newest.items()):
            record = json.loads(path.read_text())
            verdict = record.get("verdict") or {}
            slug = f"{root.name}/{unit}"
            if verdict.get("status") != "VERIFIED":
                continue
            if verdict.get("wiring") or slug in backfilled:
                eligible.append(path)
        rng = random.Random(f"{seed}:{model}")
        picked += sorted(rng.sample(eligible, min(per_model, len(eligible))))
    return picked


def windows(texts: Sequence[str], tokenizer, *, width: int = WINDOW, tokens: int = TOKENS):
    """Token windows of ``width`` from the corpus's documents, in order, up to ``tokens``.

    Each document is cut into whole windows, and its remainder is dropped.

    Args:
        texts: The corpus's documents.
        tokenizer: Turns a text into token ids.
        width: Tokens in each window.
        tokens: The token budget.

    Examples:
        >>> class T:
        ...     def __call__(self, text, add_special_tokens):
        ...         return {"input_ids": list(range(len(text)))}
        >>> windows(["abcde", "xyz"], T(), width=2, tokens=6)
        [[0, 1], [2, 3], [0, 1]]
    """
    out: list[list[int]] = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        for start in range(0, len(ids) - width + 1, width):
            if len(out) * width >= tokens:
                return out
            out.append(list(ids[start : start + width]))
    return out


# -- the model passes ------------------------------------------------------------------------


def edges(wiring, direction: str) -> dict[Key, float]:
    """A wiring reading's neuron edges in one direction, as ``{(layer, index): weight}``.

    Args:
        wiring: A :class:`~openinterpretability.core.wiring.Wiring`.
        direction: ``upstream`` or ``downstream``.
    """
    return {(e.layer, e.index): e.weight for e in getattr(wiring, f"{direction}_neurons")}


def coactivation(runner, poles: Sequence[tuple[int, int, str]], ids: Sequence[Sequence[int]]):
    """Co-activation sums of each pole with every MLP neuron, over the windows ``ids``.

    Position 0 of each window is skipped. Returns float64 arrays, by the neuron's flat
    index (layers in order):

    * ``strength`` ``[U]``: ``Σ s_u``, the pole strength of each unit;
    * ``signed`` ``[N, U]``: ``Σ a_i · s_u``;
    * ``positive``, ``negative`` ``[N, U]``: ``Σ a_i^± · s_u``;
    * ``positive_sum``, ``negative_sum`` ``[N]``: ``Σ a_i^±``.

    Args:
        runner: The model runner.
        poles: ``(layer, neuron, pole)`` of each unit.
        ids: The token windows.
    """
    import torch

    from openinterpretability.harness.hooks import pole_strength

    layers = list(range(runner.n_layers))
    sums: dict[str, torch.Tensor] = {}
    batch = 16
    for start in range(0, len(ids), batch):
        tokens = torch.tensor(ids[start : start + batch])
        with torch.no_grad():
            acts = runner.layer_activations(tokens, layers)
        # One row per token and one column per neuron of every layer. Position 0 is left
        # out (protocol 0.8). The sums are float64 on the CPU, so 100,000 tokens lose nothing.
        a = torch.cat([acts[i][:, 1:].reshape(-1, acts[i].shape[-1]) for i in layers], -1)
        a = a.float()
        offsets = np.cumsum([0] + [acts[i].shape[-1] for i in layers])
        s = torch.stack(
            [pole_strength(a[:, offsets[layer] + n], pole) for layer, n, pole in poles], -1
        )
        part = {
            "strength": s.sum(0),
            "signed": a.T @ s,
            "positive": a.clamp(min=0).T @ s,
            "negative": (-a).clamp(min=0).T @ s,
            "positive_sum": a.clamp(min=0).sum(0),
            "negative_sum": (-a).clamp(min=0).sum(0),
        }
        for name, value in part.items():
            value = value.double().cpu()
            sums[name] = sums[name] + value if name in sums else value
    out = {name: value.numpy() for name, value in sums.items()}
    out["offsets"] = offsets
    return out


def unit_factors(co: dict, u: int, keys: Iterable[Key]) -> tuple[dict, dict, dict]:
    """Unit ``u``'s co-activation factors for ``keys``: upstream, and downstream ``±``.

    Upstream: ``Σ a_i s_u / Σ s_u``. Downstream: ``Σ a_j^± s_u / Σ a_j^±``, or 0 when
    ``Σ a_j^± = 0``.

    Args:
        co: What :func:`coactivation` returns.
        u: The unit's column.
        keys: The neurons, as ``(layer, index)``.

    Examples:
        >>> co = {"strength": np.array([2.0]), "signed": np.array([[4.0], [1.0]]),
        ...       "positive": np.array([[6.0], [0.0]]), "negative": np.array([[0.0], [1.0]]),
        ...       "positive_sum": np.array([3.0, 0.0]), "negative_sum": np.array([0.0, 2.0]),
        ...       "offsets": np.array([0, 1, 2])}
        >>> unit_factors(co, 0, [(0, 0), (1, 0)])
        ({(0, 0): 2.0, (1, 0): 0.5}, {(0, 0): 2.0, (1, 0): 0.0}, {(0, 0): 0.0, (1, 0): 0.5})
    """
    strength = co["strength"][u]
    up, pos, neg = {}, {}, {}
    for key in keys:
        flat = int(co["offsets"][key[0]]) + key[1]
        up[key] = float(co["signed"][flat, u] / strength) if strength else 0.0
        p, n = co["positive_sum"][flat], co["negative_sum"][flat]
        pos[key] = float(co["positive"][flat, u] / p) if p else 0.0
        neg[key] = float(co["negative"][flat, u] / n) if n else 0.0
    return up, pos, neg


def stored_activations(record, rows: dict):
    """The record's stored activations reading: its own, else its backfilled row's.

    Args:
        record: The audit record.
        rows: Backfilled rows by ``(slug, experiment_id)``.
    """
    from openinterpretability.checking.wiring_backfill import record_wiring

    return record_wiring(record, rows)[1]


def unit_row(runner, record, co: dict, u: int, rows: dict) -> dict:
    """One unit's comparison, as a JSON row.

    Args:
        runner: The model runner.
        record: The unit's audit record.
        co: The model's co-activation sums.
        u: The unit's column in ``co``.
        rows: Backfilled wiring rows, for the stored reading.
    """
    from openinterpretability.checking.wiring_backfill import review_prompts, row_key
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.harness.wiring import weight_wiring
    from openinterpretability.harness.wiring_activations import activation_wiring

    sub, verdict = record.submission, record.verdict
    slug, eid = row_key(record)
    unit = submission_unit(sub)
    threshold = (verdict.policy or ReviewPolicy()).activation_threshold * (sub.max_activation or 0)
    row: dict = {"slug": slug, "experiment_id": eid, "model": sub.identifier.model_name}
    weights = weight_wiring(runner, unit, k=ALL)
    act = activation_wiring(runner, unit, review_prompts(record), threshold, k=ALL)
    if act is None:
        row["skipped"] = "the unit reached its threshold on no review prompt"
        return row
    row["prompts"] = act.prompts
    stored = stored_activations(record, rows)
    for direction in DIRECTIONS:
        raw, reading = edges(weights, direction), edges(act, direction)
        if not raw:
            row[direction] = None  # a layer-0 pole has no upstream neurons
            continue
        up, pos, neg = unit_factors(co, u, raw)
        twera = (
            twera_upstream(raw, up) if direction == "upstream" else twera_downstream(raw, pos, neg)
        )
        part = compare(raw, twera, reading, seed=SEED)
        if stored is not None:
            part["stored_overlap"] = overlap(top_keys(reading), list(edges(stored, direction)))
        part["top"] = {
            "raw": [list(k) for k in top_keys(raw)],
            "twera": [list(k) for k in top_keys(twera)],
            "activations": [list(k) for k in top_keys(reading)],
        }
        row[direction] = part
    return row


def report(results: Sequence[dict]) -> dict:
    """The run's summary: its settings, the stored-reading check and :func:`summarise`.

    Args:
        results: The rows that :func:`unit_row` returned, skipped units included.
    """
    kept = [r for r in results if "skipped" not in r]
    stored = [
        r[d]["stored_overlap"]
        for r in kept
        for d in DIRECTIONS
        if r.get(d) and "stored_overlap" in r[d]
    ]
    return {
        "seed": SEED,
        "k": K,
        "window": WINDOW,
        "tokens": TOKENS,
        "shuffles": SHUFFLES,
        "sampled": len(results),
        "skipped": len(results) - len(kept),
        "stored_overlap": bootstrap(stored),
        "by_model": summarise(kept),
    }


@click.command()
@click.option("--wiki", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--corpus", type=click.Path(path_type=Path, exists=True), required=True)
@click.option(
    "--backfill", type=click.Path(path_type=Path), default=Path("docs/analyses/wiring.jsonl")
)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--summary", type=click.Path(path_type=Path), required=True)
@click.option("--model", "models", multiple=True, default=MODELS)
@click.option("--per-model", default=PER_MODEL, show_default=True)
@click.option("--device", default="auto", show_default=True)
def main(wiki, corpus, backfill, out, summary, models, per_model, device) -> None:
    """Rank each sampled unit's wiring by raw weights and by TWERA, against activations.

    Args:
        wiki: The registry root.
        corpus: The scan corpus, a JSONL file of ``{"text": ...}``.
        backfill: The backfilled wiring rows.
        out: Where to write one row for each unit.
        summary: Where to write the summary.
        models: The models to sample.
        per_model: The poles to take from each model.
        device: The device to run on.
    """
    from openinterpretability.checking.wiring_backfill import _release_cached_memory, load_rows
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import AuditRecord

    rows = load_rows(backfill)
    backfilled = {slug for (slug, _), row in rows.items() if row.activations is not None}
    paths = sample_paths(wiki, backfilled, models, per_model, SEED)
    texts = [json.loads(line)["text"] for line in corpus.read_text().splitlines() if line.strip()]
    records = [AuditRecord.model_validate_json(p.read_text()) for p in paths]
    results = []
    # One model at a time: a single co-activation pass serves all of the model's units.
    for model in models:
        mine = [r for r in records if r.submission.identifier.model_name == model]
        if not mine:
            continue
        prov = mine[0].submission.provenance
        runner = _load_runner(model, device, prov.dtype or "float32", prov.model_revision)
        poles = [parse_pole(r.submission.identifier.slug.split("/", 1)[1]) for r in mine]
        ids = windows(texts, runner.tokenizer)
        click.echo(f"{model}: {len(mine)} units, {len(ids)} windows", err=True)
        co = coactivation(runner, poles, ids)
        for u, record in enumerate(mine):
            results.append(unit_row(runner, record, co, u, rows))
            _release_cached_memory()
            click.echo(f"  {results[-1]['slug']}", err=True)
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in results))
    summary.write_text(json.dumps(report(results), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
