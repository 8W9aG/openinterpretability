"""Compare RelP and gradient × activation with exact patching, on VERIFIED poles (#3582).

For each pole, the script finds a clean text and a corrupted text from the corpus:

- The clean text is the corpus text where the pole is strongest, cut after its peak
  token, so that the peak is the last token.
- The corrupted text is the start of another corpus text, with the same number of
  tokens. Of these starts, it is the one where the pole's signed activation at the last
  token is lowest.

The metric is the pole's signed activation at the last token (the activation for a
positive pole, minus it for a negative pole). It has no clamp, so its gradient is not
zero where the pole is off.

The script attributes every MLP neuron of the layers before the pole's layer, with
``attribution_patching`` and each method. It takes the union of the two methods' top
``--top`` neurons. For each neuron in the union, exact patching puts the neuron's clean
activation into the corrupted run, at every position. Then it measures the change in the
metric. For each pole and each method, the script reports the Spearman rank correlation
and the sign agreement between the estimates and the exact changes.

The poles come from ``open-interpretability query --json``:

    uv run open-interpretability query --model Qwen/Qwen2.5-0.5B --status VERIFIED \\
        --kind mlp_neuron_pole --limit 500 --json > poles.jsonl
    uv run python scripts/relp_check.py poles.jsonl --device cuda \\
        --out docs/analyses/relp-attribution.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from contextlib import suppress
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from openinterpretability.harness.hooks import NeuronHookRunner, _StopForward  # noqa: E402
from openinterpretability.harness.patching.attribution import attribution_patching  # noqa: E402

METHODS = ("gradient", "relp")


def sample_poles(rows: list[dict], n: int, min_layer: int, seed: int) -> list[dict]:
    """Return ``n`` poles at ``min_layer`` or later, spread over the layers.

    The poles are sorted by layer and cut into ``n`` equal blocks. One pole is drawn at
    random from each block.

    Args:
        rows: Query rows with ``layer``, ``neuron_idx`` and ``pole``.
        n: Number of poles to return.
        min_layer: The first layer that a pole may be in.
        seed: Seed of the random draw.

    Examples:
        >>> rows = [{"layer": i, "neuron_idx": i, "pole": "positive"} for i in range(6)]
        >>> [r["layer"] for r in sample_poles(rows, 2, 2, 0)]
        [3, 5]
    """
    kept = sorted((r for r in rows if r["layer"] >= min_layer), key=lambda r: r["layer"])
    rng = random.Random(seed)
    n = min(n, len(kept))
    if not n:
        return []
    bounds = [round(i * len(kept) / n) for i in range(n + 1)]
    return [kept[rng.randrange(bounds[i], bounds[i + 1])] for i in range(n)]


def signed(act: torch.Tensor, pole: str) -> torch.Tensor:
    """Return ``act`` for the positive pole and ``-act`` for the negative pole.

    Args:
        act: Activations of the neuron.
        pole: ``"positive"`` or ``"negative"``.

    Examples:
        >>> signed(torch.tensor([1.0, -2.0]), "negative").tolist()
        [-1.0, 2.0]
    """
    return act if pole == "positive" else -act


def find_pair(runner, ids: list[torch.Tensor], layer: int, idx: int, pole: str, min_len: int):
    """Return the clean and corrupted token ids, each ``[1, length]``, or ``None``.

    Args:
        runner: Hook runner of the model.
        ids: Token ids of each corpus text, each 1D.
        layer: The pole's layer.
        idx: The pole's neuron index.
        pole: ``"positive"`` or ``"negative"``.
        min_len: The fewest tokens that the clean text may have.
    """
    best = None
    for row in ids:
        acts = signed(runner.layer_activations(row[None], [layer])[layer][0, :, idx], pole)
        peak = int(acts[min_len - 1 :].argmax()) + min_len - 1 if len(row) >= min_len else -1
        if peak >= 0 and (best is None or float(acts[peak]) > best[0]):
            best = (float(acts[peak]), row[: peak + 1])
    if best is None:
        return None
    clean = best[1]
    starts = [row[: len(clean)] for row in ids if len(row) >= len(clean)]
    others = [s for s in starts if not torch.equal(s, clean)]
    if not others:
        return None
    batch = torch.stack(others)
    last = signed(runner.layer_activations(batch, [layer])[layer][:, -1, idx], pole)
    return clean[None], batch[int(last.argmin())][None]


def strength_metric(runner, layer: int, idx: int, pole: str):
    """Return a hook on the pole's layer and a metric that reads what the hook stored.

    The metric is the pole's signed activation at the last token of the first prompt.

    Args:
        runner: Hook runner of the model.
        layer: The pole's layer.
        idx: The pole's neuron index.
        pole: ``"positive"`` or ``"negative"``.
    """
    store: dict[str, torch.Tensor] = {}

    def hook(_module, args) -> None:
        """Store the layer's MLP activations.

        Args:
            _module: The down projection (unused).
            args: Its positional inputs; ``args[0]`` is the MLP activations.
        """
        store["act"] = args[0]

    def metric(_logits: torch.Tensor) -> torch.Tensor:
        """The stored signed activation at the last token.

        Args:
            _logits: The model's logits (unused).
        """
        return signed(store["act"][0, -1, idx].float(), pole)

    # The metric gets only the logits, so the hook keeps the activations, with their graph.
    return runner.down_proj(layer).register_forward_pre_hook(hook), metric, store


def _patcher(clean: torch.Tensor, n: int):
    """Return a hook that puts the clean activation of neuron ``n`` into the run.

    Args:
        clean: The clean MLP activations of the unit's layer.
        n: The unit's neuron.

    Examples:
        >>> _patcher(torch.ones(1, 2, 3), 1)(torch.zeros(1, 2, 3))[0, :, 1].tolist()
        [1.0, 1.0]
    """

    def patch(act: torch.Tensor) -> torch.Tensor:
        """Return a copy of ``act`` with neuron ``n``'s clean activation.

        Args:
            act: The MLP activations of the unit's layer.
        """
        act = act.clone()
        act[..., n] = clean[..., n].to(act.dtype)
        return act

    return patch


@torch.no_grad()
def exact_changes(runner, clean, corrupted, units, layer: int, idx: int, pole: str):
    """Return the metric change when each unit's clean activation goes into the corrupted run.

    Args:
        runner: Hook runner of the model.
        clean: Clean token ids ``[1, length]``.
        corrupted: Corrupted token ids ``[1, length]``.
        units: ``(layer, neuron)`` pairs to patch.
        layer: The pole's layer.
        idx: The pole's neuron index.
        pole: ``"positive"`` or ``"negative"``.
    """
    # One clean pass gives every unit's clean activation.
    clean_acts = runner.layer_activations(clean, sorted({u[0] for u in units}))

    def strength(interventions) -> float:
        """The metric on the corrupted run with ``interventions``.

        Args:
            interventions: Map of layer to MLP activation hook.
        """
        seen: dict[str, torch.Tensor] = {}

        def stop(act):
            """Store the pole's layer and end the pass.

            Args:
                act: The pole layer's MLP activations.
            """
            seen["act"] = act
            raise _StopForward

        with suppress(_StopForward), runner.hooks({**interventions, layer: stop}):
            runner.forward(runner.encode(corrupted))
        return float(signed(seen["act"][0, -1, idx].float(), pole))

    # The change is against the unpatched corrupted run, one unit patched at a time.
    base = strength({})
    changes = []
    for at, n in units:
        changes.append(strength({at: _patcher(clean_acts[at], n)}) - base)
    return changes


def ranks(values: list[float]) -> list[float]:
    """Return the rank of each value, from 0, with ties given their mean rank.

    Args:
        values: Numbers to rank.

    Examples:
        >>> ranks([3.0, 1.0, 3.0, 2.0])
        [2.5, 0.0, 2.5, 1.0]
    """
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(a: list[float], b: list[float]) -> float:
    """Return the Spearman rank correlation of ``a`` and ``b`` (0 when one is constant).

    Args:
        a: First values.
        b: Second values, in the same order.

    Examples:
        >>> spearman([1.0, 2.0, 3.0], [10.0, 30.0, 20.0])
        0.5
        >>> spearman([1.0, 1.0], [1.0, 2.0])
        0.0
    """
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    var = sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)
    return cov / var**0.5 if var else 0.0


def sign_agreement(a: list[float], b: list[float]) -> float:
    """Return the share of pairs where ``a`` and ``b`` have the same sign.

    Args:
        a: First values.
        b: Second values, in the same order.

    Examples:
        >>> sign_agreement([1.0, -1.0, 2.0, 0.0], [3.0, 1.0, 0.5, -1.0])
        0.5
    """
    return statistics.fmean(_sign(x) == _sign(y) for x, y in zip(a, b, strict=True))


def _sign(x: float) -> int:
    """Return 1, 0 or -1, the sign of ``x``.

    Args:
        x: A number.
    """
    return (x > 0) - (x < 0)


def bootstrap_interval(diffs: list[float], seed: int, n: int = 10000) -> tuple[float, float]:
    """Return the 95% bootstrap interval of the mean of ``diffs``.

    Args:
        diffs: One difference for each pole.
        seed: Seed of the resampling.
        n: Number of resamples.

    Examples:
        >>> bootstrap_interval([1.0, 1.0, 1.0], 0, 100)
        (1.0, 1.0)
    """
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def compare_pole(runner, clean, corrupted, layer: int, idx: int, pole: str, top: int) -> dict:
    """Return each method's estimates, the exact changes and the two scores, for one pole.

    Args:
        runner: Hook runner of the model.
        clean: Clean token ids ``[1, length]``.
        corrupted: Corrupted token ids ``[1, length]``.
        layer: The pole's layer.
        idx: The pole's neuron index.
        pole: ``"positive"`` or ``"negative"``.
        top: Number of top units to take from each method.
    """
    # Remove the metric's hook also when an attribution fails.
    handle, metric, _ = strength_metric(runner, layer, idx, pole)
    try:
        scores = {
            m: attribution_patching(runner, clean, corrupted, range(layer), metric=metric, method=m)
            for m in METHODS
        }
    finally:
        handle.remove()
    # Both methods are scored on the same units: the union of their top units.
    units: list[tuple[int, int]] = []
    for m in METHODS:
        flat = torch.cat([scores[m][i].float() for i in range(layer)])
        width = len(scores[m][0])
        for f in flat.abs().topk(top).indices.tolist():
            if (f // width, f % width) not in units:
                units.append((f // width, f % width))
    exact = exact_changes(runner, clean, corrupted, units, layer, idx, pole)
    out: dict = {"units": [list(u) for u in units], "exact": exact}
    for m in METHODS:
        est = [float(scores[m][at][n]) for at, n in units]
        out[m] = {
            "estimates": est,
            "spearman": spearman(est, exact),
            "sign_agreement": sign_agreement(est, exact),
        }
    return out


def summarise(results: list[dict], seed: int) -> dict:
    """Return each method's mean scores, and the RelP − gradient difference with its interval.

    Args:
        results: One :func:`compare_pole` result for each pole.
        seed: Seed of the bootstrap.
    """
    out: dict = {"poles": len(results)}
    for key in ("spearman", "sign_agreement"):
        for m in METHODS:
            out[f"{m}_{key}"] = statistics.fmean(r[m][key] for r in results)
        diffs = [r["relp"][key] - r["gradient"][key] for r in results]
        out[f"diff_{key}"] = statistics.fmean(diffs)
        out[f"diff_{key}_ci95"] = bootstrap_interval(diffs, seed)
    return out


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("poles", type=Path, help="JSON lines from open-interpretability query")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--corpus", type=Path, default=ROOT / "corpus.jsonl")
    p.add_argument("--texts", type=int, default=200, help="corpus texts to search")
    p.add_argument("--tokens", type=int, default=64, help="tokens kept of each text")
    p.add_argument("--min-len", type=int, default=8, help="fewest tokens in a clean text")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--min-layer", type=int, default=4)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, required=True, help="JSON lines to write")
    return p


def _report(slug: str, result: dict) -> None:
    """Print one pole's two scores for each method.

    Args:
        slug: The pole's slug.
        result: The pole's :func:`compare_pole` result.
    """
    scores = (
        f"{m} rho={result[m]['spearman']:.2f} sign={result[m]['sign_agreement']:.2f}"
        for m in METHODS
    )
    print(f"{slug}: " + ", ".join(scores), flush=True)


def main(argv: list[str] | None = None) -> int:
    """Run the comparison and write the JSON lines: the summary first, then one line a pole.

    Args:
        argv: Command-line arguments, or ``None`` for ``sys.argv``.
    """
    args = _parser().parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    runner = NeuronHookRunner(model.to(args.device).eval(), tok)
    # Each text is cut to ``--tokens`` tokens, so that each pass is short.
    lines = args.corpus.read_text().splitlines()[: args.texts]
    ids = [torch.tensor(tok.encode(json.loads(t)["text"])[: args.tokens]) for t in lines]
    rows = [json.loads(line) for line in args.poles.read_text().splitlines() if line.strip()]
    results = []
    for row in sample_poles(rows, args.n, args.min_layer, args.seed):
        layer, idx, pole = row["layer"], row["neuron_idx"], row["pole"]
        pair = find_pair(runner, ids, layer, idx, pole, args.min_len)
        if pair is None:
            print(f"L{layer}-N{idx}-{pole}: no pair, skipped", flush=True)
            continue
        result = {"slug": row["slug"], "clean": tok.decode(pair[0][0])}
        result["corrupted"] = tok.decode(pair[1][0])
        result.update(compare_pole(runner, *pair, layer, idx, pole, args.top))
        results.append(result)
        _report(row["slug"], result)
    if not results:
        print("No pole had a pair of texts.")
        return 1
    summary = summarise(results, args.seed)
    # Keep only the names of paths, so that the file has no path of this machine.
    kept = {k: v.name if isinstance(v, Path) else v for k, v in vars(args).items()}
    head = {"model": args.model, "args": kept, "summary": summary}
    args.out.write_text("".join(json.dumps(r) + "\n" for r in [head, *results]))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
