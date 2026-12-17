"""A toy-model check for the two superposition finders (issue #5136).

The script trains the absolute-value model of Elhage et al. (2022) at several
sparsities. Each feature's true direction over the hidden neurons is known. The
script then runs both finders of ``openinterpretability/superposition_finders.py`` on
each represented feature, and writes one row for each feature and finder.

The model is ``h = ReLU(W1 x)`` and ``y = ReLU(W2 h + b)``, with ``n`` features and
``m`` neurons. A feature is 0 with probability ``S`` (the sparsity), and otherwise
uniform on [-1, 1]. The target is ``|x|``, and feature ``i`` has the importance
``0.8 ** i``.

- **Truth.** Feature ``i``'s direction is ``|W1[:, i]|``. When only feature ``i`` is
  active, the mean hidden activation is ``|W1[:, i]| / 4``.
- **Represented.** On inputs where only feature ``i`` is active, the error of output
  ``i`` is less than half of the error of the output at ``x = 0``. That output is the
  bias alone, so a feature that the bias alone fits is not represented.
- **Sparse probe.** ``sparse_probe`` on the hidden activations. The label is 1 when
  feature ``i`` is not zero. Half of the rows force feature ``i`` on, and half force it
  off. The other features follow the sparsity.
- **Circuit.** Each neuron's attribution to output ``i`` is its activation times the
  gradient of output ``i``, averaged over the rows with feature ``i`` on. The rows go
  through ``from_circuit``.
- **Recovered.** The cosine of the finder's direction with the truth is 0.9 or more.
- **Ceiling.** The cosine of the truth with its own ``k`` largest weights. No direction
  over ``k`` neurons has a larger cosine with the truth.

Usage::

    uv run python scripts/toy_superposition.py --out papers/toy-superposition-finders/results.jsonl
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import click
import torch

from openinterpretability.superposition_finders import from_circuit, sparse_probe

N_FEATURES = 100
N_NEURONS = 40
IMPORTANCE_DECAY = 0.8  # feature i has the importance IMPORTANCE_DECAY ** i
SPARSITIES = (0.0, 0.7, 0.9, 0.97, 0.99)
SEEDS = (0, 1, 2)
KS = (2, 4, 8, 16)  # the number of neurons that each finder keeps
RECOVERED = 0.9  # the smallest cosine with the truth that counts as recovered
REPRESENTED = 0.5  # the largest error ratio for a feature that the model represents
STEPS = 10_000
BATCH = 1024
LEARNING_RATE = 3e-3
PROBE_ROWS = 2000  # rows for each feature's finders, half with the feature on
SOURCE = "toy absolute-value model (#5136)"


class AbsModel(torch.nn.Module):
    """The absolute-value model: ``ReLU(W2 ReLU(W1 x) + b)``.

    Args:
        n: The number of features.
        m: The number of hidden neurons.
    """

    def __init__(self, n: int, m: int):
        """Make the weights with Xavier-normal values and a zero bias.

        Args:
            n: The number of features.
            m: The number of hidden neurons.
        """
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.nn.init.xavier_normal_(torch.empty(m, n)))
        self.w2 = torch.nn.Parameter(torch.nn.init.xavier_normal_(torch.empty(n, m)))
        self.b = torch.nn.Parameter(torch.zeros(n))

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        """The hidden activations ``ReLU(W1 x)``, ``[batch, m]``.

        Args:
            x: The features, ``[batch, n]``.
        """
        return torch.relu(x @ self.w1.T)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The outputs, ``[batch, n]``.

        Args:
            x: The features, ``[batch, n]``.
        """
        return torch.relu(self.hidden(x) @ self.w2.T + self.b)


def features(rows: int, n: int, sparsity: float, generator: torch.Generator) -> torch.Tensor:
    """``[rows, n]`` features: 0 with probability ``sparsity``, else uniform on [-1, 1].

    Args:
        rows: The number of rows.
        n: The number of features.
        sparsity: The probability that a feature is 0.
        generator: The random generator.

    Examples:
        >>> x = features(4, 3, 1.0, torch.Generator().manual_seed(0))
        >>> float(x.abs().sum())
        0.0
    """
    values = torch.rand(rows, n, generator=generator) * 2 - 1
    on = torch.rand(rows, n, generator=generator) >= sparsity
    return values * on


def importance(n: int) -> torch.Tensor:
    """Each feature's importance, ``IMPORTANCE_DECAY ** i``.

    Args:
        n: The number of features.

    Examples:
        >>> [round(v, 2) for v in importance(3).tolist()]
        [1.0, 0.8, 0.64]
    """
    return IMPORTANCE_DECAY ** torch.arange(n, dtype=torch.float32)


def train(sparsity: float, seed: int, *, n: int, m: int, steps: int) -> AbsModel:
    """Train one model with Adam on the importance-weighted squared error.

    Args:
        sparsity: The probability that a feature is 0.
        seed: The seed of the weights and the data.
        n: The number of features.
        m: The number of hidden neurons.
        steps: The number of training steps.
    """
    torch.manual_seed(seed)
    model = AbsModel(n, m)
    generator = torch.Generator().manual_seed(seed)
    weight = importance(n)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(steps):
        x = features(BATCH, n, sparsity, generator)
        loss = (weight * (model(x) - x.abs()).pow(2)).sum(1).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model


def error_ratio(model: AbsModel, i: int, generator: torch.Generator, rows: int = 1000) -> float:
    """Output ``i``'s squared error over the error of its output at ``x = 0``.

    Only feature ``i`` is on. The output at ``x = 0`` is the best that the bias alone
    gives, so a ratio near 1 means that the model ignores the feature.

    Args:
        model: The trained model.
        i: The feature.
        generator: The random generator.
        rows: The number of inputs.
    """
    n = model.w1.shape[1]
    x = torch.zeros(rows, n)
    x[:, i] = torch.rand(rows, generator=generator) * 2 - 1
    with torch.no_grad():
        y = model(x)[:, i]
        bias_only = model(torch.zeros(1, n))[0, i]
    target = x[:, i].abs()
    return float((y - target).pow(2).mean() / (bias_only - target).pow(2).mean())


def probe_data(n: int, i: int, sparsity: float, generator: torch.Generator, rows: int):
    """``(x, labels)``: half of the rows have feature ``i`` on, and half have it off.

    The other features follow the sparsity. The label is 1 when feature ``i`` is on.

    Args:
        n: The number of features.
        i: The feature.
        sparsity: The probability that another feature is 0.
        generator: The random generator.
        rows: The number of rows.

    Examples:
        >>> x, y = probe_data(5, 2, 1.0, torch.Generator().manual_seed(0), 4)
        >>> y.tolist(), bool((x[:2, 2] != 0).all()), float(x[2:].abs().sum())
        ([1.0, 1.0, 0.0, 0.0], True, 0.0)
    """
    x = features(rows, n, sparsity, generator)
    half = rows // 2
    value = torch.rand(half, generator=generator) * 2 - 1
    x[:half, i] = torch.where(value == 0, torch.ones_like(value), value)
    x[half:, i] = 0.0
    labels = torch.zeros(rows)
    labels[:half] = 1.0
    return x, labels


def attributions(model: AbsModel, x: torch.Tensor, i: int) -> torch.Tensor:
    """Each neuron's mean activation × gradient of output ``i``, over the rows of ``x``.

    Args:
        model: The trained model.
        x: The features, ``[rows, n]``.
        i: The output.
    """
    h = model.hidden(x).detach().requires_grad_(True)
    out = torch.relu(h @ model.w2.T + model.b)[:, i].sum()
    (grad,) = torch.autograd.grad(out, h)
    return (h * grad).mean(0).detach()


def circuit_rows(values: torch.Tensor) -> list[dict]:
    """Rows in the form of ``scripts/sva_circuit.py``, ranked by absolute attribution.

    Args:
        values: One attribution for each neuron.

    Examples:
        >>> [(r["rank"], r["neuron_idx"]) for r in circuit_rows(torch.tensor([0.1, -0.5, 0.3]))]
        [(1, 1), (2, 2), (3, 0)]
    """
    order = sorted(range(len(values)), key=lambda j: -abs(float(values[j])))
    return [
        {"table": "neuron", "rank": r + 1, "layer": 0, "neuron_idx": j,
         "attribution": float(values[j])}
        for r, j in enumerate(order)
    ]  # fmt: skip


def dense(members: dict[int, float], m: int) -> list[float]:
    """A direction over ``m`` neurons from ``{neuron: weight}``.

    Args:
        members: The weight of each member neuron.
        m: The number of neurons.

    Examples:
        >>> dense({1: 2.0}, 3)
        [0.0, 2.0, 0.0]
    """
    return [members.get(j, 0.0) for j in range(m)]


def cosine(a: list[float], b: list[float]) -> float:
    """The cosine of two directions, or 0 when one of them is zero.

    Args:
        a: The first direction.
        b: The second direction.

    Examples:
        >>> cosine([1.0, 0.0], [1.0, 1.0])
        0.7071067811865475
        >>> cosine([0.0, 0.0], [1.0, 0.0])
        0.0
    """
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norms if norms else 0.0


def top_neurons(direction: list[float], k: int) -> set[int]:
    """The ``k`` neurons with the largest absolute weights.

    Args:
        direction: The direction.
        k: The number of neurons.

    Examples:
        >>> sorted(top_neurons([0.1, -0.9, 0.5], 2))
        [1, 2]
    """
    return set(sorted(range(len(direction)), key=lambda j: -abs(direction[j]))[:k])


def finder_row(name: str, k: int, members: dict[int, float], truth: list[float]) -> dict:
    """One finder's result for one feature.

    Args:
        name: The finder.
        k: The number of neurons it keeps.
        members: The weight of each neuron it chose.
        truth: The feature's true direction.

    Examples:
        >>> r = finder_row("circuit", 1, {0: 1.0}, [1.0, 0.0])
        >>> r["cosine"], r["recovered"], r["support_overlap"]
        (1.0, True, 1.0)
    """
    direction = dense(members, len(truth))
    value = cosine(direction, truth)
    shared = top_neurons(truth, k) & set(members)
    return {"finder": name, "k": k, "cosine": round(value, 4), "recovered": value >= RECOVERED,
            "support_overlap": round(len(shared) / k, 4),
            "neurons": sorted(members), "direction": [round(v, 4) for v in direction]}  # fmt: skip


def random_cosine(truth: list[float], k: int, generator: torch.Generator, draws: int = 200):
    """The mean cosine of the truth with ``k`` random neurons of equal weight.

    Args:
        truth: The feature's true direction.
        k: The number of neurons.
        generator: The random generator.
        draws: The number of random sets.
    """
    m = len(truth)
    total = 0.0
    for _ in range(draws):
        chosen = torch.randperm(m, generator=generator)[:k].tolist()
        total += cosine(dense(dict.fromkeys(chosen, 1.0), m), truth)
    return total / draws


def run_feature(model: AbsModel, i: int, sparsity: float, generator: torch.Generator,
                rows: int) -> list[dict]:  # fmt: skip
    """The rows of both finders, the ceiling and the random baseline, for feature ``i``.

    Each ``k`` of ``KS`` that is smaller than the number of neurons gives one row of each.

    Args:
        model: The trained model.
        i: The feature.
        sparsity: The sparsity of the other features.
        generator: The random generator.
        rows: The number of rows for the finders.
    """
    n, m = model.w1.shape[1], model.w1.shape[0]
    truth = model.w1[:, i].detach().abs().tolist()
    x, labels = probe_data(n, i, sparsity, generator, rows)
    with torch.no_grad():
        acts = model.hidden(x)
    circuit = circuit_rows(attributions(model, x[labels == 1], i))
    out = []
    for k in (k for k in KS if k < m):
        neurons, weights, accuracy = sparse_probe(acts, labels, k=k, seed=i)
        probe = finder_row("sparse-probe", k, dict(zip(neurons, weights, strict=True)), truth)
        out.append({**probe, "probe_accuracy": round(accuracy, 4)})
        found = from_circuit(circuit, top=k, min_members=2, source=SOURCE)
        members = {mb.neuron_idx: mb.weight for mb in found[0][1].members} if found else {}
        out.append(finder_row("circuit", k, members, truth))
        best = {j: truth[j] for j in top_neurons(truth, k)}
        out.append(finder_row("ceiling", k, best, truth))
        baseline = random_cosine(truth, k, generator)
        out.append({"finder": "random", "k": k, "cosine": round(baseline, 4),
                    "recovered": None, "support_overlap": round(k / m, 4)})  # fmt: skip
    return out


def run_model(sparsity: float, seed: int, *, n: int, m: int, steps: int, rows: int):
    """All rows for one trained model: one ``feature`` row per feature, then finder rows.

    Args:
        sparsity: The probability that a feature is 0.
        seed: The seed of the model.
        n: The number of features.
        m: The number of hidden neurons.
        steps: The number of training steps.
        rows: The number of rows for the finders.
    """
    model = train(sparsity, seed, n=n, m=m, steps=steps)
    generator = torch.Generator().manual_seed(10_000 + seed)
    out = []
    for i in range(n):
        ratio = error_ratio(model, i, generator)
        truth = model.w1[:, i].detach().abs()
        base = {"sparsity": sparsity, "seed": seed, "feature": i}
        out.append({**base, "kind": "feature", "error_ratio": round(ratio, 4),
                    "represented": ratio < REPRESENTED, "norm": round(float(truth.norm()), 4),
                    "truth": [round(v, 4) for v in truth.tolist()]})  # fmt: skip
        if ratio < REPRESENTED:
            out += [{**base, "kind": "finder", **r} for r in run_feature(model, i, sparsity,
                                                                           generator, rows)]
    return out


def summary(rows: list[dict]) -> list[dict]:
    """One row for each sparsity, finder and ``k``: the share of represented features recovered.

    Args:
        rows: The feature and finder rows.

    Examples:
        >>> rs = [{"kind": "feature", "sparsity": 0.9, "seed": 0, "feature": 0, "represented": True},
        ...       {"kind": "finder", "sparsity": 0.9, "seed": 0, "feature": 0, "finder": "circuit",
        ...        "k": 2, "cosine": 0.95, "recovered": True}]
        >>> s = summary(rs)[0]
        >>> s["recovered"], s["represented"], s["rate"]
        (1, 1, 1.0)
    """
    out = []
    keys = sorted({(r["sparsity"], r["finder"], r["k"]) for r in rows if r["kind"] == "finder"})
    for sparsity, finder, k in keys:
        part = [r for r in rows if r["kind"] == "finder" and r["sparsity"] == sparsity
                and r["finder"] == finder and r["k"] == k]  # fmt: skip
        represented = sum(r["kind"] == "feature" and r["sparsity"] == sparsity
                          and r["represented"] for r in rows)  # fmt: skip
        recovered = sum(bool(r["recovered"]) for r in part)
        cosines = sorted(r["cosine"] for r in part)
        out.append({"kind": "summary", "sparsity": sparsity, "finder": finder, "k": k,
                    "represented": represented, "recovered": recovered,
                    "rate": round(recovered / represented, 4) if represented else None,
                    "median_cosine": cosines[len(cosines) // 2]})  # fmt: skip
    return out


@click.command()
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--sparsities", default=",".join(map(str, SPARSITIES)), show_default=True)
@click.option("--seeds", default=",".join(map(str, SEEDS)), show_default=True)
@click.option("--n", "n", default=N_FEATURES, show_default=True)
@click.option("--m", "m", default=N_NEURONS, show_default=True)
@click.option("--steps", default=STEPS, show_default=True)
@click.option("--rows", default=PROBE_ROWS, show_default=True)
def main(out: Path, sparsities: str, seeds: str, n: int, m: int, steps: int, rows: int):
    """Train the toy models, run both finders and write the rows to ``--out``.

    Each model's rows go to ``<out>.partial`` when the model is done. A run that starts
    with that file does not train its models again. The file is removed at the end.

    Args:
        out: The JSONL file to write.
        sparsities: Comma-separated sparsities.
        seeds: Comma-separated seeds.
        n: The number of features.
        m: The number of hidden neurons.
        steps: The number of training steps.
        rows: The number of rows for the finders.
    """
    runs = [(float(s), int(seed)) for s in sparsities.split(",") for seed in seeds.split(",")]
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(out.suffix + ".partial")
    results = [json.loads(line) for line in partial.read_text().splitlines()] if partial.exists() else []
    finished = {(r["sparsity"], r["seed"]) for r in results}
    todo = [run for run in runs if run not in finished]
    start = time.monotonic()
    for done, (sparsity, seed) in enumerate(todo, start=1):
        rows_of_model = run_model(sparsity, seed, n=n, m=m, steps=steps, rows=rows)
        with partial.open("a") as file:  # a stopped run starts again after this model
            file.write("".join(json.dumps(r) + "\n" for r in rows_of_model))
        results += rows_of_model
        eta = (time.monotonic() - start) / done * (len(todo) - done)
        click.echo(f"{done}/{len(todo)} S={sparsity} seed={seed} done, ETA {eta:.0f}s")
    results = [r for r in results if (r["sparsity"], r["seed"]) in set(runs)]
    results += summary(results)
    out.write_text("".join(json.dumps(r) + "\n" for r in results))
    partial.unlink(missing_ok=True)
    for row in (r for r in results if r["kind"] == "summary"):
        click.echo(f"S={row['sparsity']} {row['finder']} k={row['k']}: "
                   f"{row['recovered']}/{row['represented']} median cos {row['median_cosine']}")  # fmt: skip


if __name__ == "__main__":
    main()
