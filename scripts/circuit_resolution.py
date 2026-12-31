"""How many circuits each model gets under three Leiden rules (#5898).

``circuit_ids.clusters`` runs Leiden with the networkx defaults: the Constant Potts Model
(CPM) at resolution 1. Under CPM, two units join only when the weight between them is
more than the resolution. So the count of circuits can depend on the scale of a model's
wiring weights. For each model, this script writes the edge weights' quantiles
and the clusters of 3+ units under :data:`RULES`. Under the CPM median and modularity rules,
the clusters change with ``PYTHONHASHSEED`` although Leiden's seed is fixed, so the
recorded run sets it::

    PYTHONHASHSEED=0 uv run python scripts/circuit_resolution.py \
        --out docs/analyses/circuit-resolution.jsonl
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import click
import networkx as nx

from openinterpretability import circuit_ids

# Each rule: its name, the Leiden metric, and the resolution ("median" = the median weight).
RULES = (
    ("cpm-1", "cpm", 1.0),
    ("cpm-median", "cpm", "median"),
    ("modularity-1", "modularity", 1.0),
)


def weight_quantiles(graph: nx.Graph) -> dict[str, float]:
    """The minimum, quartiles and maximum of the graph's edge weights.

    Args:
        graph: Wiring graph with at least one edge.
    """
    weights = sorted(w for *_, w in graph.edges(data="weight"))
    q1, median, q3 = statistics.quantiles(weights, n=4, method="inclusive")
    return {"min": weights[0], "q1": q1, "median": median, "q3": q3, "max": weights[-1]}


def rule_clusters(graph: nx.Graph, metric: str, resolution: float) -> dict[str, int]:
    """The count, largest size and total units of the graph's clusters of 3+ units.

    Args:
        graph: Wiring graph with at least one edge.
        metric: Leiden metric, ``cpm`` or ``modularity``.
        resolution: Leiden resolution.
    """
    found = nx.community.leiden_communities(
        graph, weight="weight", seed=circuit_ids.SEED, metric=metric, resolution=resolution
    )
    sizes = [len(c) for c in found if len(c) >= circuit_ids.MIN_SIZE]
    return {"circuits": len(sizes), "largest": max(sizes, default=0), "units": sum(sizes)}


def measure(slug: str, graph: nx.Graph) -> dict:
    """One model's row: its graph's size, its weights, and its clusters under each rule.

    Args:
        slug: Model slug.
        graph: The model's wiring graph from ``circuit_ids.wiring_graph``.
    """
    row = {"model": slug, "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()}
    if row["edges"] == 0:
        return row
    row["weights"] = weight_quantiles(graph)
    row["edges_above_1"] = sum(w > 1.0 for *_, w in graph.edges(data="weight"))
    for name, metric, resolution in RULES:
        value = row["weights"]["median"] if resolution == "median" else resolution
        row[name] = {"resolution": value, **rule_clusters(graph, metric, value)}
    return row


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(out: Path) -> None:
    """Write one row per model to ``out``.

    Args:
        out: Output JSONL file path.
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.builder.registry.tree import build_tree
    from openinterpretability.checking.wiring_backfill import load_rows
    from openinterpretability.core.errata import load_errata
    from openinterpretability.core.paths import DEFAULT_WIKI_DIR

    rows = load_rows()
    models = build_tree(load_archive(DEFAULT_WIKI_DIR), load_errata(DEFAULT_WIKI_DIR))
    lines = [measure(m.slug, circuit_ids.wiring_graph(m, rows)) for m in models]
    out.write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines))
    for line in lines:
        click.echo(json.dumps(line, sort_keys=True))


if __name__ == "__main__":
    main()
