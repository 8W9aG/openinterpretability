# Leiden's resolution and the number of circuits

Run on 2026-12-14 for issue #5898. `circuit_ids.clusters` finds a model's circuits with `nx.community.leiden_communities` and the networkx 3.7 defaults: the Constant Potts Model (CPM) with resolution 1. No document or issue chose these values. This page measures whether they decide which models get circuits. It does not change the rule. The rows are in `circuit-resolution.jsonl`, from:

```bash
PYTHONHASHSEED=0 uv run python scripts/circuit_resolution.py --out docs/analyses/circuit-resolution.jsonl
```

## Why the scale of the weights matters under CPM

CPM gives a community the sum of its edge weights, less the resolution times the number of pairs of its units. Two single units join only when the weight between them is more than the resolution. So at resolution 1, a model whose edges all weigh less than 1 can get no circuit at all, whatever its structure. The weights are each edge's mean absolute wiring weight (`circuit_ids.wiring_graph`). Their scale differs from model to model.

## The edge weights

The graph is each model's non-hub wiring graph, as `clusters` builds it.

| Model | Units | Edges | Min | 25 % | Median | 75 % | Max | Edges above 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-2 | 732 | 997 | 0.0001 | 0.061 | 0.308 | 0.741 | 4.64 | 165 |
| Qwen2.5-0.5B | 603 | 1,185 | 0.0046 | 0.118 | 0.197 | 0.343 | 26.5 | 66 |
| Qwen2.5-1.5B | 126 | 116 | 0.051 | 0.154 | 0.278 | 0.558 | 4.34 | 10 |
| Pythia-70m | 1,777 | 7,034 | 0.0001 | 0.036 | 0.069 | 0.100 | 0.757 | 0 |

## Circuits under three rules

Each cell gives the number of clusters of 3 or more units, then the largest cluster's size, then the units in all of them.

| Model | CPM, resolution 1 (today) | CPM, resolution = median weight | Modularity, resolution 1 |
| --- | --- | --- | --- |
| GPT-2 | 7 · 7 · 27 | 36 · 14 · 139 | 39 · 86 · 678 |
| Qwen2.5-0.5B | 4 · 6 · 18 | 19 · 14 · 93 | 35 · 113 · 493 |
| Qwen2.5-1.5B | 0 · 0 · 0 | 3 · 4 · 10 | 10 · 21 · 98 |
| Pythia-70m | 0 · 0 · 0 | 83 · 7 · 275 | 22 · 176 · 1,777 |

## What this shows

- **The rule today decides by the scale of the weights.** Pythia-70m has the largest wiring graph in the registry, with 1,777 units and 7,034 edges, and it gets no circuit. Its heaviest edge weighs 0.757, so at resolution 1 no two of its units can join. GPT-2 gets 7 circuits from the 165 edges above 1. So a model's count of circuits shows the scale of its weights, not only its structure. The issue's concern holds.
- **CPM at the median weight gives every model circuits of a similar size.** The largest circuits have 4 to 14 units. 3 to 83 circuits cover 8 % to 19 % of the units. The rule scales with each model's weights, so a model's weight scale no longer decides whether it has circuits.
- **Modularity makes large communities.** Its largest clusters have 86 to 176 units, and every one of Pythia-70m's units falls in a cluster of 3 or more. These are regions of the graph rather than circuits that a task study can test (`docs/PROTOCOL.md` §4, *Circuits*).
- **Only the rule today is stable under Python's string hashing.** Leiden's seed is fixed (`circuit_ids.SEED`), but the clusters under the median CPM rule and under modularity change with `PYTHONHASHSEED`. Some step visits the unit names in the order of a set, which depends on string hashing. This run didn't find which step. Over three hash seeds, GPT-2's largest modularity cluster had 86, 87 or 88 units, and Qwen2.5-0.5B's median-CPM clusters covered 93, 96 or 97 units. Under CPM at resolution 1, `clusters` gave the same clusters for each seed, for GPT-2 and Qwen2.5-0.5B. Circuit ids are written once. So a change of rule also needs a fixed order of the units, for example nodes added in sorted order with `PYTHONHASHSEED` set. Another option is a test that shows the order doesn't change the clusters.

## What is left

A change to the rule creates new circuit ids and changes the records in `data/circuits/`, so the maintainer decides it (`docs/circuits-and-hubs.md`, *Identity across builds*). The question is on #5898.
