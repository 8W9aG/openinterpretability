"""Add the recorded routes to the traffic map, and test it at equal relative size (#6963).

``scripts/traffic_map.py`` scores each site of pythia-70m by the VERIFIED poles' readings.
The registry also records *explanations*: for one prompt, the units that bring the answer
back. Raw coverage C_r is ``(kept − ablated) / (clean − ablated)`` on the answer's
log-probability (``openinterpretability.explain.explain_coverage``). This script does two things.

``score`` writes one ``route_site`` row for each site:

    route(s) = Σ_r w_r · ‖∂C_r/∂θ_s‖

w_r is the share of the corpus sample's tokens that are route r's answer token. The corpus
means stay fixed in the gradient. ``route_unweighted`` leaves w_r out.

``test`` changes the paper's tested sites again. With ``--size absolute``, the noise is the
paper's: norm 1 and the same seed. With ``--size relative``, its norm is the site's own
weight norm, with ``--draws`` draws at each site. Each changed model gets corpus means of its
own, as in the interference report. A ``route_test`` row holds each route's coverage. With
``--poles``, it also holds the paper's keep test. The script appends each row when it is
done, so a run that stops continues where it was.

    uv run python scripts/traffic_routes.py score --out papers/traffic-map/results.routes.jsonl
    uv run python scripts/traffic_routes.py test --size relative --poles \\
        --out papers/traffic-map/results.relative.jsonl
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import traffic_map as tm  # noqa: E402
from random_delta_changes import changed  # noqa: E402

from openinterpretability.core.records.answer_records import parse_unit  # noqa: E402
from openinterpretability.explain.explain_batched import KeptSets  # noqa: E402
from openinterpretability.harness.attention_kernels import exact_attention_grads  # noqa: E402
from openinterpretability.interference.keep import sample_windows, verified_records  # noqa: E402
from openinterpretability.interference.routes import explanation_records  # noqa: E402

MAP = "papers/traffic-map/results.jsonl"
MEANS_TOKENS = 20_000  # as the interference report
SEED = 6963
SIZES = ("absolute", "relative")


class RouteBatch(KeptSets):
    """The raw coverage of several routes whose prompts have the same number of tokens.

    It uses the ablation of :class:`KeptSets`, with one prompt in each row.
    """

    def __init__(self, runner, means, ids: torch.Tensor, tokens: list[int], units: list[list]):  # pylint: disable=super-init-not-called
        """Build the masks of the kept units once. No pass runs here.

        Args:
            runner: The model's runner.
            means: The unit means that the ablation uses.
            ids: The prompts' token ids, ``[routes, tokens]``.
            tokens: Each route's answer token.
            units: Each route's explained units.
        """
        self.runner, self.means, self.ids = runner, means, ids.to(runner.device)
        self.position, self.explained = -1, []
        self.width = int(means.neurons[0].shape[-1])
        self.tokens = torch.tensor(tokens, device=runner.device)
        self.kept_masks = self._mask_rows((), units)
        self.empty_masks = tuple(torch.zeros_like(m) for m in self.kept_masks)

    def _answers(self, masks=None) -> torch.Tensor:
        """Each route's answer log-probability, with the units outside ``masks`` ablated.

        Args:
            masks: The kept units, or None for the model as it is.
        """
        layers = range(self.runner.n_layers)
        neurons, heads = {}, None
        if masks is not None:
            neurons = {la: self._neurons(la, masks[0], masks[1]) for la in layers}
            heads = {la: self._heads(la, masks[2]) for la in layers}
        with self.runner.hooks(neurons, None, heads):
            logits = self._forward_pos(len(self.tokens))
        return torch.log_softmax(logits, -1).gather(1, self.tokens[:, None])[:, 0]

    def coverage(self) -> torch.Tensor:
        """Each route's raw coverage. It keeps the graph when gradients are on."""
        clean, ablated = self._answers(), self._answers(self.empty_masks)
        return (self._answers(self.kept_masks) - ablated) / (clean - ablated)


def by_length(ids: list[list[int]], most: int = 64) -> list[list[int]]:
    """The indices of the prompts, in groups of one length and at most ``most`` prompts.

    Args:
        ids: Each prompt's token ids.
        most: The most prompts in one group.

    Examples:
        >>> by_length([[1], [2, 3], [4], [5]], most=2)
        [[0, 2], [3], [1]]
    """
    groups = defaultdict(list)
    for i, row in enumerate(ids):
        groups[len(row)].append(i)
    return [g[k : k + most] for _, g in sorted(groups.items()) for k in range(0, len(g), most)]


class Routes:
    """The recorded explanations of one model, ready to measure on a changed model."""

    def __init__(self, runner, wiki_dir: Path, corpus: Path):
        """Read the best explanation of each prompt, and the corpus texts for the means.

        Args:
            runner: The model's runner.
            wiki_dir: The registry that holds the explanations.
            corpus: The JSONL corpus of the unit means.
        """
        records = sorted(explanation_records(wiki_dir, tm.MODEL), key=lambda r: (r.prompt, r.id))
        self.runner, self.records = runner, [r for r in records if r.position == -1]
        self.ids = [runner.encode(r.prompt)["input_ids"][0].tolist() for r in self.records]
        self.units = [[parse_unit(u) for u in r.inputs.explained] for r in self.records]
        self.tokens = [r.inputs.token_id for r in self.records]
        self.texts = [json.loads(line)["text"] for line in corpus.read_text().splitlines()]

    def means(self):
        """The unit means of the model as it is now, with no file cache."""
        from openinterpretability.explain import MEANS_ENV, unit_means

        before = os.environ.get(MEANS_ENV)
        os.environ[MEANS_ENV] = "off"  # each changed model has means of its own
        try:
            return unit_means(self.runner, tm.MODEL, self.texts, MEANS_TOKENS)
        finally:
            if before is None:
                del os.environ[MEANS_ENV]
            else:
                os.environ[MEANS_ENV] = before

    def batch(self, means, members: list[int]) -> RouteBatch:
        """The :class:`RouteBatch` of the routes ``members``.

        Args:
            means: The unit means.
            members: Indices of routes whose prompts have one length.
        """
        ids = torch.tensor([self.ids[i] for i in members])
        return RouteBatch(self.runner, means, ids, [self.tokens[i] for i in members],
                          [self.units[i] for i in members])  # fmt: skip

    def coverages(self, means) -> list[float]:
        """Each route's raw coverage on the model as it is now.

        Args:
            means: The unit means of that model.
        """
        out = [0.0] * len(self.ids)
        with torch.no_grad():
            for members in by_length(self.ids):
                found = self.batch(means, members).coverage().tolist()
                for i, value in zip(members, found, strict=True):
                    out[i] = value
        return out


def answer_weights(tokens: list[int], batches: list[torch.Tensor]) -> list[float]:
    """Each route's weight: the share of the sample's tokens that are its answer token.

    Args:
        tokens: Each route's answer token.
        batches: The corpus sample.

    Examples:
        >>> answer_weights([7, 9], [torch.tensor([[7, 7, 1, 2]])])
        [0.5, 0.0]
    """
    count = Counter(t for b in batches for t in b.flatten().tolist())
    total = sum(count.values())
    return [count[t] / total for t in tokens]


def route_scores(routes: Routes, means, weights: list[float], say=print) -> dict:
    """Each site's route score, from one backward pass for each route.

    Args:
        routes: The routes.
        means: The base model's unit means, which stay fixed.
        weights: Each route's weight, from :func:`answer_weights`.
        say: Prints a progress line.

    Returns:
        ``{(kind, layer): {"route", "route_unweighted"}}``, each a vector over the sites.
    """
    model = routes.runner.model
    params, heads = tm.output_weights(model), model.config.num_attention_heads
    for p in model.parameters():
        p.requires_grad_(False)
    for w in params.values():
        w.requires_grad_(True)
    out = {k: {"route": 0.0, "route_unweighted": 0.0} for k in params}
    start = time.monotonic()
    try:
        # One backward pass for each route: the norm of a sum isn't the sum of the norms.
        for i, weight in enumerate(weights):
            for w in params.values():
                w.grad = None
            with torch.enable_grad(), exact_attention_grads(routes.runner.model.device):
                routes.batch(means, [i]).coverage().sum().backward()
            for key, w in params.items():
                norms = tm.column_norms(w.grad, key[0], heads).detach().cpu()
                out[key]["route"] = out[key]["route"] + weight * norms
                out[key]["route_unweighted"] = out[key]["route_unweighted"] + norms
            if (i + 1) % 50 == 0:
                say(f"route {i + 1}/{len(weights)}: {time.monotonic() - start:.0f} s")
    finally:
        for w in params.values():
            w.grad = None
            w.requires_grad_(False)
    return out


def plan(rows: list[dict], size: str, draws: int) -> list[dict]:
    """The changes to make: the paper's tested sites, with a norm and a seed for each draw.

    The first draw of every site comes before the second, so a run that stops early still
    covers every site.

    Args:
        rows: The rows of ``papers/traffic-map/results.jsonl``.
        size: ``absolute`` for the paper's changes, or ``relative`` for the site's own norm.
        draws: The draws at each site, for ``relative``.
    """
    sites = {(r["kind"], r["layer"], r["index"]): r for r in rows if r["table"] == "site"}
    tested = [r for r in rows if r["table"] == "test"]
    out = []
    for draw in range(draws if size == "relative" else 1):
        for i, t in enumerate(tested):
            site = sites[t["kind"], t["site_layer"], t["index"]]
            relative = size == "relative"
            out.append({
                "size": size, "noise_draw": draw, "draw": t["draw"], "kind": t["kind"],
                "layer": t["site_layer"], "index": t["index"], "site": site,
                "norm": site["weight_norm"] if relative else t["norm"],
                "seed": SEED + 1000 * draw + i if relative else tm.SEED + t["seed"],
            })  # fmt: skip
    return out


def pole_records(wiki_dir: Path, slugs: set[str]) -> list:
    """The standing VERIFIED records of the poles ``slugs``, from their own folders only.

    A pole's standing depends on its own records and the errata. So this reads a copy of
    those folders, not the whole registry, which holds over 11,000 records.

    Args:
        wiki_dir: The registry.
        slugs: The poles to read.
    """
    with tempfile.TemporaryDirectory() as tmp:
        for slug in slugs:
            shutil.copytree(wiki_dir / "experiments" / slug, Path(tmp) / "experiments" / slug)
        for name in wiki_dir.glob("errata.jsonl*"):
            shutil.copy(name, tmp)
        return verified_records(Path(tmp), tm.MODEL)


class Poles:
    """The keep test of the paper's 176 poles, with the base model's readings kept."""

    def __init__(self, runner, wiki_dir: Path, rows: list[dict]):
        """Read the poles on the base model.

        Args:
            runner: The base model.
            wiki_dir: The registry that holds the VERIFIED records.
            rows: The paper's rows. Its ``base`` rows name the poles.

        Raises:
            click.ClickException: A pole of the paper no longer stands VERIFIED.
        """
        slugs = {r["slug"] for r in rows if r["table"] == "base"}
        self.records = pole_records(wiki_dir, slugs)
        if {r.submission.identifier.slug for r in self.records} != slugs:
            raise click.ClickException(f"{len(self.records)} records for {len(slugs)} poles")
        self.runner, self.batches = runner, sample_windows(runner.tokenizer)
        self.base = tm.base_columns(runner, self.batches, self.records)
        cache = tm.probe_activations(runner, self.records)
        firsts = tm.first_position_activations(runner, self.records)
        on_base = {r.submission.identifier.slug: tm.cached_readings(runner, r, cache, firsts)
                   for r in self.records}  # fmt: skip
        self.state = {"on_base": on_base, "cache": cache, "firsts": firsts}

    def test(self, change: dict) -> dict:
        """The poles that flip under ``change``, and the mean drift of their probes.

        Args:
            change: The change to the base model's weights.
        """
        summary, *poles = tm.run_condition(self.runner, self.batches, self.records, self.base,
                                           self.state, change, {})  # fmt: skip
        drift = [statistics.mean(p["drift"]) for p in poles if p["base_passes"] and p["drift"]]
        return {"flips": len(summary["flipped"]), "flipped": summary["flipped"],
                "mean_drift": round(statistics.mean(drift), 6)}  # fmt: skip


def _key(row: dict) -> tuple:
    """What tells one change of a plan from the others.

    Args:
        row: A change of :func:`plan`, or its result row.
    """
    return row["size"], row["noise_draw"], row["kind"], row["layer"], row["index"]


@click.group()
def cli() -> None:
    """Score the sites by the recorded routes, and test the scores."""


def _shared(function):
    """The options that both commands take.

    Args:
        function: The command.
    """
    for option in (
        click.option("--wiki-dir", default="wiki", type=click.Path(path_type=Path)),
        click.option("--corpus", default="corpus.jsonl", type=click.Path(path_type=Path)),
        click.option("--device", default="cpu", show_default=True),
        click.option("--out", required=True, type=click.Path(path_type=Path)),
    ):
        function = option(function)
    return function


@cli.command()
@_shared
def score(out, device, corpus, wiki_dir) -> None:  # pragma: no cover - loads the model
    """Write each route's coverage and weight, and each site's route score.

    Args:
        out: The JSONL file to write.
        device: The device of the model.
        corpus: The corpus of the unit means.
        wiki_dir: The registry.
    """
    from openinterpretability.cli import _load_runner

    runner = _load_runner(tm.MODEL, device, "float32", None)
    routes = Routes(runner, wiki_dir, corpus)
    means = routes.means()
    coverage = routes.coverages(means)
    weights = answer_weights(routes.tokens, sample_windows(runner.tokenizer))
    rows = [{"table": "route", "route": i, "prompt_id": r.prompt_id, "record": r.id,
             "answer": r.answer, "weight": w, "coverage": c, "recorded": r.raw_coverage}
             for i, (r, w, c) in enumerate(
                 zip(routes.records, weights, coverage, strict=True))]  # fmt: skip
    found = route_scores(routes, means, weights, lambda s: click.echo(s, err=True))
    rows += [{"table": "route_site", "kind": kind, "layer": layer, "index": index,
              **{k: float(f"{float(v[index]):.6g}") for k, v in found[kind, layer].items()}}
             for kind, layer, index, _, _ in tm.site_params(runner.model)]  # fmt: skip
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))


@cli.command()
@_shared
@click.option("--map", "map_path", default=MAP, type=click.Path(path_type=Path))
@click.option("--size", type=click.Choice(SIZES), required=True)
@click.option("--draws", default=3, show_default=True, help="Draws at each site, for relative.")
@click.option("--poles/--no-poles", default=False, help="Run the poles' keep test too.")
@click.option("--limit", default=0, help="Stop after this many new changes; 0 for all.")
def test(
    out, device, map_path, corpus, wiki_dir, size, draws, poles, limit
) -> None:  # pragma: no cover - loads the model
    """Change each tested site, and measure the routes and the poles on the changed model.

    Args:
        out: The JSONL file to append to. The changes that it holds are not made again.
        device: The device of the model.
        map_path: The paper's rows, which name the poles and the tested sites.
        corpus: The corpus of the unit means.
        wiki_dir: The registry.
        size: The size of each change.
        draws: The draws at each site.
        poles: Run the keep test of the paper's poles.
        limit: The most new changes to make.
    """
    from openinterpretability.cli import _load_runner

    rows = [json.loads(line) for line in map_path.read_text().splitlines()]
    done = {_key(json.loads(line)) for line in out.read_text().splitlines()} if out.exists() else ()
    todo = [c for c in plan(rows, size, draws) if _key(c) not in done][: limit or None]
    runner = _load_runner(tm.MODEL, device, "float32", None)
    routes = Routes(runner, wiki_dir, corpus)
    keep = Poles(runner, wiki_dir, rows) if poles else None
    click.echo(f"{len(todo)} changes to make", err=True)
    start = time.monotonic()
    for i, spec in enumerate(todo):
        site = spec.pop("site")
        change = tm.site_change(runner.model, site, spec["norm"], spec["seed"])
        with changed(runner.model, change):
            coverage = routes.coverages(routes.means())
        row = {"table": "route_test", **spec, "coverage": [round(c, 6) for c in coverage]}
        row |= keep.test(change) if keep else {}
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        left = (time.monotonic() - start) / (i + 1) * (len(todo) - i - 1) / 60
        click.echo(f"{i + 1}/{len(todo)} {spec['kind']} L{spec['layer']}/{spec['index']} "
                   f"flips {row.get('flips')} ETA {left:.0f} min", err=True)  # fmt: skip


if __name__ == "__main__":
    cli()
