"""Sequential ROME edits at one layer of pythia-70m, and the VERIFIED poles above it (#5362).

Gupta et al. find that ROME and MEMIT forget slowly and then collapse as edits pile up.
This script makes :data:`EDITS` ROME edits in turn at layer :data:`rome_keep.LAYER`. Each
edit sets one city's country to a wrong one, and it is fitted on the model as the earlier
edits left it. The second moment C stays the base model's, as in ROME. A null sequence adds
random rank-one updates, the n-th with the norm of the n-th ROME edit.

At the base and after each count of edits in :data:`CHECKPOINTS`, a ``checkpoint`` row gives:

* the keep test of every VERIFIED pole, and the layer's distance ‖W_n − W_0‖ / ‖W_0‖.
* the share of the edits so far whose new object is the top prediction (retention).
* the language-model loss on the corpus sample.

A ``pole`` row for each pole and checkpoint gives its readings. ``--editor alphaedit`` makes
the edits with AlphaEdit instead (``alphaedit``, #6987)::

    uv run python scripts/rome_sequence.py --device cuda --out papers/rome-sequence/results.jsonl
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from alphaedit import alphaedit_update, null_projector  # noqa: E402
from nf4_keep import run_condition  # noqa: E402
from random_delta_keep import (  # noqa: E402
    base_columns,
    base_rows,
    cached_readings,
    changed,
    first_position_activations,
    probe_activations,
)
from rome_keep import (  # noqa: E402
    COV_TOKENS,
    LAYER,
    MODEL,
    contexts,
    down,
    fit_value,
    param_name,
    random_rank_one,
    rome_update,
    second_moment,
)
from rome_sequence_rows import (  # noqa: E402
    done_checkpoints,
    fact_rows,
    read_rows,
    write_rows,
)

from openinterpretability.interference.keep import (  # noqa: E402
    SAMPLE_TOKENS,
    sample_windows,
    verified_records,
)

EDITS = 100  # edits in each sequence
# The edit counts at which both sequences are tested: dense early, where pythia-70m changes most.
CHECKPOINTS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80, 100)
# The checkpoints of the runs of #6987, a subset of CHECKPOINTS, so that pairs line up.
SPARSE = (0, 1, 2, 3, 5, 8, 13, 20, 30, 50, 80, 100)
SEED = 5362
RELATION = " is located in the country of"
# Each city with its true country, so that the new object is never the true one.
CITIES = (
    ("Paris", "France"), ("Lyon", "France"), ("Marseille", "France"), ("Berlin", "Germany"),
    ("Munich", "Germany"), ("Hamburg", "Germany"), ("Rome", "Italy"), ("Milan", "Italy"),
    ("Naples", "Italy"), ("Madrid", "Spain"), ("Barcelona", "Spain"), ("Seville", "Spain"),
    ("Tokyo", "Japan"), ("Osaka", "Japan"), ("Kyoto", "Japan"), ("Beijing", "China"),
    ("Shanghai", "China"), ("Guangzhou", "China"), ("Delhi", "India"), ("Mumbai", "India"),
    ("Bangalore", "India"), ("Rio de Janeiro", "Brazil"), ("Sao Paulo", "Brazil"),
    ("Brasilia", "Brazil"), ("Toronto", "Canada"), ("Montreal", "Canada"),
    ("Vancouver", "Canada"), ("Guadalajara", "Mexico"), ("Monterrey", "Mexico"),
    ("Cancun", "Mexico"), ("Moscow", "Russia"), ("Saint Petersburg", "Russia"),
    ("Novosibirsk", "Russia"), ("Cairo", "Egypt"), ("Alexandria", "Egypt"), ("Luxor", "Egypt"),
    ("Nairobi", "Kenya"), ("Mombasa", "Kenya"), ("Lagos", "Nigeria"), ("Abuja", "Nigeria"),
    ("Lima", "Peru"), ("Cusco", "Peru"), ("Santiago", "Chile"), ("Valparaiso", "Chile"),
    ("Athens", "Greece"), ("Thessaloniki", "Greece"), ("Istanbul", "Turkey"),
    ("Ankara", "Turkey"), ("Izmir", "Turkey"), ("Tehran", "Iran"), ("Isfahan", "Iran"),
    ("Baghdad", "Iraq"), ("Basra", "Iraq"), ("Jerusalem", "Israel"), ("Tel Aviv", "Israel"),
    ("Haifa", "Israel"), ("Warsaw", "Poland"), ("Krakow", "Poland"), ("Gdansk", "Poland"),
    ("Stockholm", "Sweden"), ("Gothenburg", "Sweden"), ("Oslo", "Norway"),
    ("Bergen", "Norway"), ("Helsinki", "Finland"), ("Tampere", "Finland"),
    ("Copenhagen", "Denmark"), ("Aarhus", "Denmark"), ("Dublin", "Ireland"),
    ("Cork", "Ireland"), ("Edinburgh", "Scotland"), ("Glasgow", "Scotland"),
    ("Aberdeen", "Scotland"), ("Manchester", "England"), ("Liverpool", "England"),
    ("Birmingham", "England"), ("Sydney", "Australia"), ("Melbourne", "Australia"),
    ("Brisbane", "Australia"), ("Perth", "Australia"), ("Buenos Aires", "Argentina"),
    ("Cordoba", "Argentina"), ("Mendoza", "Argentina"), ("Havana", "Cuba"),
    ("Hanoi", "Vietnam"), ("Saigon", "Vietnam"), ("Bangkok", "Thailand"),
    ("Chiang Mai", "Thailand"), ("Seoul", "Korea"), ("Busan", "Korea"),
    ("Karachi", "Pakistan"), ("Lahore", "Pakistan"), ("Islamabad", "Pakistan"),
    ("Lisbon", "Portugal"), ("Porto", "Portugal"), ("Vienna", "Austria"),
    ("Salzburg", "Austria"), ("Brussels", "Belgium"), ("Antwerp", "Belgium"),
    ("Zurich", "Switzerland"), ("Geneva", "Switzerland"), ("Bern", "Switzerland"),
    ("Amsterdam", "Netherlands"), ("Rotterdam", "Netherlands"), ("Kiev", "Ukraine"),
    ("Odessa", "Ukraine"), ("Bucharest", "Romania"), ("Budapest", "Hungary"),
    ("Casablanca", "Morocco"), ("Marrakech", "Morocco"), ("Rabat", "Morocco"),
    ("Addis Ababa", "Ethiopia"), ("Bogota", "Colombia"), ("Medellin", "Colombia"),
    ("Caracas", "Venezuela"), ("Jakarta", "Indonesia"), ("Bali", "Indonesia"),
    ("Florence", "Italy"), ("Venice", "Italy"), ("Turin", "Italy"), ("Valencia", "Spain"),
    ("Bilbao", "Spain"), ("Cologne", "Germany"), ("Frankfurt", "Germany"),
    ("Dresden", "Germany"), ("Nice", "France"), ("Bordeaux", "France"),
    ("Toulouse", "France"), ("Hiroshima", "Japan"), ("Nagoya", "Japan"),
    ("Sapporo", "Japan"), ("Shenzhen", "China"), ("Wuhan", "China"), ("Chengdu", "China"),
    ("Kolkata", "India"), ("Chennai", "India"), ("Hyderabad", "India"),
    ("Calgary", "Canada"), ("Ottawa", "Canada"), ("Quebec", "Canada"),
    ("Adelaide", "Australia"), ("Canberra", "Australia"), ("Leeds", "England"),
    ("Bristol", "England"), ("Oxford", "England"), ("Cambridge", "England"),
    ("Kazan", "Russia"), ("Sochi", "Russia"), ("Giza", "Egypt"), ("Kano", "Nigeria"),
    ("Malmo", "Sweden"), ("Trondheim", "Norway"), ("Galway", "Ireland"),
    ("Lviv", "Ukraine"), ("Kharkiv", "Ukraine"), ("Debrecen", "Hungary"),
    ("Fez", "Morocco"), ("Cali", "Colombia"), ("Maracaibo", "Venezuela"),
    ("Surabaya", "Indonesia"), ("Bandung", "Indonesia"),
)  # fmt: skip


def make_facts(tokenizer, n: int = EDITS, seed: int = SEED) -> list[tuple[str, str, str]]:
    """``n`` counterfactual facts: each city's country set to another, one-token country.

    Args:
        tokenizer: The model's tokenizer, which checks that each new object is one token.
        n: How many facts.
        seed: The seed of the cities' order and their new countries.

    Returns:
        ``(subject, relation, new object)`` triples, each city once.

    Raises:
        ValueError: There are fewer than ``n`` cities.
    """
    countries = sorted({c for _, c in CITIES if len(tokenizer(" " + c)["input_ids"]) == 1})
    cities = [pair for pair in CITIES if pair[1] in countries]
    if len(cities) < n:
        raise ValueError(f"{len(cities)} cities, fewer than {n}")
    rng = random.Random(seed)
    rng.shuffle(cities)
    return [(city, RELATION, " " + rng.choice([c for c in countries if c != true]))
            for city, true in cities[:n]]  # fmt: skip


def top_share(model, tokenizer, facts) -> float:
    """The share of ``facts`` whose new object is the model's top prediction, with no prefix.

    Args:
        model: The model, as it is now.
        tokenizer: Its tokenizer.
        facts: The facts.
    """
    if not facts:
        return 0.0
    device = next(model.parameters()).device
    hits = 0
    with torch.no_grad():
        for subject, relation, obj in facts:
            ids = torch.tensor([tokenizer(subject + relation)["input_ids"]], device=device)
            hits += int(model(ids).logits[0, -1].argmax()) == tokenizer(obj)["input_ids"][0]
    return hits / len(facts)


def sample_loss(model, batches: list[torch.Tensor]) -> float:
    """The model's mean next-token loss on the corpus sample.

    Args:
        model: The model, as it is now.
        batches: The corpus sample.
    """
    device = next(model.parameters()).device
    with torch.no_grad():
        losses = [float(model(b.to(device), labels=b.to(device)).loss) for b in batches]
    return sum(losses) / len(losses)


def distance(delta: torch.Tensor | dict, weight: torch.Tensor | dict) -> float:
    """‖ΔW‖ / ‖W_0‖, the normalised weight distance of the edited layer or layers.

    Args:
        delta: The summed change of the layer's output matrix. For edits of several layers,
            each layer's change by parameter name, and the norms are over all of them.
        weight: The base output matrix, or each layer's by parameter name.
    """

    def norm(value: torch.Tensor | dict) -> float:
        """The Frobenius norm over one matrix, or over all the matrices of a dict.

        Args:
            value: The matrix or matrices.
        """
        parts = value.values() if isinstance(value, dict) else [value]
        return sum(float(p.double().norm()) ** 2 for p in parts) ** 0.5

    return norm(delta) / norm(weight)


EDITORS = ("rome", "alphaedit")


def fit_edits(model, tokenizer, facts, cov, ctx_windows, layer: int = LAYER,
              editor: str = "rome", done: list | None = None, save=None,
              deadline: float | None = None) -> list:  # fmt: skip
    """Fit each fact's edit in turn, each on the model as the earlier edits left it.

    Args:
        model: The base model. It is put back as it was after each fit.
        tokenizer: Its tokenizer.
        facts: The facts, in the order of the sequence.
        cov: The base model's second moment C at the edited layer.
        ctx_windows: Corpus batches that give the fit's prefixes.
        layer: The edited layer.
        editor: ``rome`` or ``alphaedit``.
        done: The ``(Λ, u, k*)`` of edits fitted before, to continue from.
        save: Called with the list after each edit, to keep it across runs.
        deadline: A ``time.monotonic()`` after which no new edit starts.

    Returns:
        Each edit's Λ, u and k*, in order, on the CPU. It is short of ``facts`` when the
        deadline came first.
    """
    block, name = down(model, layer), param_name(layer)
    edits = list(done or [])
    # Sum the earlier edits, so a resumed run fits on the model that a whole run would see.
    delta = torch.zeros_like(block.weight, device="cpu")
    for lam, u, _ in edits:
        delta += torch.outer(lam, u)
    proj = null_projector(cov) if editor == "alphaedit" else None
    for fact in facts[len(edits) :]:
        if deadline is not None and time.monotonic() > deadline:
            break
        with changed(model, {name: delta}):
            ctxs = contexts(tokenizer, ctx_windows, fact[0])
            key, value = fit_value(model, tokenizer, ctxs, fact, layer)
            weight, bias = block.weight.detach(), block.bias.detach()
            if editor == "rome":
                lam, u = rome_update(weight, bias, cov, key, value)
            else:
                # AlphaEdit keeps the outputs of the earlier edits' keys through K_pK_pᵀ.
                keys = torch.stack([k for _, _, k in edits]).to(key.device) if edits else None
                gram = keys.T @ keys if keys is not None else torch.zeros_like(cov)
                lam, u = alphaedit_update(weight, bias, proj, gram, key, value)
        edits.append((lam.cpu(), u.cpu(), key.cpu()))
        delta += torch.outer(lam, u).cpu()
        if save is not None:
            save(edits)
    return edits


def deltas(edits, kind: str, null_seed: int = SEED) -> list[torch.Tensor]:
    """The summed change after each edit: the editor's own, or random edits of the same norms.

    Args:
        edits: Each edit's Λ and u, from :func:`fit_edits` (a third item is ignored).
        kind: ``random`` for the matched-norm null; any other kind gives the edits themselves.
        null_seed: The n-th random edit (from 0) is drawn with ``null_seed + n``.

    Returns:
        The summed change of the layer's output matrix after 1, 2, … edits.
    """
    out, total = [], None
    for i, (lam, u, *_) in enumerate(edits):
        a, b = (lam, u) if kind != "random" else random_rank_one(lam, u, null_seed + i)
        step = torch.outer(a, b)
        total = step if total is None else total + step
        out.append(total.clone())
    return out


def checkpoint(env: dict, kind: str, n: int, delta, facts) -> list[dict]:
    """The keep test and the model's measures after the first ``n`` edits of one sequence.

    Args:
        env: The run's shared state: ``runner``, ``batches``, ``records``, ``base`` and
            ``state`` for ``run_condition``, ``weight``, the base output matrix, ``layer``
            and ``fields``, extra columns for the checkpoint row.
        kind: The editor, or ``random``.
        n: The number of edits made.
        delta: The summed change after ``n`` edits, or each edited layer's by parameter name.
        facts: The facts of the sequence.

    Returns:
        The checkpoint row, then one row for each pole.
    """
    layer = env.get("layer", LAYER)
    runner = env["runner"]
    change = delta if isinstance(delta, dict) else {param_name(layer): delta}
    fields = {"model": MODEL, "condition": kind, "edits": n, "edit_layer": layer,
              "sample_tokens": SAMPLE_TOKENS}  # fmt: skip
    summary, *poles = run_condition(runner, env["batches"], env["records"], env["base"],
                                    env["state"], change, fields)  # fmt: skip
    with changed(runner.model, change):
        measures = {
            "retention": round(top_share(runner.model, runner.tokenizer, facts[:n]), 4),
            "latest": round(top_share(runner.model, runner.tokenizer, facts[n - 1 : n]), 4)
            if n
            else None,
            "loss": round(sample_loss(runner.model, env["batches"]), 5),
        }
    above = [p for p in poles if p["layer"] > layer and p["base_passes"]]
    summary |= {"table": "checkpoint", **env.get("fields", {}), **measures,
                "distance": round(distance(delta, env["weight"]), 6),
                "keeps_above": sum(p["keeps"] for p in above), "poles_above": len(above),
                "keeps_below": sum(p["keeps"] for p in poles if p["layer"] <= layer)}  # fmt: skip
    return [summary, *poles]


def fit_logged(model, tokenizer, facts, layer: int, editor: str, done: list, edits_cache,
               deadline) -> list:  # pragma: no cover - loads the corpus  # fmt: skip
    """Fit the edits with :func:`fit_edits`, keep them in ``edits_cache`` and log each one.

    C and the context windows are kept beside ``edits_cache``, so that a resumed run does not
    read the corpus again.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        facts: The facts of the sequence.
        layer: The edited layer.
        editor: ``rome`` or ``alphaedit``.
        done: The edits fitted before.
        edits_cache: The ``.pt`` file of the edits, or None.
        deadline: A ``time.monotonic()`` after which no new edit starts, or None.

    Returns:
        The edits, as :func:`fit_edits` returns them.
    """
    cov_cache = edits_cache.with_suffix(".cov.pt") if edits_cache else None
    cached = torch.load(cov_cache) if cov_cache and cov_cache.exists() else None
    if isinstance(cached, dict):
        cov, ctx = cached["cov"], cached["ctx"]
    else:
        windows = sample_windows(tokenizer, COV_TOKENS)
        ctx = windows[-3:]
        # An older cache holds only C, as a bare tensor.
        cov = cached if cached is not None else second_moment(model, windows, layer).cpu()
        if cov_cache:
            torch.save({"cov": cov.cpu(), "ctx": ctx}, cov_cache)
    cov = cov.to(next(model.parameters()).device)
    started = time.monotonic()

    def save(fitted: list) -> None:
        """Keep the edits so far, and log the count with an estimate of the time left.

        Args:
            fitted: Every edit so far, the earlier runs' among them.
        """
        if edits_cache:
            torch.save(fitted, edits_cache)
        new = len(fitted) - len(done)
        left = (time.monotonic() - started) / new * (len(facts) - len(fitted))
        click.echo(f"edit {len(fitted)}/{len(facts)}, about {left / 60:.1f} min of fits left",
                   err=True)  # fmt: skip

    return fit_edits(
        model,
        tokenizer,
        facts,
        cov,
        ctx,
        layer,
        editor,
        done,
        save,
        deadline,
    )


def encode_once(runner) -> None:
    """Make ``runner`` keep the tokens of each text, so that it encodes the text once.

    A checkpoint encodes each probe text twice, and each time sends its tokens to the GPU.
    That was most of a checkpoint's time on a shared GPU (#15703). An edit changes weights
    and not the tokenizer, so the tokens hold for the whole run.

    Args:
        runner: The loaded model's runner. Its ``encode`` is replaced on this object alone.
    """
    encode, kept = runner.encode, {}

    def cached(inputs):
        """``encode``, from the kept tokens when ``inputs`` is one text.

        Args:
            inputs: As ``encode`` takes them. Only a single text is kept, alone or
                in a list of one, which ``encode`` treats the same.
        """
        one = [inputs] if isinstance(inputs, str) else inputs
        if not isinstance(one, list) or len(one) != 1 or not isinstance(one[0], str):
            return encode(inputs)
        if one[0] not in kept:
            kept[one[0]] = encode(inputs)
        return kept[one[0]]

    runner.encode = cached


def make_env(runner, records, layer: int, paper, poles_from) -> dict:  # pragma: no cover
    """Read every pole on the base model, and gather what :func:`checkpoint` needs.

    Args:
        runner: The loaded model's runner.
        records: The VERIFIED records to test.
        layer: The edited layer.
        paper: The poles of ``poles_from``, from ``nf4_keep.paper_poles``, or None.
        poles_from: The results file that named the poles, or None.

    Returns:
        The ``env`` of :func:`checkpoint`, with no ``fields`` yet.
    """
    from nf4_keep import differing

    encode_once(runner)
    batches = sample_windows(runner.tokenizer)
    cache, firsts = probe_activations(runner, records), first_position_activations(runner, records)
    on_base = {r.submission.identifier.slug: cached_readings(runner, r, cache, firsts)
               for r in records}  # fmt: skip
    if paper is not None and (moved := differing(on_base, paper)):
        click.echo(f"{len(moved)} poles read differently from {poles_from}: {moved}", err=True)
    return {"runner": runner, "batches": batches, "records": records,
            "base": base_columns(runner, batches, records),
            "state": {"on_base": on_base, "cache": cache, "firsts": firsts},
            "weight": down(runner.model, layer).weight.detach().cpu().clone(),
            "layer": layer}  # fmt: skip


def run_checkpoints(env: dict, edits: list, facts: list, lines: list[dict], out: Path,
                    todo: list[int], deadline: float | None) -> bool:  # fmt: skip
    """Test the edits and their random null at each checkpoint in ``todo`` not yet in ``lines``.

    The rows go into ``lines``, and ``out`` is written again after each checkpoint.

    Args:
        env: From :func:`make_env`, with ``fields``. Its ``deltas``, if it has one, is called
            in place of :func:`deltas`, for edits of several layers.
        edits: The fitted edits.
        facts: The facts of the sequence.
        lines: The rows so far. New rows are added to it.
        out: The results file.
        todo: The edit counts to test.
        deadline: A ``time.monotonic()`` after which no new checkpoint starts, or None.

    Returns:
        True when every checkpoint is done, False when the deadline stopped the run.
    """
    done, weight = done_checkpoints(lines), env["weight"]
    zero = ({k: torch.zeros_like(v) for k, v in weight.items()} if isinstance(weight, dict)
            else torch.zeros_like(weight))  # fmt: skip
    fields = env["fields"]
    for kind in (fields["editor"], "random"):
        steps = env.get("deltas", deltas)(edits, kind, fields["null_seed"])
        for n in (c for c in todo if (kind, c) not in done):
            if deadline is not None and time.monotonic() > deadline:
                return False
            rows = checkpoint(env, kind, n, steps[n - 1] if n else zero, facts)
            lines += rows
            click.echo(json.dumps({k: rows[0][k] for k in ("condition", "edits", "keeps_above",
                       "keeps_below", "distance", "retention", "loss")}), err=True)  # fmt: skip
            write_rows(out, lines)
    return True


@click.command()
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
@click.option("--edits", "n_edits", default=EDITS, show_default=True)
@click.option("--layer", default=LAYER, show_default=True, help="The edited layer.")
@click.option("--editor", type=click.Choice(EDITORS), default="rome", show_default=True)
@click.option("--order-seed", default=SEED, show_default=True,
              help="The seed of the facts' order and their new countries.")  # fmt: skip
@click.option("--null-seed", default=SEED, show_default=True,
              help="The n-th random edit is drawn with this seed + n.")  # fmt: skip
@click.option("--poles-from", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="A results file whose base rows name the poles to test.")  # fmt: skip
@click.option(
    "--edits-cache",
    type=click.Path(dir_okay=False, path_type=Path),
    help="A .pt file that keeps the fitted edits, so a stopped run continues.",
)
@click.option("--minutes", type=float, help="Stop at a safe point after this many minutes.")
@click.option("--sparse", is_flag=True, help="Test at the SPARSE checkpoints only.")
def main(wiki_dir, out, device, n_edits, layer, editor, order_seed, null_seed, poles_from,
         edits_cache, minutes, sparse) -> None:  # pragma: no cover - loads the model  # fmt: skip
    """Fit the edit sequence, then test it and its random null at each checkpoint.

    A run with ``--edits-cache`` and ``--minutes`` stops at a safe point and continues from
    there when it runs again with the same options. It skips the checkpoints in ``--out``.

    Args:
        wiki_dir: The registry that holds the VERIFIED records.
        out: The JSONL file to write. It is written again after each checkpoint.
        device: The device of the model.
        n_edits: The number of edits in each sequence.
        layer: The edited layer.
        editor: ``rome`` or ``alphaedit``.
        order_seed: The seed of the facts.
        null_seed: The seed of the random sequence.
        poles_from: A results file whose ``base`` rows name the poles, or None for all.
        edits_cache: Where the fitted edits are kept, or None.
        minutes: The time budget, or None.
        sparse: Test at :data:`SPARSE`, not at :data:`CHECKPOINTS`.
    """
    from nf4_keep import paper_poles

    from openinterpretability.cli import _load_runner

    deadline = time.monotonic() + 60 * minutes if minutes else None
    records = verified_records(wiki_dir, MODEL)
    paper = paper_poles(poles_from, MODEL) if poles_from else None
    if paper is not None:
        records = [r for r in records if r.submission.identifier.slug in paper]
    runner = _load_runner(MODEL, device, "float32", None)
    model, tokenizer = runner.model, runner.tokenizer
    model.requires_grad_(False)
    facts = make_facts(tokenizer, n_edits, order_seed)
    done = torch.load(edits_cache) if edits_cache and edits_cache.exists() else []
    edits = done if len(done) == len(facts) else fit_logged(
        model, tokenizer, facts, layer, editor, done, edits_cache, deadline)  # fmt: skip
    if len(edits) < len(facts):
        click.echo(f"stopped after {len(edits)} of {len(facts)} edits: run again", err=True)
        return
    env = make_env(runner, records, layer, paper, poles_from)
    env["fields"] = {"editor": editor, "order_seed": order_seed, "null_seed": null_seed}
    lines = read_rows(out) or (base_rows(records, env["state"]["on_base"], MODEL)
                               + fact_rows(facts, edits, editor))  # fmt: skip
    todo = [c for c in (SPARSE if sparse else CHECKPOINTS) if c <= n_edits]
    if not run_checkpoints(env, edits, facts, lines, out, todo, deadline):
        click.echo("stopped at the time budget: run again", err=True)
        return
    click.echo("done", err=True)


if __name__ == "__main__":
    main()
