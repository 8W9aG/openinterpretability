"""Sequential ROME edits at one layer of pythia-70m, and the VERIFIED poles above it (#5362).

Gupta et al. find that ROME and MEMIT forget slowly and then collapse as edits pile up.
This script makes :data:`EDITS` ROME edits in turn at layer :data:`rome_keep.LAYER`. Each
edit sets one city's country to a wrong one, and it is fitted on the model as the earlier
edits left it. The second moment C stays the base model's, as in ROME. A null sequence adds
random rank-one updates, the n-th with the norm of the n-th ROME edit.

At the base and after each count of edits in :data:`CHECKPOINTS`, a ``checkpoint`` row gives:

* the keep test of every VERIFIED pole, with ``random_delta_keep``'s batched readings.
* the edited layer's normalised weight distance ‖W_n − W_0‖ / ‖W_0‖.
* the share of the edits so far whose new object is the top prediction (retention).
* the language-model loss on the corpus sample.

A ``pole`` row for each pole and checkpoint gives its readings::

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


def distance(delta: torch.Tensor, weight: torch.Tensor) -> float:
    """‖ΔW‖ / ‖W_0‖, the edited layer's normalised weight distance.

    Args:
        delta: The summed change of the layer's output matrix.
        weight: The layer's base output matrix.
    """
    return float(delta.double().norm() / weight.double().norm())


EDITORS = ("rome", "alphaedit")
# AlphaEdit's null space: the eigendirections of C below this eigenvalue, the authors' default.
NULL_THRESHOLD = 1e-2
# AlphaEdit's ridge λ on the update (the authors' L2 hyperparameter). With λ = 1 a lone edit
# at layer 2 wrote only about 75% of its residual at k* (k*ᵀPk* ≈ 3), and the first edits failed.
ALPHA_L2 = 0.1


def null_projector(cov: torch.Tensor, threshold: float = NULL_THRESHOLD) -> torch.Tensor:
    """AlphaEdit's P: the projector onto the eigendirections of C below ``threshold``.

    Fang et al. (2025) project each update onto the null space of the preserved keys K₀,
    so that ΔK₀ ≈ 0. Here C stands for K₀K₀ᵀ / n, as in the authors' code.

    Args:
        cov: The second moment C of the hidden activations, ``[hidden, hidden]``.
        threshold: The largest eigenvalue that counts as null.

    Returns:
        P, ``[hidden, hidden]``, on the device of ``cov``.

    Examples:
        >>> p = null_projector(torch.diag(torch.tensor([1.0, 0.001, 0.0])))
        >>> p.diagonal().tolist()
        [0.0, 1.0, 1.0]
    """
    values, vectors = torch.linalg.eigh(cov.cpu().double())
    kept = vectors[:, values < threshold]
    return (kept @ kept.T).float().to(cov.device)


def alphaedit_update(weight, bias, proj, gram, key, value,
                     l2: float = ALPHA_L2) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """AlphaEdit's update for one fact, as a rank-one ``(Λ, u)``.

    The authors' code solves ``(P(K_pK_pᵀ + k₁k₁ᵀ) + λI) X = P k₁ rᵀ`` and adds ``Xᵀ``,
    where r = v* − Wk₁ − b and K_p holds the keys of the earlier edits. With one key, X is
    ``(A⁻¹Pk₁) rᵀ``, so the update is ``r uᵀ`` with ``u = A⁻¹Pk₁``.

    Args:
        weight: The output matrix W, ``[d_model, hidden]``, as the earlier edits left it.
        bias: Its bias b, ``[d_model]``.
        proj: P, from :func:`null_projector`.
        gram: K_pK_pᵀ of the earlier edits' keys, ``[hidden, hidden]``.
        key: k₁, ``[hidden]``.
        value: v*, ``[d_model]``.
        l2: λ.

    Returns:
        Λ = r, ``[d_model]``, and u, ``[hidden]``.

    Examples:
        >>> w, b = torch.zeros(2, 3), torch.zeros(2)
        >>> k, v = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([2.0, 0.0])
        >>> lam, u = alphaedit_update(w, b, torch.eye(3), torch.zeros(3, 3), k, v, l2=1.0)
        >>> (torch.outer(lam, u) @ k).tolist()  # half of r, because λ = k₁ᵀk₁
        [1.0, 0.0]
    """
    resid = value - weight @ key - bias
    system = proj @ (gram + torch.outer(key, key))
    system = system + l2 * torch.eye(len(key), dtype=key.dtype, device=key.device)
    return resid, torch.linalg.solve(system, proj @ key)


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
        delta: The summed change after ``n`` edits.
        facts: The facts of the sequence.

    Returns:
        The checkpoint row, then one row for each pole.
    """
    layer = env.get("layer", LAYER)
    runner, change = env["runner"], {param_name(layer): delta}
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


def read_rows(path: Path) -> list[dict]:
    """The rows already in ``path``, or none when it does not exist.

    Args:
        path: A results file of this script.
    """
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def done_checkpoints(rows: list[dict]) -> set[tuple[str, int]]:
    """The ``(condition, edits)`` of each checkpoint row, which a resumed run skips.

    Args:
        rows: The rows already written.

    Examples:
        >>> done_checkpoints([{"table": "checkpoint", "condition": "rome", "edits": 3},
        ...                   {"table": "pole", "condition": "rome", "edits": 4}])
        {('rome', 3)}
    """
    return {(r["condition"], r["edits"]) for r in rows if r["table"] == "checkpoint"}


def write_rows(path: Path, rows: list[dict]) -> None:
    """Write ``rows`` to ``path`` through a temporary file, so a stop never leaves half a file.

    Args:
        path: The results file.
        rows: Every row of the run so far.
    """
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def fit_logged(model, tokenizer, facts, layer: int, editor: str, done: list, edits_cache,
               deadline) -> list:  # pragma: no cover - loads the corpus  # fmt: skip
    """Fit the edits with :func:`fit_edits`, keep them in ``edits_cache`` and log each one.

    C is kept beside ``edits_cache``, so that a resumed run does not read the corpus again.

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
    if cov_cache and cov_cache.exists():
        cov = torch.load(cov_cache).to(next(model.parameters()).device)
    else:
        cov = second_moment(model, sample_windows(tokenizer, COV_TOKENS), layer)
        if cov_cache:
            torch.save(cov.cpu(), cov_cache)
    started = time.monotonic()

    def save(fitted: list) -> None:
        """Keep the edits so far, and log the count with an estimate of the time left."""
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
        sample_windows(tokenizer, COV_TOKENS)[-3:],
        layer,
        editor,
        done,
        save,
        deadline,
    )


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
    from nf4_keep import differing, paper_poles

    from openinterpretability.cli import _load_runner

    deadline = time.monotonic() + 60 * minutes if minutes else None
    records = verified_records(wiki_dir, MODEL)
    paper = paper_poles(poles_from, MODEL) if poles_from else None
    if paper is not None:
        records = [r for r in records if r.submission.identifier.slug in paper]
    runner = _load_runner(MODEL, device, "float32", None)
    model, tokenizer = runner.model, runner.tokenizer
    for p in model.parameters():
        p.requires_grad_(False)
    facts = make_facts(tokenizer, n_edits, order_seed)
    done = torch.load(edits_cache) if edits_cache and edits_cache.exists() else []
    edits = done if len(done) == len(facts) else fit_logged(
        model, tokenizer, facts, layer, editor, done, edits_cache, deadline)  # fmt: skip
    if len(edits) < len(facts):
        click.echo(f"stopped after {len(edits)} of {len(facts)} edits: run again", err=True)
        return
    batches = sample_windows(tokenizer)
    cache, firsts = probe_activations(runner, records), first_position_activations(runner, records)
    on_base = {r.submission.identifier.slug: cached_readings(runner, r, cache, firsts)
               for r in records}  # fmt: skip
    if paper is not None and (moved := differing(on_base, paper)):
        click.echo(f"{len(moved)} poles read differently from {poles_from}: {moved}", err=True)
    env = {"runner": runner, "batches": batches, "records": records,
           "base": base_columns(runner, batches, records),
           "state": {"on_base": on_base, "cache": cache, "firsts": firsts},
           "weight": down(model, layer).weight.detach().cpu().clone(), "layer": layer,
           "fields": {"editor": editor, "order_seed": order_seed,
                      "null_seed": null_seed}}  # fmt: skip
    lines = read_rows(out)
    if not lines:
        lines = base_rows(records, on_base, MODEL)
        lines += [{"table": "fact", "index": i, "subject": f[0], "object": f[2].strip(),
                   "edit_norm": round(float(lam.norm() * u.norm()), 6),
                   "written": round(float(u @ key), 6)}
                  for i, (f, (lam, u, key))
                  in enumerate(zip(facts, edits, strict=True))]  # fmt: skip
    done_rows, zero = done_checkpoints(lines), torch.zeros_like(env["weight"])
    for kind in (editor, "random"):
        steps = deltas(edits, kind, null_seed)
        todo = (c for c in (SPARSE if sparse else CHECKPOINTS) if c <= n_edits)
        for n in (c for c in todo if (kind, c) not in done_rows):
            if deadline is not None and time.monotonic() > deadline:
                click.echo("stopped at the time budget: run again", err=True)
                return
            rows = checkpoint(env, kind, n, steps[n - 1] if n else zero, facts)
            lines += rows
            click.echo(json.dumps({k: rows[0][k] for k in ("condition", "edits", "keeps_above",
                       "keeps_below", "distance", "retention", "loss")}), err=True)  # fmt: skip
            write_rows(out, lines)
    click.echo("done", err=True)


if __name__ == "__main__":
    main()
