"""Do route-checked proxies make generic fixes (#5240, exp. 3)?

Issue #5238 §4 says that a fix is fitted on **proxy questions**, not on the original
questions, and that the original questions are a test. A proxy counts only when the base
model's route for it shares the original failure's route, above a random null. This script
asks what that check adds. It fits **one** corrector of the kind that experiments 5 and 6 use
(one residual MLP block after the last block, λ = 0.1, μ = 1), on three fit sets of equal size:

- **original:** the copy family's 155 train prompts, in the original wording (no proxies).
- **checked:** proxies whose route overlaps the originals' consensus route above the null,
  and that the base model fails in the same way (it copies the first clause's unit).
- **strict:** as checked, but the overlap must reach the overlap of 90% of the original
  questions themselves, not only the random null.
- **unchecked:** proxies drawn from the same pool with no check. This is the matched null.

The pool is what a proxy writer gives for these failures, from templates: the wrong copies of
#13748's new facts (``subject-unit-pairs.jsonl``) in the original wording and in the fit half
of the 13 other wordings, and the lone second clauses that the base model gets wrong.

A route is the 20 MLP neurons with the largest |act × grad| of the right unit's logit minus
the copied unit's logit, at the last position (the ARC-Easy study's route).

    uv run python scripts/route_checked_proxies.py --out docs/analyses/route-checked-proxies.jsonl
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import click
import torch


def _load(name: str):
    """Load a sibling script as a module.

    Args:
        name: The script's file name, with no suffix.

    Returns:
        The module.
    """
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return sys.modules[name]


mgf = _load("mechanism_gate_fix")

WORDINGS = Path("docs/analyses/copy-family-wordings.jsonl")
PAIRS = Path("docs/analyses/subject-unit-pairs.jsonl")
ROUTE_UNITS = 20  # neurons in each route and in the consensus route
POOL_PER_GROUP = 300  # candidate proxies drawn from each group of the pool, before the check
FIT_N = 155  # prompts in each fit set: the number of the original questions
SEEDS = (0, 1)  # draws of each proxy fit set, and the corrector's replicate
TEST_WORDINGS = 7  # of the 13 other wordings, held out from the pool for the tests
SPLIT_SEED = 5240
COPY_GROUPS = ("new_first", "new_subject", "new_unit")  # the pool's wrong-copy groups
SINGLE = "single"  # the pool's lone second clauses
STRICT_QUANTILE = 0.1  # the strict check's cut: this quantile of the originals' own overlaps
ARMS = ("original", "checked", "strict", "unchecked")
PAIRS_TESTED = (("checked", "unchecked"), ("strict", "unchecked"), ("checked", "original"),
                ("unchecked", "original"))


def split_wordings(names: list[str], k: int = TEST_WORDINGS, seed: int = SPLIT_SEED) -> tuple:
    """Split the other wordings into a fit half and a test half, by wording.

    Items of one wording are near-duplicates, so the split is by wording, not by item.

    Args:
        names: The other wordings' names.
        k: How many go to the test half.
        seed: The seed of the shuffle.

    Returns:
        The fit wordings and the test wordings, each sorted.

    Examples:
        >>> fit, test = split_wordings(["a", "b", "c", "d"], k=1)
        >>> len(fit), len(test), sorted(fit + test)
        (3, 1, ['a', 'b', 'c', 'd'])
    """
    order = sorted(names)
    random.Random(seed).shuffle(order)
    return sorted(order[k:]), sorted(order[:k])


def pool_rows(rows: list[dict], fit_wordings: set[str], per_group: int = POOL_PER_GROUP,
              seed: int = SPLIT_SEED) -> list[dict]:  # fmt: skip
    """The candidate proxies: wrong prompts of the pool's groups in the fit wordings.

    Each wrong-copy group gives at most ``per_group`` prompts, drawn at random. Every lone
    second clause that the base model gets wrong is kept: it has no wording.

    Args:
        rows: The prompt rows of ``subject-unit-pairs.jsonl``.
        fit_wordings: The wordings that the pool may use, with ``original``.
        per_group: The most prompts from each wrong-copy group.
        seed: The seed of the draw.

    Returns:
        The candidates, each with its group.

    Examples:
        >>> rows = [{"group": "new_unit", "kind": "wrong_copy", "wording": "a"},
        ...         {"group": "new_unit", "kind": "wrong_copy", "wording": "b"},
        ...         {"group": "new_unit", "kind": "right_copy", "wording": "a"},
        ...         {"group": "single", "kind": "single_wrong", "wording": "single"}]
        >>> [(r["group"], r["wording"]) for r in pool_rows(rows, {"a"})]
        [('new_unit', 'a'), ('single', 'single')]
    """
    rng = random.Random(seed)
    out = []
    for group in COPY_GROUPS:
        have = [r for r in rows if r["group"] == group and r["kind"] == "wrong_copy"
                and r["wording"] in fit_wordings]  # fmt: skip
        out += rng.sample(have, min(per_group, len(have)))
    return out + [r for r in rows if r["group"] == SINGLE and r["kind"] == "single_wrong"]


def consensus(routes: list[list[str]], k: int = ROUTE_UNITS) -> list[str]:
    """The ``k`` units that occur in the most routes, ties broken by name.

    Args:
        routes: One route per original question.
        k: How many units to keep.

    Returns:
        The consensus route.

    Examples:
        >>> consensus([["a", "b"], ["b", "c"], ["b", "a"]], k=2)
        ['b', 'a']
    """
    counts = Counter(u for r in routes for u in set(r))
    return [u for u, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def overlap(a: list[str], b: list[str]) -> float:
    """The Jaccard overlap of two routes (the grouping measure of #5238).

    Args:
        a: One route.
        b: The other.

    Returns:
        The overlap, in [0, 1], and 0 when either route is empty.

    Examples:
        >>> overlap(["a", "b"], ["b", "c"])
        0.3333333333333333
        >>> overlap([], ["a"])
        0.0
    """
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def null_cut(routes: list[list[str]], k: int = ROUTE_UNITS, draws: int = 2000,
             seed: int = SPLIT_SEED, quantile: float = 0.95) -> float:  # fmt: skip
    """The random null of the check: an upper quantile of the overlap of random routes.

    Each draw takes two random sets of ``k`` units from the units that the routes use. This
    is the null of ``calibrate_overlap_null`` in ``openinterpretability.fix.evaluation``.

    Args:
        routes: Every route measured.
        k: The units in each random route.
        draws: How many pairs to draw.
        seed: The seed of the draws.
        quantile: The quantile kept.

    Returns:
        The cut: a proxy passes when its overlap is above it.

    Examples:
        >>> null_cut([["a"], ["a"]], k=1, draws=10)
        1.0
    """
    units = sorted({u for r in routes for u in r})
    rng = random.Random(seed)
    k = min(k, len(units))
    values = sorted(overlap(rng.sample(units, k), rng.sample(units, k)) for _ in range(draws))
    return values[min(draws - 1, int(quantile * draws))]


def same_failure(row: dict, top: str) -> bool:
    """Whether the base model fails the proxy in the original failure's way: it copies.

    Args:
        row: The proxy's row.
        top: The base model's top token, decoded.

    Returns:
        True when the proxy has a copied unit and the top token is that unit.

    Examples:
        >>> same_failure({"copied": " legs"}, " legs")
        True
        >>> same_failure({"copied": None}, " the")
        False
    """
    return row.get("copied") is not None and top == row["copied"]


def draw(rows: list, n: int, seed: int) -> list:
    """A random draw of ``n`` rows, or all of them when there are fewer.

    Args:
        rows: The rows.
        n: How many to draw.
        seed: The seed.

    Returns:
        The drawn rows.

    Examples:
        >>> draw([1, 2, 3], 5, 0)
        [1, 2, 3]
        >>> len(draw(list(range(10)), 4, 0))
        4
    """
    if len(rows) <= n:
        return list(rows)
    return random.Random(seed).sample(rows, n)


def floor_cut(scores: list[float], quantile: float = STRICT_QUANTILE) -> float:
    """The strict cut: a low quantile of the original questions' own overlaps.

    A proxy passes the strict check when it is as near the consensus route as most of the
    original questions are.

    Args:
        scores: Each original question's overlap with the consensus route.
        quantile: The quantile kept.

    Returns:
        The cut, or 0.0 for no scores.

    Examples:
        >>> floor_cut([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        0.2
        >>> floor_cut([])
        0.0
    """
    if not scores:
        return 0.0
    return sorted(scores)[int(quantile * len(scores))]


def group_rows(groups: list[str], scores: list[float], flags: dict[str, list[bool]],
               drawn: dict[str, list[int]]) -> list[dict]:  # fmt: skip
    """Per pool group: the candidates, their mean overlap, each check's pass share, each arm's share.

    Args:
        groups: Each candidate's group.
        scores: Each candidate's overlap with the consensus route.
        flags: Per check, whether each candidate passes it.
        drawn: Per proxy arm, the candidates that its fit sets used (with repeats over seeds).

    Returns:
        One row per group.

    Examples:
        >>> group_rows(["a", "a", "b"], [0.2, 0.4, 0.0], {"ok": [True, False, True]},
        ...            {"checked": [0, 2]})  # doctest: +NORMALIZE_WHITESPACE
        [{'table': 'group', 'group': 'a', 'candidates': 2, 'overlap': 0.3, 'ok': 0.5,
          'checked': 0.5},
         {'table': 'group', 'group': 'b', 'candidates': 1, 'overlap': 0.0, 'ok': 1.0,
          'checked': 0.5}]
    """
    rows = []
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        row = {"table": "group", "group": g, "candidates": len(idx),
               "overlap": round(sum(scores[i] for i in idx) / len(idx), 4)}  # fmt: skip
        for name, flag in flags.items():
            row[name] = round(sum(flag[i] for i in idx) / len(idx), 4)
        for arm, used in drawn.items():
            row[arm] = round(sum(groups[i] == g for i in used) / max(1, len(used)), 4)
        rows.append(row)
    return rows


def arm_row(arm: str, hits: dict[str, list[bool]], broken: list[bool], kl: float,
            seeds: int) -> dict:  # fmt: skip
    """One arm's result row: the share fixed of each test set, with its interval.

    The hits pool the arm's seeds, so an interval covers both the prompts and the seeds.

    Args:
        arm: The arm's name.
        hits: Per test set, whether each prompt is fixed, over every seed.
        broken: Whether each right copy is broken, over every seed.
        kl: The mean corpus token KL over the seeds.
        seeds: How many seeds the hits pool.

    Returns:
        The row.

    Examples:
        >>> arm_row("x", {"s": [True, False]}, [False, False], 0.1, 1)["s"]
        {'fixed': 0.5, 'low': 0.0, 'high': 1.0, 'n': 2}
    """
    row = {"table": "arm", "arm": arm, "seeds": seeds}
    for name, h in hits.items():
        lo, hi = mgf.share_interval(h)
        row[name] = {"fixed": round(sum(h) / len(h), 4), "low": round(lo, 4),
                     "high": round(hi, 4), "n": len(h) // seeds}  # fmt: skip
    row["right_broken"] = round(sum(broken) / max(1, len(broken)), 4)
    row["corpus_kl"] = round(kl, 6)
    return row


def _route(model, tokenizer, prompt: str, right: str, wrong: str) -> list[str]:  # pragma: no cover
    """The prompt's route: the top neurons of the right − wrong logit margin.

    It needs a loaded model, so no unit test reaches it.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        prompt: The prompt.
        right: The right unit.
        wrong: The unit that the base model gives.

    Returns:
        The route's units, as ``L<layer>-N<index>``.
    """
    from openinterpretability.fix.family import token

    acts: list = []
    hooks = [layer.mlp.act.register_forward_hook(
        lambda _m, _i, out, la=la: (out.retain_grad(), acts.append((la, out))) and None)
        for la, layer in enumerate(model.gpt_neox.layers)]  # fmt: skip
    try:
        ids = torch.tensor([tokenizer.encode(prompt)])
        embeds = model.gpt_neox.embed_in(ids).detach().requires_grad_(True)
        logits = model(inputs_embeds=embeds).logits[0, -1].float()
        (logits[token(tokenizer, right)] - logits[token(tokenizer, wrong)]).backward()
    finally:
        for h in hooks:
            h.remove()
    scored = []
    for la, out in acts:
        attr = (out[0, -1] * out.grad[0, -1]).abs().detach()
        vals, idx = attr.topk(ROUTE_UNITS)
        scored += [(float(v), f"L{la}-N{int(i)}") for v, i in zip(vals, idx, strict=True)]
    scored.sort(key=lambda s: -s[0])
    return [u for _, u in scored[:ROUTE_UNITS]]


@torch.no_grad()
def _kl(runner, corrector, windows: torch.Tensor) -> float:  # pragma: no cover
    """The corrector's mean token KL on corpus windows. It needs a loaded model.

    Args:
        runner: The base model's runner.
        corrector: The fitted corrector, not hooked in.
        windows: The token windows.

    Returns:
        The mean KL(base ‖ fixed) per token.
    """
    total, n = 0.0, 0
    for i in range(0, len(windows), 16):
        w = windows[i : i + 16]
        base = torch.log_softmax(runner.model(w).logits.float(), -1)
        with corrector:
            fixed = torch.log_softmax(runner.model(w).logits.float(), -1)
        total += float((base.exp() * (base - fixed)).sum(-1).sum())
        n += w.numel()
    return total / n


@click.command()
@click.option("--out", type=click.Path(path_type=Path),
              default=Path("docs/analyses/route-checked-proxies.jsonl"))  # fmt: skip
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--steps", default=200, show_default=True, help="The corrector's most steps.")
@click.option("--routes", "routes_path", type=click.Path(path_type=Path), default=None,
              help="A cache of the routes: read when it exists, else written.")
@click.option("--fits", "fits_path", type=click.Path(path_type=Path), default=None,
              help="A cache of each fit's results: a new run skips the fits in it.")
def main(out: Path, corpus: Path, steps: int, routes_path: Path | None,
         fits_path: Path | None) -> None:  # fmt: skip  # long-function: one run; pragma: no cover
    """Check the proxies' routes, fit the corrector on each fit set, and write the rows.

    Args:
        out: Where to write the rows.
        corpus: The corpus of the gentle term and of the KL measure.
        steps: The corrector's most optimiser steps.
        routes_path: The routes' cache, or None for no cache.
        fits_path: The fits' cache, or None for no cache.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.fix.arms import Gentle, train
    from openinterpretability.fix.family import FAMILY, MODEL, Family, Item, read_family, top_tokens
    from openinterpretability.fix.gated import Gate, GatedLayer
    from openinterpretability.fix.layer import LAYER_LR, STOP_SHARE
    from openinterpretability.fix.plan import LAMBDA
    from openinterpretability.fix.wordings import item, pair, read_wordings, train_windows, unseen
    from openinterpretability.patches.graph import Graph

    runner = _load_runner(MODEL, "cpu", "float32", attn_implementation="eager")
    for p in runner.model.parameters():
        p.requires_grad_(False)
    model, tok = runner.model, runner.tokenizer
    fam = read_family(FAMILY)
    words = read_wordings(FAMILY, WORDINGS)
    windows = train_windows(tok, corpus, "cpu")
    other = sorted(n for n in words.wrong if n != "original")
    fit_w, test_w = split_wordings(other)
    click.echo(f"fit wordings: {fit_w}\ntest wordings: {test_w}")

    # The pool, the base model's answers, and the routes.
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines()]
    pool = pool_rows([r for r in rows if r["table"] == "prompt"], {"original", *fit_w})
    tops = [tok.decode([t]) for t in top_tokens(model, tok, [r["prompt"] for r in pool])]
    started = time.monotonic()
    cache = {}
    if routes_path and routes_path.exists():
        cache = json.loads(routes_path.read_text(encoding="utf-8"))
        click.echo(f"read the routes from {routes_path}")
    with torch.enable_grad():
        orig_routes = cache.get("originals") or [
            _route(model, tok, i.prompt, i.right, i.copied) for i in fam.train]
        routes = cache.get("pool") or []
        for n, (r, t) in enumerate(zip(pool[len(routes) :], tops[len(routes) :], strict=True), 1):
            routes.append(_route(model, tok, r["prompt"], r["right"], r["copied"] or t))
            if n % 200 == 0:
                eta = (time.monotonic() - started) / n * (len(pool) - n)
                click.echo(f"routes {n}/{len(pool)}, ETA {eta / 60:.1f} min")
    if routes_path and not cache:
        routes_path.write_text(json.dumps({"originals": orig_routes, "pool": routes}),
                               encoding="utf-8")  # fmt: skip
    core = consensus(orig_routes)
    cut = null_cut(orig_routes + routes)
    scores = [overlap(r, core) for r in routes]
    same = [same_failure(r, t) for r, t in zip(pool, tops, strict=True)]
    passed = [s > cut and f for s, f in zip(scores, same, strict=True)]
    orig_scores = [overlap(r, core) for r in orig_routes]
    floor = floor_cut(orig_scores)
    strict = [s >= floor and f for s, f in zip(scores, same, strict=True)]
    click.echo(f"null cut {cut:.3f}: {sum(passed)}/{len(pool)} candidates pass; "
               f"strict cut {floor:.3f}: {sum(strict)} pass")  # fmt: skip

    def as_item(r: dict, t: str) -> Item:
        """The candidate as a fit item: its copied unit, or the base model's answer."""
        return Item(r["prompt"], r["right"], r["copied"] or t)

    items = [as_item(r, t) for r, t in zip(pool, tops, strict=True)]
    checked_idx = [i for i, p in enumerate(passed) if p]
    strict_idx = [i for i, p in enumerate(strict) if p]
    fit_n = min(FIT_N, len(strict_idx))  # each proxy arm fits on this many prompts

    # The tests.
    train_reworded = [r for n in test_w for r in words.wrong[n] if pair(r) in words.train_pairs]
    new_reworded, _ = unseen(words, test_w)
    _, right_rows = unseen(words, ["original", *test_w])
    tests = {"originals": list(fam.train), "heldout": list(fam.heldout),
             "train_facts_reworded": [item(r) for r in train_reworded],
             "new_facts_reworded": [item(r) for r in new_reworded]}  # fmt: skip
    right_items = [item(r) for r in right_rows]
    click.echo(", ".join(f"{k}: {len(v)}" for k, v in tests.items())
               + f", right copies: {len(right_items)}")  # fmt: skip

    graph = Graph(model)
    layer = len(graph.layers) - 1
    w_out = graph.weight(f"blocks.{layer}.mlp.W_out")
    hook = f"blocks.{layer}.hook_resid_post"
    hits = {a: {k: [] for k in tests} for a in ARMS}
    broken = {a: [] for a in ARMS}
    kls = {a: [] for a in ARMS}
    drawn = {"checked": [], "strict": [], "unchecked": []}
    from openinterpretability.fix.family import token

    def tops_right(its: list) -> torch.Tensor:
        """Whether the hooked-in model's top token is each item's right unit."""
        right = torch.tensor([token(tok, i.right) for i in its])
        return torch.tensor(top_tokens(model, tok, [i.prompt for i in its])) == right

    base_right = {k: tops_right(its) for k, its in tests.items()}
    base_right["right"] = tops_right(right_items)
    cached = {}
    if fits_path and fits_path.exists():
        for line in fits_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            cached[(r["arm"], r["seed"])] = r
    fits = []
    for seed in SEEDS:
        sets = {"checked": draw(checked_idx, fit_n, seed),
                "strict": draw(strict_idx, fit_n, seed + 50),
                "unchecked": draw(list(range(len(pool))), fit_n, seed + 100)}
        for arm in ARMS:
            fit = fam.train if arm == "original" else [items[i] for i in sets[arm]]
            if arm != "original":
                drawn[arm] += sets[arm]
            if (arm, seed) in cached:
                c = cached[(arm, seed)]
                for k in tests:
                    hits[arm][k] += c["hits"][k]
                broken[arm] += c["broken"]
                kls[arm].append(c["kl"])
                fits.append(c["row"])
                click.echo(f"seed {seed} {arm}: read from {fits_path}")
                continue
            torch.manual_seed(mgf.SEED + seed)
            always = Gate(hook, torch.zeros(int(w_out.shape[0])), 1.0, 0.0)
            corr = GatedLayer(graph, layer, int(w_out.shape[1]), int(w_out.shape[0]), always)
            t0 = time.monotonic()
            losses = train(runner, corr, Family(fit, [], fam.retain), LAMBDA, steps,
                           gentle=Gentle(mgf.MU, windows), lr=LAYER_LR, stop=STOP_SHARE,
                           replicate=seed)  # fmt: skip
            new = {}
            with corr:
                for k, its in tests.items():
                    new[k] = (~base_right[k] & tops_right(its)).tolist()
                    hits[arm][k] += new[k]
                gone = (base_right["right"] & ~tops_right(right_items)).tolist()
            broken[arm] += gone
            kls[arm].append(_kl(runner, corr, windows[:64]))
            fits.append({"table": "fit", "arm": arm, "seed": seed, "n": len(fit),
                         "steps": len(losses), "loss": round(losses[-1], 4),
                         "originals_fixed": round(sum(hits[arm]["originals"][-len(fam.train):])
                                                  / len(fam.train), 4)})  # fmt: skip
            if fits_path:
                with fits_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"arm": arm, "seed": seed, "hits": new, "broken": gone,
                                        "kl": kls[arm][-1], "row": fits[-1]}) + "\n")
            click.echo(f"seed {seed} {arm}: {len(fit)} prompts, {len(losses)} steps, "
                       f"{time.monotonic() - t0:.0f}s; {json.dumps(fits[-1])}")

    result = [arm_row(a, hits[a], broken[a], sum(kls[a]) / len(kls[a]), len(SEEDS))
              for a in ARMS]  # fmt: skip
    diffs = []
    for a, b in PAIRS_TESTED:
        for k in tests:
            d, lo, hi = mgf.paired_difference(hits[a][k], hits[b][k])
            diffs.append({"table": "difference", "a": a, "b": b, "set": k,
                          "difference": round(d, 4), "low": round(lo, 4), "high": round(hi, 4)})
    flags = {"same_failure": same, "above_null": [s > cut for s in scores],
             "passed": passed, "passed_strict": strict}  # fmt: skip
    groups = group_rows([r["group"] for r in pool], scores, flags, drawn)
    meta = {"table": "metadata", "issue": 5240, "experiment": 3, "model": MODEL,
            "family": str(FAMILY), "wordings": str(WORDINGS), "pool": str(PAIRS),
            "fit_wordings": fit_w, "test_wordings": test_w, "route_units": ROUTE_UNITS,
            "consensus": core, "null_cut": round(cut, 4), "candidates": len(pool),
            "passed": sum(passed), "same_failure": sum(same),
            "strict_cut": round(floor, 4), "passed_strict": sum(strict), "proxy_fit_n": fit_n,
            "overlap_mean_pool": round(sum(scores) / len(scores), 4),
            "overlap_mean_originals": round(sum(orig_scores) / len(orig_scores), 4),
            "fit_n": FIT_N, "seeds": list(SEEDS), "lambda": LAMBDA, "mu": mgf.MU,
            "corpus_windows": 64, **{f"{k}_n": len(v) for k, v in tests.items()},
            "right_n": len(right_items), "bootstrap": mgf.BOOTSTRAP}  # fmt: skip
    all_rows = [meta, *groups, *fits, *result, *diffs]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
    for r in all_rows[1:]:
        click.echo(json.dumps(r))
    click.echo(f"wrote {len(all_rows)} rows → {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
