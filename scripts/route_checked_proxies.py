"""Do route-checked proxies make generic fixes (#5240, exp. 3)?

Issue #5238 §4 says that a fix is fitted on **proxy questions**, not on the original
questions, and that the original questions are a test. A proxy counts only when the base
model's route for it shares the original failure's route, above a random null. This script
asks what that check adds. It fits **one** corrector of the kind that experiments 5 and 6
use: one residual MLP block after the last block, λ = 0.1, μ = 1. It fits it on four fit
sets of equal size:

- **original:** the copy family's 155 train prompts, in the original wording (no proxies).
- **checked:** proxies whose route overlaps the originals' consensus route above the null.
  Also, the base model fails them in the same way: it copies the first clause's unit.
- **strict:** as checked, but the overlap must reach the overlap of 90% of the original
  questions themselves.
- **unchecked:** proxies drawn from the same pool with no check. This is the matched null.

The pool is what a proxy writer gives for these failures, from templates. It has the wrong
copies of #13748's new facts (``subject-unit-pairs.jsonl``) in the original wording. It has
them in the fit half of the 13 other wordings too. It also has the lone second clauses that the base
model gets wrong.

A route is the 20 MLP neurons with the largest |act × grad| at the last position. The
gradient is of the right unit's logit minus the copied unit's logit.
This is the ARC-Easy study's route.

The fits read the last block's states once (``proxy_checks.cached_fit``), because the
corrector's inputs do not depend on its weights.

    uv run python scripts/route_checked_proxies.py --out docs/analyses/route-checked-proxies.jsonl
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import click
import torch

from openinterpretability.harness.attention_kernels import exact_attention_grads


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
pc = _load("proxy_checks")

WORDINGS = Path("docs/analyses/copy-family-wordings.jsonl")
PAIRS = Path("docs/analyses/subject-unit-pairs.jsonl")
FIT_N = 155  # prompts in each fit set: the number of the original questions
SEEDS = (0, 1)  # draws of each proxy fit set, and the corrector's replicate
KL_WINDOWS = 64  # corpus windows of the KL measure
ARMS = ("original", "checked", "strict", "unchecked")
PAIRS_TESTED = (
    ("checked", "unchecked"),
    ("strict", "unchecked"),
    ("checked", "original"),
    ("unchecked", "original"),
)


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


def _route(  # long-function: hook, backward, rank; pragma: no cover
    model, tokenizer, prompt: str, right: str, wrong: str
) -> list[str]:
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

    def keep(la: int):
        """A hook that keeps layer ``la``'s activations and their gradient.

        Args:
            la: The layer.

        Returns:
            The hook.
        """

        def hook(_module, _inputs, out):
            """Keep the activations, and ask autograd to keep their gradient.

            Args:
                _module: The MLP's activation module.
                _inputs: Its inputs.
                out: Its output, the activations.
            """
            out.retain_grad()
            acts.append((la, out))

        return hook

    hooks = [layer.mlp.act.register_forward_hook(keep(la))
             for la, layer in enumerate(model.gpt_neox.layers)]  # fmt: skip
    try:
        ids = torch.tensor([tokenizer.encode(prompt)])
        embeds = model.gpt_neox.embed_in(ids).detach().requires_grad_(True)
        with exact_attention_grads(embeds.device):
            logits = model(inputs_embeds=embeds).logits[0, -1].float()
            (logits[token(tokenizer, right)] - logits[token(tokenizer, wrong)]).backward()
    finally:
        for h in hooks:
            h.remove()
    scored = []
    for la, out in acts:
        attr = (out[0, -1] * out.grad[0, -1]).abs().detach()
        vals, idx = attr.topk(pc.ROUTE_UNITS)
        scored += [(float(v), f"L{la}-N{int(i)}") for v, i in zip(vals, idx, strict=True)]
    scored.sort(key=lambda s: -s[0])
    return [u for _, u in scored[: pc.ROUTE_UNITS]]


@click.command()
@click.option("--out", type=click.Path(path_type=Path),
              default=Path("docs/analyses/route-checked-proxies.jsonl"))  # fmt: skip
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--steps", default=200, show_default=True, help="The corrector's most steps.")
@click.option(
    "--routes",
    "routes_path",
    type=click.Path(path_type=Path),
    default=None,
    help="A cache of the routes: read when it exists, else written.",
)
@click.option(
    "--fits",
    "fits_path",
    type=click.Path(path_type=Path),
    default=None,
    help="A cache of each fit's results: a new run skips the fits in it.",
)
@click.option(
    "--states",
    "states_path",
    type=click.Path(path_type=Path),
    default=None,
    help="A cache of the last block's states: read when it exists, else written.",
)
def main(  # long-function: one run; pragma: no cover
    out: Path,
    corpus: Path,
    steps: int,
    routes_path: Path | None,
    fits_path: Path | None,
    states_path: Path | None,
) -> None:
    """Check the proxies' routes, fit the corrector on each fit set, and write the rows.

    Args:
        out: Where to write the rows.
        corpus: The corpus of the gentle term and of the KL measure.
        steps: The corrector's most optimiser steps.
        routes_path: The routes' cache, or None for no cache.
        fits_path: The fits' cache, or None for no cache.
        states_path: The last block's states' cache, or None for no cache.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.fix.family import FAMILY, MODEL, Item, read_family, token, top_tokens
    from openinterpretability.fix.gated import Gate, GatedLayer, last_states, window_states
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
    fit_w, test_w = pc.split_wordings(other)
    click.echo(f"fit wordings: {fit_w}\ntest wordings: {test_w}")

    # The pool, the base model's answers, and the routes.
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines()]
    pool = pc.pool_rows([r for r in rows if r["table"] == "prompt"], {"original", *fit_w})
    tops = [tok.decode([t]) for t in top_tokens(model, tok, [r["prompt"] for r in pool])]
    started = time.monotonic()
    cache = {}
    if routes_path and routes_path.exists():
        cache = json.loads(routes_path.read_text(encoding="utf-8"))
        click.echo(f"read the routes from {routes_path}")
    with torch.enable_grad():
        orig_routes = cache.get("originals") or [
            _route(model, tok, i.prompt, i.right, i.copied) for i in fam.train
        ]
        routes = cache.get("pool") or []
        for n, (r, t) in enumerate(zip(pool[len(routes) :], tops[len(routes) :], strict=True), 1):
            routes.append(_route(model, tok, r["prompt"], r["right"], r["copied"] or t))
            if n % 200 == 0:
                eta = (time.monotonic() - started) / n * (len(pool) - n)
                click.echo(f"routes {n}/{len(pool)}, ETA {eta / 60:.1f} min")
    if routes_path and not cache:
        routes_path.write_text(json.dumps({"originals": orig_routes, "pool": routes}),
                               encoding="utf-8")  # fmt: skip
    core = pc.consensus(orig_routes)
    cut = pc.null_cut(orig_routes + routes)
    scores = [pc.overlap(r, core) for r in routes]
    same = [pc.same_failure(r, t) for r, t in zip(pool, tops, strict=True)]
    passed = [s > cut and f for s, f in zip(scores, same, strict=True)]
    orig_scores = [pc.overlap(r, core) for r in orig_routes]
    floor = pc.floor_cut(orig_scores)
    strict = [s >= floor and f for s, f in zip(scores, same, strict=True)]
    click.echo(f"null cut {cut:.3f}: {sum(passed)}/{len(pool)} candidates pass; "
               f"strict cut {floor:.3f}: {sum(strict)} pass")  # fmt: skip

    def as_item(r: dict, t: str) -> Item:
        """The candidate as a fit item: its copied unit, or the base model's answer.

        Args:
            r: The candidate's row.
            t: The base model's top token, decoded.

        Returns:
            The item.
        """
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

    # The last block's states, read once: the corrector's inputs do not depend on its weights.
    def head(x: torch.Tensor) -> torch.Tensor:
        """The model after the last block: the final norm and the unembedding.

        Args:
            x: The last block's states.

        Returns:
            The logits, as float32.
        """
        return model.get_output_embeddings()(model.gpt_neox.final_layer_norm(x)).float()

    def states(its: list) -> torch.Tensor:
        """The last block's states at each item's last position.

        Args:
            its: The items.

        Returns:
            The states, ``[n, hidden]``.
        """
        return last_states(model, tok, [i.prompt for i in its], hook)

    def ids(its: list, field: str) -> torch.Tensor:
        """Each item's token of ``field``: its right or its copied unit.

        Args:
            its: The items.
            field: ``right`` or ``copied``.

        Returns:
            The token ids.
        """
        return torch.tensor([token(tok, getattr(i, field)) for i in its])

    t0 = time.monotonic()
    if states_path and states_path.exists():
        test_states, pool_states, retain_states, win_states = torch.load(states_path)
    else:
        test_states = {k: states(its) for k, its in tests.items()}
        test_states["right"] = states(right_items)
        pool_states, retain_states = states(items), states(fam.retain)
        win_states = window_states(model, windows, hook, windows.numel())
        win_states = win_states.reshape(len(windows), windows.shape[1], -1)
        if states_path:
            torch.save((test_states, pool_states, retain_states, win_states), states_path)
    orig_states = test_states["originals"]
    test_right = {k: ids(its, "right") for k, its in tests.items()}
    test_right["right"] = ids(right_items, "right")
    click.echo(f"states read in {time.monotonic() - t0:.0f}s; windows {tuple(win_states.shape)}")

    @torch.no_grad()
    def tops_right(fix, k: str) -> torch.Tensor:
        """Whether the top token is the right unit, for each item of test set ``k``.

        Args:
            fix: The corrector, or None for the base model.
            k: The test set.

        Returns:
            One boolean for each item.
        """
        x = test_states[k]
        return head(x if fix is None else x + fix.term(x)).argmax(-1) == test_right[k]

    @torch.no_grad()
    def corpus_kl(fix) -> float:
        """The fix's mean token KL(base ‖ fixed) on the first windows.

        Args:
            fix: The corrector.

        Returns:
            The KL.
        """
        x = win_states[:KL_WINDOWS]
        base = torch.log_softmax(head(x), -1)
        new = torch.log_softmax(head(x + fix.term(x)), -1)
        return float((base.exp() * (base - new)).sum(-1).mean())

    base_right = {k: tops_right(None, k) for k in test_states}
    cached = {}
    if fits_path and fits_path.exists():
        for line in fits_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            cached[(r["arm"], r["seed"])] = r
    fits = []
    for seed in SEEDS:
        sets = {"checked": pc.draw(checked_idx, fit_n, seed),
                "strict": pc.draw(strict_idx, fit_n, seed + 50),
                "unchecked": pc.draw(list(range(len(pool))), fit_n, seed + 100)}  # fmt: skip
        for arm in ARMS:
            if arm == "original":
                fit, fit_states = list(fam.train), orig_states
            else:
                drawn[arm] += sets[arm]
                fit, fit_states = [items[i] for i in sets[arm]], pool_states[sets[arm]]
            if (arm, seed) in cached:
                c = cached[(arm, seed)]
                for k in tests:
                    hits[arm][k] += c["hits"][k]
                broken[arm] += c["broken"]
                kls[arm].append(c["kl"])
                fits.append(c["row"])
                click.echo(f"seed {seed} {arm}: read from {fits_path}")
                continue
            always = Gate(hook, torch.zeros(int(w_out.shape[0])), 1.0, 0.0)
            corr = GatedLayer(graph, layer, int(w_out.shape[1]), int(w_out.shape[0]), always,
                              seed=mgf.SEED + seed)  # fmt: skip
            t0 = time.monotonic()
            losses = pc.cached_fit(corr, head, (fit_states, ids(fit, "right"), ids(fit, "copied")),
                                retain_states, win_states, steps, LAMBDA, mgf.MU, LAYER_LR,
                                STOP_SHARE, replicate=seed)  # fmt: skip
            new = {k: (~base_right[k] & tops_right(corr, k)).tolist() for k in tests}
            for k in tests:
                hits[arm][k] += new[k]
            gone = (base_right["right"] & ~tops_right(corr, "right")).tolist()
            broken[arm] += gone
            kls[arm].append(corpus_kl(corr))
            fits.append(
                {
                    "table": "fit",
                    "arm": arm,
                    "seed": seed,
                    "n": len(fit),
                    "steps": len(losses),
                    "loss": round(losses[-1], 4),
                    "originals_fixed": round(sum(new["originals"]) / len(fam.train), 4),
                }
            )
            if fits_path:
                with fits_path.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "arm": arm,
                                "seed": seed,
                                "hits": new,
                                "broken": gone,
                                "kl": kls[arm][-1],
                                "row": fits[-1],
                            }
                        )
                        + "\n"
                    )
            click.echo(
                f"seed {seed} {arm}: {len(fit)} prompts, {len(losses)} steps, "
                f"{time.monotonic() - t0:.0f}s; {json.dumps(fits[-1])}"
            )

    result = [arm_row(a, hits[a], broken[a], sum(kls[a]) / len(kls[a]), len(SEEDS))
              for a in ARMS]  # fmt: skip
    diffs = []
    for a, b in PAIRS_TESTED:
        for k in tests:
            d, lo, hi = mgf.paired_difference(hits[a][k], hits[b][k])
            diffs.append(
                {
                    "table": "difference",
                    "a": a,
                    "b": b,
                    "set": k,
                    "difference": round(d, 4),
                    "low": round(lo, 4),
                    "high": round(hi, 4),
                }
            )
    flags = {"same_failure": same, "above_null": [s > cut for s in scores],
             "passed": passed, "passed_strict": strict}  # fmt: skip
    groups = pc.group_rows([r["group"] for r in pool], scores, flags, drawn)
    meta = {"table": "metadata", "issue": 5240, "experiment": 3, "model": MODEL,
            "family": str(FAMILY), "wordings": str(WORDINGS), "pool": str(PAIRS),
            "fit_wordings": fit_w, "test_wordings": test_w, "route_units": pc.ROUTE_UNITS,
            "consensus": core, "null_cut": round(cut, 4), "candidates": len(pool),
            "passed": sum(passed), "same_failure": sum(same),
            "strict_cut": round(floor, 4), "passed_strict": sum(strict), "proxy_fit_n": fit_n,
            "overlap_mean_pool": round(sum(scores) / len(scores), 4),
            "overlap_mean_originals": round(sum(orig_scores) / len(orig_scores), 4),
            "fit_n": FIT_N, "seeds": list(SEEDS), "lambda": LAMBDA, "mu": mgf.MU,
            "corpus_windows": KL_WINDOWS, "fits": "cached states",
            **{f"{k}_n": len(v) for k, v in tests.items()},
            "right_n": len(right_items), "bootstrap": mgf.BOOTSTRAP}  # fmt: skip
    all_rows = [meta, *groups, *fits, *result, *diffs]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
    for r in all_rows[1:]:
        click.echo(json.dumps(r))
    click.echo(f"wrote {len(all_rows)} rows → {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
