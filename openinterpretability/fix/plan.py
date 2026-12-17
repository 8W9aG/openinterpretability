"""The fix planner: a ladder of fix techniques on one failure family (#13180, #5220).

The planner fits each rung of the ladder, from the most general technique to the most
specific (maintainer, 2026-12-09):

1. **E**: a few-shot prefix, with no weight change.
2. **F**: a closed-form edit with MEMIT, and **F-alpha** with AlphaEdit, which keeps the
   retain prompts' keys unchanged.
3. Low-rank fits on each candidate site, at each rank. The sites are the fact layers' MLPs
   (B), every MLP (C), the early MLPs, and random sets of early heads and of all heads.
4. **layer**: a whole new layer after one block, trained only until the fit prompts answer
   right (maintainer, 2026-12-13). Each placement is a setting.
5. The controls: the copy heads (A), random heads with B's parameter count (D) and B on
   random units (P). The planner fits and reports them, but never chooses them.

Each trained fit is gentle (μ = 1 × KL on ordinary text), and it is repeated for each
training replicate, which moves its random streams. E and F have no randomness, so they run
once. The gate refits a fit at μ = :data:`REFIT_MU` in two cases. One is a text change
over :data:`GATE_KL`. The other is fewer than :data:`GATE_KEPT` of the right copies kept.
Both fits are kept.

The data are two files. The family file (``docs/analyses/copy-family.jsonl``) gives the
train and retain splits. The wordings file (``docs/analyses/copy-family-wordings.jsonl``)
gives the same facts in other words. The wordings other than ``original`` are split into
two folds. Each fit trains on the original wording and one fold. It is scored on the other
fold and on the original wording's held-out prompts. Its **generality** pools those unseen
failures. Its **interference** is the token KL(base ‖ fixed) on corpus windows.
``frontier.py`` then chooses the fix: the least interference above a floor of generality.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch

from openinterpretability.fix.family import Family, Layout
from openinterpretability.fix.measures import measure
from openinterpretability.fix.wordings import Wordings, fit_family, folds

GATE_KL, GATE_KEPT = 0.1, 0.95  # the gate: a fit past either is refitted (#5220)
MU, REFIT_MU = 1.0, 3.0  # the KL weights of a gentle fit and of its refit
LAMBDA = 0.1  # the weight of the retain KL term
HEADS_SEED, HEADS_N = 1, 13  # the draw of the random head sets, and their size
F_BATCH = 8  # windows in each forward pass of F's second moment, so the logits fit the GPU
CONTROLS = ("A", "D", "P")


@dataclass(frozen=True)
class Rung:
    """One technique of the ladder.

    Attributes:
        name: The rung, such as ``B`` or ``mlp-early``.
        kind: ``prefix`` (E), ``closed`` (F), ``trained``, ``layer`` (K), ``written`` (G),
            ``table`` (H), ``corrector`` (I) or ``circuit`` (J).
        arm: The arm of ``fix/arms.py`` that fits it, or F's variant (``memit`` or
            ``alphaedit``).
        sites: The weights it changes, as ``(target, head)``, or None for the arm's own.
        placebo: True when it is fitted on random units (P).
        placements: For ``layer``, the blocks that the new layer can follow.
    """

    name: str
    kind: str
    arm: str = "B"
    sites: tuple[tuple[str, int | None], ...] | None = None
    placebo: bool = False
    placements: tuple[int, ...] = ()

    @property
    def trains(self) -> bool:
        """True for a rung that trains, so that it has replicates and the gate.

        Examples:
            >>> [Rung(n, k).trains for n, k in [("B", "trained"), ("K", "layer"), ("F", "closed")]]
            [True, True, False]
        """
        return self.kind in ("trained", "layer", "corrector", "circuit")

    @property
    def control(self) -> bool:
        """True for a rung that tests the method. A control is never chosen.

        Examples:
            >>> Rung("P", "trained").control, Rung("B", "trained").control
            (True, False)
        """
        return self.name in CONTROLS


def ladder(layout: Layout, layers: int, heads: int, seed: int = HEADS_SEED,
           n_heads: int = HEADS_N) -> list[Rung]:  # fmt: skip
    """The rungs, most general first, then the controls.

    Args:
        layout: Where the arms act: the copy heads and the fact layers.
        layers: The model's layer count.
        heads: Heads in each layer.
        seed: The seed of the random head sets.
        n_heads: Heads in each random set.

    Returns:
        The rungs in the order that the planner fits them.

    Examples:
        >>> rungs = ladder(Layout(), layers=6, heads=8)
        >>> " ".join(r.name for r in rungs)
        'E F F-alpha B C mlp-early heads-early heads-all layer G H I J A D P'
        >>> [r.name for r in rungs if r.control]
        ['A', 'D', 'P']
        >>> rungs[5].sites
        (('blocks.0.mlp.W_out', None), ('blocks.1.mlp.W_out', None), ('blocks.2.mlp.W_out', None))
        >>> len(rungs[6].sites), len(rungs[7].sites)
        (13, 13)
    """
    early = range(max(1, layers // 2))

    def random_heads(span) -> tuple[tuple[str, int | None], ...]:
        """``n_heads`` random heads of the layers in ``span``, outside the copy heads.

        Args:
            span: The layers.
        """
        pool = [(f"blocks.{layer}.attn.W_O", h) for layer in span for h in range(heads)
                if (layer, h) not in layout.copy_heads]  # fmt: skip
        random.Random(seed).shuffle(pool)
        return tuple(pool[:n_heads])

    mlp = lambda span: tuple((f"blocks.{layer}.mlp.W_out", None) for layer in span)  # noqa: E731
    return [Rung("E", "prefix"), Rung("F", "closed", "memit"),
            Rung("F-alpha", "closed", "alphaedit"),
            Rung("B", "trained", "B"), Rung("C", "trained", "C"),
            Rung("mlp-early", "trained", sites=mlp(early)),
            Rung("heads-early", "trained", sites=random_heads(early)),
            Rung("heads-all", "trained", sites=random_heads(range(layers))),
            Rung("layer", "layer", placements=tuple(range(layers))),
            Rung("G", "written"), Rung("H", "table"), Rung("I", "corrector"),
            Rung("J", "circuit"),
            Rung("A", "trained", "A"), Rung("D", "trained", "D"),
            Rung("P", "trained", "B", placebo=True)]  # fmt: skip


def gate_failed(row: dict, gate_kl: float = GATE_KL, gate_kept: float = GATE_KEPT) -> bool:
    """True when a fit changed ordinary text too much, or broke too many right copies.

    Args:
        row: The fit's row, with ``interference`` and ``heldout_right_kept``.
        gate_kl: The highest text change that passes.
        gate_kept: The lowest share of right copies kept that passes.

    Returns:
        Whether the fit must be refitted.

    Examples:
        >>> gate_failed({"interference": 0.1, "heldout_right_kept": 0.95})
        False
        >>> gate_failed({"interference": 0.11, "heldout_right_kept": 1.0})
        True
        >>> gate_failed({"interference": 0.0, "heldout_right_kept": 0.94})
        True
    """
    return row["interference"] > gate_kl or row["heldout_right_kept"] < gate_kept


def steps(rungs: list[Rung], ranks: tuple[int, ...], n_folds: int = 2,
          replicates: int = 1) -> Iterator[tuple]:  # fmt: skip
    """Each first fit of the plan, in order, as ``(rung, rank, fold, replicate)``.

    E has no rank, and F's ranks are ``ranks`` and the edit as solved (None). A ``layer``
    rung's rank is its placement. E and F have one replicate.

    Args:
        rungs: The ladder.
        ranks: The ranks of the trained and closed-form rungs.
        n_folds: The folds.
        replicates: The training replicates of each trained fit.

    Yields:
        ``(rung, rank, fold, replicate)``.

    Examples:
        >>> rs = [Rung("E", "prefix"), Rung("F", "closed"), Rung("B", "trained"),
        ...       Rung("layer", "layer", placements=(2,))]
        >>> got = [(r.name, k, f, n) for r, k, f, n in steps(rs, (1,), 1, 2)]
        >>> got  # doctest: +NORMALIZE_WHITESPACE
        [('E', None, 0, 0), ('F', 1, 0, 0), ('F', None, 0, 0), ('B', 1, 0, 0), ('B', 1, 0, 1),
         ('layer', 2, 0, 0), ('layer', 2, 0, 1)]
    """
    for rung in rungs:
        rank_list = {"prefix": (None,), "closed": (*ranks, None), "layer": rung.placements,
                     "written": (None,), "corrector": (None,), "table": (None,),
                     "circuit": (None,)}.get(
            rung.kind, ranks)  # fmt: skip
        for rank in rank_list:
            for fold in range(n_folds):
                for replicate in range(replicates if rung.trains else 1):
                    yield rung, rank, fold, replicate


def setting(rung: Rung, rank: int | None, gated: bool) -> str:
    """The name of a setting: its rung, its rank and whether it went through the gate.

    Args:
        rung: The rung.
        rank: The rank, or None.
        gated: True for the gate's choice, False for the gentle fit.

    Returns:
        A name such as ``B-r1-mu1`` or ``B-r1-gated``.

    Examples:
        >>> setting(Rung("B", "trained"), 1, False), setting(Rung("B", "trained"), 4, True)
        ('B-r1-mu1', 'B-r4-gated')
        >>> setting(Rung("E", "prefix"), None, False), setting(Rung("F", "closed"), None, False)
        ('E', 'F-full')
        >>> setting(Rung("layer", "layer"), 3, True), setting(Rung("I", "corrector"), None, False)
        ('layer3-gated', 'I-mu1')
    """
    if rung.kind in ("prefix", "table", "written"):
        return rung.name
    if rung.kind == "layer":
        return f"{rung.name}{rank}-{'gated' if gated else 'mu1'}"
    if rung.kind in ("corrector", "circuit"):
        return f"{rung.name}-{'gated' if gated else 'mu1'}"
    if rung.kind == "closed":
        return f"{rung.name}-r{rank}" if rank is not None else f"{rung.name}-full"
    return f"{rung.name}-r{rank}-{'gated' if gated else 'mu1'}"


def plan_rows(fits: list[dict]) -> list[dict]:
    """The plan's rows for the frontier: each fit as its setting, and each gated setting.

    A trained setting gives two points. One is the gentle fit (``mu1``). The other is the
    gate's choice (``gated``): the refit in the folds where the gate failed, else the gentle
    fit. A ``gated`` point is left out when no fold was refitted, because it would be the
    ``mu1`` point again. A stack's row (``fix/stack.py``) has a ``base``. Its setting is
    ``<base>+<setting>``, and it has no ``gated`` point.

    Args:
        fits: The fit rows, each with ``rung``, ``rank``, ``fold``, ``mu`` and the measures.

    Returns:
        Rows with ``setting``, ``rung``, ``fold``, ``replicate``, ``generality``,
        ``interference``, ``control`` and ``draft``. ``rung`` is that of the last arm.

    Examples:
        >>> f = [{"rung": "B", "kind": "trained", "rank": 1, "fold": 0, "mu": 1.0,
        ...       "generality": 0.8, "interference": 0.2, "control": False, "draft": "a"},
        ...      {"rung": "B", "kind": "trained", "rank": 1, "fold": 0, "mu": 3.0,
        ...       "generality": 0.7, "interference": 0.05, "control": False, "draft": "b"}]
        >>> [(r["setting"], r["generality"]) for r in plan_rows(f)]
        [('B-r1-mu1', 0.8), ('B-r1-gated', 0.7)]
    """
    out: list[dict] = []
    groups: dict[tuple, dict[float, dict]] = {}
    for f in fits:
        key = (f["rung"], f["kind"], f["rank"], f["fold"], f.get("replicate", 0), f.get("base"))
        groups.setdefault(key, {})[f["mu"]] = f
    keep = ("generality", "interference", "control", "draft")
    refitted = {(k[0], k[2], k[5]) for k, by_mu in groups.items() if REFIT_MU in by_mu}
    for (name, kind, rank, fold, replicate, base), by_mu in groups.items():
        rung = Rung(name, kind)
        first = by_mu[min(by_mu)]
        where = {"rung": name, "fold": fold, "replicate": replicate}
        alone = setting(rung, rank, False)
        out.append({"setting": f"{base}+{alone}" if base else alone, **where,
                    **{k: first[k] for k in keep}, "prefix": first.get("prefix")})  # fmt: skip
        if rung.trains and (name, rank, base) in refitted and not base:
            chosen = by_mu.get(REFIT_MU, first)
            out.append({
                "setting": setting(rung, rank, True), **where,
                **{k: chosen[k] for k in keep}, "prefix": chosen.get("prefix"),
            })  # fmt: skip
    return out


def row_key(row: dict) -> tuple:
    """The key of a fit row in a plan's ``done`` rows: a stack's key also has its base.

    Args:
        row: The fit row.

    Returns:
        ``(rung, rank, fold, mu, replicate)``, then ``base`` for a stack.

    Examples:
        >>> row_key({"rung": "H", "rank": None, "fold": 0, "mu": 1.0})
        ('H', None, 0, 1.0, 0)
        >>> row_key({"rung": "H", "rank": None, "fold": 0, "mu": 1.0, "base": "F-full"})
        ('H', None, 0, 1.0, 0, 'F-full')
    """
    key = (row["rung"], row["rank"], row["fold"], row["mu"], row.get("replicate", 0))
    return (*key, row["base"]) if row.get("base") else key


def chosen_draft(rows: list[dict], chosen: str | None) -> str | None:
    """The draft of the chosen fit on fold 0 and replicate 0, the patch that the plan proposes.

    Args:
        rows: The plan rows, as :func:`plan_rows` gives them.
        chosen: The chosen setting, or None.

    Returns:
        The draft's path, or None when there is no choice or the choice has no patch (E).

    Examples:
        >>> rows = [{"setting": "B-r1-mu1", "fold": 1, "draft": "f1.json"},
        ...         {"setting": "B-r1-mu1", "fold": 0, "draft": "f0.json"}]
        >>> chosen_draft(rows, "B-r1-mu1"), chosen_draft(rows, None), chosen_draft(rows, "E")
        ('f0.json', None, None)
    """
    return next((r["draft"] for r in rows if r["setting"] == chosen and r["fold"] == 0
                 and r.get("replicate", 0) == 0), None)  # fmt: skip


def run_ladder(rungs: list[Rung], ranks: tuple[int, ...], fit: Callable[..., dict],
               done: dict[tuple, dict], n_folds: int = 2,
               replicates: int = 1) -> Iterator[dict]:  # fmt: skip
    """Each new fit row of the plan, in ladder order, with the gate's refits.

    Args:
        rungs: The ladder.
        ranks: The ranks.
        fit: Fits one ``(rung, rank, fold, mu, replicate)`` and returns its row.
        done: The rows of an earlier run, by ``(rung, rank, fold, mu, replicate)``. They are
            not fitted again.
        n_folds: The folds.
        replicates: The training replicates.

    Yields:
        Each row that ``fit`` returns.
    """
    for rung, rank, fold, replicate in steps(rungs, ranks, n_folds, replicates):
        for mu in (MU, REFIT_MU) if rung.trains else (MU,):
            key = (rung.name, rank, fold, mu, replicate)
            if mu == REFIT_MU and not gate_failed(done[(rung.name, rank, fold, MU, replicate)]):
                break
            if key not in done:
                done[key] = fit(rung, rank, fold, mu, replicate)
                yield done[key]


@dataclass
class Context:
    """What every fit of one plan shares.

    Attributes:
        runner: The base model's runner, with no gradient on its weights.
        model_name: The base model's name.
        wordings: The prompts and splits.
        layout: Where the arms act.
        test: The text change's corpus windows, ``[n, length]``.
        train: The gentle term's corpus windows.
        batches: F's corpus windows, in small batches.
        out: The plan's folder.
        steps: The optimiser steps of each trained fit.
    """

    runner: object
    model_name: str
    wordings: Wordings
    layout: Layout
    test: torch.Tensor
    train: torch.Tensor
    batches: list[torch.Tensor]
    out: Path
    steps: int

    @property
    def folds(self) -> list[list[str]]:
        """The two folds of the wordings."""
        return folds(list(self.wordings.wrong))


def train_rung(ctx: Context, rung: Rung, rank: int | None, fam: Family, mu: float,
               replicate: int):  # fmt: skip
    """Fit one rung that changes weights (F, a trained rung or a new layer) on ``fam``.

    Args:
        ctx: The plan.
        rung: The rung. It is not E.
        rank: The rank, the placement of a new layer, or None for F as solved.
        fam: The family that the fit trains on.
        mu: The KL weight of a trained fit.
        replicate: The training replicate.

    Returns:
        The fit.
    """
    from openinterpretability.fix.arms import Gentle, Site, fit_trained
    from openinterpretability.fix.circuit import fit_circuit
    from openinterpretability.fix.closed_form import fit_closed_form
    from openinterpretability.fix.gated import fit_gated
    from openinterpretability.fix.layer import fit_layer
    from openinterpretability.fix.table import fit_table
    from openinterpretability.fix.written import fit_written

    if rung.kind == "closed":
        return fit_closed_form(ctx.runner, fam, ctx.layout, ctx.batches, rank, rung.arm)
    if rung.kind == "layer":
        return fit_layer(ctx.runner, fam, rank, LAMBDA, ctx.steps, Gentle(mu, ctx.train),
                         replicate)  # fmt: skip
    if rung.kind == "written":
        return fit_written(ctx.runner, fam, ctx.layout, ctx.train)
    if rung.kind == "table":
        return fit_table(ctx.runner, fam, ctx.layout, ctx.train)
    if rung.kind == "corrector":
        return fit_gated(ctx.runner, fam, ctx.train, LAMBDA, ctx.steps, Gentle(mu, ctx.train),
                         replicate)  # fmt: skip
    if rung.kind == "circuit":
        return fit_circuit(ctx.runner, fam, LAMBDA, ctx.steps, Gentle(mu, ctx.train), replicate)
    chosen = [Site(t, h) for t, h in rung.sites] if rung.sites else None
    return fit_trained(ctx.runner, rung.arm, fam, ctx.layout, LAMBDA, rank, ctx.steps,
                       Gentle(mu, ctx.train), chosen, replicate)  # fmt: skip


def write_draft(ctx: Context, fit, fam: Family) -> tuple[Path, list]:
    """Write ``fit`` as a draft patch under the plan's folder, and check it at zero strength.

    Args:
        ctx: The plan.
        fit: The fit, with its file stem in ``fit.arm``.
        fam: The family that it trained on, which the draft's message lists.

    Returns:
        The draft's path, and its replayed ops.
    """
    from openinterpretability.fix.family import checked, draft

    model = ctx.runner.model
    path = ctx.out / "drafts" / f"{fit.arm}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    revision = getattr(model.config, "_commit_hash", None) or "main"
    path.write_text(json.dumps(draft(fit, f"{ctx.model_name}@{revision}", fam)) + "\n",
                    encoding="utf-8")  # fmt: skip
    return path, checked(path, model)[1]


def fit_one(ctx: Context, rung: Rung, rank: int | None, fold: int, mu: float,
            replicate: int = 0) -> dict:  # fmt: skip
    """Fit one rung on one fold, measure it, and return its row.

    Args:
        ctx: The plan.
        rung: The rung.
        rank: The rank, the placement of a new layer, or None for E and for F as solved.
        fold: The fold that the fit trains on. The other fold is unseen.
        mu: The KL weight of a trained fit.
        replicate: The training replicate.

    Returns:
        The fit's row.
    """
    from openinterpretability.fix.family import few_shot
    from openinterpretability.fix.removal import placebo

    fam = fit_family(ctx.wordings, ctx.folds[fold])
    if rung.placebo:
        fam = placebo(fam)
    prefix, ops, path, steps_taken = "", None, None, None
    if rung.kind == "prefix":
        prefix = few_shot(fam)
    else:
        fit = train_rung(ctx, rung, rank, fam, mu, replicate)
        steps_taken = len(fit.losses) or None
        fit.arm = (f"{rung.name}-r{rank if rank is not None else 'full'}-f{fold}"
                   f"-s{replicate}-mu{mu:g}")  # fmt: skip
        path, ops = write_draft(ctx, fit, fam)
    row = {"rung": rung.name, "kind": rung.kind, "rank": rank, "fold": fold, "mu": mu,
           "replicate": replicate, "control": rung.control, "steps": steps_taken}  # fmt: skip
    return {
        **row,
        **measure(ctx, fam, fold, ops, prefix),
        "draft": str(path) if path else None,
        "prefix": prefix or None,
    }
