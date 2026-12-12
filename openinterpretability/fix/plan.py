"""The fix planner: a ladder of fix techniques on one failure family (#13180, #5220).

The planner fits each rung of the ladder, from the most general technique to the most
specific (maintainer, 2026-12-09):

1. **E**: a few-shot prefix, with no weight change.
2. **F**: a closed-form edit with MEMIT, and **F-alpha** with AlphaEdit, which keeps the
   retain prompts' keys unchanged.
3. Low-rank fits on each candidate site, at each rank: the fact layers' MLPs (B), every MLP
   (C), the early MLPs, a random set of early heads and a random set of all heads.
4. The controls: the copy heads (A), random heads with B's parameter count (D) and B on
   random units (P). The planner fits and reports them, but never chooses them.

Each trained fit is gentle (μ = 1 × KL on ordinary text). A fit with a text change over
:data:`GATE_KL`, or with fewer than :data:`GATE_KEPT` of the right copies kept, is refitted
at μ = :data:`REFIT_MU`. Both fits are kept.

The data are a family file (``docs/analyses/copy-family.jsonl``, its train and retain splits)
and a wordings file (``docs/analyses/copy-family-wordings.jsonl``, the same facts in other
words). The wordings other than ``original`` are split into two folds. Each fit is fitted on
the original wording and one fold, and scored on the other fold and on the original
wording's held-out prompts. Its **generality** pools those unseen failures. Its
**interference** is the token KL(base ‖ fixed) on corpus windows. ``frontier.py`` then
chooses the knee.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import torch

from openinterpretability.fix.family import Family, Item, Layout, token

GATE_KL, GATE_KEPT = 0.1, 0.95  # the gate: a fit past either is refitted (#5220)
MU, REFIT_MU = 1.0, 3.0  # the KL weights of a gentle fit and of its refit
LAMBDA = 0.1  # the weight of the retain KL term
FOLD_SEED = 11  # the split of the wordings into folds (the #7007 pilot's seed)
HEADS_SEED, HEADS_N = 1, 13  # the draw of the random head sets, and their size
KL_BATCH = 4  # corpus windows in each forward pass of the text change
TRAIN_WINDOW, TRAIN_DOC_TOKENS = 128, 2048  # the gentle term's windows, and tokens per document
F_BATCH = 8  # windows in each forward pass of F's second moment, so the logits fit the GPU
CONTROLS = ("A", "D", "P")


@dataclass(frozen=True)
class Rung:
    """One technique of the ladder.

    Attributes:
        name: The rung, such as ``B`` or ``mlp-early``.
        kind: ``prefix`` (E), ``closed`` (F) or ``trained``.
        arm: The arm of ``fix/arms.py`` that fits it, or F's variant (``memit`` or
            ``alphaedit``).
        sites: The weights it changes, as ``(target, head)``, or None for the arm's own.
        placebo: True when it is fitted on random units (P).
    """

    name: str
    kind: str
    arm: str = "B"
    sites: tuple[tuple[str, int | None], ...] | None = None
    placebo: bool = False

    @property
    def control(self) -> bool:
        """True for a rung that tests the method. A control is never chosen."""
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
        >>> [r.name for r in rungs]  # doctest: +NORMALIZE_WHITESPACE
        ['E', 'F', 'F-alpha', 'B', 'C', 'mlp-early', 'heads-early', 'heads-all', 'A', 'D', 'P']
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
            Rung("A", "trained", "A"), Rung("D", "trained", "D"),
            Rung("P", "trained", "B", placebo=True)]  # fmt: skip


@dataclass
class Wordings:
    """The family's prompts in each wording, and the family's splits by fact pair.

    Attributes:
        wrong: The wrong copies of each wording, in the order of the pairs.
        right: The right copies of each wording.
        train_pairs: The ``(first, second)`` subjects of the family's train prompts.
        retain_pairs: Those of its retain prompts.
        train: The family's train prompts, in its file's order.
    """

    wrong: dict[str, list[dict]]
    right: dict[str, list[dict]]
    train_pairs: set[tuple[str, str]]
    retain_pairs: set[tuple[str, str]]
    train: list[Item] = field(default_factory=list)


def pair(row: dict) -> tuple[str, str]:
    """The fact pair of a row: its two subjects.

    Args:
        row: A family or wordings row.

    Returns:
        ``(first, second)``.

    Examples:
        >>> pair({"first": "ant", "second": "year"})
        ('ant', 'year')
    """
    return row["first"], row["second"]


def item(row: dict) -> Item:
    """A row as an :class:`Item`.

    Args:
        row: A family or wordings row.

    Returns:
        The prompt with its right and copied units.

    Examples:
        >>> item({"prompt": "p", "right": " a", "copied": " b"})
        Item(prompt='p', right=' a', copied=' b')
    """
    return Item(row["prompt"], row["right"], row["copied"])


def read_wordings(family: Path, wordings: Path) -> Wordings:
    """The wordings file's prompts, with the family file's splits.

    Args:
        family: The family file, whose splits say which pairs are fitted and kept.
        wordings: The wordings file. It must hold the ``original`` wording.

    Returns:
        The prompts and splits.

    Raises:
        ValueError: The wordings file has no ``original`` wording.
    """
    rows = [json.loads(line) for line in family.read_text(encoding="utf-8").splitlines()]
    prompts = [r for r in rows if r.get("table") == "prompt"]
    out = Wordings({}, {}, {pair(r) for r in prompts if r["split"] == "train"},
                   {pair(r) for r in prompts if r["split"] == "retain"},
                   [item(r) for r in prompts if r["split"] == "train"])  # fmt: skip
    for line in wordings.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("table") != "wording":
            continue
        kind = out.wrong if row["kind"] == "wrong_copy" else out.right
        kind.setdefault(row["wording"], []).append(row)
    if "original" not in out.wrong:
        raise ValueError(f"{wordings} has no 'original' wording")
    for name in out.wrong.keys() - out.right.keys():
        out.right[name] = []
    return out


def folds(names: list[str], seed: int = FOLD_SEED) -> list[list[str]]:
    """The wordings other than ``original``, shuffled and split into two folds.

    Args:
        names: Every wording, in the file's order.
        seed: The seed of the shuffle.

    Returns:
        Two folds. The first has the extra wording when the count is odd.

    Examples:
        >>> folds(["original", "a", "b", "c"], seed=0)
        [['a', 'c'], ['b']]
    """
    other = [n for n in names if n != "original"]
    random.Random(seed).shuffle(other)
    half = (len(other) + 1) // 2
    return [other[:half], other[half:]]


def fit_family(w: Wordings, fold: list[str]) -> Family:
    """The family that one fold's fit trains on.

    The train prompts are the fold's wrong copies of the family's train pairs, then the
    family's own train prompts. The retain prompts are the right copies of the retain pairs,
    in the original wording and the fold.

    Args:
        w: The wordings.
        fold: The wordings of the fold.

    Returns:
        The family, with no held-out prompts.
    """
    train = [item(r) for n in fold for r in w.wrong[n] if pair(r) in w.train_pairs]
    seen = {i.prompt for i in train}
    train += [i for i in w.train if i.prompt not in seen]
    retain = [item(r) for n in ["original", *fold] for r in w.right[n]
              if pair(r) in w.retain_pairs]  # fmt: skip
    return Family(train, [], retain, [])


def unseen(w: Wordings, names: list[str]) -> tuple[list[dict], list[dict]]:
    """The wrong and right copies of ``names`` that no fit used.

    Args:
        w: The wordings.
        names: The wordings to read.

    Returns:
        The wrong copies off the train pairs, and the right copies off the retain pairs.
    """
    wrong = [r for n in names for r in w.wrong[n] if pair(r) not in w.train_pairs]
    right = [r for n in names for r in w.right[n] if pair(r) not in w.retain_pairs]
    return wrong, right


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


def pooled(heldout: float, n_heldout: int, wordings: float, n_wordings: int) -> float:
    """The share of all unseen failures fixed, from the two parts' shares and counts.

    Args:
        heldout: The share of the original wording's held-out failures fixed.
        n_heldout: Their count.
        wordings: The share of the unseen fold's failures fixed.
        n_wordings: Their count.

    Returns:
        The pooled share.

    Examples:
        >>> pooled(1.0, 100, 0.5, 300)
        0.625
    """
    return (heldout * n_heldout + wordings * n_wordings) / (n_heldout + n_wordings)


def steps(rungs: list[Rung], ranks: tuple[int, ...], n_folds: int = 2) -> Iterator[tuple]:
    """Each first fit of the plan, in order, as ``(rung, rank, fold)``.

    E has no rank, and F's ranks are ``ranks`` and the edit as solved (None).

    Args:
        rungs: The ladder.
        ranks: The ranks of the trained and closed-form rungs.
        n_folds: The folds.

    Yields:
        ``(rung, rank, fold)``.

    Examples:
        >>> rs = [Rung("E", "prefix"), Rung("F", "closed"), Rung("B", "trained")]
        >>> [(r.name, k, f) for r, k, f in steps(rs, (1,), 1)]
        [('E', None, 0), ('F', 1, 0), ('F', None, 0), ('B', 1, 0)]
    """
    for rung in rungs:
        rank_list = (None,) if rung.kind == "prefix" else (*ranks, None) if rung.kind == "closed" \
            else ranks  # fmt: skip
        for rank in rank_list:
            for fold in range(n_folds):
                yield rung, rank, fold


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
    """
    if rung.kind == "prefix":
        return rung.name
    if rung.kind == "closed":
        return f"{rung.name}-r{rank}" if rank is not None else f"{rung.name}-full"
    return f"{rung.name}-r{rank}-{'gated' if gated else 'mu1'}"


def plan_rows(fits: list[dict]) -> list[dict]:
    """The plan's rows for the frontier: each fit as its setting, and each gated setting.

    A trained setting gives two points: the gentle fit (``mu1``), and the gate's choice
    (``gated``), which is the refit in the folds where the gate failed. A ``gated`` point is
    left out when no fold was refitted, because it would be the ``mu1`` point again.

    Args:
        fits: The fit rows, each with ``rung``, ``rank``, ``fold``, ``mu`` and the measures.

    Returns:
        Rows with ``setting``, ``fold``, ``generality``, ``interference``, ``control`` and
        ``draft``.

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
        groups.setdefault((f["rung"], f["kind"], f["rank"], f["fold"]), {})[f["mu"]] = f
    keep = ("generality", "interference", "control", "draft")
    refitted = {(k[0], k[2]) for k, by_mu in groups.items() if REFIT_MU in by_mu}
    for (name, kind, rank, fold), by_mu in groups.items():
        rung = Rung(name, kind)
        first = by_mu[min(by_mu)]
        out.append({"setting": setting(rung, rank, False), "fold": fold,
                    **{k: first[k] for k in keep}})  # fmt: skip
        if kind == "trained" and (name, rank) in refitted:
            chosen = by_mu.get(REFIT_MU, first)
            out.append({"setting": setting(rung, rank, True), "fold": fold,
                        **{k: chosen[k] for k in keep}})  # fmt: skip
    return out


def knee_draft(rows: list[dict], knee: str | None) -> str | None:
    """The draft of the knee's fit on fold 0, the patch that the plan proposes.

    Args:
        rows: The plan rows, as :func:`plan_rows` gives them.
        knee: The knee's setting, or None.

    Returns:
        The draft's path, or None when there is no knee or the knee has no patch (E).

    Examples:
        >>> rows = [{"setting": "B-r1-mu1", "fold": 1, "draft": "f1.json"},
        ...         {"setting": "B-r1-mu1", "fold": 0, "draft": "f0.json"}]
        >>> knee_draft(rows, "B-r1-mu1"), knee_draft(rows, None), knee_draft(rows, "E")
        ('f0.json', None, None)
    """
    return next((r["draft"] for r in rows if r["setting"] == knee and r["fold"] == 0), None)


def run_ladder(rungs: list[Rung], ranks: tuple[int, ...], fit: Callable[..., dict],
               done: dict[tuple, dict], n_folds: int = 2) -> Iterator[dict]:
    """Each new fit row of the plan, in ladder order, with the gate's refits.

    Args:
        rungs: The ladder.
        ranks: The ranks.
        fit: Fits one ``(rung, rank, fold, mu)`` and returns its row.
        done: The rows of an earlier run, by ``(rung, rank, fold, mu)``. They are not fitted
            again.
        n_folds: The folds.

    Yields:
        Each row that ``fit`` returns.
    """
    for rung, rank, fold in steps(rungs, ranks, n_folds):
        mus = (MU,) if rung.kind != "trained" else (MU, REFIT_MU)
        for mu in mus:
            key = (rung.name, rank, fold, mu)
            if mu == REFIT_MU and not gate_failed(done[(rung.name, rank, fold, MU)]):
                break
            if key not in done:
                done[key] = fit(rung, rank, fold, mu)
                yield done[key]


@torch.no_grad()
def text_change(model, windows: torch.Tensor, ops, batch: int = KL_BATCH) -> float:
    """The mean token KL(base ‖ patched) on ``windows``, with the patch ``ops``.

    Args:
        model: The base model.
        windows: The corpus windows, ``[n, length]``.
        ops: The patch's replayed ops, or None for no patch.
        batch: Windows in each forward pass.

    Returns:
        The KL. 0 when ``ops`` is None.
    """
    from openinterpretability.patches.apply import applied

    if ops is None:
        return 0.0
    total = 0.0
    for i in range(0, len(windows), batch):
        x = windows[i : i + batch]
        base = torch.log_softmax(model(x).logits.float(), -1)
        with applied(model, ops):
            logp = torch.log_softmax(model(x).logits.float(), -1)
        total += float((base.exp() * (base - logp)).sum(-1).mean()) * len(x)
    return total / len(windows)


def share_right(model, tokenizer, rows: list[dict], prefix: str = "") -> float:
    """The share of ``rows`` whose top token is the right unit.

    Args:
        model: The model, with any patch applied.
        tokenizer: Its tokenizer.
        rows: The prompts.
        prefix: Text put before each prompt, for E.

    Returns:
        The share, or 0.0 for no rows.
    """
    from openinterpretability.fix.family import top_tokens

    if not rows:
        return 0.0
    got = top_tokens(model, tokenizer, [prefix + r["prompt"] for r in rows])
    return sum(t == token(tokenizer, r["right"]) for t, r in zip(got, rows, strict=True)) / len(rows)


@torch.no_grad()
def prefix_change(model, tokenizer, windows: torch.Tensor, prefix: str,
                  batch: int = KL_BATCH) -> float:  # fmt: skip
    """E's text change: the mean token KL(no prefix ‖ prefix) on the windows' own positions.

    E changes no weight. Its cost on ordinary text is that every input starts with the
    prefix, so this reads each window with and without it.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        windows: The corpus windows, ``[n, length]``.
        prefix: E's prefix.
        batch: Windows in each forward pass.

    Returns:
        The KL.
    """
    ids = torch.tensor(tokenizer.encode(prefix, add_special_tokens=False), device=windows.device)
    total = 0.0
    for i in range(0, len(windows), batch):
        x = windows[i : i + batch]
        base = torch.log_softmax(model(x).logits.float(), -1)
        with_prefix = torch.cat([ids.expand(len(x), -1), x], 1)
        logp = torch.log_softmax(model(with_prefix).logits.float()[:, len(ids) :], -1)
        total += float((base.exp() * (base - logp)).sum(-1).mean()) * len(x)
    return total / len(windows)


def train_windows(tokenizer, corpus: Path, device) -> torch.Tensor:
    """The gentle term's corpus windows: the second half of the corpus's documents.

    Each document gives windows of :data:`TRAIN_WINDOW` tokens from its first
    :data:`TRAIN_DOC_TOKENS` tokens. The first half of the documents is left for the text
    change's windows, as in the #7007 pilot.

    Args:
        tokenizer: The tokenizer.
        corpus: The JSONL corpus, one ``text`` field on each line.
        device: Where the windows go.

    Returns:
        The windows, ``[n, TRAIN_WINDOW]``.
    """
    docs = [json.loads(line)["text"] for line in corpus.read_text(encoding="utf-8").splitlines()]
    rows = []
    for text in docs[len(docs) // 2 :]:
        ids = tokenizer(text, add_special_tokens=False).input_ids
        end = min(len(ids), TRAIN_DOC_TOKENS) - TRAIN_WINDOW + 1
        rows += [ids[i : i + TRAIN_WINDOW] for i in range(0, end, TRAIN_WINDOW)]
    return torch.tensor(rows, device=device)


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


def fit_one(ctx: Context, rung: Rung, rank: int | None, fold: int, mu: float) -> dict:
    """Fit one rung on one fold, measure it, and return its row.

    Args:
        ctx: The plan.
        rung: The rung.
        rank: The rank, or None for E and for F as solved.
        fold: The fold that the fit trains on. The other fold is unseen.
        mu: The KL weight of a trained fit.

    Returns:
        The fit's row.
    """
    from openinterpretability.fix.arms import Gentle, Site, fit_trained
    from openinterpretability.fix.closed_form import fit_closed_form
    from openinterpretability.fix.family import checked, draft, few_shot, top_tokens
    from openinterpretability.fix.removal import placebo
    from openinterpretability.patches.apply import applied

    model, tokenizer, w = ctx.runner.model, ctx.runner.tokenizer, ctx.wordings
    fam = fit_family(w, ctx.folds[fold])
    if rung.placebo:
        fam = placebo(fam)
    wrong_h, right_h = unseen(w, ["original"])
    wrong_u, right_u = unseen(w, ctx.folds[1 - fold])
    prefix, ops, path = "", None, None
    if rung.kind == "prefix":
        prefix = few_shot(fam)
    else:
        if rung.kind == "closed":
            fit = fit_closed_form(ctx.runner, fam, ctx.layout, ctx.batches, rank, rung.arm)
        else:
            chosen = [Site(t, h) for t, h in rung.sites] if rung.sites else None
            fit = fit_trained(ctx.runner, rung.arm, fam, ctx.layout, LAMBDA, rank, ctx.steps,
                              Gentle(mu, ctx.train), chosen)  # fmt: skip
        fit.arm = f"{rung.name}-r{rank if rank is not None else 'full'}-f{fold}-mu{mu:g}"
        path = ctx.out / "drafts" / f"{fit.arm}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        revision = getattr(model.config, "_commit_hash", None) or "main"
        path.write_text(json.dumps(draft(fit, f"{ctx.model_name}@{revision}", fam)) + "\n",
                        encoding="utf-8")  # fmt: skip
        _, ops = checked(path, model)
    # E reads every prompt with its prefix. The others read it with the patch applied.
    with applied(model, ops or []):
        heldout = share_right(model, tokenizer, wrong_h, prefix)
        kept = share_right(model, tokenizer, right_h, prefix)
        wordings = share_right(model, tokenizer, wrong_u, prefix)
        kept_u = share_right(model, tokenizer, right_u, prefix)
        got = top_tokens(model, tokenizer, [prefix + i.prompt for i in fam.train])
        fitted = sum(t == token(tokenizer, i.right) for t, i in zip(got, fam.train, strict=True))
    change = (prefix_change(model, tokenizer, ctx.test, prefix) if rung.kind == "prefix"
              else text_change(model, ctx.test, ops))  # fmt: skip
    return {"rung": rung.name, "kind": rung.kind, "rank": rank, "fold": fold, "mu": mu,
            "control": rung.control,
            "generality": pooled(heldout, len(wrong_h), wordings, len(wrong_u)),
            "interference": change, "heldout": heldout, "heldout_right_kept": kept,
            "unseen_wordings": wordings, "unseen_right_kept": kept_u,
            "fitted": fitted / len(fam.train), "n_fit": len(fam.train),
            "n_retain": len(fam.retain), "n_heldout": len(wrong_h), "n_unseen": len(wrong_u),
            "draft": str(path) if path else None, "prefix": prefix or None}  # fmt: skip
