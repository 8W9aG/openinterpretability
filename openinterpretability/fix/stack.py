"""Stacks of fix arms: a specific arm on top of a general one (#5220).

The ladder (``fix/plan.py``) fits each arm alone, and the frontier then chooses one fit. A
stack starts from a fit on the frontier, the *base*. It adds a later arm of the ladder for
the prompts that the base still gets wrong. The search is greedy:

1. The base is the frontier's knee. There is no stack when the knee has no patch (E), when
   it already reaches the floor, or when it already has :data:`MAX_ARMS` arms.
2. For each fold, the base's *leftovers* are the fold's train prompts that the base patch
   still gets wrong. The retain prompts stay the same.
3. Each later rung of the ladder trains on the leftovers at μ=1 and the first rank, with
   the base patch applied.
4. The base ops and the new ops are one draft patch. The plan measures that draft as one
   fix, so its interference is the KL from the unpatched model, and it pays for both arms.
5. The stack rows join the plan, and the search repeats with the new knee.

A gate of the new arm reads its hook point before any op of the combined draft acts. While
the arm trains, the base patch acts before the gate reads. The measure is that of the
combined draft, which is the patch that the plan proposes.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.fix.frontier import FLOOR, choose

if TYPE_CHECKING:
    from openinterpretability.fix.family import Family
    from openinterpretability.fix.plan import Context, Rung

MAX_ARMS = 3  # the most arms in one stack: the base's arms and the new one


def arms(setting: str) -> int:
    """The number of arms in a plan setting. A stack joins its arms' settings with ``+``.

    Args:
        setting: The setting.

    Returns:
        The number of arms.

    Examples:
        >>> arms("F-full"), arms("F-full+H"), arms("F-full+H+J-rNone-mu1")
        (1, 2, 3)
    """
    return setting.count("+") + 1


def next_base(rows: list[dict], floor: float = FLOOR, max_arms: int = MAX_ARMS) -> str | None:
    """The setting that the next stack starts from: the knee, when a stack can improve it.

    Args:
        rows: The plan rows, with ``setting``, ``generality``, ``interference`` and ``draft``.
        floor: The least generality of a chosen fix. A knee at the floor needs no stack.
        max_arms: The most arms in one stack.

    Returns:
        The knee's setting, or None when there is no knee, when it has no patch on some
        fold, when it reaches the floor, or when it has ``max_arms`` arms.

    Examples:
        >>> rows = [{"setting": "F", "generality": 0.4, "interference": 0.01, "draft": "f"},
        ...         {"setting": "C", "generality": 0.9, "interference": 0.1, "draft": "c"}]
        >>> next_base(rows), next_base(rows, floor=0.3), next_base(rows, max_arms=1)
        ('F', None, None)
    """
    knee = choose(rows, floor)["knee"]
    group = [r for r in rows if r["setting"] == knee]
    if not group or any(r["draft"] is None for r in group) or arms(knee) >= max_arms:
        return None
    if sum(r["generality"] for r in group) / len(group) >= floor:
        return None
    return knee


def later(ladder: list[Rung], order: list[str], rung: str) -> list[Rung]:
    """The rungs of ``ladder`` that can go on top of an arm of rung ``rung``.

    They are the rungs after ``rung`` in the full ladder's ``order``. Controls and E are
    left out: a control never makes a fix, and E is a prefix with no patch.

    Args:
        ladder: The rungs that the plan fits.
        order: Every rung's name, in the full ladder's order.
        rung: The rung of the base's last arm.

    Returns:
        The rungs, in ladder order. Empty when ``rung`` is not in ``order``.

    Examples:
        >>> from openinterpretability.fix.plan import Rung
        >>> rs = [Rung("E", "prefix"), Rung("F", "closed"), Rung("H", "table"),
        ...       Rung("A", "trained")]
        >>> [r.name for r in later(rs, ["E", "F", "H", "A"], "F")], later(rs, ["E"], "Q")
        (['H'], [])
    """
    if rung not in order:
        return []
    start = order.index(rung)
    return [r for r in ladder if r.name in order and order.index(r.name) > start
            and not r.control and r.kind != "prefix"]  # fmt: skip


def leftovers(model, tokenizer, fam: Family, ops) -> Family:
    """``fam`` with only the train prompts that the patch ``ops`` still gets wrong.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        fam: The family.
        ops: The base's replayed ops.

    Returns:
        The family, with the same retain prompts.
    """
    from openinterpretability.fix.family import token, top_tokens
    from openinterpretability.patches.apply import applied

    with applied(model, ops):
        got = top_tokens(model, tokenizer, [i.prompt for i in fam.train])
    wrong = [i for t, i in zip(got, fam.train, strict=True) if t != token(tokenizer, i.right)]
    return replace(fam, train=wrong)


def combine(base: Path, new: Path, out: Path) -> Path:
    """Write one draft with the base draft's ops, then the new draft's ops.

    The op ids differ, because each one starts with its fit's file stem. The message is the
    new draft's, with the stack's ``arm`` and the two drafts' names in ``stack``.

    Args:
        base: The base's draft.
        new: The new arm's draft.
        out: The combined draft's path.

    Returns:
        ``out``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as t:
        ...     d = Path(t)
        ...     _ = (d / "a.json").write_text('{"ops": [1], "message": {"arm": "A"}}')
        ...     _ = (d / "b.json").write_text('{"ops": [2], "message": {"arm": "B"}}')
        ...     json.loads(combine(d / "a.json", d / "b.json", d / "ab.json").read_text())
        {'ops': [1, 2], 'message': {'arm': 'A+B', 'stack': ['a.json', 'b.json']}}
    """
    first, second = (json.loads(p.read_text(encoding="utf-8")) for p in (base, new))
    message = {**second["message"], "arm": f"{first['message']['arm']}+{second['message']['arm']}",
               "stack": [base.name, new.name]}  # fmt: skip
    out.write_text(json.dumps({**second, "ops": first["ops"] + second["ops"],
                               "message": message}) + "\n", encoding="utf-8")  # fmt: skip
    return out


def fit_stacked(ctx: Context, base: str, base_draft: str, rung: Rung, rank: int | None,
                fold: int) -> dict | None:  # fmt: skip
    """Fit ``rung`` on the base's leftovers with the base applied, and measure the stack.

    Args:
        ctx: The plan.
        base: The base's setting.
        base_draft: The base's draft on this fold.
        rung: The new arm's rung.
        rank: Its rank, or None.
        fold: The fold.

    Returns:
        The stack's row, with ``base`` and ``n_left``. None when the base leaves no train
        prompt wrong, because the stack would be the base again.
    """
    from openinterpretability.fix.family import checked
    from openinterpretability.fix.measures import measure
    from openinterpretability.fix.plan import MU, train_rung, write_draft
    from openinterpretability.fix.wordings import fit_family
    from openinterpretability.patches.apply import applied

    model = ctx.runner.model
    fam = fit_family(ctx.wordings, ctx.folds[fold])
    base_ops = checked(Path(base_draft), model)[1]
    left = leftovers(model, ctx.runner.tokenizer, fam, base_ops)
    if not left.train:
        return None
    with applied(model, base_ops):
        fit = train_rung(ctx, rung, rank, left, MU, 0)
    fit.arm = (f"{rung.name}-r{rank if rank is not None else 'full'}-f{fold}-s0-mu1"
               f"-on-{base.replace('+', '_')}")  # fmt: skip
    new, _ = write_draft(ctx, fit, left)
    path = combine(Path(base_draft), new, new.with_name(f"{new.stem}-stack.json"))
    ops = checked(path, model)[1]
    row = {"rung": rung.name, "kind": rung.kind, "rank": rank, "fold": fold, "mu": MU,
           "replicate": 0, "control": False, "steps": len(fit.losses) or None, "base": base,
           "n_left": len(left.train)}  # fmt: skip
    return {**row, **measure(ctx, fam, fold, ops, ""), "draft": str(path), "prefix": None}


def run_stacks(ladder: list[Rung], order: list[str], ranks: tuple[int, ...],
               fit: Callable[..., dict | None], done: dict[tuple, dict], floor: float = FLOOR,
               max_arms: int = MAX_ARMS, n_folds: int = 2) -> Iterator[dict]:  # fmt: skip
    """Each new stack row of the greedy search, after the ladder's rows.

    Args:
        ladder: The rungs that the plan fits.
        order: Every rung's name, in the full ladder's order.
        ranks: The ranks. A stack's new arm takes the first one, as :func:`plan.steps` does.
        fit: Fits ``(base, base_draft, rung, rank, fold)`` and returns its row, or None.
        done: Every row so far, by :func:`plan.row_key`. New rows are added to it.
        floor: The least generality of a chosen fix.
        max_arms: The most arms in one stack.
        n_folds: The folds.

    Yields:
        Each row that ``fit`` returns.
    """
    from openinterpretability.fix.plan import MU, plan_rows, steps

    tried: set[str] = set()
    while (base := next_base(plan_rows(list(done.values())), floor, max_arms)) not in tried:
        if base is None:
            return
        tried.add(base)
        rows = [r for r in plan_rows(list(done.values())) if r["setting"] == base]
        drafts = {r["fold"]: r["draft"] for r in rows if r["replicate"] == 0}
        for rung, rank, fold, _ in steps(later(ladder, order, rows[0]["rung"]), ranks[:1],
                                         n_folds):  # fmt: skip
            key = (rung.name, rank, fold, MU, 0, base)
            if key not in done and (row := fit(base, drafts[fold], rung, rank, fold)):
                done[key] = row
                yield row
