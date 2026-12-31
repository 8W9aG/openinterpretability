"""The measures of one fix: its generality on unseen failures, and its interference.

Generality pools the original wording's held-out failures and the unseen fold's failures.
Interference is the token KL(base ‖ fixed) on corpus windows. E changes no weight, so its
interference is the KL between each window read with and without its prefix.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from openinterpretability.fix.family import Family, Item, token
from openinterpretability.fix.wordings import item as to_item
from openinterpretability.fix.wordings import unseen

if TYPE_CHECKING:
    from openinterpretability.fix.plan import Context

KL_BATCH = 4  # corpus windows in each forward pass of the text change
SAMPLE_HELDOUT = 5  # held-out failures recorded alongside the failure example (#13268)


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

    Examples:
        >>> share_right(None, None, [])
        0.0
    """
    if not rows:
        return 0.0
    return right_count(model, tokenizer, rows, prefix) / len(rows)


def right_count(model, tokenizer, rows: list[dict], prefix: str = "") -> int:
    """How many of ``rows`` have the right unit as their top token.

    Args:
        model: The model, with any patch applied.
        tokenizer: Its tokenizer.
        rows: The prompts.
        prefix: Text put before each prompt, for E.

    Returns:
        The count, or 0 for no rows.

    Examples:
        >>> right_count(None, None, [])
        0
    """
    from openinterpretability.fix.family import top_tokens

    if not rows:
        return 0
    got = top_tokens(model, tokenizer, [prefix + r["prompt"] for r in rows])
    return sum(t == token(tokenizer, r["right"]) for t, r in zip(got, rows, strict=True))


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


def measure(ctx: Context, fam: Family, fold: int, ops, prefix: str) -> dict:
    """The measures of one fit: generality, interference, and their parts.

    Args:
        ctx: The plan.
        fam: The family that the fit trained on.
        fold: The fold that it trained on. The other fold is unseen.
        ops: The fit's patch, or None for E.
        prefix: E's prefix, or empty.

    Returns:
        The measures, as part of the fit's row.
    """
    from openinterpretability.fix.family import top_tokens
    from openinterpretability.patches.apply import applied

    model, tokenizer, w = ctx.runner.model, ctx.runner.tokenizer, ctx.wordings
    wrong_h, right_h = unseen(w, ["original"])
    wrong_u, right_u = unseen(w, ctx.folds[1 - fold])
    # E reads every prompt with its prefix. The others read it with the patch applied.
    with applied(model, ops or []):
        heldout = share_right(model, tokenizer, wrong_h, prefix)
        kept = share_right(model, tokenizer, right_h, prefix)
        wordings = share_right(model, tokenizer, wrong_u, prefix)
        kept_u = share_right(model, tokenizer, right_u, prefix)
        got = top_tokens(model, tokenizer, [prefix + i.prompt for i in fam.train])
        fitted = sum(t == token(tokenizer, i.right) for t, i in zip(got, fam.train, strict=True))
    change = (prefix_change(model, tokenizer, ctx.test, prefix) if ops is None
              else text_change(model, ctx.test, ops))  # fmt: skip
    return {"generality": pooled(heldout, len(wrong_h), wordings, len(wrong_u)),
            "interference": change, "heldout": heldout, "heldout_right_kept": kept,
            "unseen_wordings": wordings, "unseen_right_kept": kept_u,
            "fitted": fitted / len(fam.train), "n_fit": len(fam.train),
            "n_retain": len(fam.retain), "n_heldout": len(wrong_h),
            "n_unseen": len(wrong_u)}  # fmt: skip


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


def chosen_prefix(rows: list[dict], chosen: str | None) -> str:
    """The few-shot prefix of the chosen fit on fold 0 and replicate 0, or empty.

    Args:
        rows: The plan rows, as :func:`~openinterpretability.fix.plan.plan_rows` gives them.
        chosen: The chosen setting, or None.

    Returns:
        The prefix for a prefix setting such as ``E``, or ``""``.

    Examples:
        >>> rows = [{"setting": "E", "fold": 0, "prefix": "p. "}]
        >>> chosen_prefix(rows, "E"), chosen_prefix(rows, "B")
        ('p. ', '')
    """
    return next((r.get("prefix") or "" for r in rows if r["setting"] == chosen and r["fold"] == 0
                 and r.get("replicate", 0) == 0), "")  # fmt: skip


def patched_outputs(model, tokenizer, items: list[tuple[Item, bool]], ops=None,
                    prefix: str = "") -> list[dict]:  # fmt: skip
    """The chosen fix's top token on each failure prompt, with its before and target units.

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        items: ``(item, heldout)`` pairs to evaluate.
        ops: The replayed patch ops, or None for a prefix setting.
        prefix: Few-shot prefix put before each prompt, for ``E``.

    Returns:
        One dict per item, with ``prompt``, ``before``, ``after``, ``target`` and ``heldout``.

    Examples:
        >>> patched_outputs(None, None, [])
        []
    """
    from openinterpretability.fix.family import top_tokens
    from openinterpretability.patches.apply import applied

    if not items:
        return []
    prompts = [prefix + entry.prompt for entry, _ in items]
    with applied(model, ops or []):
        tokens = top_tokens(model, tokenizer, prompts)
    return [
        {"prompt": entry.prompt, "before": entry.copied, "after": tokenizer.decode([tok]),
         "target": entry.right, "heldout": heldout}
        for (entry, heldout), tok in zip(items, tokens, strict=True)
    ]  # fmt: skip


def chosen_outputs(ctx: Context, draft: Path | None, prefix: str = "",
                   limit: int = SAMPLE_HELDOUT) -> list[dict]:  # fmt: skip
    """Record the chosen fix's top answer on the failure example and held-out failures.

    Args:
        ctx: The plan context, with the model, tokenizer and wordings.
        draft: The chosen draft patch, or None for a prefix setting such as ``E``.
        prefix: Few-shot prefix for ``E``, or empty.
        limit: Maximum number of held-out failures to record.

    Returns:
        One dict for the failure example and up to ``limit`` held-out failures.
    """
    wrong_h, _ = unseen(ctx.wordings, ["original"])
    items = [(i, False) for i in ctx.wordings.train[:1]]
    items += [(to_item(r), True) for r in wrong_h[:limit]]
    return patched_outputs(ctx.runner.model, ctx.runner.tokenizer, items, draft_ops(draft),
                           prefix)  # fmt: skip


def draft_ops(draft: Path | None):
    """The replayed ops of a draft patch, or None when there is no draft.

    Args:
        draft: The draft patch's file, or None for a prefix setting such as ``E``.

    Returns:
        The ops, or None.

    Examples:
        >>> draft_ops(None)
    """
    from openinterpretability.patches.history import replay
    from openinterpretability.patches.session import read_draft

    if draft is None:
        return None
    patch = read_draft(draft)
    return replay(patch.id, {patch.id: patch}.__getitem__)


@torch.no_grad()
def train_answers(model, tokenizer, items: list[Item], ops=None, prefix: str = "") -> list[dict]:
    """Each prompt's top answer on the base model and on the model with the fix (#13533).

    Args:
        model: The base model.
        tokenizer: Its tokenizer.
        items: The prompts that the fix trained on, with their right units.
        ops: The fix's replayed patch ops, or None for a prefix setting.
        prefix: The few-shot prefix of the fix, put before each prompt, for ``E``.

    Returns:
        One dict per item, with ``prompt``, ``target``, ``before`` and ``after``.

    Examples:
        >>> train_answers(None, None, [])
        []
    """
    from openinterpretability.fix.family import top_tokens
    from openinterpretability.patches.apply import applied

    if not items:
        return []
    prompts = [entry.prompt for entry in items]
    before = top_tokens(model, tokenizer, prompts)
    with applied(model, ops or []):
        after = top_tokens(model, tokenizer, [prefix + p for p in prompts])
    return [
        {"prompt": entry.prompt, "target": entry.right, "before": tokenizer.decode([b]),
         "after": tokenizer.decode([a])}
        for entry, b, a in zip(items, before, after, strict=True)
    ]  # fmt: skip


PATCHED_UNITS = 5  # the patched answer's units that a fix record keeps (#13533)


def patched_explanations(runner, model_name: str, target, prompts: list[str], wiki_dir: Path,
                         texts: list[str], mean_tokens: int) -> list[dict]:  # fmt: skip
    """The coverage and top units of each prompt's answer on the patched model (#13533).

    This is the analysis of ``explain --patch``, with no LLM. It loads the model once for
    all of the prompts, as ``explain-family`` does. The unit means take the patch's key, so
    they are never the base model's means.

    Args:
        runner: The loaded base model's runner.
        model_name: The base model.
        target: The resolved patch (``patches.session.resolve``).
        prompts: The prompts to explain.
        wiki_dir: The registry, for the units' labels.
        texts: The corpus of the unit means.
        mean_tokens: The corpus tokens for each unit's mean.

    Returns:
        One dict per prompt, with ``prompt``, ``patched_coverage`` (None when the coverage
        can't be measured) and ``patched_units``.

    Examples:
        >>> patched_explanations(None, "m", None, [], Path("w"), [], 0)
        []
    """
    from openinterpretability.cli.runs.cli_explain import Ask
    from openinterpretability.explain import unit_means
    from openinterpretability.explain.explain_family import analyse_family
    from openinterpretability.patches.session import patched

    if not prompts:
        return []
    with patched(runner.model, target):
        means = unit_means(runner, model_name + target.key, texts, mean_tokens)
        # The two zeros are edges and show. They change only what explain prints.
        asks = [Ask(model_name, p, None, -1, PATCHED_UNITS, 0, None, 0)  # pragma: no mutate
                for p in prompts]  # fmt: skip
        founds, _ = analyse_family(runner, means, asks, wiki_dir)
    return [
        {"prompt": p, "patched_coverage": f.coverage["coverage"],
         "patched_units": [u.label for u in f.result.poles[:PATCHED_UNITS]]}
        for p, f in zip(prompts, founds, strict=True)  # pragma: no mutate, equivalent
    ]  # fmt: skip
