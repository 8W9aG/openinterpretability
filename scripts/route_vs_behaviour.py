"""Does explaining every prompt pay off (#5240, exp. 11; #5220 §9.6)?

The fix of #5220 may use a prompt only when the prompt has an explanation at the coverage
target. The interference report then checks each explanation's route on the fixed model.
This script asks what that route level sees that a behaviour check does not. It compares
two readings of each explained prompt under the chosen fix:

- **Route level.** The route broke or kept, from the fixed record's full report.
- **Behaviour level.** The top token on each side, and the base answer's probability and
  logit margin. Also the KL divergence at the answer position.

It also compares the arms of ``papers/explanation-guided-fixes/results-arms.jsonl`` on the
two levels. For each arm, it reads the routes broken on retain prompts and its token KL.

    uv run python scripts/route_vs_behaviour.py --out docs/analyses/route-vs-behaviour.jsonl
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

import click
import torch

from openinterpretability.interference.fisher import auc, spearman

RECORD = Path("wiki/fixes/EleutherAI--pythia-70m/1ca26bf312ef/20261219T050717Z.json")
EXPLANATIONS = Path("wiki/explanations/EleutherAI--pythia-70m")
ARMS = Path("papers/explanation-guided-fixes/results-arms.jsonl")
SPLITS = ("train", "heldout", "retain", "other")  # the order of the table's rows
FLOOR = 0.8  # the plan's generality floor (#5220 §5)
BATCH = 32  # prompts in each forward pass
BOOTSTRAP = 2000
SEED = 5240


def split_of(prompt: str, family: dict[str, tuple[str, str]]) -> str:
    """The split of ``prompt`` in the copy family, or ``other`` when it is not in it.

    Args:
        prompt: The explained prompt.
        family: Each family prompt's ``(kind, split)``.

    Returns:
        ``train`` or ``heldout`` for a wrong copy, ``retain`` for a right copy, else ``other``.

    Examples:
        >>> fam = {"a": ("wrong_copy", "train"), "b": ("right_copy", "retain")}
        >>> [split_of(p, fam) for p in ("a", "b", "c")]
        ['train', 'retain', 'other']
    """
    kind, split = family.get(prompt, ("other", "other"))
    return "retain" if kind == "right_copy" else split


def answer_stats(base: torch.Tensor, fixed: torch.Tensor, answer: int) -> dict:
    """The behaviour of one prompt on the base and the fixed model.

    The margin is the answer's logit minus the highest other logit.

    Args:
        base: The base model's logits at the answer position, ``[vocab]``.
        fixed: The fixed model's logits at the same position.
        answer: The base answer's token id.

    Returns:
        The top tokens, the answer's probability and margin on each side, and the KL
        divergence from the base to the fixed distribution.

    Examples:
        >>> s = answer_stats(torch.tensor([2.0, 0.0]), torch.tensor([0.0, 2.0]), 0)
        >>> s["top_base"], s["top_fixed"], s["changed"], s["margin_base"], s["margin_fixed"]
        (0, 1, True, 2.0, -2.0)
    """
    out = {}
    for side, logits in (("base", base), ("fixed", fixed)):
        others = logits.clone()
        others[answer] = float("-inf")
        out[f"top_{side}"] = int(logits.argmax())
        out[f"p_{side}"] = round(float(logits.softmax(-1)[answer]), 6)
        out[f"margin_{side}"] = round(float(logits[answer] - others.max()), 6)
    log_p, log_q = base.log_softmax(-1), fixed.log_softmax(-1)
    out["kl"] = round(float((log_p.exp() * (log_p - log_q)).sum()), 6)
    out["changed"] = out["top_base"] != out["top_fixed"]
    return out


def crosstab(rows: list[dict]) -> list[dict]:
    """For each split, how the route level and the answer agree.

    Args:
        rows: One row per prompt, with ``split``, ``broken`` and ``changed``.

    Returns:
        One row per split, and one for all prompts: the four cells of route broken or kept
        against answer changed or kept.

    Examples:
        >>> rows = [{"split": "retain", "broken": True, "changed": False},
        ...         {"split": "retain", "broken": False, "changed": False}]
        >>> [(r["split"], r["n"], r["broken_answer_kept"]) for r in crosstab(rows)]
        [('retain', 2, 1), ('all', 2, 1)]
    """
    out = []
    for split in [*SPLITS, "all"]:
        part = [r for r in rows if split in ("all", r["split"])]
        if not part:
            continue
        cell = {(b, c): 0 for b in (True, False) for c in (True, False)}
        for r in part:
            cell[(r["broken"], r["changed"])] += 1
        out.append({"table": "crosstab", "split": split, "n": len(part),
                    "broken_answer_changed": cell[(True, True)],
                    "broken_answer_kept": cell[(True, False)],
                    "kept_answer_changed": cell[(False, True)],
                    "kept_answer_kept": cell[(False, False)]})  # fmt: skip
    return out


def mean_difference(a: list[float], b: list[float], seed: int = SEED,
                    resamples: int = BOOTSTRAP) -> tuple[float, float, float]:  # fmt: skip
    """The mean of ``a`` minus the mean of ``b``, with a 95% bootstrap interval.

    Each resample draws ``a`` and ``b`` again on their own, because they are other items.

    Args:
        a: The first group's values.
        b: The second group's values.
        seed: The seed of the resamples.
        resamples: How many resamples.

    Returns:
        The difference, and the interval's two ends.

    Examples:
        >>> mean_difference([2.0, 2.0], [1.0, 1.0])
        (1.0, 1.0, 1.0)
    """
    rng = random.Random(seed)
    values = sorted(
        statistics.fmean(rng.choices(a, k=len(a))) - statistics.fmean(rng.choices(b, k=len(b)))
        for _ in range(resamples)
    )
    diff = statistics.fmean(a) - statistics.fmean(b)
    return (
        round(diff, 6),
        round(values[int(0.025 * resamples)], 6),
        round(values[int(0.975 * resamples) - 1], 6),
    )


def drop(row: dict, key: str) -> float:
    """How far one reading falls from the base to the fixed model.

    Args:
        row: One prompt's row from :func:`answer_stats`.
        key: ``margin`` or ``p``.

    Returns:
        The base value minus the fixed value.

    Examples:
        >>> drop({"p_base": 0.5, "p_fixed": 0.2}, "p")
        0.3
    """
    return row[f"{key}_base"] - row[f"{key}_fixed"]


def weakening(rows: list[dict], split: str) -> dict:
    """Whether a broken route marks a weaker answer, where the answer did not change.

    Args:
        rows: One row per prompt, from :func:`answer_stats` with ``split`` and ``broken``.
        split: The split to read.

    Returns:
        The margin drop and the probability drop of broken against kept routes, each with
        its interval. Also the AUC of each behaviour reading for a broken route.

    Examples:
        >>> rows = [{"split": "retain", "broken": b, "changed": False, "margin_base": 2.0,
        ...          "margin_fixed": m, "p_base": 0.5, "p_fixed": p, "kl": k}
        ...         for b, m, p, k in ((True, 0.5, 0.2, 0.3), (False, 1.9, 0.5, 0.01))]
        >>> w = weakening(rows, "retain")
        >>> w["broken"], w["kept"], w["margin_drop"][0], w["auc_kl"]
        (1, 1, 1.4, 1.0)
    """
    part = [r for r in rows if r["split"] == split and not r["changed"]]
    broken = [r for r in part if r["broken"]]
    kept = [r for r in part if not r["broken"]]
    out = {"table": "weakening", "split": split, "broken": len(broken), "kept": len(kept)}
    if not broken or not kept:
        return out

    for key in ("margin", "p"):
        out[f"{key}_drop"] = mean_difference([drop(r, key) for r in broken],
                                             [drop(r, key) for r in kept])  # fmt: skip
        out[f"auc_{key}_drop"] = round(auc([drop(r, key) for r in part],
                                           [r["broken"] for r in part]), 4)  # fmt: skip
    out["auc_kl"] = round(auc([r["kl"] for r in part], [r["broken"] for r in part]), 4)
    return out


def arm_level(arms: list[dict], floor: float = FLOOR) -> dict:
    """The arms on the route level and the behaviour level, and the arm each rule picks.

    Args:
        arms: The rows of ``results-arms.jsonl``.
        floor: The generality that an arm must reach to be picked.

    Returns:
        The rank correlation of the share of retain routes broken with token KL and with
        counted flips, the arm that least token KL picks, and the arm that least retain
        routes broken picks, ties broken by token KL.

    Examples:
        >>> arms = [{"setting": s, "control": False, "generality": g, "token_kl": k,
        ...          "counted_flips": f, "routes_by_split": {"retain": {"sampled": 10,
        ...          "broken": b}}} for s, g, k, f, b in (("x", 0.9, 0.01, 5, 6),
        ...          ("y", 0.9, 0.02, 3, 2), ("z", 0.5, 0.0, 1, 0))]
        >>> r = arm_level(arms)
        >>> r["pick_kl"], r["pick_route"], r["arms"]
        ('x', 'y', 3)
    """
    rows = [a for a in arms if a.get("routes_by_split", {}).get("retain", {}).get("sampled")]
    share = [a["routes_by_split"]["retain"]["broken"] / a["routes_by_split"]["retain"]["sampled"]
             for a in rows]  # fmt: skip
    able = [(s, a) for s, a in zip(share, rows, strict=True)
            if not a["control"] and a["generality"] >= floor]  # fmt: skip
    shares = {a["setting"]: round(s, 4) for s, a in zip(share, rows, strict=True)}
    rho_kl = spearman(share, [a["token_kl"] for a in rows])
    rho_flips = spearman(share, [a["counted_flips"] for a in rows])
    return {"table": "arms", "arms": len(rows),
            "rho_retain_routes_kl": None if rho_kl is None else round(rho_kl, 4),
            "rho_retain_routes_flips": None if rho_flips is None else round(rho_flips, 4),
            "pick_kl": min(able, key=lambda x: x[1]["token_kl"])[1]["setting"],
            "pick_route": min(able, key=lambda x: (x[0], x[1]["token_kl"]))[1]["setting"],
            "retain_share": shares}  # fmt: skip


def _read(path: Path) -> list[dict]:
    """The rows of a JSONL file.

    Args:
        path: The file.

    Returns:
        One dict per line.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _explained() -> list[dict]:  # pragma: no cover - reads the registry
    """Each explained prompt's latest record: its prompt and its answer.

    Returns:
        One dict per explanation folder.
    """
    out = []
    for folder in sorted(EXPLANATIONS.iterdir()):
        record = json.loads(sorted(folder.glob("*.json"))[-1].read_text(encoding="utf-8"))
        out.append({"prompt": record["prompt"], "answer": record["answer"]})
    return out


@torch.no_grad()
def _logits(runner, prompts: list[str]) -> torch.Tensor:  # pragma: no cover - runs a model
    """The logits at each prompt's last position, in batches.

    Args:
        runner: The model's runner, with any patch hooked in.
        prompts: The prompts.

    Returns:
        ``[n, vocab]``.
    """
    from openinterpretability.fix.family import last_logits

    parts = []
    for i in range(0, len(prompts), BATCH):
        parts.append(last_logits(runner.model, runner.tokenizer, prompts[i : i + BATCH]))
        click.echo(f"  forward {min(i + BATCH, len(prompts))}/{len(prompts)}")
    return torch.cat(parts)


@click.command()
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--wiki-dir", type=click.Path(path_type=Path), default=Path("wiki"))
def main(out: Path, wiki_dir: Path) -> None:  # pragma: no cover - runs a model
    """Read each explained prompt on both levels under the chosen fix, and write the rows.

    Args:
        out: Where to write the rows.
        wiki_dir: The registry that holds the patch.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.fix.family import FAMILY, MODEL, token
    from openinterpretability.patches.session import patched, resolve

    record = json.loads(RECORD.read_text(encoding="utf-8"))
    chosen = record["chosen"]
    broken = set(chosen["interference"]["routes_broken"])
    family = {r["prompt"]: (r["kind"], r["split"]) for r in _read(FAMILY)
              if r.get("table") == "prompt"}  # fmt: skip
    prompts = _explained()
    runner = _load_runner(MODEL, "cpu", "float32")
    texts = [p["prompt"] for p in prompts]
    click.echo("[1/2] base model")
    base = _logits(runner, texts)
    click.echo("[2/2] fixed model")
    with patched(runner.model, resolve(chosen["patch_id"], wiki_dir, MODEL)):
        fixed = _logits(runner, texts)
    rows = []
    for i, p in enumerate(prompts):
        answer = token(runner.tokenizer, p["answer"])
        stats = answer_stats(base[i], fixed[i], answer)
        rows.append({"table": "prompt", "prompt": p["prompt"],
                     "split": split_of(p["prompt"], family), "answer": p["answer"],
                     "answer_is_base_top": stats["top_base"] == answer,
                     "broken": p["prompt"] in broken, **stats})  # fmt: skip
    meta = {"table": "metadata", "issue": 5240, "experiment": 11, "model": MODEL,
            "record": str(RECORD), "patch_id": chosen["patch_id"],
            "setting": chosen["setting"], "routes": chosen["interference"]["routes"],
            "routes_broken": len(broken), "prompts": len(rows), "floor": FLOOR,
            "bootstrap": BOOTSTRAP, "seed": SEED}  # fmt: skip
    summary = [*crosstab(rows), *(weakening(rows, s) for s in ("retain", "train", "heldout"))]
    summary.append(arm_level(_read(ARMS)))
    out.parent.mkdir(parents=True, exist_ok=True)
    all_rows = [meta, *summary, *rows]
    out.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
    for r in summary:
        click.echo(json.dumps({k: v for k, v in r.items() if k != "retain_share"}))
    click.echo(f"wrote {len(all_rows)} rows → {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
