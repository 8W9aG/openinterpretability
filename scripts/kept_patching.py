"""Does an answer route's patching effect vanish on a kept counterfactual? (#14907).

The answer gate ``patching`` patches the route from a corrupted prompt into the clean run.
Its null, ``patching_null``, patches matched random unit sets from the same prompt. This
script adds the other null: the same route, patched from a prompt where the claim says the
answer stays. Those are the claim's ``kept`` counterfactuals, and, as a second set, the
reviewer's probes that expect ``kept``. Only prompts with the clean prompt's token count are
used, because the patch copies activations position by position.

For each VERIFIED answer record, it writes one ``patch`` row per source prompt and unit set.
The row's change is the clean log-probability of the answer minus the patched one, in nats.
The script writes no registry record.

    uv run python scripts/kept_patching.py --out papers/patching-condition-null/results.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MEAN_TOKENS = 20_000  # the corpus tokens of each model's unit means, as the review uses
HALF = 0.5  # a kept change at least this share of the corrupted change counts as large


def sources(claim, probes, n_tokens) -> list[tuple[str, str]]:
    """The prompts to patch from, each with its kind, in a fixed order.

    The corrupted prompt comes first. Then the claim's ``kept`` counterfactuals, then the
    reviewer's ``kept`` probes. A prompt with another token count than the clean prompt, a
    prompt equal to the clean prompt, and a repeat are left out.

    Args:
        claim: The answer claim, with ``prompt``, ``corrupted`` and ``counterfactuals``.
        probes: The reviewer's probes, with ``prompts``.
        n_tokens: A callable that gives the token count of a text.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> c = N(prompt="a b", corrupted="a c", counterfactuals=[
        ...     N(prompt="d b", expect="kept"), N(prompt="a e", expect="changed"),
        ...     N(prompt="d b c", expect="kept")])
        >>> p = N(prompts=[N(prompt="a b", expect="kept"), N(prompt="f b", expect="kept"),
        ...                N(prompt="d b", expect="kept")])
        >>> sources(c, p, lambda t: len(t.split()))
        [('corrupted', 'a c'), ('kept', 'd b'), ('probe_kept', 'f b')]
    """
    want, seen = n_tokens(claim.prompt), {claim.prompt}
    out = [("corrupted", claim.corrupted)]
    seen.add(claim.corrupted)
    pairs = [("kept", c.prompt) for c in claim.counterfactuals if c.expect == "kept"]
    pairs += [("probe_kept", p.prompt) for p in probes.prompts if p.expect == "kept"]
    for kind, prompt in pairs:
        if prompt not in seen and n_tokens(prompt) == want:
            out.append((kind, prompt))
            seen.add(prompt)
    return out


def summary(rows: list[dict], kind: str = "kept") -> dict:
    """One record's kept changes against its corrupted change.

    Args:
        rows: The record's ``patch`` rows.
        kind: The source kind to compare: ``kept`` or ``probe_kept``.

    Returns:
        ``corrupted`` (the route's change from the corrupted prompt), ``kept`` (the route's
        change from each prompt of ``kind``), ``ratios`` (each kept change over the corrupted
        change), ``max_ratio`` (the largest absolute ratio, or None with no prompt) and
        ``large`` (whether ``max_ratio`` is at least :data:`HALF`).

    Examples:
        >>> rows = [{"source": "corrupted", "set": "route", "change": 4.0},
        ...         {"source": "kept", "set": "route", "change": -1.0},
        ...         {"source": "kept", "set": "route", "change": 2.4},
        ...         {"source": "kept", "set": "null", "change": 9.0}]
        >>> s = summary(rows)
        >>> s["ratios"], s["max_ratio"], s["large"]
        ([-0.25, 0.6], 0.6, True)
        >>> summary(rows, "probe_kept")["large"]
        False
    """
    route = [r for r in rows if r["set"] == "route"]
    corrupted = next(r["change"] for r in route if r["source"] == "corrupted")
    kept = [r["change"] for r in route if r["source"] == kind]
    ratios = [round(k / corrupted, 4) for k in kept]
    top = max((abs(x) for x in ratios), default=None)
    return {"corrupted": corrupted, "kept": kept, "ratios": ratios, "max_ratio": top,
            "large": top is not None and top >= HALF}  # fmt: skip


def null_rank(rows: list[dict], prompt: str) -> float | None:
    """The share of random sets whose change from ``prompt`` is smaller than the route's.

    Changes compare by absolute value.

    Args:
        rows: The record's ``patch`` rows.
        prompt: The source prompt.

    Returns:
        A share in [0, 1], or None when no random set was measured.

    Examples:
        >>> rows = [{"prompt": "x", "set": "route", "change": 2.0},
        ...         {"prompt": "x", "set": "null", "change": 1.0},
        ...         {"prompt": "x", "set": "null", "change": 3.0}]
        >>> null_rank(rows, "x")
        0.5
        >>> null_rank(rows, "y") is None
        True
    """
    mine = [r for r in rows if r["prompt"] == prompt]
    nulls = [r["change"] for r in mine if r["set"] == "null"]
    if not nulls:
        return None
    route = next(r["change"] for r in mine if r["set"] == "route")
    return sum(abs(n) < abs(route) for n in nulls) / len(nulls)


def carry(row: dict, floor: float = 0.3) -> float | None:
    """The share of a prompt's own gap that patching the route moves.

    The own gap is the clean log-probability minus the log-probability on the source
    prompt. A share near 1 means the route carries the whole difference between the two
    prompts. Below ``floor`` nats of gap, the share is too noisy, and it is None.

    Args:
        row: One ``patch`` row.
        floor: The smallest absolute gap, in nats, that gets a share.

    Examples:
        >>> carry({"change": 2.0, "own_gap": 4.0})
        0.5
        >>> carry({"change": 0.1, "own_gap": -0.2}) is None
        True
    """
    gap = row["own_gap"]
    return round(row["change"] / gap, 4) if abs(gap) >= floor else None


def measure_record(runner, means, record, name: str) -> list[dict]:  # pragma: no cover
    """Every ``patch`` row of one record.

    Args:
        runner: The record's model.
        means: Its unit means.
        record: The answer record.
        name: The record's path, for the rows.
    """
    import random

    from openinterpretability.answers.answer_review import (
        _measure_lp,
        answer_token,
        every_unit,
        patch_hooks,
    )
    from openinterpretability.core.records.answer_records import parse_unit
    from openinterpretability.explain.explain_coverage import matched_draw

    claim, policy = record.claim, record.verdict.policy
    token = answer_token(runner, claim.answer)
    lp = _measure_lp(runner, claim.prompt, token, claim.position)
    clean = lp()
    route = [parse_unit(u) for u in claim.route]
    seed = record.verdict.measures.null_seed or 0
    rng, units = random.Random(seed), every_unit(runner, means)
    nulls = [matched_draw(rng, units, route) for _ in range(policy.null_sets)]
    rows = []
    for kind, prompt in sources(claim, record.probes, lambda t: len(runner.tokenizer.encode(t))):
        own = clean - lp(prompt)
        for label, sets in (("route", [route]), ("null", nulls)):
            for i, s in enumerate(sets):
                change = clean - lp(hooks=patch_hooks(runner, prompt, s))
                rows.append({"table": "patch", "record": name, "model": claim.model_name,
                             "answer": claim.answer, "clean_prompt": claim.prompt,
                             "source": kind, "prompt": prompt, "set": label, "index": i,
                             "clean": round(clean, 4), "own_gap": round(own, 4),
                             "change": round(change, 4), "seed": seed})  # fmt: skip
    return rows


@click.command()
@click.option("--records", default="wiki/answers", show_default=True,
              type=click.Path(exists=True, file_okay=False, path_type=Path))  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--corpus", default="corpus.jsonl", type=click.Path(path_type=Path))
@click.option("--device", default="cpu", show_default=True)
def main(records: Path, out: Path, corpus: Path, device: str) -> None:  # pragma: no cover
    """Measure every VERIFIED answer record under ``records``.

    Args:
        records: The folder of answer records.
        out: The JSONL file to write.
        corpus: The corpus of the unit means.
        device: The device of each model.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.records.answer_records import AnswerRecord
    from openinterpretability.explain import unit_means
    from openinterpretability.scans.evidence import read_corpus

    found = []
    for path in sorted(records.rglob("*.json")):
        record = AnswerRecord.model_validate_json(path.read_text(encoding="utf-8"))
        if str(record.verdict.status) == "VERIFIED":
            found.append((path, record))
    texts = read_corpus(corpus)[0]
    rows: list[dict] = []
    loaded: dict[str, tuple] = {}
    for i, (path, record) in enumerate(found, 1):
        model = record.claim.model_name
        if model not in loaded:
            loaded.clear()
            runner = _load_runner(model, device, "float32", None)
            loaded[model] = (runner, unit_means(runner, model, texts, MEAN_TOKENS))
        mine = measure_record(*loaded[model], record, str(path))
        rows += mine
        s = summary(mine)
        click.echo(f"{i}/{len(found)} {path}: corrupted {s['corrupted']:.3f} nats, "
                   f"kept ratios {s['ratios']}", err=True)  # fmt: skip
        for r in (r for r in mine if r["set"] == "route"):
            above = null_rank(mine, r["prompt"])
            click.echo(f"  {r['source']} {r['prompt']!r}: carry {carry(r)}, "
                       f"above {above} of the random sets", err=True)  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
