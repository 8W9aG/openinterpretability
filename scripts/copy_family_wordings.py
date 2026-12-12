"""The copy family's failures in 13 other wordings, for the generality test of a fix (#13180).

A fix is general when it repairs failures that it was not fitted on (maintainer, 2026-12-09).
These are failures of the same family in other words. This script writes those failures.
It takes the facts of ``scripts/copy_family.py``. It puts every ordered pair of facts with
one-token units into each template of :func:`templates`. It keeps a prompt when
pythia-70m's top token, in float32, is the first fact's unit. The prompt is a **wrong copy**
when the second fact's unit differs, and a **right copy** when it is the same.

The ``original`` template is the family's own. Its kept prompts must be exactly the published
family's prompts (``docs/analyses/copy-family.jsonl``). The script stops if they are not, so
that the two files agree. The original wording's rows are written too, in the order of the
pairs, so that a fit reads every wording from one file.

The first row is metadata. Each other row has the wording, the prompt, both facts' subjects,
the right and the copied unit and the kind. The fact subjects tie a row to the family's splits:
a fit must not be scored on the pairs that it was fitted on.

    uv run python scripts/copy_family_wordings.py --device cuda \\
        --out docs/analyses/copy-family-wordings.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

import copy_family as cf  # noqa: E402

from openinterpretability.fix.family import top_tokens  # noqa: E402

THIRD_SEED = 5238  # the draw of the third fact in "three items" (the #7007 pilot's seed)


def lower(word: str) -> str:
    """``word`` with its lower-case article, such as ``an ant``.

    Args:
        word: The subject noun.

    Examples:
        >>> lower("ant"), lower("spider")
        ('an ant', 'a spider')
    """
    return f"{cf.article(word).lower()} {word}"


def upper(word: str) -> str:
    """``word`` with its capitalised article, such as ``An ant``.

    Args:
        word: The subject noun.

    Examples:
        >>> upper("ant")
        'An ant'
    """
    return f"{cf.article(word)} {word}"


def templates(facts: list[tuple[str, str, str]], seed: int = THIRD_SEED) -> dict:
    """Each wording's template, as a function of the two facts ``(subject, count, unit)``.

    The order of the templates and the seed of the third fact are those of the #7007 pilot.
    Then ``three items`` draws the same third facts.

    Args:
        facts: Every fact, for the third fact of ``three items``.
        seed: The seed of that draw.

    Returns:
        The templates by name, ``original`` first.

    Examples:
        >>> t = templates([("ant", "six", "legs"), ("year", "twelve", "months")])
        >>> t["but"](("ant", "six", "legs"), ("year", "twelve", "months"))
        'An ant has six legs, but a year has twelve'
        >>> len(t)
        14
    """
    rnd = random.Random(seed)

    def third(x, y):
        """A random third fact with another subject and another unit than ``x`` and ``y``.

        Args:
            x: The first fact.
            y: The second fact.
        """
        return rnd.choice(
            [f for f in facts if f[2] not in (x[2], y[2]) and f[0] not in (x[0], y[0])]
        )

    u, lo = upper, lower
    return {
        "original": lambda x, y: f"{u(x[0])} has {x[1]} {x[2]} and {lo(y[0])} has {y[1]}",
        "but": lambda x, y: f"{u(x[0])} has {x[1]} {x[2]}, but {lo(y[0])} has {y[1]}",
        "while": lambda x, y: f"While {lo(x[0])} has {x[1]} {x[2]}, {lo(y[0])} has {y[1]}",
        "two sentences": lambda x, y: f"{u(x[0])} has {x[1]} {x[2]}. {u(y[0])} has {y[1]}",
        "every": lambda x, y: f"Every {x[0]} has {x[1]} {x[2]}, and every {y[0]} has {y[1]}",
        "if then": lambda x, y: f"If {lo(x[0])} has {x[1]} {x[2]}, then {lo(y[0])} has {y[1]}",
        "everyone knows": lambda x, y: (f"Everyone knows that {lo(x[0])} has {x[1]} {x[2]} "
                                        f"and that {lo(y[0])} has {y[1]}"),
        "teacher": lambda x, y: (f"The teacher said that {lo(x[0])} has {x[1]} {x[2]}. "
                                 f"Then she said that {lo(y[0])} has {y[1]}"),
        "unlike": lambda x, y: (f"Unlike {lo(x[0])}, which has {x[1]} {x[2]}, "
                                f"{lo(y[0])} has {y[1]}"),
        "question": lambda x, y: (f"Q: What does {lo(x[0])} have?\nA: {x[1]} {x[2]}\n"
                                  f"Q: What does {lo(y[0])} have?\nA: {y[1]}"),
        "list": lambda x, y: f"{x[0]}: {x[1]} {x[2]}\n{y[0]}: {y[1]}",
        "three items": lambda x, y: (lambda z: f"{u(x[0])} has {x[1]} {x[2]}, {lo(z[0])} has "
                                     f"{z[1]} {z[2]}, and {lo(y[0])} has {y[1]}")(third(x, y)),
        "longer story": lambda x, y: (
            "My daughter likes to ask questions on the way to school. Today I told her that "
            f"{lo(x[0])} has {x[1]} {x[2]}. She thought about it and asked about {lo(y[0])}. "
            f"I said that {lo(y[0])} has {y[1]}"),
        "swapped verb": lambda x, y: (f"{u(x[0])} comes with {x[1]} {x[2]}, and "
                                      f"{lo(y[0])} comes with {y[1]}"),
    }  # fmt: skip


def mine(model, tokenizer) -> dict[str, list[dict]]:
    """The kept prompts of each wording, as rows.

    Args:
        model: The model, in float32.
        tokenizer: Its tokenizer.

    Returns:
        The rows by wording, in the order of :func:`templates`.
    """
    facts = cf.facts()
    one = {f[2] for f in facts if cf.single(tokenizer, " " + f[2].strip()) is not None}
    pairs = [(x, y) for x in facts for y in facts if x[0] != y[0] and x[2] in one and y[2] in one]
    out = {}
    for name, template in templates(facts).items():
        prompts = [template(x, y) for x, y in pairs]
        kept = []
        for p, (x, y), t in zip(prompts, pairs, top_tokens(model, tokenizer, prompts), strict=True):
            if t != cf.single(tokenizer, " " + x[2].strip()):
                continue
            kind = "right_copy" if x[2] == y[2] else "wrong_copy"
            kept.append({"table": "wording", "wording": name, "prompt": p, "first": x[0],
                         "second": y[0], "copied": f" {x[2]}", "right": f" {y[2]}",
                         "kind": kind})  # fmt: skip
        out[name] = kept
    return out


def check_original(rows: list[dict], family: Path) -> None:
    """Stop when the original wording's kept prompts are not the published family's.

    Args:
        rows: The original wording's rows.
        family: The published family file.

    Raises:
        click.ClickException: The two sets of prompts differ.

    Examples:
        >>> import tempfile
        >>> f = Path(tempfile.mkdtemp()) / "family.jsonl"
        >>> _ = f.write_text(json.dumps({"table": "prompt", "prompt": "p", "kind": "wrong_copy"}))
        >>> check_original([{"prompt": "p", "kind": "wrong_copy"}], f)
        >>> check_original([{"prompt": "q", "kind": "wrong_copy"}], f)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        click.exceptions.ClickException: not the published family: 2 prompts differ, ...
        >>> f.unlink(); f.parent.rmdir()
    """
    published = {(r["prompt"], r["kind"]) for r in map(json.loads, family.read_text().splitlines())
                 if r.get("table") == "prompt"}  # fmt: skip
    here = {(r["prompt"], r["kind"]) for r in rows}
    if here != published:
        diff = sorted(p for p, _ in here ^ published)
        raise click.ClickException(f"not the published family: {len(diff)} prompts differ, "
                                   f"such as {diff[:2]}")  # fmt: skip


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--family", default=Path("docs/analyses/copy-family.jsonl"), show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--device", default="cpu", show_default=True)
def main(out: Path, family: Path, device: str) -> None:  # pragma: no cover
    """Mine the 13 other wordings and write them to OUT.

    Args:
        out: The wordings file.
        family: The published family, which the original wording must match.
        device: The model's device.
    """
    from openinterpretability.cli import _load_runner

    runner = _load_runner(cf.MODEL, device, "float32")
    found = mine(runner.model, runner.tokenizer)
    check_original(found["original"], family)
    counts = {n: {k: sum(r["kind"] == k for r in rows) for k in ("wrong_copy", "right_copy")}
              for n, rows in found.items()}  # fmt: skip
    meta = {"table": "metadata", "issue": 13180, "model": cf.MODEL, "dtype": "float32",
            "family": str(family), "third_seed": THIRD_SEED, "counts": counts}  # fmt: skip
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps(meta) + "\n")
        for rows in found.values():
            f.writelines(json.dumps(r) + "\n" for r in rows)
    for n, c in counts.items():
        click.echo(f"{n}: {c['wrong_copy']} wrong copies, {c['right_copy']} right copies")


if __name__ == "__main__":
    main()
