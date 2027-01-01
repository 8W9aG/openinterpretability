"""Calibrate Jev's label flags on stored token-check rounds (issue #9222).

A stored ``review.check.prompt.md`` lists the probes and labels that the reviewer was
shown in its last token-check round. The ``review.probes.json`` next to it is the probe
set after that round. A shown probe whose text is gone, or whose label changed, is one
that the reviewer fixed. This script asks Jev, from the hypothesis alone, what it
predicts for each shown probe. It reports how many fixed probes Jev flags at each
threshold. It also reports how much the check prompt shrinks when only flagged probes are
shown in full.

    uv run python scripts/label_flag_calibration.py ../openinterpretability*/exchange \\
        --cache logs/label-flags.jsonl --out docs/analyses/label-flags.json

Jev's answers go to ``--cache``, so a second run calls Jev only for new units.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent))

from openinterpretability.agents import jev, token_check  # noqa: E402
from openinterpretability.harness.scoring.explanation_scores import auroc  # noqa: E402

PROBE_LINE = re.compile(r"^(\d+)\. expected (active|inactive): (.*)$")
NOUNS = {"Neuron": "neuron", "Head": "head", "Latent": "latent"}
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
CLAIMED = "Claimed activating tokens: "
TOKENS = "   tokens: "
NEW_SET = 0.5  # a unit with this share of its probes gone wrote a new set, not fixes


def read_unit(prompt: Path) -> dict | None:
    """Return the hypothesis, the noun and the shown probes of one check prompt.

    Args:
        prompt: A stored ``review.check.prompt.md``.

    Returns:
        ``{"hypothesis", "noun", "blocks"}``, where each block is ``(label, text, lines)``
        in probe order, or None when the prompt or its probes file can't be read.
    """
    probes_file = prompt.with_name("review.probes.json")
    if not probes_file.exists():
        return None
    lines = prompt.read_text().splitlines()
    hypothesis = next((ln[12:] for ln in lines if ln.startswith("Hypothesis: ")), None)
    noun = next((NOUNS[ln.split(":")[0]] for ln in lines if ln.split(":")[0] in NOUNS), None)
    blocks: list[tuple[bool, str, list[str]]] = []
    for line in lines:
        if (m := PROBE_LINE.match(line)) is not None:
            try:
                blocks.append((m[2] == "active", ast.literal_eval(m[3]), [line]))
            except (SyntaxError, ValueError):
                return None
        elif blocks and line.startswith("   "):
            blocks[-1][2].append(line)
    if not (hypothesis and noun and blocks):
        return None
    # A block with no 'tokens' line shows its text with a MARK at each token boundary.
    blocks = [
        (label, text if any(ln.startswith(TOKENS) for ln in block)
         else text.replace(token_check.MARK, ""), block)
        for label, text, block in blocks
    ]  # fmt: skip
    claimed_line = next((ln for ln in lines if ln.startswith(CLAIMED)), CLAIMED + "[]")
    claimed = ast.literal_eval(claimed_line.removeprefix(CLAIMED))
    final = {p["text"]: p["expected_active"] for p in json.loads(probes_file.read_text())["probes"]}
    fixed = [final.get(text) != label for label, text, _ in blocks]
    shapes = [today(text, block, claimed) for _, text, block in blocks]
    return {"hypothesis": hypothesis, "noun": noun, "blocks": blocks, "fixed": fixed,
            "split": [s for s, _ in shapes], "size": [n for _, n in shapes]}  # fmt: skip


def _unmark(marked_text: str) -> list[str]:
    """Split a ``token_check.marked`` string back into its tokens (#9270).

    Args:
        marked_text: A probe's text with ``token_check.MARK`` at non-space boundaries.

    Returns:
        The tokens in order.
    """
    tokens = []
    for piece in marked_text.split(token_check.MARK):
        if piece:
            # A single space between non-space characters starts the next token (#9217).
            tokens.extend(re.split(r"(?<=[^ ])(?= [^ ])", piece))
    return tokens


def today(text: str, block: list[str], claimed: list[str]) -> tuple[bool, int]:
    """Return if a stored probe block can depend on a split, and its length in today's form.

    A block stored before #9217 lists the probe's tokens on a 'tokens' line. Today that
    line is gone when the marked text (:func:`token_check.marked`) can show the tokens.
    Both forms re-run :func:`token_check.split_triggers` under today's split rule (#9270).

    Args:
        text: The probe's text.
        block: The block's lines.
        claimed: The submission's claimed activating tokens.

    Returns:
        ``(split, characters)``.
    """
    tokens_line = next((ln for ln in block if ln.startswith(TOKENS)), None)
    if tokens_line is None:
        tokens = _unmark(ast.literal_eval(block[0].split(": ", 1)[1]))
        return bool(token_check.split_triggers(text, tokens, claimed)), len("\n".join(block))
    try:
        tokens = ast.literal_eval("[" + tokens_line.removeprefix(TOKENS).replace(" | ", ", ") + "]")
    except (SyntaxError, ValueError):
        return True, len("\n".join(block))  # unknown tokens: count the block as in full
    split = bool(token_check.split_triggers(text, tokens, claimed))
    compact = token_check.marked(text, tokens)
    if compact is None:
        return split, len("\n".join(block))
    rest = [ln for ln in block[1:] if not ln.startswith(TOKENS)]
    first = block[0].split(": ", 1)[0] + f": {compact!r}"
    return split, len("\n".join([first, *rest]))


def jev_answers(key: str, unit: dict, cache: dict) -> list[float]:
    """Return Jev's probability for each shown probe, from ``cache`` or one call.

    Args:
        key: The unit's folder, the cache key.
        unit: The unit from :func:`read_unit`.
        cache: The answers already known, by key. A new answer is added.

    Returns:
        One probability for each probe, in probe order.
    """
    if key not in cache:
        texts = [text for _, text, _ in unit["blocks"]]
        cache[key] = jev.predict_labels(unit["hypothesis"], texts, noun=unit["noun"])
    return cache[key]


def prompt_sizes(unit: dict, flags: list[bool]) -> tuple[int, int]:
    """Return the characters of the probe listing in today's form, and with Jev's flags.

    With flags, a probe stays in full when Jev flags it or its label can depend on a
    split. The others are in short form, with no flag line.

    Args:
        unit: The unit from :func:`read_unit`.
        flags: Jev's flag for each probe.

    Returns:
        ``(before, after)`` in characters.
    """
    before = after = 0
    parts = zip(unit["blocks"], unit["split"], unit["size"], flags, strict=True)
    for n, ((label, text, _), split, size, flag) in enumerate(parts):
        before += size
        if flag:
            after += size + 1 + len(token_check.flag_line(label))
        elif split:
            after += size
        else:
            after += len(token_check.short_line(n, label, text))
    return before, after


def load_rows(roots: tuple[Path, ...], cache: Path) -> list[tuple[dict, list[float]]]:
    """Return each usable unit under ``roots`` with Jev's answers, and cache new answers.

    Args:
        roots: The folders to search for ``review.check.prompt.md``.
        cache: A JSONL file of Jev's answers by unit. New answers are appended.

    Returns:
        ``(unit, probabilities)`` for each unit that is not a new probe set.
    """
    known = {}
    if cache.exists():
        known = {r["key"]: r["p"] for r in map(json.loads, cache.read_text().splitlines())}
    rows = []
    for prompt in sorted({p.resolve() for r in roots for p in r.rglob("review.check.prompt.md")}):
        unit = read_unit(prompt)
        if unit is None or sum(unit["fixed"]) >= NEW_SET * len(unit["fixed"]):
            continue
        key = f"{prompt.parent.parent.name}/{prompt.parent.name}"
        fresh = key not in known
        p = jev_answers(key, unit, known)
        if fresh:
            with cache.open("a") as fh:
                fh.write(json.dumps({"key": key, "p": p}) + "\n")
        rows.append((unit, p))
    return rows


def at_threshold(rows: list[tuple[dict, list[float]]], t: float, fixed: list[bool]) -> dict:
    """Return the flags, the fixed probes they keep in full, and the sizes at threshold ``t``.

    Args:
        rows: The units and Jev's answers, from :func:`load_rows`.
        t: The threshold.
        fixed: For each probe of ``rows`` in order, if the reviewer fixed it.

    Returns:
        One row of the report.
    """
    before = after = 0
    flags_all, full_all = [], []
    for unit, p in rows:
        flags = [
            (prob >= t) != label for (label, _, _), prob in zip(unit["blocks"], p, strict=True)
        ]
        flags_all += flags
        b, a = prompt_sizes(unit, flags)
        before, after = before + b, after + a
        # A probe stays in full when Jev flags it or when its label can depend on a split.
        full_all += [f or sp for f, sp in zip(flags, unit["split"], strict=True)]
    hit = sum(f and x for f, x in zip(flags_all, fixed, strict=True))
    kept = sum(f and x for f, x in zip(full_all, fixed, strict=True))
    return {
        "threshold": t,
        "flagged": sum(flags_all),
        "flag_rate": round(sum(flags_all) / len(flags_all), 3),
        "fixed_flagged": hit,
        "recall": round(hit / max(1, sum(fixed)), 3),
        "full": sum(full_all),
        "fixed_in_full": kept,
        "fixed_in_full_share": round(kept / max(1, sum(fixed)), 3),
        "listing_chars_before": before,
        "listing_chars_after": after,
    }


@click.command()
@click.argument("roots", nargs=-1, type=click.Path(exists=True, path_type=Path))
@click.option("--cache", type=click.Path(path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(roots: tuple[Path, ...], cache: Path, out: Path) -> None:
    """Calibrate the label flags on the check prompts under ROOTS.

    Args:
        roots: The folders to search for stored token checks.
        cache: A JSONL file of Jev's answers by unit, read and appended to.
        out: The JSON report to write.
    """
    rows = load_rows(roots, cache)
    scores, fixed = [], []
    for unit, p in rows:
        for (label, _, _), prob, was_fixed in zip(unit["blocks"], p, unit["fixed"], strict=True):
            scores.append(1 - prob if label else prob)  # how far Jev disagrees with the label
            fixed.append(was_fixed)
    report = {
        "units": len(rows),
        "units_with_fixes": sum(any(u["fixed"]) for u, _ in rows),
        "probes": len(fixed),
        "fixed": sum(fixed),
        "split": sum(sum(u["split"]) for u, _ in rows),
        "fixed_split": sum(
            sp and x for u, _ in rows for sp, x in zip(u["split"], u["fixed"], strict=True)
        ),
        "auroc": auroc(scores, fixed),
        "thresholds": [at_threshold(rows, t, fixed) for t in THRESHOLDS],
    }
    out.write_text(json.dumps(report, indent=1) + "\n")
    click.echo(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
