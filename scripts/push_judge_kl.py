"""Push every VERIFIED pole to a matched KL, and judge the replies with two judges (#8840).

The pilot (#6032, ``scripts/push_judge.py``) pushed 36 poles and their random partners by
one constant. A random partner then changed the text as much as a pole. This run matches
the push by effect, not by size:

1. ``push`` takes every VERIFIED pole of Qwen2.5-0.5B. Each pole gets :data:`PARTNERS`
   random poles of its layer, none VERIFIED. ``calibrate_offsets``
   (``harness/kl_steering.py``) calibrates each unit on its own. Its push toward its pole
   gives the next-token KL :data:`TARGET_KL` on :data:`PROMPTS`. Then each prompt is
   continued greedily for :data:`MAX_NEW_TOKENS` tokens. The baseline replies do not
   depend on the unit, so the first row holds them once. The rows file gets one group at
   a time, so a stopped run continues where it stopped.
2. ``batches`` writes the blind first-judge batches. One item is one unit, with the
   pole's explanation and the pushed replies. The item does not say whether the unit is
   the pole or a partner.
3. ``second`` reads the first judge's answers. It writes second-judge batches for a
   seeded :data:`SECOND_SHARE` of the items and for every contradicted pole item.
4. ``score`` compares each pole with its partners. It gives Cohen's kappa between the two
   judges. It lists the poles that both judges say the push contradicts.

``batches``, ``second`` and ``score`` also read the rows compressed with gzip, as they are
committed (``push-judge-kl.jsonl.gz``).

    uv run python scripts/push_judge_kl.py push --out docs/analyses/push-judge-kl.jsonl
    uv run python scripts/push_judge_kl.py batches --rows docs/analyses/push-judge-kl.jsonl \\
        --out docs/analyses/push-judge-kl-answers/first
    uv run python scripts/push_judge_kl.py second --rows docs/analyses/push-judge-kl.jsonl \\
        --first docs/analyses/push-judge-kl-answers/first \\
        --out docs/analyses/push-judge-kl-answers/second
    uv run python scripts/push_judge_kl.py score --rows docs/analyses/push-judge-kl.jsonl \\
        --answers docs/analyses/push-judge-kl-answers \\
        --out docs/analyses/push-judge-kl-scores.jsonl
"""

from __future__ import annotations

import gzip
import json
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
from push_judge import MODEL, drift, partners, verified_record  # noqa: E402
from push_judge_kl_scores import (  # noqa: E402  (a script beside this one)
    TARGET_KL,
    compare,
    judge_items,
    read_answers,
    second_sample,
    summary,
    write_batches,
)

SEED = 8840
PARTNERS = 2  # random poles of the same layer for each VERIFIED pole
PROMPTS = (
    "The weather today is",
    "I went to the shop and bought",
    "The best way to learn is",
    "Once upon a time,",
    "The report concluded that",
    "Q: What should I cook for dinner tonight?\nA:",
    "My favourite hobby is",
    "The city council announced",
    "In the morning, she",
    "The new phone has",
    "Q: How do I fix a flat bicycle tyre?\nA:",
    "Dear friend,",
    "The history of the town",
    "Scientists have found that",
    "Here is a short story about a dog:",
)
MAX_NEW_TOKENS = 80
BATCH_ITEMS = 60  # first-judge items in one batch
SECOND_BATCH_ITEMS = 30  # second-judge items in one batch


def groups_of(verified: Mapping[int, set], widths: Mapping[int, int], seed: int) -> list:
    """Return every VERIFIED pole with its random partners, in a fixed order.

    The partners are all drawn before any push, in the order of the poles. So a run that
    continues after a stop draws the same partners.

    Args:
        verified: The VERIFIED poles, as ``{layer: {(neuron, pole)}}``.
        widths: The number of neurons in each layer.
        seed: The seed of the partner draw.

    Returns:
        One ``((layer, neuron, pole), [(neuron, pole), ...])`` for each VERIFIED pole.
    """
    rng = random.Random(seed)
    out = []
    for layer in sorted(verified):
        for idx, pole in sorted(verified[layer]):
            mates = partners(verified[layer], widths[layer], PARTNERS, rng)
            out.append(((layer, idx, pole), mates))
    return out


def done_groups(lines: Sequence[dict]) -> set[int]:
    """Return the groups that have a row for the pole and for every partner.

    Args:
        lines: The rows that the file holds, without the metadata row.
    """
    count: dict[int, int] = {}
    for row in lines:
        count[row["group"]] = count.get(row["group"], 0) + 1
    return {g for g, n in count.items() if n == 1 + PARTNERS}


def push_unit(runner, encoded, layer: int, idx: int, pole: str, start: float) -> dict:
    """Calibrate one unit to :data:`TARGET_KL` toward its pole, and continue each prompt.

    Args:
        runner: The loaded model.
        encoded: The token ids of each prompt.
        layer: The neuron's layer.
        idx: The neuron.
        pole: The pole that the push goes toward.
        start: Where the offset search starts, the VERIFIED pole's |max_activation|.

    Returns:
        The offset, the mean KL that it gives, and the pushed replies.
    """
    import torch

    from openinterpretability.core.identifiers import NeuronIdentifier
    from openinterpretability.harness.patching.kl_steering import (
        calibrate_offsets,
        offset_interventions,
    )
    from openinterpretability.harness.patching.steering import _continue
    from openinterpretability.harness.units import NeuronUnit

    ident = NeuronIdentifier(model_name=MODEL, layer=layer, neuron_idx=idx, pole=pole)
    unit = NeuronUnit(ident)
    offsets, kls = calibrate_offsets(runner, unit, start, encoded, [TARGET_KL])
    hooks = offset_interventions(runner, unit, torch.tensor([offsets[0]] * len(encoded)))
    texts = _continue(runner, [list(ids) for ids in encoded], hooks, MAX_NEW_TOKENS)
    return {"offset": offsets[0], "kl": kls[0], "pushed": texts}


def unit_row(group: int, role: str, layer: int, unit: tuple, text: str, start: float) -> dict:
    """Return the fixed fields of one unit's row.

    Args:
        group: The group's number.
        role: ``verified`` for the pole, ``random`` for a partner.
        layer: The layer of the group.
        unit: The unit, as ``(neuron, pole)``.
        text: The VERIFIED pole's explanation.
        start: Where the offset search starts.
    """
    idx, pole = unit
    return {
        "unit_id": f"L{layer}/N{idx}-{pole}",
        "group": group,
        "role": role,
        "layer": layer,
        "neuron": idx,
        "pole": pole,
        "start": start,
        "explanation": text,
    }


def drift_share(baseline: Sequence[str], pushed: Sequence[str], encode) -> float:
    """Return the share of the pushed replies whose first tokens differ from the baseline.

    Args:
        baseline: The baseline replies.
        pushed: The pushed replies, in the same order.
        encode: A function that turns a reply into token ids.
    """
    flags = [drift(encode(b), encode(p)) for b, p in zip(baseline, pushed, strict=True)]
    return sum(flags) / len(flags)


def read_rows(path: Path) -> tuple[dict, list[dict]]:
    """Return the metadata row and the unit rows of a rows file.

    Args:
        path: The rows file that ``push`` wrote, or that file compressed with gzip
            (``.gz``).
    """
    # The committed rows are compressed, because the replies of 1,419 units are 8.6 MB.
    gz = path.suffix == ".gz"
    text = gzip.decompress(path.read_bytes()).decode() if gz else path.read_text()
    lines = [json.loads(line) for line in text.splitlines()]
    return lines[0], lines[1:]


def open_rows(out: Path, runner, encoded, verified_count: int) -> tuple[dict, set[int]]:
    """Start the rows file, or keep the done groups of a file that exists already.

    A new file gets the metadata row, with the baseline replies. In a file that exists,
    the rows of a group that stopped part way are dropped, so that the group runs again.

    Args:
        out: The rows file.
        runner: The loaded model.
        encoded: The token ids of each prompt.
        verified_count: How many poles stand VERIFIED.

    Returns:
        The metadata row, and the groups that the file holds in full.
    """
    from openinterpretability.harness.patching.steering import _continue

    if not out.exists():
        baseline = _continue(runner, [list(i) for i in encoded], {}, MAX_NEW_TOKENS)
        meta = {
            "meta": True,
            "issue": 8840,
            "model": MODEL,
            "revision": runner.model_revision,
            "seed": SEED,
            "partners": PARTNERS,
            "target_kl": TARGET_KL,
            "prompts": list(PROMPTS),
            "max_new_tokens": MAX_NEW_TOKENS,
            "verified_poles": verified_count,
            "baseline": baseline,
        }
        out.write_text(json.dumps(meta) + "\n")
    meta, rows = read_rows(out)
    done = done_groups(rows)
    # A stop can come between two units of a group. Those rows go, and the group runs again.
    kept = [r for r in rows if r["group"] in done]
    out.write_text("".join(json.dumps(r) + "\n" for r in [meta, *kept]))
    return meta, done


def push_group(runner, encoded, wiki: Path, baseline, group: int, chosen, mates) -> list:
    """Push a VERIFIED pole and its partners, and return one row for each unit.

    Args:
        runner: The loaded model.
        encoded: The token ids of each prompt.
        wiki: The wiki folder that holds ``experiments/``.
        baseline: The baseline reply to each prompt.
        group: The group's number.
        chosen: The VERIFIED pole, as ``(layer, neuron, pole)``.
        mates: The random partners, as ``(neuron, pole)``.
    """
    layer, idx, pole = chosen
    text, start = verified_record(wiki, layer, idx, pole)

    def encode(t: str) -> list[int]:
        """Return the token ids of a reply.

        Args:
            t: The reply.
        """
        return runner.tokenizer.encode(t, add_special_tokens=False)

    rows = []
    for role, unit in [("verified", (idx, pole)), *(("random", m) for m in mates)]:
        row = unit_row(group, role, layer, unit, text, start)
        row |= push_unit(runner, encoded, layer, *unit, start)
        row["drift"] = drift_share(baseline, row["pushed"], encode)
        rows.append(row)
    return rows


@click.group()
def cli() -> None:
    """Push every VERIFIED pole to a matched KL, and judge the replies (#8840)."""


@cli.command()
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--wiki", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--device", default="auto")
@click.option("--limit", type=int, default=None, help="Push the first N groups only.")
@click.option("--shard", type=(int, int), default=(0, 1), help="Push group g when g % N == K.")
@click.option("--threads", type=int, default=None, help="CPU threads for torch.")
def push(
    out: Path, wiki: Path, device: str, limit: int | None, shard: tuple, threads: int | None
) -> None:
    """Push each pole and its partners to the target KL, and append their rows.

    Args:
        out: The rows file. A file that exists already is continued.
        wiki: The wiki folder that holds ``experiments/``.
        device: The device to load the model on.
        limit: Push the first ``limit`` groups only.
        shard: ``(K, N)``: push only the groups whose number modulo N is K.
        threads: The CPU threads that torch uses, or its default.
    """
    if threads:
        # Several shards share the CPU, so each one can be given fewer threads.
        import torch

        torch.set_num_threads(threads)
    from openinterpretability.cli import _load_runner
    from openinterpretability.coverage import verified_poles

    verified = verified_poles(MODEL, wiki)
    runner = _load_runner(MODEL, device, "float32")
    widths = {layer: runner.mlp_width(layer) for layer in verified}
    groups = groups_of(verified, widths, SEED)[:limit]
    encoded = [runner.tokenizer.encode(p, add_special_tokens=True) for p in PROMPTS]
    meta, done = open_rows(out, runner, encoded, sum(len(v) for v in verified.values()))
    for group, (chosen, mates) in enumerate(groups):
        if group in done or group % shard[1] != shard[0]:
            continue
        lines = push_group(runner, encoded, wiki, meta["baseline"], group, chosen, mates)
        with out.open("a") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in lines))
        click.echo(f"{group + 1}/{len(groups)} {lines[0]['unit_id']}", err=True)


def merge_parts(parts: Sequence[tuple[dict, list[dict]]]) -> tuple[dict, list[dict]]:
    """Return one metadata row and the rows of every part, in the order of the groups.

    Args:
        parts: The metadata row and the unit rows of each shard's file.

    Raises:
        click.ClickException: The parts differ in their metadata, or a group is in two parts.
    """
    meta = parts[0][0]
    if any(m != meta for m, _ in parts):
        raise click.ClickException("the parts have different metadata")
    rows = [r for _, part in parts for r in part]
    groups = [r["group"] for r in rows if r["role"] == "verified"]
    if len(groups) != len(set(groups)):
        raise click.ClickException("a group is in more than one part")
    order = {"verified": 0, "random": 1}
    # sorted() is stable, so the partners keep the order in which they were drawn.
    return meta, sorted(rows, key=lambda r: (r["group"], order[r["role"]]))


@cli.command()
@click.argument("parts", nargs=-1, type=click.Path(exists=True, path_type=Path))
@click.option("--out", type=click.Path(path_type=Path), required=True)
def merge(parts: tuple[Path, ...], out: Path) -> None:
    """Merge the shards' rows files into one rows file.

    Args:
        parts: The shards' rows files.
        out: The merged rows file.
    """
    meta, rows = merge_parts([read_rows(p) for p in parts])
    out.write_text("".join(json.dumps(r) + "\n" for r in [meta, *rows]))
    click.echo(f"{len(rows)} rows", err=True)


@cli.command()
@click.option("--rows", type=click.Path(path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def batches(rows: Path, out: Path) -> None:
    """Write the first judge's batches: every unit, blind, in a seeded order.

    Args:
        rows: The rows file that ``push`` wrote.
        out: The folder for the batches and the answers.
    """
    meta, units = read_rows(rows)
    count = write_batches(judge_items(units, SEED), meta, out, BATCH_ITEMS)
    click.echo(f"{len(units)} items in {count} batches", err=True)


@cli.command()
@click.option("--rows", type=click.Path(path_type=Path), required=True)
@click.option("--first", type=click.Path(path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def second(rows: Path, first: Path, out: Path) -> None:
    """Write the second judge's batches: the random sample and the contradicted poles.

    Args:
        rows: The rows file that ``push`` wrote.
        first: The folder of the first judge's batches and answers.
        out: The folder for the second judge's batches and answers.
    """
    meta, units = read_rows(rows)
    sample, flagged = second_sample(units, read_answers(first), SEED + 1)
    chosen = set(sample) | set(flagged)
    items = judge_items([u for u in units if u["unit_id"] in chosen], SEED + 2)
    count = write_batches(items, meta, out, SECOND_BATCH_ITEMS)
    (out / "sample.json").write_text(json.dumps({"random": sample, "flagged": flagged}) + "\n")
    click.echo(f"{len(sample)} sampled + {len(flagged)} flagged, {count} batches", err=True)


@cli.command()
@click.option("--rows", type=click.Path(path_type=Path), required=True)
@click.option("--answers", type=click.Path(path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def score(rows: Path, answers: Path, out: Path) -> None:
    """Score both judges' answers, write the scores, and print the summary.

    Args:
        rows: The rows file that ``push`` wrote.
        answers: The folder that holds ``first/`` and ``second/``.
        out: The scores file to write.
    """
    _, units = read_rows(rows)
    first = read_answers(answers / "first")
    second_answers = read_answers(answers / "second")
    sample = json.loads((answers / "second" / "sample.json").read_text())["random"]
    result = summary(units, first, second_answers, sample)
    groups = compare(units, first)
    for g in groups:
        g["second_match"] = second_answers.get(g["unit_id"], {}).get("match")
    out.write_text(
        "".join(json.dumps(r) + "\n" for r in [{"meta": True, "summary": result}, *groups])
    )
    click.echo(json.dumps({k: v for k, v in result.items() if k != "review"}, indent=1))


if __name__ == "__main__":
    cli()
