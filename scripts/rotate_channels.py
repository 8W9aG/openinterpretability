"""Test ROTATE's vocabulary channels against VERIFIED explanations (#5871).

ROTATE (Avrahamy, Gur-Arieh, & Geva, 2026, arXiv 2604.06005) splits a neuron's weight
vector into "vocabulary channels". A channel is a reflection of the weights whose
projection onto the vocabulary has a high kurtosis. The method uses the weights only.
This script asks if a VERIFIED pole's top channel names the tokens of its explanation.
It must do so more often than the top channel of a random neuron in the same layer.

The channel search is a port of the authors' code, in ``rotate_pursuit.py``.

The script has two commands:

* ``run`` finds the channels of each pole and of its control neuron on the GPU. It writes
  one row for each pole and side, and the items for the blind judge.
* ``summarise`` reads those rows and the judge's answers. It writes the rates, with their
  intervals, by model, side and the #5144 label.

    uv run python scripts/rotate_channels.py run --out docs/analyses/rotate-channels.jsonl \\
        --judge-dir docs/analyses/rotate-channels-judge
    uv run python scripts/rotate_channels.py summarise --rows docs/analyses/rotate-channels.jsonl \\
        --judge-dir docs/analyses/rotate-channels-judge \\
        --out docs/analyses/rotate-channels.summary.json
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rotate_judge import SEED, load_answers, write_judge  # noqa: E402
from rotate_pursuit import PursuitConfig, find_channels, kurtosis  # noqa: E402

MODELS = ("openai-community/gpt2", "EleutherAI/pythia-70m")
SIDES = ("in", "out")
CHANNELS = 3  # channels found for each neuron; the question is about the first
TOP = 20  # tokens read from a channel
BOOT = 2000
BATCH = 256  # neurons optimised together
LABELS_DIR = Path("papers/token-set-ceiling/labels")

# ---------------------------------------------------------------------------
# Reading and scoring a channel
# ---------------------------------------------------------------------------


def normalise(token: str) -> str:
    """A token's text as the overlap compares it: no edge spaces or ``Ġ``, lower case.

    Args:
        token: A decoded token or a token that an explanation lists.

    Examples:
        >>> normalise(" Paris"), normalise("ĠThe"), normalise("F")
        ('paris', 'the', 'f')
    """
    return token.replace("Ġ", " ").replace("▁", " ").strip().lower()


def top_ids(logits: torch.Tensor, tail: str, k: int = TOP) -> list[int]:
    """The ``k`` token ids at the end of ``tail`` of one projection.

    ``tail`` is ``"high"``, ``"low"`` or ``"skew"``. ``"skew"`` reads the tail on the side
    of the skew, as ROTATE's mask does, and ``"high"`` when the skew is zero.

    Args:
        logits: ``[vocab]`` projection.
        tail: Which end to read.
        k: How many ids.

    Examples:
        >>> top_ids(torch.tensor([0.0, 5.0, -1.0, 0.5]), "high", 2)
        [1, 3]
        >>> top_ids(torch.tensor([0.0, 0.1, -9.0, 0.2]), "skew", 1)
        [2]
    """
    if tail == "skew":
        z = (logits - logits.mean()) / logits.std(unbiased=False).clamp_min(1e-8)
        tail = "low" if float((z**3).mean()) < 0 else "high"
    order = torch.argsort(logits, descending=tail == "high")
    return order[:k].tolist()


def hit(tokens: Sequence[str], targets: set[str]) -> bool:
    """True when one of ``tokens``, normalised, is in ``targets``. Empty tokens never hit.

    Args:
        tokens: A channel's top tokens.
        targets: The explanation's tokens, normalised.

    Examples:
        >>> hit([" Paris", "ing"], {"paris"}), hit([" ", "x"], {""})
        (True, False)
    """
    return any((t := normalise(tok)) and t in targets for tok in tokens)


def pick_controls(poles: Sequence[dict], width: int, seed: int = SEED) -> dict[str, int]:
    """``{slug: neuron}``: a control neuron in the pole's layer that has no VERIFIED pole.

    Args:
        poles: Rows with ``slug``, ``layer`` and ``neuron``.
        width: The MLP width of the model.
        seed: The seed of the draw.

    Raises:
        ValueError: When a layer has no neuron left to draw.
    """
    rng = random.Random(seed)
    verified: dict[int, set[int]] = {}
    for p in poles:
        verified.setdefault(p["layer"], set()).add(p["neuron"])
    out = {}
    for p in sorted(poles, key=lambda p: p["slug"]):
        free = width - len(verified[p["layer"]])
        if free <= 0:
            raise ValueError(f"layer {p['layer']} has no neuron without a VERIFIED pole")
        while (n := rng.randrange(width)) in verified[p["layer"]]:
            pass
        out[p["slug"]] = n
    return out


def pole_sign(pole: str) -> float:
    """``1`` for a positive pole, ``-1`` for a negative pole.

    Args:
        pole: ``"positive"`` or ``"negative"``.

    Examples:
        >>> pole_sign("positive"), pole_sign("negative")
        (1.0, -1.0)
    """
    return 1.0 if pole == "positive" else -1.0


def read_channels(vecs: torch.Tensor, channels: torch.Tensor, unembed: torch.Tensor, sign: float,
                  decode: Callable[[list[int]], list[str]]) -> dict:  # fmt: skip
    """The top tokens of one neuron's channels and of its raw projection.

    Args:
        vecs: ``[d]`` weight vector.
        channels: ``[channels, d]`` channels of ``vecs``.
        unembed: ``[vocab, d]`` projection to the vocabulary.
        sign: The pole's sign, to read the tail that the pole pushes.
        decode: Maps token ids to their text, one string for each id.
    """
    unembed = unembed.float()
    proj = (channels.to(unembed) @ unembed.T).cpu()
    raw = (sign * (vecs.to(unembed) @ unembed.T)).cpu()
    return {
        "skew": [decode(top_ids(p, "skew")) for p in proj],
        "pole": [decode(top_ids(sign * p, "high")) for p in proj],
        "raw": decode(top_ids(raw, "high")),
        "kurtosis": [round(float(kurtosis(p)), 3) for p in proj],
        "cos": [
            round(float(torch.nn.functional.cosine_similarity(c.to(vecs), vecs, dim=0)), 4)
            for c in channels
        ],
    }


def score(reading: dict, targets: set[str]) -> dict:
    """The overlap hits of one reading against an explanation's tokens.

    Args:
        reading: The output of :func:`read_channels`.
        targets: The explanation's tokens, normalised.

    Examples:
        >>> r = {"skew": [["a"], ["b"]], "pole": [["c"], ["d"]], "raw": ["b"]}
        >>> score(r, {"b"})
        {'top': False, 'any': True, 'top_pole': False, 'any_pole': False, 'raw': True}
    """
    return {
        "top": hit(reading["skew"][0], targets),
        "any": any(hit(t, targets) for t in reading["skew"]),
        "top_pole": hit(reading["pole"][0], targets),
        "any_pole": any(hit(t, targets) for t in reading["pole"]),
        "raw": hit(reading["raw"], targets),
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def paired_interval(
    a: Sequence[bool], b: Sequence[bool], seed: int = SEED, draws: int = BOOT
) -> list[float]:
    """The 95% bootstrap interval of ``mean(a) - mean(b)``, resampling the pairs.

    Args:
        a: The poles' hits.
        b: The controls' hits, in the same order.
        seed: The bootstrap seed.
        draws: The resamples.

    Examples:
        >>> paired_interval([True] * 5, [False] * 5)
        [1.0, 1.0]
        >>> paired_interval([], [])
        [0.0, 0.0]
    """
    n = len(a)
    if n == 0:
        return [0.0, 0.0]
    rng = random.Random(seed)
    diffs = [int(x) - int(y) for x, y in zip(a, b, strict=True)]
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return [round(means[int(0.025 * draws)], 4), round(means[int(0.975 * draws) - 1], 4)]


def rate(xs: Sequence[bool]) -> dict:
    """The share of ``xs`` that is true, with its 95% Wilson interval.

    Args:
        xs: The outcomes.

    Examples:
        >>> rate([True, False])["rate"]
        0.5
    """
    from openinterpretability.interference.keep import wilson

    k, n = sum(map(bool, xs)), len(xs)
    return {"n": n, "k": k, "rate": round(k / n, 4) if n else None, "ci": wilson(k, n)}


def summarise_group(rows: Sequence[dict], answers: dict[str, str]) -> dict:
    """The overlap rates of poles and controls, their paired difference, and the judge.

    ``top_vs_raw`` compares the pole's top channel with the pole's raw projection. It shows
    if the rotation adds a hit that the plain projection doesn't have.

    Args:
        rows: The rows of one group.
        answers: ``{"<slug>|<side>": "pole" | "control"}`` from the judge.
    """
    out = {"n": len(rows)}
    for key in ("top", "any", "top_pole", "any_pole", "raw"):
        p = [r["pole_hits"][key] for r in rows]
        c = [r["control_hits"][key] for r in rows]
        out[key] = {"pole": rate(p), "control": rate(c),
                    "diff": round((sum(p) - sum(c)) / len(rows), 4) if rows else None,
                    "diff_ci": paired_interval(p, c)}  # fmt: skip
    top, raw = [r["pole_hits"]["top"] for r in rows], [r["pole_hits"]["raw"] for r in rows]
    out["top_vs_raw"] = {"top_only": sum(t and not w for t, w in zip(top, raw, strict=True)),
                         "raw_only": sum(w and not t for t, w in zip(top, raw, strict=True)),
                         "diff_ci": paired_interval(top, raw)}  # fmt: skip
    picks = [
        answers[f"{r['slug']}|{r['side']}"] == "pole"
        for r in rows
        if f"{r['slug']}|{r['side']}" in answers
    ]
    out["judge"] = rate(picks)
    return out


def groups(rows: Sequence[dict]) -> dict[str, list[dict]]:
    """The rows by group: all, model, side, ``token-set`` against ``context``, and crossings.

    Args:
        rows: The rows that :func:`run` writes.
    """
    out: dict[str, list[dict]] = {}
    for r in rows:
        keys = [
            "all",
            f"side={r['side']}",
            f"model={r['model']}",
            f"model={r['model']}|side={r['side']}",
        ]
        if r["label"] != "unlabelled":
            kind = "token-set" if r["label"] == "token-set" else "context"
            keys += ["labelled", f"label={kind}", f"side={r['side']}|label={kind}"]
        for key in keys:
            out.setdefault(key, []).append(r)
    return out


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def load_labels(folder: Path = LABELS_DIR) -> dict[str, str]:
    """``{slug: label}`` from the first rater's #5144 label files.

    Args:
        folder: The folder of ``labels-*.json``.
    """
    out = {}
    for path in sorted(folder.glob("labels-*.json")):
        out |= {row["slug"]: row["label"] for row in json.loads(path.read_text())}
    return out


def side_vectors(runner, layer: int, side: str):
    """``([width, d], [vocab, d])``: one side's weight rows and its vocabulary projection.

    The input side reads ``wiring.mlp_reads`` through the input embedding, and the output
    side reads ``w_out`` through the final norm and the unembedding. GPT-2 ties the two.

    Args:
        runner: The loaded model runner.
        layer: The layer.
        side: ``"in"`` or ``"out"``.
    """
    import weight_kurtosis as wk

    if side == "in":
        return wk.read_rows(runner, layer), runner.model.get_input_embeddings().weight.detach()
    return wk.write_rows(runner, layer), runner.model.get_output_embeddings().weight.detach()


@click.group()
def cli() -> None:
    """Test ROTATE's channels against VERIFIED explanations."""


def collect_poles(records: Sequence, model: str, labels: dict[str, str]) -> list[dict]:
    """One dict for each VERIFIED pole, sorted by slug, with its #5144 label.

    Args:
        records: The model's VERIFIED records.
        model: The model's name.
        labels: The #5144 labels by slug. A pole with no label gets ``"unlabelled"``.
    """
    poles = []
    for record in records:
        ident = record.submission.identifier
        poles.append({"slug": ident.slug, "model": model, "layer": ident.layer,
                      "neuron": ident.neuron_idx,
                      "pole": str(getattr(ident.pole, "value", ident.pole)),
                      "label": labels.get(ident.slug, "unlabelled"),
                      "explanation": record.submission.natural_language_explanation,
                      "tokens": list(record.submission.activating_tokens)})  # fmt: skip
    return sorted(poles, key=lambda p: p["slug"])


def layer_rows(runner, poles: Sequence[dict], controls: dict[str, int], layer: int, side: str,
               device: str) -> list[dict]:  # fmt: skip
    """The rows of one layer and side: the channels of each pole and its control, scored.

    Args:
        runner: The model's runner.
        poles: The poles of this layer.
        controls: The control neuron of each pole, by slug.
        layer: The layer.
        side: ``"in"`` or ``"out"``.
        device: The torch device.
    """
    tok = runner.tokenizer
    decode = lambda ids: [tok.decode([i]) for i in ids]  # noqa: E731
    weights, unembed = side_vectors(runner, layer, side)
    unembed = unembed.float().to(device)
    neurons = sorted({p["neuron"] for p in poles} | {controls[p["slug"]] for p in poles})
    found = {}
    cfg = PursuitConfig(num_channels=CHANNELS)
    for start in range(0, len(neurons), BATCH):
        chunk = neurons[start : start + BATCH]
        chans = find_channels(weights[chunk].float(), unembed, cfg, seed=SEED)
        found |= dict(zip(chunk, chans, strict=True))
    rows = []
    for p in poles:
        sign, targets = pole_sign(p["pole"]), {normalise(t) for t in p["tokens"]} - {""}
        c = controls[p["slug"]]
        mine = read_channels(weights[p["neuron"]], found[p["neuron"]], unembed, sign, decode)
        theirs = read_channels(weights[c], found[c], unembed, sign, decode)
        rows.append({**{k: p[k] for k in ("slug", "model", "layer", "neuron", "pole", "label",
                                          "explanation", "tokens")},
                     "side": side, "control": c, "pole_channels": mine, "control_channels": theirs,
                     "pole_hits": score(mine, targets),
                     "control_hits": score(theirs, targets)})  # fmt: skip
    return rows


@cli.command()
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--judge-dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--device", default="cuda")
@click.option("--limit", default=0, help="Poles per model, for a smoke run. 0 means all.")
def run(wiki_dir: Path, out: Path, judge_dir: Path, device: str, limit: int) -> None:
    """Find the channels of each VERIFIED pole and its control, and score them.

    Args:
        wiki_dir: The registry.
        out: The rows, one for each pole and side.
        judge_dir: The folder for the judge's item and key files.
        device: The torch device.
        limit: Poles per model, for a smoke run.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.interference.keep import verified_records

    labels = load_labels()
    rows = []
    for model in MODELS:
        records = verified_records(wiki_dir, model)
        poles = collect_poles(records, model, labels)
        labelled = sum(p["label"] != "unlabelled" for p in poles)
        click.echo(f"{model}: {len(poles)} VERIFIED poles, {labelled} with a label", err=True)
        # Draw the controls before a smoke run cuts the poles, so no VERIFIED neuron is one.
        controls = pick_controls(poles, records[0].submission.model_mlp_width)
        poles = poles[:limit] if limit else poles
        runner = _load_runner(model, device, "float32", None)
        for side in SIDES:
            for layer in sorted({p["layer"] for p in poles}):
                at = [p for p in poles if p["layer"] == layer]
                rows += layer_rows(runner, at, controls, layer, side, device)
                click.echo(f"{model} L{layer} {side}: {len(at)} poles", err=True)
        del runner
    # Sort, so that the rows and the judge's seeded order don't depend on the layer order.
    rows.sort(key=lambda r: (r["slug"], r["side"]))
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    n_items = write_judge(rows, judge_dir)
    click.echo(f"{len(rows)} rows, {n_items} judge items", err=True)


@cli.command()
@click.option("--rows", "rows_path", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--judge-dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def summarise(rows_path: Path, judge_dir: Path, out: Path) -> None:
    """Write the rates and intervals of each group.

    Args:
        rows_path: The rows that ``run`` wrote.
        judge_dir: The judge's folder.
        out: The summary JSON.
    """
    # Split on a newline only: a token such as U+2028 is a line break to splitlines().
    rows = [json.loads(line) for line in rows_path.read_text().split("\n") if line]
    answers = load_answers(judge_dir)
    summary = {name: summarise_group(rs, answers) for name, rs in sorted(groups(rows).items())}
    body = ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in summary.items())
    out.write_text(f"{{\n{body}\n}}\n")
    click.echo(
        json.dumps(
            {k: {m: v[m] for m in ("n", "top", "judge")} for k, v in summary.items()}, indent=1
        )
    )


if __name__ == "__main__":
    cli()
