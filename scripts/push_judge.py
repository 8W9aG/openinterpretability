"""Push VERIFIED poles and random poles, and judge what the model writes (issue #6032).

*Mapping every neuron in Qwen3-8B* (#6030) pushes a neuron by adding a constant at every
token, and a judge reads the replies. A neuron counts only when it beats random neurons
of its layer pushed as hard. This script runs a pilot of that test on Qwen2.5-0.5B's
VERIFIED poles:

1. ``push`` takes a seeded sample of VERIFIED poles, stratified over the layers. Each
   pole gets :data:`PARTNERS` random poles of the same layer. Every unit gets the same
   push: ``k`` times the VERIFIED pole's ``|max_activation|``, for each ``k`` in
   :data:`SIZES`. Each push goes toward the unit's pole and away from it. The push is
   added to the neuron at every position of the prompt and of the reply. The replies are
   greedy.
2. ``push`` also writes blind judge batches. One item is one unit at one setting, with
   the pole's explanation, the baseline replies and the pushed replies. The item does not
   say whether the unit is the pole or a random partner.
3. ``score`` reads the judges' answers and compares each pole with its partners.

    uv run python scripts/push_judge.py push --out docs/analyses/push-judge.jsonl \\
        --batches build/push-judge
    uv run python scripts/push_judge.py score --rows docs/analyses/push-judge.jsonl \\
        --batches docs/analyses/push-judge-answers \\
        --out docs/analyses/push-judge-scores.jsonl

The judges write ``answer-*.json`` beside the batch prompts. The pilot's answers and the
item keys are kept in ``docs/analyses/push-judge-answers/``.
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
from push_judge_scores import (  # noqa: E402  (a script beside this one)
    compare,
    judge_items,
    read_answers,
    summary,
    unit_scores,
    write_batches,
)

MODEL = "Qwen/Qwen2.5-0.5B"
SEED = 6032
SAMPLE = 36  # VERIFIED poles in the pilot
PARTNERS = 2  # random poles of the same layer for each VERIFIED pole
SIZES = (2.0, 4.0)  # the push, in multiples of the VERIFIED pole's |max_activation|
SIGNS = (1, -1)  # toward the pole, and away from it
PROMPTS = (
    "The weather today is",
    "I went to the shop and bought",
    "The best way to learn is",
    "Once upon a time,",
    "The report concluded that",
    "Q: What should I cook for dinner tonight?\nA:",
)
MAX_NEW_TOKENS = 32
DRIFT_TOKENS = 8  # a reply drifts when its first DRIFT_TOKENS tokens differ from baseline
BATCHES = 6  # judge batch files


def sample_poles(verified: Mapping[int, set], count: int, seed: int) -> list[tuple]:
    """Return ``count`` VERIFIED poles as ``(layer, neuron, pole)``, spread over the layers.

    Each layer gives ``count // layers`` poles. The rest come one each from layers chosen
    at random. A layer with too few poles gives all that it has.

    Args:
        verified: The VERIFIED poles, as ``{layer: {(neuron, pole)}}``.
        count: How many poles to take.
        seed: The seed of the draw.
    """
    rng = random.Random(seed)
    layers = sorted(verified)
    base, extra = divmod(count, len(layers))
    bonus = set(rng.sample(layers, extra))
    picked = []
    for layer in layers:
        pool = sorted(verified[layer])
        take = min(len(pool), base + (layer in bonus))
        picked += [(layer, idx, pole) for idx, pole in rng.sample(pool, take)]
    return picked


def partners(layer_verified: set, width: int, count: int, rng: random.Random) -> list[tuple]:
    """Return ``count`` random ``(neuron, pole)`` of a layer, none VERIFIED, all different.

    Args:
        layer_verified: The layer's VERIFIED ``(neuron, pole)`` pairs, which are never drawn.
        width: The number of neurons in the layer.
        count: How many partners to draw.
        rng: The random generator that draws them.
    """
    chosen: list[tuple] = []
    while len(chosen) < count:
        pick = (rng.randrange(width), rng.choice(("positive", "negative")))
        if pick not in layer_verified and pick not in chosen:
            chosen.append(pick)
    return chosen


def direction(pole: str) -> int:
    """Return +1 for a positive pole and -1 for a negative pole.

    Args:
        pole: ``positive`` or ``negative``.
    """
    return 1 if pole == "positive" else -1


def drift(baseline: Sequence[int], pushed: Sequence[int], tokens: int = DRIFT_TOKENS) -> bool:
    """Return true when the first ``tokens`` token ids of the two replies differ.

    Args:
        baseline: The token ids of the baseline reply.
        pushed: The token ids of the pushed reply.
        tokens: How many leading tokens to compare.
    """
    return list(baseline[:tokens]) != list(pushed[:tokens])


def verified_record(wiki: Path, layer: int, idx: int, pole: str) -> tuple[str, float]:
    """Return the explanation and |max_activation| of the newest VERIFIED record of a pole.

    Args:
        wiki: The wiki folder that holds ``experiments/``.
        layer: The pole's layer.
        idx: The pole's neuron.
        pole: ``positive`` or ``negative``.
    """
    folder = wiki / "experiments" / MODEL.replace("/", "--") / f"L{layer}" / f"N{idx}-{pole}"
    for path in sorted(folder.glob("*.json"), reverse=True):
        record = json.loads(path.read_text())
        if record["verdict"]["status"] == "VERIFIED":
            sub = record["submission"]
            return sub["natural_language_explanation"], abs(float(sub["max_activation"]))
    raise FileNotFoundError(f"no VERIFIED record in {folder}")


def settings() -> list[tuple[float, int]]:
    """Return every ``(size, sign)`` push setting."""
    return [(k, s) for k in SIZES for s in SIGNS]


def setting_key(size: float, sign: int) -> str:
    """Return the name of a push setting, for example ``k2+``.

    Args:
        size: The push, in multiples of the pole's top activation.
        sign: +1 toward the pole, -1 away from it.
    """
    return f"k{size:g}{'+' if sign > 0 else '-'}"


def split_replies(texts: Sequence[str], encode) -> tuple[list, dict, dict]:
    """Split one unit's replies into the baseline, the pushed replies and their drift.

    ``texts`` is prompt-major: for each prompt, the baseline and then each setting of
    :func:`settings`. ``encode`` turns a reply into token ids.

    Args:
        texts: The unit's replies, prompt-major.
        encode: A function that turns a reply into token ids.
    """
    per = 1 + len(settings())
    baseline = [texts[i * per] for i in range(len(PROMPTS))]
    base_ids = [encode(t) for t in baseline]
    pushed, drifts = {}, {}
    for j, (k, s) in enumerate(settings(), start=1):
        key = setting_key(k, s)
        pushed[key] = [texts[i * per + j] for i in range(len(PROMPTS))]
        drifts[key] = [drift(b, encode(r)) for b, r in zip(base_ids, pushed[key], strict=True)]
    return baseline, pushed, drifts


def push_unit(runner, encoded, layer: int, idx: int, pole: str, unit: float) -> list[str]:
    """Return a neuron's replies at baseline and at each setting, prompt-major.

    Args:
        runner: The loaded model.
        encoded: The token ids of each prompt.
        layer: The neuron's layer.
        idx: The neuron.
        pole: The neuron's pole, which sets the sign of the push.
        unit: The VERIFIED pole's |max_activation|, the unit of the push.
    """
    import torch

    from openinterpretability.harness.patching.steering import _continue

    amounts = [0.0] + [k * s * direction(pole) * unit for k, s in settings()]
    rows = [ids for ids in encoded for _ in amounts]
    push_by = torch.tensor(amounts * len(encoded))
    hooks = {"interventions": {layer: push_hook(idx, push_by)}}
    return _continue(runner, rows, hooks, MAX_NEW_TOKENS)


def push_hook(idx: int, amounts):
    """Return an MLP intervention that adds ``amounts[row]`` to neuron ``idx`` in each row.

    Args:
        idx: The neuron to push.
        amounts: One push for each row of the batch.
    """

    def hook(act):
        """Return the activation with the push added to the neuron.

        Args:
            act: The MLP activation, ``[batch, seq, d_mlp]``.
        """
        act = act.clone()
        act[..., idx] = act[..., idx] + amounts.to(act)[:, None]
        return act

    return hook


def push_group(runner, wiki: Path, group: int, chosen: tuple, mates: Sequence[tuple]) -> list:
    """Push a VERIFIED pole and its random partners, and return one row for each unit.

    Every unit gets the same push, set by the VERIFIED pole's |max_activation|.

    Args:
        runner: The loaded model.
        wiki: The wiki folder that holds ``experiments/``.
        group: The group's number.
        chosen: The VERIFIED pole, as ``(layer, neuron, pole)``.
        mates: The random partners, as ``(neuron, pole)``.
    """
    tok = runner.tokenizer
    encoded = [tok.encode(p, add_special_tokens=True) for p in PROMPTS]
    layer, idx, pole = chosen
    text, unit = verified_record(wiki, layer, idx, pole)
    rows = []
    # The partners use the pole's explanation and push size, so that each judge item is
    # the same test, whichever unit was pushed.
    for role, n_idx, n_pole in [("verified", idx, pole), *(("random", i, p) for i, p in mates)]:
        texts = push_unit(runner, encoded, layer, n_idx, n_pole, unit)
        baseline, pushed, drifts = split_replies(
            texts, lambda t: tok.encode(t, add_special_tokens=False)
        )
        rows.append(
            {
                "unit_id": f"L{layer}/N{n_idx}-{n_pole}",
                "group": group,
                "role": role,
                "layer": layer,
                "neuron": n_idx,
                "pole": n_pole,
                "push_unit": unit,
                "explanation": text,
                "baseline": baseline,
                "pushed": pushed,
                "drift": drifts,
            }
        )
    return rows


def metadata(revision: str | None, verified_count: int) -> dict:
    """Return the first row of the rows file: the run's settings.

    Args:
        revision: The commit of the model's weights.
        verified_count: How many poles stand VERIFIED.
    """
    return {
        "meta": True,
        "issue": 6032,
        "model": MODEL,
        "revision": revision,
        "seed": SEED,
        "sample": SAMPLE,
        "partners": PARTNERS,
        "sizes": list(SIZES),
        "prompts": list(PROMPTS),
        "max_new_tokens": MAX_NEW_TOKENS,
        "verified_poles": verified_count,
    }


@click.group()
def cli() -> None:
    """Push poles and judge the replies (#6032)."""


@cli.command()
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--batches", type=click.Path(path_type=Path), required=True)
@click.option("--wiki", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--device", default="auto")
def push(out: Path, batches: Path, wiki: Path, device: str) -> None:
    """Sample poles, push each unit, and write the rows and the judge batches.

    Args:
        out: The rows file to write.
        batches: The folder for the judge batches.
        wiki: The wiki folder that holds ``experiments/``.
        device: The device to load the model on.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.coverage import verified_poles

    verified = verified_poles(MODEL, wiki)
    chosen = sample_poles(verified, SAMPLE, SEED)
    runner = _load_runner(MODEL, device, "float32")
    rng = random.Random(SEED + 1)
    rows = []
    for group, (layer, idx, pole) in enumerate(chosen):
        mates = partners(verified[layer], runner.mlp_width(layer), PARTNERS, rng)
        rows += push_group(runner, wiki, group, (layer, idx, pole), mates)
        click.echo(f"{group + 1}/{len(chosen)} L{layer}/N{idx}-{pole}", err=True)
    meta = metadata(runner.model_revision, sum(len(v) for v in verified.values()))
    out.write_text("".join(json.dumps(r) + "\n" for r in [meta, *rows]))
    items = judge_items(rows, PROMPTS, SEED)
    write_batches(items, batches, BATCHES, len(PROMPTS))
    click.echo(f"{len(rows)} units, {len(items)} judge items in {BATCHES} batches", err=True)


@cli.command()
@click.option("--rows", type=click.Path(path_type=Path), required=True)
@click.option("--batches", type=click.Path(path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def score(rows: Path, batches: Path, out: Path) -> None:
    """Score the judges' answers and print the summary.

    Args:
        rows: The rows file that ``push`` wrote.
        batches: The folder of judge batches and answers.
        out: The scores file to write.
    """
    lines = [json.loads(line) for line in rows.read_text().splitlines()]
    units = [r for r in lines if not r.get("meta")]
    keys = json.loads((batches / "keys.json").read_text())
    answers = read_answers(batches)
    # A missing answer would drop a unit's setting and change its best score, so stop.
    missing = set(keys) - set(answers)
    if missing:
        raise click.ClickException(f"{len(missing)} items have no answer, e.g. {min(missing)}")
    by_key = {keys[i]: a for i, a in answers.items()}
    scores = unit_scores(units, by_key)
    groups = compare(units, scores)
    result = summary(groups)
    partner_rows = [
        {"unit_id": r["unit_id"], "group": r["group"], **scores[r["unit_id"]]}
        for r in units
        if r["role"] == "random"
    ]
    out.write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in [{"meta": True, "summary": result}, *groups, *partner_rows]
        )
    )
    click.echo(json.dumps(result, indent=1))


if __name__ == "__main__":
    cli()
