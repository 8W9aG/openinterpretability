"""Do two matched poles that share an explanation do the same thing? (#3817, part 3).

The paper ``papers/explanations-across-models/`` tests whether a VERIFIED explanation
predicts when a matched pole of another model fires. This script compares what the two
poles do to the next token, for each closest match that passed the same explanation. It
uses two measures:

* **Direct path.** Each pole's output direction is read through its own model's
  unembedding, with the pole's sign. This is the logit lens of ``output_token_projection``.
  Spearman's rho compares the two score vectors over the token strings that both
  vocabularies have.
* **Ablation.** Each pole is zero-ablated in its own model on the pair's texts. These are
  the positive test prompts of the source study and of the transfer study. Pearson's r
  compares the two changes in the next-token probabilities over the shared token strings.

For each pair, the source pole is also compared with random poles of the target model, by
a seeded draw. The direct path uses ``DIRECT_CONTROLS`` random poles. Ablation uses
``ABLATION_CONTROLS`` random poles whose ablation changes the next token on the same texts,
with a KL of at least ``MIN_KL``. A pole that does not fire there has no effect to compare.
The script makes no LLM call and writes no registry record:

    uv run python scripts/explanation_transfer_roles.py --device cuda \\
        --bfloat16 Qwen/Qwen2.5-1.5B --out papers/explanations-across-models/roles.jsonl
"""

from __future__ import annotations

import json
import random
import re
import statistics
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explanation_transfer_roles_stats import (  # noqa: E402
    pearson,
    percentile,
    shared_index,
    spearman,
    summary_rows,
    top_strings,
    vocab_strings,
)

RESULTS = Path("papers/explanations-across-models/results.jsonl")
REEVALUATED = Path("docs/analyses/explanation-transfer-reevaluated.jsonl")
CONTROL = Path("papers/explanations-across-models/control.jsonl")
EXPERIMENTS = Path("wiki/experiments")
SEED = 3817
DIRECT_CONTROLS = 100
ABLATION_CONTROLS = 20
MAX_DRAWS = 40  # the most random poles drawn per pair to find the ablation controls
# nats. A matched pole fires on the pair's texts, and a random pole seldom does. So a random
# pole's ablation moves the next token far less: a median of about 5e-6 against 2e-3. The
# floor only drops poles that do not fire on the texts at all. The rows give both sizes.
MIN_KL = 1e-6
CHUNK = 4  # texts per forward pass, so that the logits of a chunk stay small
SLUG = re.compile(
    r"^(?P<model>[^/]+)/L(?P<layer>\d+)/N(?P<neuron>\d+)-(?P<pole>positive|negative)$"
)


def parse_slug(slug: str) -> tuple[str, int, int, str]:
    """Return (model name, layer, neuron, pole) of a pole slug.

    Args:
        slug: Pole slug such as ``Qwen--Qwen2.5-0.5B/L5/N3833-positive``.

    Examples:
        >>> parse_slug("openai-community--gpt2/L3/N1037-negative")
        ('openai-community/gpt2', 3, 1037, 'negative')
    """
    found = SLUG.match(slug)
    if found is None:
        raise ValueError(f"not a pole slug: {slug}")
    model = found["model"].replace("--", "/", 1)
    return model, int(found["layer"]), int(found["neuron"]), found["pole"]


def _jsonl(path: Path) -> list[dict]:
    """The rows of a JSONL file.

    Args:
        path: Path of the file.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def verified_pairs(results: Path, reevaluated: Path, control: Path) -> list[dict]:
    """The closest-match studies that passed, each with its source's experiment.

    A study's source experiment comes from the re-measured rows, or else from the control's
    list, which names it in the source.

    Args:
        results: The paper's results, from ``scripts/explanation_transfer.py``.
        reevaluated: The re-measured rows of every transfer study.
        control: The designed control's list of studies.
    """
    sources = {(r["pole"], r["experiment"]): r["source_experiment"] for r in _jsonl(reevaluated)}
    for row in _jsonl(control):
        if row["kind"] == "study":
            path = Path(row["record"])
            pole = "/".join(path.parts[-4:-1])
            sources.setdefault((pole, path.stem), row["source"].rsplit("/", 1)[1])
    pairs = []
    for row in _jsonl(results):
        if (row["kind"] == "study" and "scope" not in row and row["class"] == "sister"
                and row["status"] == "VERIFIED"):  # fmt: skip
            pairs.append({
                "source": row["source"],
                "source_experiment": sources[(row["pole"], row["experiment"])],
                "pole": row["pole"], "experiment": row["experiment"],
                "tokenizer": row["tokenizer"], "pearson": row["pearson"],
            })  # fmt: skip
    return pairs


def positive_texts(record: Path) -> list[str]:
    """The texts of a record's review that its explanation says activate the pole.

    Args:
        record: Path of an experiment record with a verdict.
    """
    verdict = json.loads(record.read_text(encoding="utf-8"))["verdict"]
    kinds = {"hard_negative", "positive_holdout"}
    return [r["prompt"] for r in verdict["adversarial_test_results"]
            if r["kind"] in kinds and r["expected_active"]]  # fmt: skip


def pair_texts(pair: dict, root: Path) -> list[str]:
    """The positive texts of the source study and of the transfer study, each once.

    Args:
        pair: One row of :func:`verified_pairs`.
        root: Directory of the registry's experiment records.
    """
    source = root / pair["source"] / f"{pair['source_experiment']}.json"
    study = root / pair["pole"] / f"{pair['experiment']}.json"
    return list(dict.fromkeys(positive_texts(source) + positive_texts(study)))


def random_poles(rng: random.Random, widths: list[int]):
    """Yield random ``(layer, neuron, pole)`` units of a model, forever.

    Args:
        rng: Seeded random generator.
        widths: The MLP width of each layer.
    """
    while True:
        layer = rng.randrange(len(widths))
        yield layer, rng.randrange(widths[layer]), rng.choice(("positive", "negative"))


def direct_scores(runner, layer: int, neuron: int, pole: str):
    """The pole's direct-path score for every token id, as a CPU tensor.

    Args:
        runner: The model's ``NeuronHookRunner``.
        layer: The neuron's layer.
        neuron: The neuron's index in its layer.
        pole: ``positive`` or ``negative``; a negative pole's scores change sign.
    """
    unembed = runner.model.get_output_embeddings().weight.detach()
    scores = unembed @ runner.neuron_output_direction(layer, neuron).to(unembed.dtype)
    return (-scores if pole == "negative" else scores).float().cpu()


def _chunks(texts: list[str]) -> list[list[str]]:
    """The texts in groups of ``CHUNK``, one group per forward pass.

    Args:
        texts: The pair's texts.

    Examples:
        >>> [len(c) for c in _chunks(["t"] * 9)]
        [4, 4, 1]
    """
    return [texts[start : start + CHUNK] for start in range(0, len(texts), CHUNK)]


def clean_logprobs(runner, texts: list[str]) -> list:
    """The next-token log-probabilities of each chunk of ``texts``, with no intervention.

    Args:
        runner: The model's ``NeuronHookRunner``.
        texts: The pair's texts.
    """
    from openinterpretability.harness.readouts.lookahead import next_token_logprobs

    return [next_token_logprobs(runner, chunk) for chunk in _chunks(texts)]


def ablation_shift(runner, texts: list[str], clean: list, layer: int, neuron: int, pole: str):
    """(KL, probability change per token id) when the pole is zero-ablated on ``texts``.

    Each chunk's values are weighted by its number of positions, so the result is the mean
    over all positions of all texts.

    Args:
        runner: The model's ``NeuronHookRunner``.
        texts: The pair's texts.
        clean: The texts' :func:`clean_logprobs`.
        layer: The neuron's layer.
        neuron: The neuron's index in its layer.
        pole: ``positive`` or ``negative``.
    """
    from openinterpretability.harness.hooks import ablate_pole
    from openinterpretability.harness.readouts.lookahead import next_token_shift

    ablation = {"interventions": {layer: ablate_pole(neuron, pole)}}
    kl, shift, total = 0.0, None, 0
    for chunk, base in zip(_chunks(texts), clean, strict=True):
        count = base.shape[0]
        part_kl, part = next_token_shift(runner, chunk, ablation, clean=base)
        kl += float(part_kl) * count
        shift = part.cpu() * count if shift is None else shift + part.cpu() * count
        total += count
    return kl / total, shift / total


def _models(pairs: list[dict]) -> list[str]:
    """Every model that a pair's source or tested pole is in, in name order.

    Args:
        pairs: Rows of :func:`verified_pairs`.
    """
    return sorted({parse_slug(p[side])[0] for p in pairs for side in ("source", "pole")})


def _done(out: Path) -> dict[tuple[str, str], dict]:
    """The pair rows that ``out`` has already, by (tested pole, experiment).

    Args:
        out: The output JSONL path, which may not exist yet.
    """
    rows = _jsonl(out) if out.exists() else []
    return {(r["pole"], r["experiment"]): r for r in rows if r["kind"] == "pair"}


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--bfloat16", "low", multiple=True, help="A model to load in bfloat16.")
@click.option("--model", "only", multiple=True, help="Measure only the pairs tested in this model.")
@click.option(
    "--shard",
    default="0/1",
    show_default=True,
    help="K/N: measure only the pairs whose place in the list is K modulo N.",
)
def main(out: Path, device: str, low: tuple[str, ...], only: tuple[str, ...], shard: str) -> None:
    """Compare the roles of the two poles of each passing closest match, and write the rows.

    The first pass measures the source pole of each pair that is left. The second pass
    measures each tested pole and its random controls, and compares them with the source.
    One model is in memory at a time. Each pair's row goes to ``out`` when it is done, so a
    stopped run continues. At the end, ``out`` holds the pair rows in pair order, then the
    summary rows of all the pairs that it has.

    Args:
        out: JSONL path for the rows: one per pair, then the summary rows.
        device: Target device name or ``auto``.
        low: Models to load in bfloat16, for a GPU that has no room for float32.
        only: Models whose tested poles this run measures. With none, every model.
        shard: ``K/N``, so that N runs with K from 0 to N - 1 share the pairs.
    """
    from transformers import AutoTokenizer

    from openinterpretability.cli import _load_runner

    pairs = verified_pairs(RESULTS, REEVALUATED, CONTROL)
    done = _done(out)
    k, n = map(int, shard.split("/"))
    left = [i for i, p in enumerate(pairs) if (p["pole"], p["experiment"]) not in done
            and (not only or parse_slug(p["pole"])[0] in only) and i % n == k]  # fmt: skip
    texts = {i: pair_texts(pairs[i], EXPERIMENTS) for i in left}
    strings = {}
    for model in _models([pairs[i] for i in left]):
        tokenizer = AutoTokenizer.from_pretrained(model)
        strings[model] = vocab_strings(tokenizer.decode, len(tokenizer))
    dtypes = {m: "bfloat16" if m in low else "float32" for m in strings}
    load = lambda model: _load_runner(model, device, dtypes[model], None, None)  # noqa: E731
    sources = _measure_sources(pairs, left, texts, load)
    out.parent.mkdir(parents=True, exist_ok=True)
    for model in strings:  # pass 2: the tested poles and their controls
        mine = [i for i in left if parse_slug(pairs[i]["pole"])[0] == model]
        if not mine:
            continue
        runner = load(model)
        widths = [runner.mlp_width(layer) for layer in range(runner.n_layers)]
        for i in mine:
            row = compare(pairs[i], texts[i], sources[i], runner, widths, strings, dtypes)
            done[(row["pole"], row["experiment"])] = row
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            click.echo(f"{row['pole']}: direct {row['direct']} (p{row['direct_percentile']}), "
                       f"ablation {row['ablation']} (p{row['ablation_percentile']})")  # fmt: skip
        del runner
    rows = [done[key] for p in pairs if (key := (p["pole"], p["experiment"])) in done]
    with out.open("w", encoding="utf-8") as f:
        for row in rows + summary_rows(rows):
            f.write(json.dumps(row) + "\n")


def _measure_sources(pairs: list[dict], left: list[int], texts: dict, load) -> dict[int, tuple]:
    """Measure the source pole of each pair that is left, one model at a time.

    Args:
        pairs: Rows of :func:`verified_pairs`.
        left: The places in ``pairs`` of the pairs that this run measures.
        texts: The texts of each pair that is left, by place.
        load: A function that returns the ``NeuronHookRunner`` of a model name.

    Returns:
        For each place in ``left``, the source pole's (direct scores, (KL, ablation shift)).
    """
    sources: dict[int, tuple] = {}
    for model in _models([pairs[i] for i in left]):
        mine = [i for i in left if parse_slug(pairs[i]["source"])[0] == model]
        if not mine:
            continue
        runner = load(model)
        for i in mine:
            _, layer, neuron, pole = parse_slug(pairs[i]["source"])
            clean = clean_logprobs(runner, texts[i])
            sources[i] = (direct_scores(runner, layer, neuron, pole),
                          ablation_shift(runner, texts[i], clean, layer, neuron, pole))  # fmt: skip
            click.echo(f"source {pairs[i]['source']}: KL {sources[i][1][0]:.2g}")
        del runner
    return sources


def _controls(runner, widths, skip, texts, clean, s_direct, s_shift, ids_t, seed: str):
    """Draw random poles of the tested model, and compare each with the source pole.

    The draw stops when the direct path has ``DIRECT_CONTROLS`` poles and ablation has
    ``ABLATION_CONTROLS`` poles, or when ``MAX_DRAWS`` poles were drawn for ablation. A pole
    whose ablation moves the next token by less than ``MIN_KL`` is not an ablation control.

    Args:
        runner: The ``NeuronHookRunner`` of the tested pole's model.
        widths: The MLP width of each layer of that model.
        skip: The tested pole as (layer, neuron, pole), which is never a control.
        texts: The pair's texts.
        clean: The texts' :func:`clean_logprobs` in the tested model.
        s_direct: The source pole's direct scores over the shared tokens.
        s_shift: The source pole's ablation shift over the shared tokens.
        ids_t: The tested model's token ids of the shared tokens.
        seed: The seed of the draw.

    Returns:
        (direct-path correlations, ablation correlations, ablation KLs, ablation draws).
    """
    draws = random_poles(random.Random(seed), widths)
    direct_control, ablation_control, control_kl, drawn = [], [], [], 0
    while len(direct_control) < DIRECT_CONTROLS or (
            len(ablation_control) < ABLATION_CONTROLS and drawn < MAX_DRAWS):  # fmt: skip
        unit = next(draws)
        if unit == skip:
            continue
        if len(direct_control) < DIRECT_CONTROLS:
            direct_control.append(spearman(s_direct, direct_scores(runner, *unit)[ids_t]))
        if len(ablation_control) < ABLATION_CONTROLS and drawn < MAX_DRAWS:
            drawn += 1
            kl, shift = ablation_shift(runner, texts, clean, *unit)
            if kl >= MIN_KL:
                ablation_control.append(pearson(s_shift, shift[ids_t]))
                control_kl.append(kl)
    return direct_control, ablation_control, control_kl, drawn


def compare(pair, texts, source, runner, widths, strings, dtypes) -> dict:
    """One pair's row: the tested pole and its random controls against the source pole.

    Args:
        pair: One row of :func:`verified_pairs`.
        texts: The pair's texts.
        source: The source pole's (direct scores, (KL, ablation shift)).
        runner: The ``NeuronHookRunner`` of the tested pole's model.
        widths: The MLP width of each layer of that model.
        strings: Vocabulary strings of each model, from :func:`vocab_strings`.
        dtypes: Weight precision of each model.
    """
    source_model = parse_slug(pair["source"])[0]
    model, layer, neuron, pole = parse_slug(pair["pole"])
    ids_s, ids_t = shared_index(strings[source_model], strings[model])
    s_direct, (s_kl, s_shift) = source
    s_direct, s_shift = s_direct[ids_s], s_shift[ids_s]
    t_direct = direct_scores(runner, layer, neuron, pole)
    clean = clean_logprobs(runner, texts)
    t_kl, t_shift = ablation_shift(runner, texts, clean, layer, neuron, pole)
    direct_control, ablation_control, control_kl, drawn = _controls(
        runner, widths, (layer, neuron, pole), texts, clean, s_direct, s_shift, ids_t,
        f"{SEED}/{pair['pole']}")  # fmt: skip
    direct = spearman(s_direct, t_direct[ids_t])
    ablation = pearson(s_shift, t_shift[ids_t])
    return {
        "kind": "pair", **pair, "texts": len(texts), "shared_tokens": len(ids_s),
        "dtype_source": dtypes[source_model], "dtype_pole": dtypes[model],
        "direct": direct, "direct_control_median": round(statistics.median(direct_control), 4),
        "direct_percentile": percentile(direct, direct_control),
        "ablation_kl_source": round(s_kl, 6), "ablation_kl_pole": round(t_kl, 6),
        "ablation": ablation,
        "ablation_controls": len(ablation_control), "ablation_draws": drawn,
        "ablation_kl_control_median": (float(f"{statistics.median(control_kl):.3g}")
                                       if control_kl else None),
        "ablation_control_median": (round(statistics.median(ablation_control), 4)
                                    if ablation_control else None),
        "ablation_percentile": percentile(ablation, ablation_control),
        "top_direct_source": top_strings(s_direct, [strings[source_model][i] for i in ids_s]),
        "top_direct_pole": top_strings(t_direct, strings[model]),
        "top_ablation_source": top_strings(s_shift, [strings[source_model][i] for i in ids_s]),
        "top_ablation_pole": top_strings(t_shift, strings[model]),
    }  # fmt: skip


if __name__ == "__main__":
    main()
