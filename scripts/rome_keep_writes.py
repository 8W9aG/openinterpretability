"""Whether a ROME edit at layer 2 of pythia-70m changes the write claims of its poles (#6949).

A ROME edit changes neuron j's write from w_j to w_j + u_j Λ, and no neuron's input. So a
pole of the edit layer fires as before, but what it writes can change. This script tests
two claims about the write of each VERIFIED pole of the edit layer:

* The lookahead claim. Every record claims that its pole is a lookahead pole or that it is
  not. The review tests this claim with ``ablation_profile`` on the base prompts of the
  record's counterfactual pairs. The script runs the same test on the base model and after
  each edit. It also keeps the ablation's KL and the tokens that lose the most probability.
* The output claim. A record with an ``output_effect`` says what the pole makes the model
  write. The script reads the write through the unembedding, with
  ``output_token_projection``, and gives the top tokens on the base model and after each
  edit.

Each ``pole`` row gives |u_j| and its percentile among the layer's neurons. The stats
script tests |u_j| against each change. The random rank-one edits of ``rome_keep.py`` give
the null.

    uv run python scripts/rome_keep_writes.py --device cpu \\
        --out papers/rome-keep/results-writes.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_delta_keep import changed  # noqa: E402
from rome_keep import (  # noqa: E402
    COV_TOKENS,
    FACTS,
    LAYER,
    MODEL,
    contexts,
    down,
    fit_value,
    param_name,
    random_rank_one,
    rome_update,
    second_moment,
    stacked,
)

from openinterpretability.harness.readouts.lookahead import (  # noqa: E402
    ablation_profile,
    output_token_projection,
)
from openinterpretability.harness.units import submission_unit  # noqa: E402
from openinterpretability.interference.keep import sample_windows, verified_records  # noqa: E402

TOP_TOKENS = 10  # tokens kept from the ablation and from the write's projection


def overlap(before: list, after: list) -> float | None:
    """The share of ``before`` that is also in ``after``, or None when ``before`` is empty.

    Args:
        before: The tokens on the base model.
        after: The tokens after the edit.
    """
    return round(len(set(before) & set(after)) / len(before), 4) if before else None


def write_reading(runner, record) -> dict:
    """The lookahead test and the write's top tokens of one pole, on the model as it is now.

    Args:
        runner: The model hook runner.
        record: The pole's VERIFIED record.

    Returns:
        Whether the measured profile agrees with the claim, the ablation's KL and top
        tokens, and the ids of the tokens that the write promotes most.
    """
    sub = record.submission
    ident = sub.identifier
    prompts = [p.base_prompt for p in sub.counterfactuals]
    measured = ablation_profile(runner, prompts, submission_unit(sub).ablation(runner),
                                k=TOP_TOKENS)  # fmt: skip
    top = output_token_projection(runner, ident.layer, ident.neuron_idx, ident.pole, TOP_TOKENS)
    return {"measured_lookahead": measured.is_lookahead,
            "lookahead_consistent": measured.is_lookahead == sub.lookahead.is_lookahead,
            "kl": round(measured.kl_divergence, 6),
            "ablation_tokens": measured.target_upcoming_tokens,
            "write_tokens": [i for i, _ in top]}  # fmt: skip


def compare(base: dict, after: dict) -> dict:
    """How a pole's write reading after an edit differs from its reading on the base model.

    Args:
        base: :func:`write_reading` on the base model.
        after: :func:`write_reading` after the edit.

    Returns:
        Whether the lookahead verdict changed, the ratio of the KLs, and the overlap of
        the ablation's tokens and of the write's tokens with the base model's.
    """
    return {"lookahead_flipped": base["lookahead_consistent"] != after["lookahead_consistent"],
            "kl_ratio": round(after["kl"] / base["kl"], 4) if base["kl"] > 0 else None,
            "ablation_overlap": overlap(base["ablation_tokens"], after["ablation_tokens"]),
            "write_overlap": overlap(base["write_tokens"], after["write_tokens"])}  # fmt: skip


def percentile(u: torch.Tensor, j: int) -> float:
    """The percentile of |u_j| among the |u| of all the layer's neurons.

    Args:
        u: u of the edit, ``[hidden]``.
        j: The neuron.
    """
    return round(float((u.abs() < u[j].abs()).sum()) / (len(u) - 1), 4)


@click.command()
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
def main(wiki_dir, out, device) -> None:
    """Edit each fact at layer 2 with ROME and at random, and test each pole's write claims.

    Args:
        wiki_dir: The registry that holds the VERIFIED records.
        out: The JSONL file to write. It is written again after each edit.
        device: The device of the model.
    """
    from openinterpretability.cli import _load_runner

    records = [r for r in verified_records(wiki_dir, MODEL)
               if r.submission.identifier.layer == LAYER]  # fmt: skip
    runner = _load_runner(MODEL, device, "float32", None)
    model, tokenizer = runner.model, runner.tokenizer
    for p in model.parameters():
        p.requires_grad_(False)
    cov = second_moment(model, sample_windows(tokenizer, COV_TOKENS), LAYER)
    ctx_windows = sample_windows(tokenizer, COV_TOKENS)[-3:]
    base = {r.submission.identifier.slug: write_reading(runner, r) for r in records}
    lines = [{"table": "base", "model": MODEL, "slug": r.submission.identifier.slug,
              "neuron": r.submission.identifier.neuron_idx, "pole": r.submission.identifier.pole,
              "claimed_lookahead": r.submission.lookahead.is_lookahead,
              "claimed_tokens": r.submission.lookahead.target_upcoming_tokens,
              "output_effect": r.submission.output_effect,
              **base[r.submission.identifier.slug]} for r in records]  # fmt: skip
    weights = down(model, LAYER)
    for i, fact in enumerate(FACTS):
        ctxs = contexts(tokenizer, ctx_windows, fact[0])
        key, value = fit_value(model, tokenizer, ctxs, fact, LAYER)
        lam, u = rome_update(weights.weight.detach(), weights.bias.detach(), cov, key, value)
        for kind, (a, b) in (("rome", (lam, u)), ("random", random_rank_one(lam, u, i))):
            with changed(model, stacked({}, param_name(LAYER), a, b)):
                for r in records:
                    ident = r.submission.identifier
                    after = write_reading(runner, r)
                    u_abs = round(float(b[ident.neuron_idx].abs()), 6)
                    lines.append({"table": "pole", "model": MODEL, "condition": kind, "fact": i,
                                  "slug": ident.slug, "u_abs": u_abs,
                                  "u_percentile": percentile(b.cpu(), ident.neuron_idx),
                                  **after, **compare(base[ident.slug], after)})  # fmt: skip
            click.echo(f"fact {i + 1}/{len(FACTS)} {kind}: done", err=True)
            out.write_text("".join(json.dumps(row) + "\n" for row in lines))


if __name__ == "__main__":
    main()
