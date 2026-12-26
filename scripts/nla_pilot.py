"""Pilot of a natural language autoencoder (NLA) for Qwen2.5-0.5B (issue #8917).

The pilot trains on the explanations that ``scripts/nla_datagen.py`` already stored. It
makes no API call. Both halves are plain PyTorch, with no reinforcement learning stage:

* Both halves train a LoRA update of rank 64 on the frozen model, not all weights: the
  GPU is shared and had 4 GB free.
* The AR (activation reconstructor) is the first 16 layers of the model plus a linear
  head. It reads an explanation and predicts the unit-norm layer-16 residual.
* The AV (activation verbalizer) is the full model. A vector replaces the embedding of one
  placeholder token, and the model writes the explanation.

Documents go to the held-out set, the AV set or the AR set, and never to two of them.

    uv run python scripts/nla_pilot.py acts
    uv run python scripts/nla_pilot.py train-ar --fraction 0.25
    uv run python scripts/nla_pilot.py train-av --fraction 0.25
    uv run python scripts/nla_pilot.py evaluate --fraction 0.25
    uv run python scripts/nla_pilot.py readings
"""

from __future__ import annotations

import json
import random

import click
from nla_pilot_lib import (
    BATCH,
    EPOCHS,
    LAYER,
    LEARNING_RATE,
    MICRO,
    PILOT,
    ROOT,
    TOP,
    add_lora,
    fve,
    load_model,
    lora_state,
    overlap,
    read_rows,
    record,
    residual,
    take_fraction,
)
from nla_pilot_models import (
    ar_forward,
    ar_predict,
    av_eval_loss,
    av_loss,
    batches,
    load_ar,
    load_av,
    verbalize,
)

from openinterpretability.harness.attention_kernels import exact_attention_grads


@click.group()
def cli() -> None:
    """Run the pilot of issue #8917."""


@cli.command()
def acts() -> None:
    """Store the layer-16 residual at the end of each explained prefix."""
    import torch

    PILOT.mkdir(parents=True, exist_ok=True)
    for name, rows in read_rows().items():
        vectors = residual([r["text"] for r in rows])
        torch.save(vectors, PILOT / f"{name}.acts.pt")
        click.echo(f"{name}: {len(rows)} rows, {len({r['doc_id'] for r in rows})} documents")


@cli.command("train-ar")
@click.option("--fraction", type=float, required=True)
def train_ar(fraction: float) -> None:
    """Train the AR on a fraction of its documents, and score it on the held-out set.

    Args:
        fraction: The share of the training documents to use, from 0 to 1.
    """
    import torch

    rows = take_fraction(read_rows()["ar"], fraction)
    keep = {r["doc_id"] for r in rows}
    all_rows = read_rows()["ar"]
    target = torch.load(PILOT / "ar.acts.pt")
    target = torch.stack([target[i] for i, r in enumerate(all_rows) if r["doc_id"] in keep])
    target = torch.nn.functional.normalize(target, dim=-1)
    tok, model = load_model(LAYER)
    head = torch.nn.Linear(model.config.hidden_size, model.config.hidden_size).cuda()
    with torch.no_grad():  # start at the mean target, so the first prediction has FVE near 0
        head.weight.mul_(0.01)
        head.bias.copy_(target.mean(0))
    params = add_lora(model) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.0)
    texts = [r["explanation"] for r in rows]
    model.train()
    step = 0
    for epoch in range(EPOCHS):
        for idx in batches(texts, BATCH, epoch):
            with exact_attention_grads(torch.device("cuda")):  # exact gradients (#8777)
                pred = ar_forward(tok, model, head, [texts[i] for i in idx])
                loss = ((pred - target[idx].cuda()) ** 2).sum(-1).mean()
                loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                click.echo(f"epoch {epoch} step {step} loss {loss.item():.4f}")
    torch.save(
        {"lora": lora_state(model), "head": head.state_dict()},
        PILOT / f"ar.{fraction}.pt",
    )
    held = read_rows()["held"]
    pred = ar_predict(tok, model, head, [r["explanation"] for r in held])
    true = torch.nn.functional.normalize(torch.load(PILOT / "held.acts.pt"), dim=-1)
    score = fve(pred.tolist(), true.tolist())
    click.echo(f"AR fraction {fraction}: {len(rows)} rows, held-out FVE {score:.4f}")
    record(f"ar.{fraction}", {"rows": len(rows), "documents": len(keep), "fve": score})


@cli.command("train-av")
@click.option("--fraction", type=float, required=True)
def train_av(fraction: float) -> None:
    """Train the AV on a fraction of its documents, and score its held-out loss.

    Args:
        fraction: The share of the training documents to use, from 0 to 1.
    """
    import torch

    all_rows = read_rows()["av"]
    rows = take_fraction(all_rows, fraction)
    keep = {r["doc_id"] for r in rows}
    acts = torch.load(PILOT / "av.acts.pt")
    vectors = torch.stack([acts[i] for i, r in enumerate(all_rows) if r["doc_id"] in keep])
    tok, model = load_model()
    params = add_lora(model)
    opt = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.0)
    texts = [r["explanation"] for r in rows]
    model.train()
    step = 0
    for epoch in range(EPOCHS):
        for idx in batches(texts, BATCH, epoch):
            for part in (idx[i : i + MICRO] for i in range(0, len(idx), MICRO)):
                with exact_attention_grads(torch.device("cuda")):  # exact gradients (#8777)
                    loss = av_loss(tok, model, vectors[part], [texts[i] for i in part])
                    (loss * len(part) / len(idx)).backward()  # gradient accumulation
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                click.echo(f"epoch {epoch} step {step} loss {loss.item():.4f}")
    torch.save(lora_state(model), PILOT / f"av.{fraction}.pt")
    held = read_rows()["held"]
    true = torch.load(PILOT / "held.acts.pt")
    texts = [r["explanation"] for r in held]
    shuffled = true[torch.randperm(len(true), generator=torch.Generator().manual_seed(0))]
    own = av_eval_loss(tok, model, true, texts)
    other = av_eval_loss(tok, model, shuffled, texts)
    click.echo(f"AV fraction {fraction}: held-out loss {own:.4f}, shuffled vectors {other:.4f}")
    record(
        f"av.{fraction}",
        {"rows": len(rows), "documents": len(keep), "loss": own, "loss_shuffled": other},
    )


@cli.command()
@click.option("--fraction", type=float, required=True)
@click.option("--n", type=int, default=150, show_default=True)
def evaluate(fraction: float, n: int) -> None:
    """Round trip on held-out rows: vector, AV reading, AR vector, FVE.

    Args:
        fraction: The share of the training documents to use, from 0 to 1.
        n: How many held-out rows to use.
    """
    import torch
    # Generate first and free the AV, because the GPU cannot hold both models at once.

    held = read_rows()["held"][:n]
    true = torch.load(PILOT / "held.acts.pt")[:n]
    tok, av = load_av(fraction)
    readings = verbalize(tok, av, true)
    shuffled = verbalize(
        tok, av, true[torch.randperm(n, generator=torch.Generator().manual_seed(0))]
    )
    del av
    torch.cuda.empty_cache()
    tok, ar, head = load_ar(1.0)
    unit = torch.nn.functional.normalize(true, dim=-1).tolist()
    own = fve(ar_predict(tok, ar, head, readings).tolist(), unit)
    other = fve(ar_predict(tok, ar, head, shuffled).tolist(), unit)
    gold = fve(ar_predict(tok, ar, head, [r["explanation"] for r in held]).tolist(), unit)
    click.echo(
        f"AV {fraction}: round-trip FVE {own:.4f}, shuffled {other:.4f}, gold text {gold:.4f}"
    )
    record(
        f"roundtrip.{fraction}",
        {"n": n, "fve": own, "fve_shuffled": other, "fve_gold_text": gold, "example": readings[0]},
    )


def _poles() -> list[tuple[dict, dict]]:
    """Return the identifier and record of each registry pole below the AV's layer."""
    poles = []
    for path in sorted((ROOT / "submissions").glob("Qwen--Qwen2.5-0.5B-L*-positive.json")):
        sub = json.loads(path.read_text())
        if sub["identifier"]["layer"] < LAYER:
            poles.append((sub["identifier"], sub))
    return poles


def _pole_inputs(poles: list[tuple[dict, dict]], seed: int) -> dict:
    """Build the four sets of vectors to read: ``w_out``, its null, and two residual sets.

    Args:
        poles: The identifier and record of each pole.
        seed: The random seed.
    """
    import torch
    # Four sets of vectors share one AV: the direction, its null, and two residual sets.

    _, base = load_model()
    wout = torch.stack(
        [
            base.model.layers[i["layer"]].mlp.down_proj.weight[:, i["neuron_idx"]].float().cpu()
            for i, _ in poles
        ]
    )
    del base
    torch.cuda.empty_cache()
    gen = torch.Generator().manual_seed(seed)
    noise = torch.nn.functional.normalize(torch.randn(wout.shape, generator=gen), dim=-1)
    rng = random.Random(seed)
    corpus = [r["text"] for r in read_rows()["held"]]
    texts, pos, other = [], [], []
    for _, sub in poles:
        examples = sub["top_examples"][:TOP]
        texts += [e["text"] for e in examples]
        pos += [e["max_token_index"] for e in examples]
        other += rng.sample(corpus, len(examples))
    return {
        "w_out": wout,
        "random_dir": noise * wout.norm(dim=-1, keepdim=True),
        "top_token": residual(texts, positions=pos),
        "random_token": residual(other),
    }


def _cos_set(vectors, w) -> float:
    """Return the mean cosine of the unit-scaled ``vectors`` with the direction ``w``.

    Args:
        vectors: Tensor of vectors, one row each.
        w: The direction.
    """
    import torch.nn.functional as fn

    return fn.cosine_similarity(fn.normalize(vectors, dim=-1), w[None]).mean().item()


def _pole_rows(poles: list[tuple[dict, dict]], vectors: dict, out: dict, back: dict) -> list[dict]:
    """Score the readings of each pole: the cosines and the overlaps.

    Args:
        poles: The identifier and record of each pole.
        vectors: Tensor of vectors, one row each.
        out: The AV's readings, by set name.
        back: The AR's vectors for the readings, by set name.
    """
    import torch.nn.functional as fn
    # Each pole owns TOP consecutive readings in the residual sets, so slice by its index.

    rows = []
    for i, (ident, sub) in enumerate(poles):
        sl = slice(TOP * i, TOP * i + TOP)
        w, text = vectors["w_out"][i], sub["natural_language_explanation"]

        rows.append(
            {
                "pole": f"L{ident['layer']}-N{ident['neuron_idx']}",
                "explanation": text,
                "reading_w_out": out["w_out"][i],
                "reading_random_dir": out["random_dir"][i],
                "readings_top": out["top_token"][sl],
                "readings_random_token": out["random_token"][sl],
                "cos_w_out": fn.cosine_similarity(back["w_out"][i], w, dim=0).item(),
                "cos_random_dir": fn.cosine_similarity(
                    back["random_dir"][i], vectors["random_dir"][i], dim=0
                ).item(),
                "cos_top_vs_w_out": _cos_set(back["top_token"][sl], w),
                "cos_random_token_vs_w_out": _cos_set(back["random_token"][sl], w),
                "overlap_top": sum(overlap(text, t) for t in out["top_token"][sl]) / TOP,
                "overlap_random_token": sum(overlap(text, t) for t in out["random_token"][sl])
                / TOP,
            }
        )
    return rows


@cli.command()
@click.option("--fraction", type=float, default=1.0, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
def readings(fraction: float, seed: int) -> None:
    """Read each Qwen2.5-0.5B pole's output direction and top tokens, against the null.

    Args:
        fraction: The share of the training documents to use, from 0 to 1.
        seed: The random seed.
    """
    import torch

    poles = _poles()
    vectors = _pole_inputs(poles, seed)
    tok, av = load_av(fraction)
    out = {name: verbalize(tok, av, vec) for name, vec in vectors.items()}
    del av
    torch.cuda.empty_cache()
    tok, ar, head = load_ar(fraction)
    back = {name: ar_predict(tok, ar, head, texts) for name, texts in out.items()}
    rows = _pole_rows(poles, vectors, out, back)
    (PILOT / f"readings.{fraction}.json").write_text(json.dumps(rows, indent=2))
    summary = {
        k: sum(r[k] for r in rows) / len(rows)
        for k in rows[0]
        if k.startswith(("cos_", "overlap_"))
    }
    click.echo(json.dumps({"poles": len(rows), **summary}, indent=2))
    record(f"readings.{fraction}", {"poles": len(rows), **summary})


if __name__ == "__main__":
    cli()
