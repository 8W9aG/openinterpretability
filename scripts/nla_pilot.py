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

import gc
import json
import random
from pathlib import Path

import click
from nla_pilot_lib import (
    BATCH,
    DEFAULT_SOURCE,
    EPOCHS,
    LAYER,
    LEARNING_RATE,
    MICRO,
    PILOT,
    ROOT,
    TOP,
    add_lora,
    empty_cache,
    fve,
    load_model,
    lora_state,
    model_groups,
    overlap,
    read_rows,
    record,
    residual,
    residual_rows,
    resolve_device,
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


def _sources(source: tuple[Path, ...]) -> tuple[Path, ...]:
    """Return ``source`` when given, else the pilot's default source file.

    Args:
        source: Source paths passed on the command line.

    Returns:
        A non-empty tuple of JSONL source paths.
    """
    return source or (DEFAULT_SOURCE,)


@click.group()
def cli() -> None:
    """Run the pilot of issue #8917."""


@cli.command()
@click.option("--source", type=click.Path(path_type=Path), multiple=True)
@click.option("--out", type=click.Path(path_type=Path), default=PILOT, show_default=True)
def acts(source: tuple[Path, ...], out: Path) -> None:
    """Store the layer-16 residual at the end of each explained prefix.

    Args:
        source: Explained JSONL files to read. Defaults to the pilot's file.
        out: Folder where cached residual tensors are written.
    """
    import torch

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in read_rows(_sources(source)).items():
        vectors = residual_rows(rows)
        torch.save(vectors, out / f"{name}.acts.pt")
        click.echo(f"{name}: {len(rows)} rows, {len({r['doc_id'] for r in rows})} documents")


def _ar_eval(tok, model, head, held: list[dict], out: Path) -> tuple[float, dict]:
    """Score the trained AR on ``held`` and return overall FVE plus per-model FVEs.

    Args:
        tok: The tokenizer.
        model: The truncated base model with LoRA.
        head: The linear prediction head.
        held: Held-out rows.
        out: Folder that holds ``held.acts.pt``.

    Returns:
        Overall FVE and a map of per-model FVE dictionaries.
    """
    import torch

    pred = ar_predict(tok, model, head, [r["explanation"] for r in held]).tolist()
    true = torch.nn.functional.normalize(torch.load(out / "held.acts.pt"), dim=-1).tolist()
    score = fve(pred, true)
    by_model = {
        name: {
            "rows": len(ids),
            "fve": fve([pred[i] for i in ids], [true[i] for i in ids]),
        }
        for name, ids in model_groups(held).items()
    }
    return score, by_model


def _av_eval(tok, model, held: list[dict], out: Path) -> tuple[float, float, dict]:
    """Score the trained AV on ``held`` with true and shuffled vectors.

    Args:
        tok: The tokenizer.
        model: The full model with LoRA.
        held: Held-out rows.
        out: Folder that holds ``held.acts.pt``.

    Returns:
        Held-out loss, shuffled-vector loss, and a map of per-model loss dictionaries.
    """
    import torch

    true = torch.load(out / "held.acts.pt")
    texts = [r["explanation"] for r in held]
    shuffled = true[torch.randperm(len(true), generator=torch.Generator().manual_seed(0))]
    own = av_eval_loss(tok, model, true, texts)
    other = av_eval_loss(tok, model, shuffled, texts)
    by_model = {
        name: {
            "rows": len(ids),
            "loss": av_eval_loss(tok, model, true[ids], [texts[i] for i in ids]),
            "loss_shuffled": av_eval_loss(tok, model, shuffled[ids], [texts[i] for i in ids]),
        }
        for name, ids in model_groups(held).items()
    }
    return own, other, by_model


@cli.command("train-ar")
@click.option("--fraction", type=float, required=True)
@click.option("--source", type=click.Path(path_type=Path), multiple=True)
@click.option("--out", type=click.Path(path_type=Path), default=PILOT, show_default=True)
@click.option("--micro", type=int, default=MICRO, show_default=True)
def train_ar(fraction: float, source: tuple[Path, ...], out: Path, micro: int) -> None:
    """Train the AR on a fraction of its documents, and score it on the held-out set.

    Args:
        fraction: The share of the training documents to use, from 0 to 1.
        source: Explained JSONL files to read. Defaults to the pilot's file.
        out: Folder with cached residuals and output checkpoints.
        micro: Micro-batch size for gradient accumulation inside ``BATCH``.
    """
    import torch

    splits = read_rows(_sources(source))
    rows = take_fraction(splits["ar"], fraction)
    keep = {r["doc_id"] for r in rows}
    acts = torch.load(out / "ar.acts.pt")
    target = torch.nn.functional.normalize(
        torch.stack([acts[i] for i, r in enumerate(splits["ar"]) if r["doc_id"] in keep]), dim=-1
    )
    device = resolve_device()
    tok, model = load_model(LAYER, device=device)
    head = torch.nn.Linear(model.config.hidden_size, model.config.hidden_size).to(device)
    with torch.no_grad():  # start at the mean target, so the first prediction has FVE near 0
        head.weight.mul_(0.01)
        head.bias.copy_(target.mean(0))
    params = add_lora(model) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.0)
    texts, step = [r["explanation"] for r in rows], 0
    model.train()
    for epoch in range(EPOCHS):
        for idx in batches(texts, BATCH, epoch):
            for part in (idx[i : i + micro] for i in range(0, len(idx), micro)):
                with exact_attention_grads(torch.device(device)):  # exact gradients (#8777)
                    pred = ar_forward(tok, model, head, [texts[i] for i in part])
                    loss = ((pred - target[part].to(device)) ** 2).sum(-1).mean()
                    (loss * len(part) / len(idx)).backward()  # gradient accumulation
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                click.echo(f"epoch {epoch} step {step} loss {loss.item():.4f}")
    torch.save({"lora": lora_state(model), "head": head.state_dict()}, out / f"ar.{fraction}.pt")
    score, by_model = _ar_eval(tok, model, head, splits["held"], out)
    click.echo(f"AR fraction {fraction}: {len(rows)} rows, held-out FVE {score:.4f}")
    entry: dict = {"rows": len(rows), "documents": len(keep), "fve": score}
    if len(by_model) > 1:
        entry["by_model"] = by_model
    record(f"ar.{fraction}", entry, out=out)


@cli.command("train-av")
@click.option("--fraction", type=float, required=True)
@click.option("--source", type=click.Path(path_type=Path), multiple=True)
@click.option("--out", type=click.Path(path_type=Path), default=PILOT, show_default=True)
@click.option("--micro", type=int, default=MICRO, show_default=True)
def train_av(fraction: float, source: tuple[Path, ...], out: Path, micro: int) -> None:
    """Train the AV on a fraction of its documents, and score its held-out loss.

    Args:
        fraction: The share of the training documents to use, from 0 to 1.
        source: Explained JSONL files to read. Defaults to the pilot's file.
        out: Folder with cached residuals and output checkpoints.
        micro: Micro-batch size for gradient accumulation inside ``BATCH``.
    """
    import torch

    splits = read_rows(_sources(source))
    all_rows = splits["av"]
    rows = take_fraction(all_rows, fraction)
    keep = {r["doc_id"] for r in rows}
    acts = torch.load(out / "av.acts.pt")
    vectors = torch.stack([acts[i] for i, r in enumerate(all_rows) if r["doc_id"] in keep])
    device = resolve_device()
    tok, model = load_model(device=device)
    params = add_lora(model)
    opt = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.0)
    texts = [r["explanation"] for r in rows]
    ckpt_path = out / f"av.{fraction}.ckpt.pt"
    start_epoch, step = 0, 0
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["lora"], strict=False)
        opt.load_state_dict(ckpt["opt"])
        start_epoch = int(ckpt["epoch"]) + 1
        step = int(ckpt["step"])
        click.echo(f"resumed AV {fraction} from epoch {start_epoch} step {step}")
    model.train()
    for epoch in range(start_epoch, EPOCHS):
        for idx in batches(texts, BATCH, epoch):
            for part in (idx[i : i + micro] for i in range(0, len(idx), micro)):
                with exact_attention_grads(torch.device(device)):  # exact gradients (#8777)
                    loss = av_loss(tok, model, vectors[part], [texts[i] for i in part])
                    (loss * len(part) / len(idx)).backward()  # gradient accumulation
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                empty_cache(device)
                click.echo(f"epoch {epoch} step {step} loss {loss.item():.4f}")
        torch.save(
            {"epoch": epoch, "step": step, "lora": lora_state(model), "opt": opt.state_dict()},
            ckpt_path,
        )
    torch.save(lora_state(model), out / f"av.{fraction}.pt")
    ckpt_path.unlink(missing_ok=True)
    own, other, by_model = _av_eval(tok, model, splits["held"], out)
    click.echo(f"AV fraction {fraction}: held-out loss {own:.4f}, shuffled vectors {other:.4f}")
    entry: dict = {"rows": len(rows), "documents": len(keep), "loss": own, "loss_shuffled": other}
    if len(by_model) > 1:
        entry["by_model"] = by_model
    record(f"av.{fraction}", entry, out=out)


@cli.command()
@click.option("--fraction", type=float, required=True)
@click.option("--n", type=int, default=150, show_default=True)
@click.option("--source", type=click.Path(path_type=Path), multiple=True)
@click.option("--out", type=click.Path(path_type=Path), default=PILOT, show_default=True)
def evaluate(fraction: float, n: int, source: tuple[Path, ...], out: Path) -> None:
    """Round trip on held-out rows: vector, AV reading, AR vector, FVE.

    Args:
        fraction: The share of the training documents to use, from 0 to 1.
        n: How many held-out rows to use.
        source: Explained JSONL files to read. Defaults to the pilot's file.
        out: Folder with cached residuals and trained checkpoints.
    """
    import torch
    # Generate first and free the AV, because the GPU cannot hold both models at once.

    device = resolve_device()
    held = read_rows(_sources(source))["held"][:n]
    true = torch.load(out / "held.acts.pt")[:n]
    tok, av = load_av(fraction, out=out, device=device)
    readings = verbalize(tok, av, true)
    shuffled = verbalize(
        tok, av, true[torch.randperm(n, generator=torch.Generator().manual_seed(0))]
    )
    del av
    gc.collect()
    empty_cache(device)
    tok, ar, head = load_ar(1.0, out=out, device=device)
    unit_t = torch.nn.functional.normalize(true, dim=-1)
    unit = unit_t.tolist()
    pred_own = ar_predict(tok, ar, head, readings)
    pred_other = ar_predict(tok, ar, head, shuffled)
    pred_gold = ar_predict(tok, ar, head, [r["explanation"] for r in held])
    own = fve(pred_own.tolist(), unit)
    other = fve(pred_other.tolist(), unit)
    gold = fve(pred_gold.tolist(), unit)
    cos_own = torch.nn.functional.cosine_similarity(pred_own, unit_t, dim=-1).mean().item()
    cos_other = torch.nn.functional.cosine_similarity(pred_other, unit_t, dim=-1).mean().item()
    cos_gold = torch.nn.functional.cosine_similarity(pred_gold, unit_t, dim=-1).mean().item()
    click.echo(
        f"AV {fraction}: round-trip FVE {own:.4f} (cos {cos_own:.4f}), "
        f"shuffled {other:.4f} (cos {cos_other:.4f}), gold text {gold:.4f} (cos {cos_gold:.4f})"
    )
    record(
        f"roundtrip.{fraction}",
        {
            "n": n,
            "fve": own,
            "fve_shuffled": other,
            "fve_gold_text": gold,
            "cos": cos_own,
            "cos_shuffled": cos_other,
            "cos_gold_text": cos_gold,
            "example": readings[0],
        },
        out=out,
    )


def _poles(sample_path: Path | None = None) -> list[tuple[dict, dict]]:
    """Return the identifier and submission of each pole below the AV's layer.

    Args:
        sample_path: Optional ``sample.json`` written by ``scripts/nla_score.py select``.
    """
    if sample_path is not None:
        poles = []
        for entry in json.loads(sample_path.read_text()):
            sub = json.loads(Path(entry["record_path"]).read_text())["submission"]
            poles.append((sub["identifier"], sub))
        return poles
    poles = []
    for path in sorted((ROOT / "submissions").glob("Qwen--Qwen2.5-0.5B-L*-positive.json")):
        sub = json.loads(path.read_text())
        if sub["identifier"]["layer"] < LAYER:
            poles.append((sub["identifier"], sub))
    return poles


def _pole_inputs(
    poles: list[tuple[dict, dict]], seed: int, sources: tuple[Path, ...] = (DEFAULT_SOURCE,)
) -> dict:
    """Build the four sets of vectors to read: ``w_out``, its null, and two residual sets.

    Args:
        poles: The identifier and record of each pole.
        seed: The random seed.
        sources: Explained JSONL files providing the held-out random-token corpus.
    """
    import torch
    # Four sets of vectors share one AV: the direction, its null, and two residual sets.

    device = resolve_device()
    _, base = load_model(device=device)
    wout = torch.stack(
        [
            (-1.0 if i.get("pole") == "negative" else 1.0)
            * base.model.layers[i["layer"]].mlp.down_proj.weight[:, i["neuron_idx"]].float().cpu()
            for i, _ in poles
        ]
    )
    del base
    gc.collect()
    empty_cache(device)
    gen = torch.Generator().manual_seed(seed)
    noise = torch.nn.functional.normalize(torch.randn(wout.shape, generator=gen), dim=-1)
    rng = random.Random(seed)
    corpus = [r["text"] for r in read_rows(sources)["held"]]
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
    # Each pole owns up to TOP consecutive readings in the residual sets.

    rows, offset = [], 0
    for i, (ident, sub) in enumerate(poles):
        count = min(TOP, len(sub["top_examples"]))
        sl = slice(offset, offset + count)
        offset += count
        w, text = vectors["w_out"][i], sub["natural_language_explanation"]
        pole = ident.get("pole", "positive")

        rows.append(
            {
                "pole": f"L{ident['layer']}-N{ident['neuron_idx']}-{pole}",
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
                "overlap_top": sum(overlap(text, t) for t in out["top_token"][sl]) / count,
                "overlap_random_token": sum(overlap(text, t) for t in out["random_token"][sl])
                / count,
            }
        )
    return rows


@cli.command()
@click.option("--fraction", type=float, default=1.0, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--source", type=click.Path(path_type=Path), multiple=True)
@click.option("--sample", type=click.Path(path_type=Path), default=None)
@click.option("--out", type=click.Path(path_type=Path), default=PILOT, show_default=True)
def readings(
    fraction: float, seed: int, source: tuple[Path, ...], sample: Path | None, out: Path
) -> None:
    """Read each Qwen2.5-0.5B pole's output direction and top tokens, against the null.

    Args:
        fraction: The share of the training documents to use, from 0 to 1.
        seed: The random seed.
        source: Explained JSONL files providing the held-out random-token corpus.
        sample: Optional ``sample.json`` from ``scripts/nla_score.py select``.
        out: Folder with the trained checkpoints and output files.
    """
    device = resolve_device()
    poles = _poles(sample)
    vectors = _pole_inputs(poles, seed, sources=_sources(source))
    tok, av = load_av(fraction, out=out, device=device)
    readings_out = {name: verbalize(tok, av, vec) for name, vec in vectors.items()}
    # Free the AV before loading the AR so both fit on a shared GPU.
    del av
    gc.collect()
    empty_cache(device)
    tok, ar, head = load_ar(fraction, out=out, device=device)
    back = {name: ar_predict(tok, ar, head, texts) for name, texts in readings_out.items()}
    rows = _pole_rows(poles, vectors, readings_out, back)
    (out / f"readings.{fraction}.json").write_text(json.dumps(rows, indent=2))
    summary = {
        k: sum(r[k] for r in rows) / len(rows)
        for k in rows[0]
        if k.startswith(("cos_", "overlap_"))
    }
    click.echo(json.dumps({"poles": len(rows), **summary}, indent=2))
    record(f"readings.{fraction}", {"poles": len(rows), **summary}, out=out)


if __name__ == "__main__":
    cli()
