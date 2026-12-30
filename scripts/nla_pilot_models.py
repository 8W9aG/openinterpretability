"""The AR and the AV of the NLA pilot: their forward passes, loss and loading (#8917)."""

from __future__ import annotations

import random
from pathlib import Path

from nla_pilot_lib import (
    LAYER,
    MAX_EXPLANATION_TOKENS,
    MICRO,
    PILOT,
    PLACEHOLDER,
    PROMPT_HEAD,
    PROMPT_TAIL,
    add_lora,
    autocast_context,
    fve,
    load_model,
    lora_state,
    resolve_device,
)


def _model_device(model) -> str:
    """Return the device name string of ``model``'s parameters.

    Args:
        model: A PyTorch module with parameters.
    """
    return str(next(model.parameters()).device)


def batches(items: list, size: int, seed: int):
    """Batches.

    Args:
        items: The items.
        size: The batch size.
        seed: The random seed.
    """
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    for i in range(0, len(order), size):
        yield order[i : i + size]


def ar_forward(tok, model, head, texts: list[str]):
    """Ar forward.

    Args:
        tok: The tokenizer.
        model: The model.
        head: The linear head of the AR.
        texts: The texts.
    """
    import torch

    device = _model_device(model)
    tok.padding_side = "right"
    batch = tok(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_EXPLANATION_TOKENS
    ).to(device)
    with autocast_context(device):
        hidden = model.model(**batch).last_hidden_state
    last = batch["attention_mask"].sum(1) - 1
    return head(hidden[torch.arange(len(texts), device=device), last].float())


def ar_predict(tok, model, head, texts: list[str]):
    """Ar predict.

    Args:
        tok: The tokenizer.
        model: The model.
        head: The linear head of the AR.
        texts: The texts.
    """
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            out.append(ar_forward(tok, model, head, texts[i : i + 32]).cpu())
    return torch.cat(out)


def av_inputs(tok, model, vectors, explanations: list[str] | None):
    """Build the AV's input embeddings, with the vector at the placeholder token.

    Args:
        tok: The tokenizer.
        model: The model.
        vectors: Tensor of vectors, one row each.
        explanations: The explanations, or None to leave the reply empty.
    """
    import torch
    # Only the placeholder embedding holds the vector, so all rows share one prompt.

    head = tok(PROMPT_HEAD)["input_ids"]
    mid = tok(PLACEHOLDER)["input_ids"]
    tail = tok(PROMPT_TAIL)["input_ids"]
    prompt = head + mid + tail
    slot = len(head)
    emb = model.get_input_embeddings()
    scale = emb.weight.norm(dim=-1).mean().item()
    seqs, labels = [], []
    for i in range(len(vectors)):
        ids = list(prompt)
        lab = [-100] * len(prompt)
        if explanations is not None:
            body = tok(explanations[i])["input_ids"][:MAX_EXPLANATION_TOKENS] + [tok.eos_token_id]
            ids += body
            lab += body
        seqs.append(ids)
        labels.append(lab)
    device = _model_device(model)
    width = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=device)
    lab = torch.tensor([x + [-100] * (width - len(x)) for x in labels], device=device)
    embeds = emb(ids)
    unit = torch.nn.functional.normalize(vectors.float().to(device), dim=-1) * scale
    embeds[:, slot] = unit.to(embeds.dtype)
    return embeds, mask, lab, len(prompt)


def av_loss(tok, model, vectors, texts: list[str]):
    """Av loss.

    Args:
        tok: The tokenizer.
        model: The model.
        vectors: Tensor of vectors, one row each.
        texts: The texts.
    """
    import torch

    embeds, mask, lab, _ = av_inputs(tok, model, vectors, texts)
    with autocast_context(_model_device(model)):
        hidden = model.model(inputs_embeds=embeds, attention_mask=mask).last_hidden_state
        keep = lab[:, 1:] != -100  # only the explanation positions need the large vocabulary
        logits = model.lm_head(hidden[:, :-1][keep])
    return torch.nn.functional.cross_entropy(logits.float(), lab[:, 1:][keep])


def av_eval_loss(tok, model, vectors, texts: list[str]) -> float:
    """Av eval loss.

    Args:
        tok: The tokenizer.
        model: The model.
        vectors: Tensor of vectors, one row each.
        texts: The texts.
    """
    import torch

    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(texts), MICRO):
            n = len(texts[i : i + MICRO])
            total += av_loss(tok, model, vectors[i : i + MICRO], texts[i : i + MICRO]).item() * n
            count += n
    return total / count


def verbalize(tok, model, vectors, max_new: int = MAX_EXPLANATION_TOKENS) -> list[str]:
    """Write the AV's reading of each vector, with greedy decoding.

    ``max_new`` matches ``MAX_EXPLANATION_TOKENS`` so readings reach EOS. Stopping early at
    120 tokens cut readings mid-clause and broke the AR's last-token readout (#8917).

    Args:
        tok: The tokenizer.
        model: The trained AV.
        vectors: Tensor ``[n, d_model]``.
        max_new: The most new tokens.

    Returns:
        One reading for each vector.
    """
    import torch

    device = _model_device(model)
    model.eval()
    tok.padding_side = "left"
    readings = []
    with torch.no_grad():
        for i in range(0, len(vectors), MICRO):
            embeds, mask, _, _ = av_inputs(tok, model, vectors[i : i + MICRO], None)
            with autocast_context(device):
                out = model.generate(
                    inputs_embeds=embeds,
                    attention_mask=mask,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            readings += tok.batch_decode(out, skip_special_tokens=True)
    return [r.strip() for r in readings]


def load_ar(fraction: float, out: Path = PILOT, device: str | None = None):
    """Load the AR trained on ``fraction``, with its tokenizer and head.

    Args:
        fraction: The share of the training documents to use, from 0 to 1.
        out: The folder that holds the saved AR checkpoint.
        device: The torch device, or None for :func:`nla_pilot_lib.default_device`.
    """
    import torch

    target = resolve_device(device)
    tok, model = load_model(LAYER, device=target)
    head = torch.nn.Linear(model.config.hidden_size, model.config.hidden_size).to(target)
    state = torch.load(out / f"ar.{fraction}.pt", map_location="cpu", weights_only=True)
    add_lora(model)
    model.load_state_dict(state["lora"], strict=False)
    head.load_state_dict(state["head"])
    return tok, model, head


def load_av(fraction: float, out: Path = PILOT, device: str | None = None):
    """Load the AV trained on ``fraction``, with its tokenizer.

    Args:
        fraction: The share of the training documents to use, from 0 to 1.
        out: The folder that holds the saved AV checkpoint.
        device: The torch device, or None for :func:`nla_pilot_lib.default_device`.
    """
    import torch

    target = resolve_device(device)
    tok, model = load_model(device=target)
    add_lora(model)
    state = torch.load(out / f"av.{fraction}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)
    return tok, model


def resume_av_checkpoint(ckpt_path: Path, model, opt) -> tuple[int, int]:
    """Load an AV epoch checkpoint into ``model`` and ``opt`` when present.

    Args:
        ckpt_path: Checkpoint file written after each completed epoch.
        model: AV model with LoRA parameters already attached.
        opt: Optimizer to restore.

    Returns:
        ``(start_epoch, step)`` to continue training from.
    """
    import torch

    if not ckpt_path.exists():
        return 0, 0
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["lora"], strict=False)
    opt.load_state_dict(ckpt["opt"])
    return int(ckpt["epoch"]) + 1, int(ckpt["step"])


def save_av_checkpoint(ckpt_path: Path, epoch: int, step: int, model, opt) -> None:
    """Save an AV epoch checkpoint for resumable long runs.

    Args:
        ckpt_path: Destination checkpoint path.
        epoch: Zero-based index of the finished epoch.
        step: Optimizer step count at the end of ``epoch``.
        model: AV model with LoRA parameters.
        opt: Optimizer whose state is saved.
    """
    import torch

    torch.save(
        {"epoch": epoch, "step": step, "lora": lora_state(model), "opt": opt.state_dict()},
        ckpt_path,
    )


def roundtrip_metrics(pred_own, pred_other, pred_gold, true) -> dict[str, float]:
    """Compute round-trip FVE and mean cosine for true, shuffled and gold-text predictions.

    Args:
        pred_own: AR predictions from the AV's true-vector readings.
        pred_other: AR predictions from the AV's shuffled-vector readings.
        pred_gold: AR predictions from the gold held-out explanations.
        true: Ground-truth layer-16 residual tensor.

    Returns:
        Dict with ``fve``, ``fve_shuffled``, ``fve_gold_text`` and matching ``cos*`` keys.
    """
    import torch

    unit_t = torch.nn.functional.normalize(true, dim=-1)
    unit = unit_t.tolist()
    return {
        "fve": fve(pred_own.tolist(), unit),
        "fve_shuffled": fve(pred_other.tolist(), unit),
        "fve_gold_text": fve(pred_gold.tolist(), unit),
        "cos": torch.nn.functional.cosine_similarity(pred_own, unit_t, dim=-1).mean().item(),
        "cos_shuffled": torch.nn.functional.cosine_similarity(pred_other, unit_t, dim=-1)
        .mean()
        .item(),
        "cos_gold_text": torch.nn.functional.cosine_similarity(pred_gold, unit_t, dim=-1)
        .mean()
        .item(),
    }
