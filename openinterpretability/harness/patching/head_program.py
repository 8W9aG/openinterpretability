"""Evaluate executable attention-head programs on a model (#3249).

Compares a program's attention matrix against one head's real pattern (IoU, Hayes, Li &
Andreas, 2026) and patches it into the forward pass. Following our review in
``docs/literature/explaining-attention-program-synthesis.md`` (#3463), causal replacement
runs alongside zero-ablation and uniform baselines on the same head.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from pydantic import Field

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.strict import StrictModel, UnitFloat
from openinterpretability.harness.hooks import NeuronHookRunner, ablate_head
from openinterpretability.harness.patching.scrubbing import downstream_kl
from openinterpretability.harness.readouts.wiring_helpers import _qkv_modules
from openinterpretability.head_program import (
    BUILTINS,
    DEFAULT_MAX_STEPS,
    attention_iou,
    run_program,
)


class HeadProgramTextScore(StrictModel):
    """Pattern-fit and causal-replacement scores for one held-out text."""

    tokens: int = Field(ge=2, description="Number of tokens in the evaluated text.")
    iou: UnitFloat = Field(description="Attention IoU between real head and program.")
    uniform_iou: UnitFloat = Field(description="Attention IoU of the uniform causal baseline.")
    first_token_iou: UnitFloat = Field(description="Attention IoU of the first-token baseline.")
    kl_program: float = Field(ge=0.0, description="Mean KL(clean || program-patched).")
    kl_zero_ablation: float = Field(ge=0.0, description="Mean KL(clean || zero-ablated).")
    kl_uniform: float = Field(ge=0.0, description="Mean KL(clean || uniform-patched).")
    ppl_change_pct_program: float = Field(
        description="Perplexity percent change when replacing the head with the program."
    )
    ppl_change_pct_zero_ablation: float = Field(
        description="Perplexity percent change when zero-ablating the head."
    )


class HeadProgramReport(StrictModel):
    """Aggregate evaluation of one executable program on one attention head."""

    model_name: str
    layer: int = Field(ge=0)
    head_idx: int = Field(ge=0)
    program_name: str
    texts_evaluated: int = Field(ge=1)
    mean_iou: UnitFloat
    mean_uniform_iou: UnitFloat
    mean_first_token_iou: UnitFloat
    mean_kl_program: float = Field(ge=0.0)
    mean_kl_zero_ablation: float = Field(ge=0.0)
    mean_kl_uniform: float = Field(ge=0.0)
    kl_recovery: float | None = Field(
        default=None,
        description="1 - mean_kl_program / mean_kl_zero_ablation when zero-ablation KL > 0.",
    )
    mean_ppl_change_pct_program: float
    mean_ppl_change_pct_zero_ablation: float
    per_text: list[HeadProgramTextScore]


def _extract_head_values(
    v_out: torch.Tensor, part: object, head: int, n_heads: int, head_dim: int
) -> torch.Tensor:
    """Slice one head's value tensor ``[batch, seq, head_dim]`` from a value projection output.

    Args:
        v_out: Raw output tensor from the layer's value projection module.
        part: Slice or index selecting ``v`` from a fused QKV projection, or ``None``.
        head: Zero-based query head index.
        n_heads: Total number of query heads in the layer.
        head_dim: Per-head channel width.

    Returns:
        Value tensor of shape ``[batch, seq, head_dim]`` for ``head``.
    """
    vals = v_out if part is None else v_out[..., part]
    batch, seq, width = vals.shape
    n_kv = width // head_dim
    kv_head = head // (n_heads // n_kv)
    return vals.reshape(batch, seq, n_kv, head_dim)[:, :, kv_head, :]


def _replace_head_hook(
    captured: list[torch.Tensor], pattern: torch.Tensor, head: int, head_dim: int
):
    """Build a ``head_interventions`` callback that replaces ``head`` with ``pattern @ V_h``.

    Args:
        captured: Single-item list populated by the value projection hook.
        pattern: Batched causal attention matrix ``[batch, seq, seq]``.
        head: Zero-based attention head index.
        head_dim: Per-head channel width.

    Returns:
        Pre-hook callback for ``attn_out(layer)``.
    """

    def replace_head(z: torch.Tensor) -> torch.Tensor:
        """Overwrite ``head``'s slice in ``z`` with ``pattern @ V_h``.

        Args:
            z: Concatenated head outputs ``[batch, seq, n_heads * head_dim]``.

        Returns:
            Cloned tensor with ``head`` replaced.
        """
        v_h = captured[-1]
        z_new = z.clone()
        mixed = torch.matmul(pattern.to(device=v_h.device, dtype=v_h.dtype), v_h)
        z_new[..., head * head_dim : (head + 1) * head_dim] = mixed.to(z.dtype)
        return z_new

    return replace_head


@contextmanager
def patch_attention_pattern(
    runner: NeuronHookRunner, layer: int, head: int, pattern: torch.Tensor
) -> Iterator[None]:
    """Replace one head's post-softmax attention matrix with ``pattern`` during a forward pass.

    Captures the head's value states ``V_h`` from the value projection and overwrites the
    head's slice entering ``attn_out(layer)`` with ``pattern @ V_h``.

    Args:
        runner: Model hook runner.
        layer: Zero-based transformer layer index.
        head: Zero-based attention head index within ``layer``.
        pattern: Causal attention matrix of shape ``[seq, seq]`` or ``[batch, seq, seq]``.

    Yields:
        ``None`` while the value capture and head replacement hooks are active.

    Raises:
        ArchitectureNotSupportedError: The model's QKV projection layout is unsupported.
        IndexError: ``head`` is out of range for the layer.
    """
    n_heads = runner.n_heads
    if not 0 <= head < n_heads:
        raise IndexError(f"head {head} out of range for {n_heads} heads")
    head_dim = runner.head_dim(layer)
    qkv = _qkv_modules(runner.layers[layer], n_heads)
    if qkv is None:
        raise ArchitectureNotSupportedError(
            f"Could not find QKV projections under {runner.layer_path}[{layer}]"
        )
    v_module, part = qkv["v"]
    captured: list[torch.Tensor] = []
    # Capture V before attn_out so the head slice can be replaced with pattern @ V_h.
    pat = pattern.unsqueeze(0) if pattern.dim() == 2 else pattern
    v_handle = v_module.register_forward_hook(
        lambda _m, _a, out: captured.append(
            _extract_head_values(out, part, head, n_heads, head_dim)
        )
    )
    try:
        with runner.hooks(
            head_interventions={layer: _replace_head_hook(captured, pat, head, head_dim)}
        ):
            yield
    finally:
        v_handle.remove()


def _perplexity(logits: torch.Tensor, input_ids: torch.Tensor) -> float:
    """Compute sequence perplexity from next-token logits and target token ids.

    Args:
        logits: Model logits of shape ``[1, seq, vocab]``.
        input_ids: Token ids of shape ``[1, seq]``.

    Returns:
        Perplexity ``exp(cross_entropy)`` over positions ``0..seq-2``.
    """
    loss = F.cross_entropy(logits[0, :-1].float(), input_ids[0, 1:])
    return math.exp(float(loss))


def _ppl_change_pct(clean_ppl: float, patched_ppl: float) -> float:
    """Percent perplexity change relative to the clean model.

    Args:
        clean_ppl: Unpatched model perplexity.
        patched_ppl: Patched model perplexity.

    Returns:
        Signed percent change ``100 * (patched - clean) / clean``.
    """
    return 100.0 * (patched_ppl - clean_ppl) / clean_ppl


@torch.no_grad()
def _score_one_text(
    runner: NeuronHookRunner,
    layer: int,
    head: int,
    source: str,
    text: str,
    max_steps: int,
) -> HeadProgramTextScore | None:
    """Evaluate ``source`` and baselines on one text for a single attention head.

    Args:
        runner: Eager-attention model runner with a tokenizer.
        layer: Zero-based transformer layer index.
        head: Zero-based attention head index.
        source: Python source defining ``predict_attention(tokens)``.
        text: Held-out text string.
        max_steps: Step budget for the AST interpreter.

    Returns:
        Per-text score, or ``None`` when ``text`` tokenizes to fewer than 2 tokens.
    """
    enc = runner.encode(text)
    ids = enc["input_ids"]
    if ids.shape[1] < 2:
        return None
    tokens = [runner.tokenizer.decode([int(tid)]) for tid in ids[0].tolist()]
    real = runner.attention_patterns(enc, layer)[0, head].float().cpu().tolist()
    pred = run_program(source, tokens, max_steps=max_steps)
    unif = run_program(BUILTINS["uniform"], tokens, max_steps=max_steps)
    sink = run_program(BUILTINS["first_token"], tokens, max_steps=max_steps)

    clean_logits = runner.forward(enc)
    clean_ppl = _perplexity(clean_logits, ids)
    # Pair program replacement with zero-ablation and uniform controls on the same text (#3463).
    with patch_attention_pattern(runner, layer, head, torch.tensor(pred, dtype=torch.float32)):
        prog_logits = runner.forward(enc)
    with runner.hooks(head_interventions={layer: ablate_head(head, runner.head_dim(layer))}):
        zero_logits = runner.forward(enc)
    with patch_attention_pattern(runner, layer, head, torch.tensor(unif, dtype=torch.float32)):
        unif_logits = runner.forward(enc)

    return HeadProgramTextScore(
        tokens=len(tokens),
        iou=round(attention_iou(real, pred), 6),
        uniform_iou=round(attention_iou(real, unif), 6),
        first_token_iou=round(attention_iou(real, sink), 6),
        kl_program=round(downstream_kl(prog_logits[0], clean_logits[0], 0), 6),
        kl_zero_ablation=round(downstream_kl(zero_logits[0], clean_logits[0], 0), 6),
        kl_uniform=round(downstream_kl(unif_logits[0], clean_logits[0], 0), 6),
        ppl_change_pct_program=round(_ppl_change_pct(clean_ppl, _perplexity(prog_logits, ids)), 4),
        ppl_change_pct_zero_ablation=round(
            _ppl_change_pct(clean_ppl, _perplexity(zero_logits, ids)), 4
        ),
    )


def evaluate_head_program(
    runner: NeuronHookRunner,
    layer: int,
    head: int,
    source: str,
    texts: Sequence[str],
    *,
    model_name: str = "unknown",
    program_name: str = "custom",
    max_steps: int = DEFAULT_MAX_STEPS,
) -> HeadProgramReport:
    """Evaluate an executable attention-head program over held-out ``texts``.

    Args:
        runner: Eager-attention model runner with a tokenizer.
        layer: Zero-based transformer layer index.
        head: Zero-based attention head index within ``layer``.
        source: Python source defining ``def predict_attention(tokens): ...``.
        texts: Held-out text snippets to evaluate on.
        model_name: Name of the model for reporting.
        program_name: Label for the evaluated program (file name or built-in name).
        max_steps: Step budget for the AST interpreter.

    Returns:
        Aggregated :class:`HeadProgramReport` across all evaluated texts.

    Raises:
        ValueError: ``runner.tokenizer`` is ``None`` or no text has at least 2 tokens.
    """
    if runner.tokenizer is None:
        raise ValueError("evaluate_head_program requires a tokenizer")
    rows = [
        score
        for text in texts
        if (score := _score_one_text(runner, layer, head, source, text, max_steps)) is not None
    ]
    if not rows:
        raise ValueError("no text had at least 2 tokens to evaluate")
    n = len(rows)
    kl_prog = sum(r.kl_program for r in rows) / n
    kl_zero = sum(r.kl_zero_ablation for r in rows) / n
    # Leave kl_recovery undefined when zero-ablation leaves logits unchanged.
    recovery = None if kl_zero == 0.0 else round(1.0 - kl_prog / kl_zero, 6)
    return HeadProgramReport(
        model_name=model_name,
        layer=layer,
        head_idx=head,
        program_name=program_name,
        texts_evaluated=n,
        mean_iou=round(sum(r.iou for r in rows) / n, 6),
        mean_uniform_iou=round(sum(r.uniform_iou for r in rows) / n, 6),
        mean_first_token_iou=round(sum(r.first_token_iou for r in rows) / n, 6),
        mean_kl_program=round(kl_prog, 6),
        mean_kl_zero_ablation=round(kl_zero, 6),
        mean_kl_uniform=round(sum(r.kl_uniform for r in rows) / n, 6),
        kl_recovery=recovery,
        mean_ppl_change_pct_program=round(sum(r.ppl_change_pct_program for r in rows) / n, 4),
        mean_ppl_change_pct_zero_ablation=round(
            sum(r.ppl_change_pct_zero_ablation for r in rows) / n, 4
        ),
        per_text=rows,
    )
