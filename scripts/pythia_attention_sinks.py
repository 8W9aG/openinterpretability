"""Per-head attention scores, sink tests and causal float64 sweeps on Pythia-70m (#8707).

``docs/analyses/pythia-float32-sensitivity.md`` found that Pythia-70m's scaled attention
scores reach 75,000 to 199,000 in layers 3 to 5. This script measures each head separately
on the same 60 record texts and on ``PROBE_TEXT``. It tests whether the large scores come
from position-0 sinks or from key biases. It also compares per-head maxima with layer
maxima for predicting the next MLP's move. Finally, it runs per-head float64 sweeps in
layers 3 and 4.

    uv run python scripts/pythia_attention_sinks.py \\
        --out docs/analyses/pythia-attention-sinks.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from openinterpretability.harness.runtime.float32_floor import PROBE_TEXT

sys.path.insert(0, str(Path(__file__).parent))
from float32_sensitivity import (  # noqa: E402  (a script beside this one)
    ARCHITECTURES,
    every_nth,
    largest_move,
    record_texts,
    run,
)
from float64_parts import _cast, module_at  # noqa: E402  (a script beside this one)
from pythia_attention_sinks_stats import (  # noqa: E402  (a script beside this one)
    LARGE_SCORE_THRESHOLD,
    aggregate_head_rows,
    head_scores_for_text,
    qkv_head_stats,
    summarize_prediction,
)

MODEL_NAME = "EleutherAI/pythia-70m"
DEFAULT_TEXTS = 60
DELIMITER_TOKENS = ("\n", ".", ",", "\r\n", "\t")


class HeadMixedAttention(nn.Module):
    """Run selected attention heads in float64 and keep the remaining heads in float32.

    Args:
        attn: Original float32 GPT-NeoX attention module.
        float64_heads: Head indices whose pre-output vectors come from the float64 copy.
    """

    def __init__(self, attn: nn.Module, float64_heads: Sequence[int]):
        """Copy ``attn`` into float64 and store the selected head indices."""
        super().__init__()
        self.f32 = attn
        self.f64 = copy.deepcopy(attn).double()
        self.float64_heads = sorted(set(float64_heads))
        self.n_heads = int(attn.config.num_attention_heads)
        self.head_size = int(attn.head_size)
        for name in ("config", "layer_idx", "attention_type"):
            if hasattr(attn, name):
                setattr(self, name, getattr(attn, name))

    def forward(self, *args, **kwargs):
        """Compute float64 head outputs, splice them before ``dense`` and run float32.

        Args:
            args: Positional arguments forwarded to the attention module.
            kwargs: Keyword arguments forwarded to the attention module.

        Returns:
            Output tuple of the wrapped attention module in float32.
        """
        z64_holder: list[torch.Tensor] = []
        h64 = self.f64.dense.register_forward_pre_hook(
            lambda _m, a: z64_holder.append(a[0].detach())
        )
        kw64 = dict(_cast(kwargs, torch.float64))
        # Clear layer_past so the float64 pass never mutates a shared KV cache.
        if "layer_past" in kw64:
            kw64["layer_past"] = None
        try:
            self.f64(*_cast(args, torch.float64), **kw64)
        finally:
            h64.remove()
        z64 = z64_holder[0]

        def _mix(_m, a):
            """Replace selected head slices before the float32 output projection.

            Args:
                _m: Output projection module (unused).
                a: Input tuple whose first element holds concatenated head vectors.

            Returns:
                Input tuple with selected head slices replaced by float64 values.
            """
            z = a[0].clone()
            zv = z.view(*z.shape[:-1], self.n_heads, self.head_size)
            z64v = z64.view(*z.shape[:-1], self.n_heads, self.head_size).float()
            for hi in self.float64_heads:
                zv[..., hi, :] = z64v[..., hi, :]
            return (zv.reshape(z.shape), *a[1:])

        h32 = self.f32.dense.register_forward_pre_hook(_mix)
        try:
            return self.f32(*args, **kwargs)
        finally:
            h32.remove()


@contextmanager
def heads_in_float64(model: nn.Module, layers_path: str, layer_heads: dict[int, Sequence[int]]):
    """Wrap named layers' attention modules with :class:`HeadMixedAttention` and restore.

    Args:
        model: Model whose attention modules are wrapped.
        layers_path: Dotted path to the layer list.
        layer_heads: Mapping from layer index to head indices run in float64.

    Yields:
        Nothing. Restores every original attention module on exit.
    """
    layers = module_at(model, layers_path)
    saved = []
    try:
        for idx, heads in layer_heads.items():
            orig = layers[idx].attention
            layers[idx].attention = HeadMixedAttention(orig, heads)
            saved.append((idx, orig))
        yield
    finally:
        for idx, orig in reversed(saved):
            layers[idx].attention = orig


def eval_moves_against_exact(
    model: nn.Module,
    exact_acts: Sequence[dict[int, list[torch.Tensor]]],
    arch: dict,
    ids: Sequence[torch.Tensor],
    layers: Sequence[int],
) -> dict[int, float]:
    """Return max MLP activation move at ``layers`` against precomputed float64 references.

    Args:
        model: Float32 or mixed-precision model under test.
        exact_acts: Precomputed float64 MLP activations, one dict per text.
        arch: Architecture entry from ``ARCHITECTURES``.
        ids: Token-ID tensors for each text.
        layers: Layer indices to measure.

    Returns:
        Mapping from layer index to maximum |float32 - float64| MLP move.
    """
    max_m = {i: 0.0 for i in layers}
    with torch.no_grad():
        for t, exact in zip(ids, exact_acts, strict=True):
            got, _ = run(model, arch, [t])
            for i in layers:
                max_m[i] = max(max_m[i], largest_move(got[i], exact[i]))
    return {i: round(v, 7) for i, v in max_m.items()}


def causal_head_sweep(
    model: nn.Module,
    exact_acts: Sequence[dict[int, list[torch.Tensor]]],
    arch: dict,
    ids: Sequence[torch.Tensor],
    large_l3_heads: Sequence[int],
    top_l3_head: int,
    n_heads: int,
) -> list[dict]:
    """Run causal per-head float64 sweeps in layers 3 and 4.

    Args:
        model: Float32 Pythia-70m model.
        exact_acts: Precomputed float64 MLP activations for each text.
        arch: Architecture entry from ``ARCHITECTURES``.
        ids: Token-ID tensors for each text.
        large_l3_heads: Head indices in layer 3 with peak |score| >= threshold.
        top_l3_head: Head index in layer 3 with the largest peak |score|.
        n_heads: Number of heads per layer.

    Returns:
        List of ``kind="causal"`` rows reporting L4 and L5 MLP moves for each config.
    """
    all_h = list(range(n_heads))
    configs: list[tuple[str, dict[int, list[int]]]] = [
        ("L3 all 8 in float64", {3: all_h}),
        ("L3 large heads in float64", {3: list(large_l3_heads)}),
        ("L3 small heads in float64", {3: [h for h in all_h if h not in large_l3_heads]}),
        (f"L3 only H{top_l3_head} in float64", {3: [top_l3_head]}),
        *(
            (f"L3 all except H{h} in float64", {3: [j for j in all_h if j != h]})
            for h in large_l3_heads
        ),
        # Hold L3 in float64 when sweeping L4 so L3's rounding doesn't confound L5's MLP move.
        ("L3 all + L4 all 8 in float64", {3: all_h, 4: all_h}),
        *(
            (
                f"L3 all + L4 all except H{h} in float64",
                {3: all_h, 4: [j for j in all_h if j != h]},
            )
            for h in all_h
        ),
    ]
    rows = []
    for label, spec in configs:
        with heads_in_float64(model, arch["layers"], spec):
            mv = eval_moves_against_exact(model, exact_acts, arch, ids, (4, 5))
        rows.append(
            {
                "kind": "causal",
                "config": label,
                "float64_heads": {str(k): v for k, v in spec.items()},
                "mlp_l4": mv[4],
                "mlp_l5": mv[5],
            }
        )
    return rows


def _run_score_pass(
    m64: nn.Module,
    ids: Sequence[torch.Tensor],
    decode: Callable[[int], str],
    delim_ids: set[int],
    k_biases_unrot: Sequence[torch.Tensor],
    rotary_ndims: int,
    n_layers: int,
) -> list[list[list[dict]]]:
    """Run ``m64`` over ``ids`` and capture per-layer, per-text, per-head score stats.

    Args:
        m64: Float64 model.
        ids: Token-ID tensors for each text.
        decode: Callable mapping one token ID to text.
        delim_ids: Delimiter single-token IDs.
        k_biases_unrot: Unrotated key-bias tensors, one per layer.
        rotary_ndims: Number of rotated head dimensions.
        n_layers: Number of transformer layers.

    Returns:
        Nested list ``stats[layer][text_idx]`` of per-head stat dicts.
    """
    captured: list[list[list[dict]]] = [[] for _ in range(n_layers)]
    real = F.scaled_dot_product_attention
    state: dict[str, object] = {"toks": [], "calls": 0}

    def wrapped(q, k, v, *args, scale=None, **kwargs):
        """Record per-head scores in float64 and forward to the real SDPA function.

        Args:
            q: Query tensor.
            k: Key tensor.
            v: Value tensor.
            args: Extra positional arguments forwarded to SDPA.
            scale: Attention score scale, or None for ``1 / sqrt(d)``.
            kwargs: Extra keyword arguments forwarded to SDPA.

        Returns:
            Output tensor from the real SDPA function.
        """
        s = scale if scale is not None else q.shape[-1] ** -0.5
        layer = int(state["calls"]) % n_layers
        state["calls"] = int(state["calls"]) + 1
        captured[layer].append(
            head_scores_for_text(
                q, k, s, state["toks"], decode, delim_ids, k_biases_unrot[layer], rotary_ndims
            )
        )
        return real(q, k, v, *args, scale=scale, **kwargs)

    # Patch SDPA for the float64 forward pass and always restore the real function.
    F.scaled_dot_product_attention = wrapped
    try:
        with torch.no_grad():
            for t in ids:
                state["toks"] = t[0].tolist()
                m64(t)
    finally:
        F.scaled_dot_product_attention = real
    return captured


def _layer_qkv_biases(
    m64: nn.Module, layers_path: str, n_layers: int, n_heads: int, head_dim: int, rotary_ndims: int
) -> tuple[list[list[dict[str, float]]], list[torch.Tensor]]:
    """Extract per-layer QKV norms and unrotated key bias slices from ``m64``.

    Args:
        m64: Float64 model.
        layers_path: Dotted path to the layer list.
        n_layers: Number of transformer layers.
        n_heads: Number of heads per layer.
        head_dim: Head dimension.
        rotary_ndims: Number of leading head dimensions rotated by RoPE.

    Returns:
        Tuple of ``(qkv_stats, k_biases_unrot)``, one entry per layer.
    """
    layers_mod = module_at(m64, layers_path)
    qkv_stats, k_biases_unrot = [], []
    for i in range(n_layers):
        qkv = layers_mod[i].attention.query_key_value
        qkv_stats.append(qkv_head_stats(qkv.weight, qkv.bias, n_heads, rotary_ndims))
        k_biases_unrot.append(
            qkv.bias.detach().double().view(n_heads, 3, head_dim)[:, 1, rotary_ndims:]
        )
    return qkv_stats, k_biases_unrot


def measure(  # long-function: orchestrates one full analysis run and emits rows in order
    model_name: str,
    texts: Sequence[str],
    emit: Callable[[dict], None],
    total_record_texts: int | None = None,
    run_causal: bool = True,
) -> None:
    """Measure per-head scores, sink tests, move prediction and causal head sweeps.

    Args:
        model_name: Model name from ``ARCHITECTURES``.
        texts: Texts to evaluate.
        emit: Callback receiving each JSONL row dictionary.
        total_record_texts: Total unique texts before sampling, for metadata.
        run_causal: True to run per-head float64 causal sweeps in layers 3 and 4.
    """
    from openinterpretability.cli import _load_runner

    arch = ARCHITECTURES[model_name]
    r32 = _load_runner(model_name, "cpu", "float32", None, None)
    m64 = copy.deepcopy(r32.model).double()
    cfg = r32.model.config
    n_layers, n_heads = int(cfg.num_hidden_layers), int(cfg.num_attention_heads)
    head_dim = int(cfg.hidden_size) // n_heads
    rotary_ndims = int(head_dim * float(getattr(cfg, "rotary_pct", 0.25)))
    context = getattr(cfg, "n_positions", None) or cfg.max_position_embeddings
    ids = [r32.encode([t])["input_ids"][:, :context] for t in texts]
    probe_ids = r32.encode([PROBE_TEXT])["input_ids"][:, :context]
    tok = r32.tokenizer
    delim_ids = {enc[0] for s in DELIMITER_TOKENS if len(enc := tok.encode(s)) == 1}
    decode = lambda tid: tok.decode([tid])  # noqa: E731
    qkv_stats, k_biases = _layer_qkv_biases(
        m64, arch["layers"], n_layers, n_heads, head_dim, rotary_ndims
    )
    captured = _run_score_pass(m64, ids, decode, delim_ids, k_biases, rotary_ndims, n_layers)
    probe_cap = _run_score_pass(
        m64, [probe_ids], decode, delim_ids, k_biases, rotary_ndims, n_layers
    )
    # Record per-text MLP moves and keep float64 L4/L5 activations for causal sweeps.
    moves = torch.zeros(len(ids), n_layers, dtype=torch.float64)
    exact_acts: list[dict[int, list[torch.Tensor]]] = []
    with torch.no_grad():
        for ti, t in enumerate(ids):
            a32, _ = run(r32.model, arch, [t])
            a64, _ = run(m64, arch, [t])
            for i in range(n_layers):
                moves[ti, i] = largest_move(a32[i], a64[i])
            if run_causal:
                exact_acts.append({i: a64[i] for i in (4, 5) if i < n_layers})
    base = {"model": model_name, "texts": len(texts)}
    emit(
        base
        | {
            "kind": "meta",
            "total_record_texts": total_record_texts or len(texts),
            "n_layers": n_layers,
            "n_heads": n_heads,
            "rotary_ndims": rotary_ndims,
            "baseline_mlp_moves": [round(float(moves[:, i].max()), 7) for i in range(n_layers)],
        }
    )
    by_layer: dict[int, list[dict]] = {}
    for i in range(n_layers):
        by_layer[i] = aggregate_head_rows(captured[i], i, qkv_stats[i], probe_cap[i][0])
        for row in by_layer[i]:
            emit(base | row)
    head_max = torch.tensor(
        [
            [[captured[i][ti][h]["max_abs"] for h in range(n_heads)] for i in range(n_layers)]
            for ti in range(len(ids))
        ],
        dtype=torch.float64,
    )
    for src, dst in ((3, 4), (4, 5)):
        if dst < n_layers:
            emit(base | summarize_prediction(head_max, moves, src, dst))
    if run_causal and n_layers > 5:
        l3 = by_layer[3]
        large_l3 = [r["head"] for r in l3 if r["max_abs"] >= LARGE_SCORE_THRESHOLD]
        top_l3 = max(l3, key=lambda r: r["max_abs"])["head"]
        for row in causal_head_sweep(r32.model, exact_acts, arch, ids, large_l3, top_l3, n_heads):
            emit(base | row)


def main() -> None:
    """Run the per-head attention score and sink analysis and write JSONL rows."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL_NAME, choices=sorted(ARCHITECTURES))
    parser.add_argument("--texts", type=int, default=DEFAULT_TEXTS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-causal", action="store_true", help="skip per-head float64 sweeps")
    args = parser.parse_args()
    all_texts = record_texts(args.model)
    texts = every_nth(all_texts, args.texts)
    # Flush each row as it finishes so long CPU runs keep completed rows on disk.
    with args.out.open("w", encoding="utf-8") as out:

        def emit(row: dict) -> None:
            """Write one JSON row and echo its start to stdout.

            Args:
                row: JSON-serializable result row.
            """
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(json.dumps(row)[:160], flush=True)

        measure(
            args.model,
            texts,
            emit,
            total_record_texts=len(all_texts),
            run_causal=not args.no_causal,
        )


if __name__ == "__main__":
    main()
