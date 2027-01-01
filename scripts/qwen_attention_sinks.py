"""Per-head attention scores, sink tests and bias parts on Qwen2.5-1.5B (#9648).

``docs/analyses/float32-floor-fit.md`` found that Qwen2.5-1.5B's scaled attention scores
reach 24,270 in layer 0. This script measures each head of each layer separately. It
uses the record texts of ``scripts/pythia_attention_sinks.py`` and ``PROBE_TEXT``.
Pythia-70m's large scores come from a constant bias offset
(``docs/analyses/pythia-attention-sinks.md``). This script tests whether Qwen2.5-1.5B's
large scores come from that offset or from position-0 sinks.

    uv run python scripts/qwen_attention_sinks.py \\
        --out docs/analyses/qwen-attention-sinks.jsonl
"""

from __future__ import annotations

import argparse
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
from float32_sensitivity import every_nth, record_texts  # noqa: E402  (a script beside this one)
from pythia_attention_sinks import DELIMITER_TOKENS  # noqa: E402  (a script beside this one)
from pythia_attention_sinks_stats import (  # noqa: E402  (a script beside this one)
    aggregate_head_rows,
    head_scores_for_text,
)
from qwen_attention_sinks_stats import (  # noqa: E402  (a script beside this one)
    aggregate_bias_fields,
    bias_fields,
    expand_kv,
    key_bias_spectrum,
    score_terms,
    weight_stats,
)

MODEL_NAME = "Qwen/Qwen2.5-1.5B"
DEFAULT_TEXTS = 60
# Statistics on one 700-token text take 0.5 s with 4 threads. When other jobs load the
# CPU, they take 11 s with 24 threads (#9648).
DEFAULT_THREADS = 4
# A RoPE pair that turns by less than this over the longest text counts as unrotated:
# cos(0.1) = 0.995, so the pair's score part changes by at most 0.5% along a row.
UNROTATED_ANGLE = 0.1


def _cpu64(x: torch.Tensor) -> torch.Tensor:
    """Return a float64 CPU copy of ``x``, detached from autograd.

    Args:
        x: Any tensor.
    """
    return x.detach().to("cpu", torch.float64)


def layer_stats(
    attn: nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    scale: float,
    proj: tuple[torch.Tensor, torch.Tensor],
    rope: tuple[torch.Tensor, torch.Tensor],
    token_ids: Sequence[int],
    decode: Callable[[int], str],
    delim_ids: set[int],
) -> list[dict]:
    """Return one layer's per-head score stats and bias parts on one text.

    The statistics run in float64 on the CPU, whatever the model's device and dtype.

    Args:
        attn: The layer's ``self_attn`` module, for its biases.
        q: Rotated queries ``[1, H, T, d]`` as SDPA gets them.
        k: Rotated keys ``[1, n_kv, T, d]`` as SDPA gets them.
        scale: Score scale factor.
        proj: Outputs of ``q_proj`` and ``k_proj``, ``[1, T, H * d]`` and ``[1, T, n_kv * d]``.
        rope: RoPE's ``(cos, sin)``, each ``[1, T, d]``.
        token_ids: Token IDs of the text.
        decode: Callable mapping one token ID to text.
        delim_ids: Delimiter single-token IDs.

    Returns:
        One dict per head, from ``head_scores_for_text`` and ``bias_fields``.
    """
    n_heads, t, d = q.shape[1], q.shape[2], q.shape[3]
    q64 = _cpu64(q)
    k_full = expand_kv(_cpu64(k), n_heads)
    q_bias, k_bias = _cpu64(attn.q_proj.bias), _cpu64(attn.k_proj.bias)
    q_in = (_cpu64(proj[0][0]) - q_bias).view(t, -1, d).transpose(0, 1)
    k_in = (_cpu64(proj[1][0]) - k_bias).view(t, -1, d).transpose(0, 1)
    cos, sin = (_cpu64(x[0]) for x in rope)
    terms = score_terms(
        q_in,
        q_bias.view(n_heads, d),
        expand_kv(k_in, n_heads),
        expand_kv(k_bias.view(-1, 1, d), n_heads)[:, 0],
        cos,
        sin,
        scale,
    )
    mask = torch.ones(t, t, dtype=torch.bool).tril()
    # The four parts must add up to the score that the model computes.
    err = sum(terms.values()) - (q64 @ k_full.transpose(-2, -1))[0] * scale
    err_max = float(err.abs().masked_fill(~mask, 0.0).max().item())
    rows = head_scores_for_text(q64, k_full, scale, token_ids, decode, delim_ids)
    bias_fields(terms, rows, mask)
    for row in rows:
        row["decomposition_error"] = err_max
    return rows


def _register_hooks(layers: Sequence[nn.Module], state: dict) -> list:
    """Hook each layer so that ``state`` holds what the SDPA wrapper needs.

    ``state["layer"]`` is the layer that runs, ``state["rope"]`` its RoPE ``(cos, sin)``,
    and ``state["proj"][(layer, "q" or "k")]`` its ``q_proj`` and ``k_proj`` outputs.

    Args:
        layers: The model's decoder layers.
        state: The dict that the hooks write to.

    Returns:
        The hook handles, for removal.
    """

    def keep(layer: int, name: str):
        """Return a forward hook that stores one projection's output for ``layer``.

        Args:
            layer: The layer index.
            name: ``"q"`` or ``"k"``.
        """
        return lambda _m, _a, out: state["proj"].__setitem__((layer, name), out.detach())

    def enter(layer: int):
        """Return a ``self_attn`` pre-hook that stores ``layer`` and RoPE's cos and sin.

        Args:
            layer: The layer index.
        """

        def hook(_m, _args, kwargs):
            """Store the layer index and RoPE's ``position_embeddings``.

            Args:
                _m: The attention module (unused).
                _args: Positional arguments (unused).
                kwargs: Keyword arguments, with ``position_embeddings``.
            """
            state["layer"] = layer
            state["rope"] = kwargs["position_embeddings"]

        return hook

    # The SDPA call doesn't say its layer, so the pre-hook records it before each call.
    handles = []
    for i, layer in enumerate(layers):
        attn = layer.self_attn
        handles.append(attn.register_forward_pre_hook(enter(i), with_kwargs=True))
        handles.append(attn.q_proj.register_forward_hook(keep(i, "q")))
        handles.append(attn.k_proj.register_forward_hook(keep(i, "k")))
    return handles


@contextmanager
def capture_scores(  # long-function: the SDPA wrapper must share state with the patch
    model: nn.Module, decode: Callable[[int], str], delim_ids: set[int]
):
    """Record per-head score statistics and bias parts in every attention layer.

    Hooks on ``q_proj`` and ``k_proj`` keep the projections before RoPE. A pre-hook on
    ``self_attn`` keeps RoPE's ``cos`` and ``sin``. A wrapper on SDPA computes the
    statistics from the rotated ``q`` and ``k`` that the model uses.

    Args:
        model: A float64 Qwen2 causal language model with SDPA attention.
        decode: Callable mapping one token ID to text.
        delim_ids: Delimiter single-token IDs.

    Yields:
        A ``(captured, set_tokens)`` pair. ``captured[layer]`` lists one per-head list of
        stat dicts for each text. Call ``set_tokens(ids)`` before each forward pass.
    """
    layers = model.model.layers
    captured: list[list[list[dict]]] = [[] for _ in layers]
    state: dict = {"toks": [], "layer": None, "proj": {}}
    handles = _register_hooks(layers, state)
    real = F.scaled_dot_product_attention

    def wrapped(q, k, v, *args, scale=None, **kwargs):
        """Record per-head stats and bias parts, then call the real SDPA function.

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
        layer = state["layer"]
        s = scale if scale is not None else q.shape[-1] ** -0.5
        proj = (state["proj"][(layer, "q")], state["proj"][(layer, "k")])
        captured[layer].append(
            layer_stats(
                layers[layer].self_attn,
                q,
                k,
                s,
                proj,
                state["rope"],
                state["toks"],
                decode,
                delim_ids,
            )
        )
        return real(q, k, v, *args, scale=scale, **kwargs)

    # Patch SDPA for the forward passes and always restore the real function.
    F.scaled_dot_product_attention = wrapped
    try:
        yield captured, lambda ids: state.__setitem__("toks", ids)
    finally:
        F.scaled_dot_product_attention = real
        for h in handles:
            h.remove()


def run_texts(
    model: nn.Module,
    ids: Sequence[torch.Tensor],
    decode: Callable[[int], str],
    delim_ids: set[int],
) -> list[list[list[dict]]]:
    """Run ``model`` on each text and return ``captured[layer][text][head]`` stat dicts.

    Args:
        model: A float64 Qwen2 causal language model with SDPA attention.
        ids: Token-ID tensors ``[1, T]``, one for each text.
        decode: Callable mapping one token ID to text.
        delim_ids: Delimiter single-token IDs.

    Returns:
        Per-layer, per-text, per-head stat dicts.
    """
    with capture_scores(model, decode, delim_ids) as (captured, set_tokens), torch.no_grad():
        for t in ids:
            set_tokens(t[0].tolist())
            model(t.to(model.device))
    return captured


def layer_rows(
    model: nn.Module,
    captured: Sequence[Sequence[Sequence[dict]]],
    probe: Sequence[Sequence[Sequence[dict]]],
) -> list[dict]:
    """Return one ``kind="head"`` row for each head of each layer.

    Args:
        model: The Qwen2 model, for its weights.
        captured: Output of :func:`run_texts` on the record texts.
        probe: Output of :func:`run_texts` on ``PROBE_TEXT``.

    Returns:
        Head rows in layer order, with score, sink, bias-part and weight fields.
    """
    cfg = model.config
    n_heads, n_kv = int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
    rows = []
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        w = weight_stats(
            attn.q_proj.weight,
            attn.q_proj.bias,
            attn.k_proj.weight,
            attn.k_proj.bias,
            n_heads,
            n_kv,
        )
        heads = aggregate_head_rows(captured[i], i, w, probe[i][0])
        # The bias parts come from this script's helpers, the rest from the Pythia helpers.
        for h, row in enumerate(heads):
            per_text = [t[h] for t in captured[i]]
            row.update(aggregate_bias_fields(per_text))
            row["probe_k_pos"] = probe[i][0][h]["k_pos"]
            row["probe_q_pos"] = probe[i][0][h]["q_pos"]
            row["decomposition_error"] = max(d["decomposition_error"] for d in per_text)
            rows.append(row)
    return rows


def measure(
    model: nn.Module,
    tokenizer,
    texts: Sequence[str],
    emit: Callable[[dict], None],
    model_name: str = MODEL_NAME,
    total_record_texts: int | None = None,
) -> None:
    """Measure per-head scores, sink weights and bias parts, and emit JSONL rows.

    Args:
        model: A float64 Qwen2 causal language model with SDPA attention.
        tokenizer: Its tokenizer.
        texts: Texts to evaluate.
        emit: Callback receiving each JSONL row dictionary.
        model_name: Model name written in each row.
        total_record_texts: Total unique texts before sampling, for metadata.
    """
    cfg = model.config
    context = int(cfg.max_position_embeddings)
    ids = [tokenizer(t, return_tensors="pt")["input_ids"][:, :context] for t in texts]
    probe_ids = tokenizer(PROBE_TEXT, return_tensors="pt")["input_ids"][:, :context]
    delim_ids = {enc[0] for s in DELIMITER_TOKENS if len(enc := tokenizer.encode(s)) == 1}
    decode = lambda tid: tokenizer.decode([tid])  # noqa: E731
    captured = run_texts(model, ids, decode, delim_ids)
    probe = run_texts(model, [probe_ids], decode, delim_ids)
    base = {"model": model_name, "texts": len(texts)}
    emit(
        base
        | {
            "kind": "meta",
            "total_record_texts": total_record_texts or len(texts),
            "n_layers": int(cfg.num_hidden_layers),
            "n_heads": int(cfg.num_attention_heads),
            "n_kv_heads": int(cfg.num_key_value_heads),
            "tokens": [int(t.shape[-1]) for t in ids],
        }
    )
    for row in layer_rows(model, captured, probe):
        emit(base | row)
    longest = max(int(t.shape[-1]) for t in ids)
    inv_freq = _cpu64(model.model.rotary_emb.inv_freq)
    for i, layer in enumerate(model.model.layers):
        spectrum = key_bias_spectrum(
            layer.self_attn.k_proj.bias,
            inv_freq,
            int(cfg.num_key_value_heads),
            longest,
            UNROTATED_ANGLE,
        )
        for row in spectrum:
            emit(base | {"kind": "key_bias", "layer": i, "tokens": longest} | row)


def model_dtype(device: str) -> torch.dtype:
    """Return float64 for the CPU and float32 for any other device.

    A 12 GB GPU can't hold Qwen2.5-1.5B in float64. The scores are still measured in
    float64 from the float32 ``q`` and ``k``, so only their last float32 bits differ.

    Args:
        device: A torch device name.
    """
    return torch.float64 if device == "cpu" else torch.float32


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser of :func:`main`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--texts", type=int, default=DEFAULT_TEXTS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu runs the model in float64; any other device runs it in float32",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help="CPU threads for the statistics; more threads slow them on a loaded machine",
    )
    return parser


def main() -> None:
    """Load the model, run the analysis and write JSONL rows."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = _parser().parse_args()
    torch.set_num_threads(args.threads)
    # The same text sample as pythia_attention_sinks.py: about 60, evenly spaced.
    all_texts = record_texts(args.model)
    texts = every_nth(all_texts, args.texts)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=model_dtype(args.device), attn_implementation="sdpa"
    ).to(args.device)
    model.eval()
    with args.out.open("w", encoding="utf-8") as out:

        def emit(row: dict) -> None:
            """Write one JSON row and echo its start to stdout.

            Args:
                row: JSON-serializable result row.
            """
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(json.dumps(row)[:160], flush=True)

        measure(model, tokenizer, texts, emit, args.model, len(all_texts))


if __name__ == "__main__":
    main()
