"""Where float32 rounding enters a model's neuron activations (#4749).

The texts are the top examples of the model's neuron records (the texts that
``scripts/neuron_float32_floor.py`` measured). Each text is run on the CPU three ways:
in float32, in float64, and in float32 with one component in float64. The rows give,
for each layer:

* ``residual``: the largest residual-stream norm at the layer's input. Also the share of
  that norm in its 1, 2 and 4 largest dimensions (massive activations).
* ``move``: the largest |float32 − float64| of the MLP activations (every neuron) and of
  the residual stream, with all of the model in float32.
* ``component``: the same MLP-activation move with one component in float64. The
  component whose float64 run removes most of the move is where the rounding enters.
* ``zeroed``: the MLP-activation move with the ``k`` largest residual dimensions zeroed
  before the MLP's layer norm, in both precisions.

    uv run python scripts/float32_sensitivity.py --model EleutherAI/pythia-70m \\
        --control openai-community/gpt2 --texts-from EleutherAI/pythia-70m --texts 60 \\
        --out docs/analyses/pythia-float32-sensitivity.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import torch

from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir
from openinterpretability.core.schemas import AuditRecord
from openinterpretability.harness.runtime.float32_floor import score_sizes, scores_seen

sys.path.insert(0, str(Path(__file__).parent))
from float64_parts import Float32, Float64, _cast, in_float64, module_at  # noqa: E402,F401  (a script beside this one)

# The module names of each model. A name is relative to one layer, or to the model when
# it starts with ``model.``. ``layers`` holds the layers. ``mlp_norm`` is the MLP's layer
# norm. The input of ``mlp_out`` is the neuron activations. ``components`` are the parts
# to run in float64 one at a time. A component's ``keep`` names the submodules that stay
# in float32. "attention core" keeps the two projections of the attention in float32.
# So only the rotary rotation, the scores, the softmax and the weighted sum change.
# ``parallel`` is true when a layer's MLP reads the layer's input, as in Pythia's parallel
# block. Then the MLP sees the attention of the layers before it only. In a sequential
# block (GPT-2, Qwen2.5), the MLP also sees its own layer's attention.
ARCHITECTURES = {
    "EleutherAI/pythia-70m": {
        "parallel": True,
        "layers": "gpt_neox.layers",
        "mlp_norm": "post_attention_layernorm",
        "mlp_out": "mlp.dense_4h_to_h",
        "components": {
            "embedding": ["model.gpt_neox.embed_in"],
            "rotary": ["model.gpt_neox.rotary_emb"],
            "attention norm": ["input_layernorm"],
            "MLP norm": ["post_attention_layernorm"],
            "attention": ["attention"],
            "attention core": ["attention", {"keep": ["query_key_value", "dense"]}],
            "attention QKV": ["attention.query_key_value"],
            "attention output": ["attention.dense"],
            "MLP input": ["mlp.dense_h_to_4h"],
            "MLP": ["mlp"],
        },
    },
    "openai-community/gpt2": {
        "layers": "transformer.h",
        "mlp_norm": "ln_2",
        "mlp_out": "mlp.c_proj",
        "components": {
            "embedding": ["model.transformer.wte", "model.transformer.wpe"],
            "attention norm": ["ln_1"],
            "MLP norm": ["ln_2"],
            "attention": ["attn"],
            "attention core": ["attn", {"keep": ["c_attn", "c_proj"]}],
            "attention QKV": ["attn.c_attn"],
            "attention output": ["attn.c_proj"],
            "MLP input": ["mlp.c_fc"],
            "MLP": ["mlp"],
        },
    },
}
# Qwen2.5 models of every size have the same module names (#8595).
for _qwen in ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"):
    ARCHITECTURES[_qwen] = {
        "layers": "model.layers",
        "mlp_norm": "post_attention_layernorm",
        "mlp_out": "mlp.down_proj",
        "components": {
            "embedding": ["model.model.embed_tokens"],
            "attention norm": ["input_layernorm"],
            "MLP norm": ["post_attention_layernorm"],
            "attention": ["self_attn"],
            "attention core": ["self_attn", {"keep": ["q_proj", "k_proj", "v_proj", "o_proj"]}],
            "MLP": ["mlp"],
        },
    }
TOP_DIMS = (1, 2, 4)


def top_share(hidden: torch.Tensor, k: int) -> torch.Tensor:
    """Each token's share of its residual norm in its ``k`` largest dimensions.

    ``hidden`` is ``[..., d]``. The share is ``‖top-k entries‖ / ‖all entries‖``, so
    1 means that the ``k`` dimensions hold the whole norm.

    Args:
        hidden: The residual stream, ``[..., d]``.
        k: How many of the largest dimensions to count.
    """
    top = hidden.abs().topk(k, dim=-1).values
    return top.norm(dim=-1) / hidden.norm(dim=-1)


def largest_move(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> float:
    """The largest |a − b| over all entries of all pairs; 0.0 for no pairs.

    Args:
        a: The first tensors.
        b: The second tensors, one for each of ``a``.
    """
    return max(
        ((x.double() - y.double()).abs().max().item() for x, y in zip(a, b, strict=True)),
        default=0.0,
    )


def massive_dims(hiddens: Iterable[torch.Tensor], k: int) -> list[int]:
    """The ``k`` dimensions with the largest mean |value| over all tokens of ``hiddens``.

    Args:
        hiddens: Residual streams or their sums, each ``[..., d]``.
        k: How many dimensions to return.
    """
    total = None
    for h in hiddens:
        part = h.abs().reshape(-1, h.shape[-1]).sum(0)
        total = part if total is None else total + part
    if total is None:
        return []
    return sorted(total.topk(k).indices.tolist())


def component_paths(arch: dict, name: str, n_layers: int) -> tuple[list[str], list[str]]:
    """The module paths of component ``name``, and the submodules that stay in float32.

    A path is repeated for each layer, except a path that starts with ``model.``, which
    names one module of the model.

    Args:
        arch: The model's entry in :data:`ARCHITECTURES`.
        name: The component's name.
        n_layers: The model's number of layers.
    """
    paths, keep = [], []
    for rel in arch["components"][name]:
        if isinstance(rel, dict):
            keep += rel["keep"]
        elif rel.startswith("model."):
            paths.append(rel.removeprefix("model."))
        else:
            paths += [f"{arch['layers']}.{i}.{rel}" for i in range(n_layers)]
    return paths, keep


def run(model, arch: dict, ids: list[torch.Tensor], zero: dict[int, list[int]] | None = None):
    """Each text's MLP activations and residual stream at every layer.

    Returns ``(acts, resid)``. ``acts[layer]`` lists the ``[tokens, neurons]`` MLP
    activations of each text. ``resid[layer]`` lists the ``[tokens, d]`` residual
    stream at the layer's input. ``zero`` maps a layer to the residual dimensions that
    are set to 0 at the input of that layer's MLP norm.

    Args:
        model: The model to run.
        arch: The model's entry in :data:`ARCHITECTURES`.
        ids: The token ids of each text, ``[1, tokens]``.
        zero: A layer's residual dimensions to set to 0 before its MLP norm, or None.
    """
    layers = module_at(model, arch["layers"])
    acts = {i: [] for i in range(len(layers))}
    resid = {i: [] for i in range(len(layers))}
    handles = []
    # The input of the MLP's output projection is the neuron activations, and the input
    # of a layer is the residual stream. Hooks copy both, and remove themselves after.
    for i, layer in enumerate(layers):
        out = module_at(layer, arch["mlp_out"])
        handles.append(
            out.register_forward_pre_hook(
                lambda _m, a, i=i: acts[i].append(a[0][0].detach().double())
            )
        )
        handles.append(
            layer.register_forward_pre_hook(
                lambda _m, a, i=i: resid[i].append(a[0][0].detach().double())
            )
        )
        if zero and zero.get(i):
            dims = zero[i]

            def _zero(_m, a, dims=dims):
                """Set ``dims`` to 0 in the norm input tuple."""
                h = a[0].clone()
                h[..., dims] = 0
                return (h, *a[1:])

            handles.append(module_at(layer, arch["mlp_norm"]).register_forward_pre_hook(_zero))
    try:
        with torch.no_grad():
            for t in ids:
                model(t)
    finally:
        for h in handles:
            h.remove()
    return acts, resid


def every_nth(items: Sequence, n: int | None) -> list:
    """About ``n`` of ``items``, evenly spaced from the first; all of them for ``None``.

    Args:
        items: The items to choose from.
        n: About how many to choose, or None for all.
    """
    if not n or n >= len(items):
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def record_texts(model_name: str, wiki_dir: Path = DEFAULT_WIKI_DIR) -> list[str]:
    """The unique top-example texts of the model's neuron records, in a fixed order.

    Args:
        model_name: The model's Hugging Face name.
        wiki_dir: The wiki that holds the records.
    """
    folder = model_name.replace("/", "--")
    texts = set()
    for path in experiments_dir(wiki_dir).glob(f"{folder}/L*/N*-*/*.json"):
        record = AuditRecord.model_validate_json(path.read_text(encoding="utf-8"))
        texts.update(ex.text for ex in record.submission.top_examples)
    return sorted(texts)


def moves(model, m64, arch: dict, ids: Sequence[torch.Tensor], zero=None) -> dict[str, list[float]]:
    """Each layer's largest |``model`` − ``m64``| over ``ids``, one text at a time.

    Returns the moves of the MLP activations (``mlp``) and of the residual stream
    (``residual``). Both models run with the same ``zero`` (see :func:`run`). One text at
    a time keeps the memory to one text's activations.

    Args:
        model: The model under test (float32, or float32 with float64 parts).
        m64: The float64 reference model.
        arch: The model's entry in :data:`ARCHITECTURES`.
        ids: The token ids of each text.
        zero: The dimensions to zero, as :func:`run` takes them.
    """
    out = {"mlp": None, "residual": None}
    for t in ids:
        got = run(model, arch, [t], zero)
        exact = run(m64, arch, [t], zero)
        for key, a, b in (("mlp", got[0], exact[0]), ("residual", got[1], exact[1])):
            layer = [largest_move(a[i], b[i]) for i in sorted(a)]
            out[key] = (
                layer
                if out[key] is None
                else [max(x, y) for x, y in zip(out[key], layer, strict=True)]
            )
    return {k: [round(x, 7) for x in v or []] for k, v in out.items()}


def residual_rows(m64, arch: dict, ids: Sequence[torch.Tensor], n_layers: int):
    """The ``scores`` row, a ``residual`` row per layer, and the dimension sums.

    The sums are each layer's per-dimension sum of |value| over all tokens, from
    which :func:`massive_dims` picks the dimensions to zero.

    Args:
        m64: The float64 model.
        arch: The model's entry in :data:`ARCHITECTURES`.
        ids: The token ids of each text.
        n_layers: The model's number of layers.
    """
    stats = [
        {"max_norm": 0.0, "max_abs": 0.0, **{f"top{k}": [] for k in TOP_DIMS}}
        for _ in range(n_layers)
    ]
    sums: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    # One float64 pass per text. Only running maxima, shares and sums are kept, so the
    # memory holds one text's residual stream at a time.
    with score_sizes(n_layers) as scores:
        for t in ids:
            _, resid = run(m64, arch, [t])
            for i in range(n_layers):
                h = resid[i][0]
                stats[i]["max_norm"] = max(stats[i]["max_norm"], h.norm(dim=-1).max().item())
                stats[i]["max_abs"] = max(stats[i]["max_abs"], h.abs().max().item())
                for k in TOP_DIMS:
                    stats[i][f"top{k}"].append(top_share(h, k))
                part = h.abs().sum(0, keepdim=True)
                sums[i] = [part if not sums[i] else sums[i][0] + part]
    seen = scores_seen(scores, arch.get("parallel", False))
    rows = [
        {
            "kind": "scores",
            "max_abs_score": [round(x, 3) for x in scores],
            "mlp_sees": [round(x, 3) for x in seen],
        }
    ]
    for i, st in enumerate(stats):
        row = {
            "kind": "residual",
            "layer": i,
            "max_norm": round(st["max_norm"], 3),
            "max_abs": round(st["max_abs"], 3),
        }
        for k in TOP_DIMS:
            shares = torch.cat(st[f"top{k}"])
            row[f"top{k}_share_max"] = round(shares.max().item(), 4)
            row[f"top{k}_share_mean"] = round(shares.mean().item(), 4)
        rows.append(row)
    return rows, sums


def measure(  # long-function: one sequence of measurements, each emitted as it ends
    model_name: str,
    texts: Sequence[str],
    emit: Callable[[dict], None],
    sweep: bool = True,
    zeroed: bool = True,
) -> None:
    """Emit the ``scores``, ``residual``, ``move``, ``component`` and ``zeroed`` rows.

    With ``sweep`` false, the ``component`` rows are left out (a control model). With
    ``zeroed`` false, the ``zeroed`` rows are left out.

    Args:
        model_name: A model named in :data:`ARCHITECTURES`.
        texts: The texts to run.
        emit: Called with each row as it is ready.
        sweep: False to leave out the ``component`` rows.
        zeroed: False to leave out the ``zeroed`` rows.
    """
    from openinterpretability.cli import _load_runner

    arch = ARCHITECTURES[model_name]
    r32 = _load_runner(model_name, "cpu", "float32", None, None)
    m64 = copy.deepcopy(r32.model).double()
    # A text longer than the model's context is cut to it (GPT-2 has 1,024 positions).
    config = r32.model.config
    context = getattr(config, "n_positions", None) or config.max_position_embeddings
    ids = [r32.encode([t])["input_ids"][:, :context] for t in texts]
    n_layers = len(module_at(r32.model, arch["layers"]))
    base = {"model": model_name, "texts": len(texts)}
    rows, sums = residual_rows(m64, arch, ids, n_layers)
    for row in rows:
        emit(base | row)
    emit(base | {"kind": "move"} | moves(r32.model, m64, arch, ids))
    for name in arch["components"] if sweep else ():
        with in_float64(r32.model, *component_paths(arch, name, n_layers)):
            emit(
                base
                | {
                    "kind": "component",
                    "component": name,
                    "mlp": moves(r32.model, m64, arch, ids)["mlp"],
                }
            )
    for i in range(n_layers) if sweep else ():
        with in_float64(r32.model, [f"{arch['layers']}.{i}"]):
            emit(
                base
                | {
                    "kind": "component",
                    "component": f"layer {i}",
                    "mlp": moves(r32.model, m64, arch, ids)["mlp"],
                }
            )
    for k in TOP_DIMS if zeroed else ():
        zero = {i: massive_dims(sums[i], k) for i in range(n_layers)}
        emit(
            base
            | {
                "kind": "zeroed",
                "k": k,
                "dims": zero,
                "mlp": moves(r32.model, m64, arch, ids, zero)["mlp"],
            }
        )


def main() -> None:
    """Measure each named model on its records' top-example texts, one JSON row a line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", action="append", default=[], choices=sorted(ARCHITECTURES),
        help="measure this model, with the component rows",
    )  # fmt: skip
    parser.add_argument(
        "--texts-from", help="take the texts of this model's records (default: each model's own)"
    )
    parser.add_argument("--texts", type=int, help="use about this many texts, evenly spaced")
    parser.add_argument(
        "--control",
        action="append",
        default=[],
        choices=sorted(ARCHITECTURES),
        help="also measure this model, without the component rows",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--append", action="store_true", help="add the rows to --out")
    parser.add_argument("--no-zeroed", action="store_true", help="leave out the zeroed rows")
    args = parser.parse_args()
    if not args.model + args.control:
        parser.error("name a model with --model or --control")
    with args.out.open("a" if args.append else "w", encoding="utf-8") as out:

        def emit(row: dict) -> None:
            """Write ``row`` as JSON and print a short preview.

            Args:
                row: Measurement row to record.
            """
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(json.dumps(row)[:200], flush=True)

        for model_name in args.model + args.control:
            texts = every_nth(record_texts(args.texts_from or model_name), args.texts)
            measure(
                model_name, texts, emit, sweep=model_name in args.model, zeroed=not args.no_zeroed
            )


if __name__ == "__main__":
    main()
