"""Shared helpers of the NLA pilot: the split, the metrics and the LoRA model (#8917)."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).parents[1]
WORK = ROOT / "exchange" / "nla" / "qwen2.5-0.5b"
DEFAULT_SOURCE = WORK / "av.explained.jsonl"
PILOT = WORK / "pilot"
BASE_MODEL = "Qwen/Qwen2.5-0.5B"
LAYER = 16  # two thirds of 24 layers, the paper's rule
HELD_OUT_SHARE = 0.10
MAX_EXPLANATION_TOKENS = 256  # Haiku reaches 227 Qwen tokens; 200 cut off the end (#8917)
EPOCHS = 3
BATCH = 16
MICRO = 4  # the AV's micro-batch: the GPU is shared
LEARNING_RATE = 2e-4  # LoRA learning rate
TOP = 3  # top examples read for each pole
LORA_RANK = 64
LORA_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PROMPT_HEAD = "Activation of a language model:"
PROMPT_TAIL = "\nWhat the model is thinking about:\n"
PLACEHOLDER = " ?"
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "when",
        "with",
        "which",
        "not",
        "no",
        "than",
        "then",
        "into",
        "more",
        "most",
        "one",
        "two",
    ]
)


def doc_set(doc_id: str) -> str:
    """Name the set of a document: ``held``, ``av`` or ``ar``.

    The set depends only on the document's id, so a rerun gives the same split.

    Args:
        doc_id: The corpus document's id.

    Returns:
        ``held`` for about 10% of the documents, else ``av`` or ``ar`` for half each.

    >>> doc_set("openbmb/Ultra-FineWeb:en:43") == doc_set("openbmb/Ultra-FineWeb:en:43")
    True
    >>> sorted({doc_set(str(i)) for i in range(200)})
    ['ar', 'av', 'held']
    """
    value = int(hashlib.sha256(doc_id.encode()).hexdigest(), 16) % 1000
    if value < HELD_OUT_SHARE * 1000:
        return "held"
    return "av" if value % 2 == 0 else "ar"


def take_fraction(rows: list[dict], fraction: float) -> list[dict]:
    """Keep the first documents that make up ``fraction`` of the documents in ``rows``.

    A document stays whole, so no document is split by a fraction.

    Args:
        rows: Rows with a ``doc_id``.
        fraction: The share of documents to keep, from 0 to 1.

    Returns:
        The rows of the kept documents, in their order.

    >>> rows = [{"doc_id": d} for d in "aabbccdd"]
    >>> [r["doc_id"] for r in take_fraction(rows, 0.5)]
    ['a', 'a', 'b', 'b']
    """
    docs = sorted({r["doc_id"] for r in rows}, key=lambda d: hashlib.sha256(d.encode()).digest())
    keep = set(docs[: max(1, round(len(docs) * fraction))])
    return [r for r in rows if r["doc_id"] in keep]


def fve(pred: list[list[float]], target: list[list[float]]) -> float:
    """Return the fraction of variance explained of ``pred`` for ``target``.

    The variance is taken around the mean of the targets, so a prediction of that mean
    scores 0, and a perfect prediction scores 1.

    Args:
        pred: Predicted vectors.
        target: True vectors, as many as ``pred``.

    Returns:
        ``1 - sum of squared errors / sum of squared deviations from the mean``.

    >>> fve([[1.0], [3.0]], [[1.0], [3.0]])
    1.0
    >>> fve([[2.0], [2.0]], [[1.0], [3.0]])
    0.0
    """
    dim = len(target[0])
    mean = [sum(t[i] for t in target) / len(target) for i in range(dim)]
    err = sum((p[i] - t[i]) ** 2 for p, t in zip(pred, target, strict=True) for i in range(dim))
    var = sum((t[i] - mean[i]) ** 2 for t in target for i in range(dim))
    return 1.0 - err / var


def content_words(text: str) -> set[str]:
    """Return the lower-case words of ``text`` that are not stop words.

    >>> sorted(content_words("The pole fires on a legal claim."))
    ['claim', 'fires', 'legal', 'pole']

    Args:
        text: The text.
    """
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOP_WORDS}


def overlap(a: str, b: str) -> float:
    """Return the share of the content words of ``a`` that ``b`` also has.

    >>> overlap("legal claim here", "a legal claim")
    0.6666666666666666
    >>> overlap("", "x")
    0.0

    Args:
        a: The first text.
        b: The second text.
    """
    words = content_words(a)
    return len(words & content_words(b)) / len(words) if words else 0.0


def read_rows(sources: tuple[Path, ...] = (DEFAULT_SOURCE,)) -> dict[str, list[dict]]:
    """Read explained rows from ``sources`` and group them by document set.

    Each document goes to one set by its ID. Combining files from two explanation models
    puts both models into every split, never one model per half (#8917).

    Args:
        sources: JSONL files of explained rows. Defaults to the pilot's single file.

    Returns:
        A map from ``held``, ``av`` and ``ar`` to rows that have an explanation.
    """
    sets: dict[str, list[dict]] = {"held": [], "av": [], "ar": []}
    for path in sources:
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("explanation"):
                    sets[doc_set(row["doc_id"])].append(row)
    return sets


def model_groups(rows: list[dict]) -> dict[str, list[int]]:
    """Group row indices by explanation model name.

    Args:
        rows: Explained rows, each with an optional ``model`` key.

    Returns:
        A map from model name to the row indices for that model.

    >>> model_groups([{"model": "a"}, {"model": "b"}, {"model": "a"}])
    {'a': [0, 2], 'b': [1]}
    """
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(row.get("model") or "unknown", []).append(index)
    return groups


def default_device() -> str:
    """Return the best PyTorch device on this machine: ``cuda``, ``mps`` or ``cpu``.

    Returns:
        The device name string.
    """
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_device(device: str | None = None) -> str:
    """Return ``device`` when explicit, else :func:`default_device`.

    Args:
        device: Explicit device name, ``"auto"``, or None.

    Returns:
        The resolved PyTorch device name.
    """
    if device is None or device == "auto":
        return default_device()
    return device


def autocast_context(device: str):
    """Return a bfloat16 autocast context for GPU devices, or a no-op context on CPU.

    Args:
        device: The PyTorch device name.

    Returns:
        A context manager for mixed-precision forward passes.
    """
    import torch

    kind = torch.device(device).type
    if kind in ("cuda", "mps"):
        return torch.autocast(kind, dtype=torch.bfloat16)
    return nullcontext()


def empty_cache(device: str) -> None:
    """Release cached allocator memory for ``device`` when the backend supports it.

    Args:
        device: The PyTorch device name.
    """
    import torch

    kind = torch.device(device).type
    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif kind == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_model(layers: int | None = None, device: str | None = None):
    """Load the base model, optionally cut to its first ``layers`` layers.

    Args:
        layers: Keep this many layers, or all of them when None.
        device: The torch device, or None for :func:`default_device`.

    Returns:
        The tokenizer and the model.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target = resolve_device(device)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype="bfloat16")
    if layers is not None:
        model.model.layers = model.model.layers[:layers]
        model.config.num_hidden_layers = layers
    return tok, model.to(target)


def lora_module(base, rank: int = LORA_RANK):
    """Wrap a frozen linear layer with a trainable low-rank update.

    Args:
        base: The ``torch.nn.Linear`` to wrap.
        rank: The rank of the update.

    Returns:
        A module that gives ``base(x) + (x A^T) B^T`` and starts equal to ``base``.
    """
    import torch

    # B starts at zero, so the wrapped layer first gives the base layer's output.
    class Lora(torch.nn.Module):
        """A frozen linear layer with a trainable low-rank update."""

        def __init__(self) -> None:
            super().__init__()
            self.base = base
            self.lora_a = torch.nn.Parameter(
                torch.randn(rank, base.in_features, device=base.weight.device)
                / base.in_features**0.5
            )
            self.lora_b = torch.nn.Parameter(
                torch.zeros(base.out_features, rank, device=base.weight.device)
            )

        def forward(self, x):
            """Forward.

            Args:
                x: The input tensor.
            """
            update = (x.to(self.lora_a.dtype) @ self.lora_a.T) @ self.lora_b.T
            return self.base(x) + update.to(x.dtype)

    return Lora()


def add_lora(model) -> list:
    """Freeze the model and add a LoRA update to each attention and MLP projection.

    Args:
        model: The causal language model.

    Returns:
        The trainable parameters.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers:
        for block in (layer.self_attn, layer.mlp):
            for name in LORA_NAMES:
                if hasattr(block, name):
                    setattr(block, name, lora_module(getattr(block, name)))
    return [p for n, p in model.named_parameters() if "lora_" in n]


def lora_state(model) -> dict:
    """Return the LoRA tensors of ``model`` by name.

    Args:
        model: The model.
    """
    return {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}


def residual(
    texts: list[str],
    layer: int = LAYER,
    positions: list[int] | None = None,
    device: str | None = None,
):
    """Return the residual stream after ``layer`` blocks, at one token of each text.

    Args:
        texts: The texts.
        layer: The number of blocks that the residual has passed.
        positions: The token index in each text, or None for the last token.
        device: The torch device, or None for :func:`default_device`.

    Returns:
        A float32 tensor ``[len(texts), d_model]`` on the CPU.
    """
    import torch

    target = resolve_device(device)
    tok, model = load_model(device=target)
    model.eval()
    out = []
    with torch.no_grad():
        for i, text in enumerate(texts):
            ids = tok(text, return_tensors="pt", truncation=True, max_length=2048).to(target)
            hidden = model.model(**ids, output_hidden_states=True).hidden_states[layer][0]
            pos = -1 if positions is None else min(positions[i], hidden.shape[0] - 1)
            out.append(hidden[pos].float().cpu())
    return torch.stack(out)


def _doc_residuals(tok, model, rows: list[dict], indices: list[int], target: str, captured: dict):
    """Extract layer residuals for all rows of one document, sharing one pass on prefixes.

    Args:
        tok: Tokenizer.
        model: Truncated language model with the residual capture hook installed.
        rows: Full list of explained rows.
        indices: Row indices belonging to this document.
        target: Resolved PyTorch device name.
        captured: Mutable dict updated by the forward hook under ``"hidden"``.

    Returns:
        List of ``(row_index, vector)`` pairs on CPU.
    """
    import torch

    toks = [tok(rows[i]["text"], truncation=True, max_length=2048)["input_ids"] for i in indices]
    longest = max(toks, key=len)
    # One forward pass serves every row whose tokens match a prefix of ``longest``.
    if all(longest[: len(ids)] == ids for ids in toks):
        model.model(input_ids=torch.tensor([longest], device=target))
        hidden = captured["hidden"][0].float().cpu()
        return [(i, hidden[len(ids) - 1]) for i, ids in zip(indices, toks, strict=True)]
    results = []
    for i, ids in zip(indices, toks, strict=True):
        model.model(input_ids=torch.tensor([ids], device=target))
        results.append((i, captured["hidden"][0, -1].float().cpu()))
    return results


def residual_rows(rows: list[dict], layer: int = LAYER, device: str | None = None):
    """Return the residual stream after ``layer`` blocks at the end of each row's prefix.

    Rows with one ``doc_id`` and matching token prefixes run in one pass on the longest
    prefix. This gives the same causal residual as separate passes (#8917).

    Args:
        rows: Explained rows, each with ``doc_id`` and ``text``.
        layer: The number of blocks that the residual has passed.
        device: The torch device, or None for :func:`default_device`.

    Returns:
        A float32 tensor ``[len(rows), d_model]`` on the CPU, in the order of ``rows``.
    """
    import torch

    target = resolve_device(device)
    tok, model = load_model(layers=layer, device=target)
    model.eval()
    captured: dict[str, torch.Tensor] = {}
    # Hook block ``layer - 1`` so the residual is pre-norm, matching ``hidden_states[layer]``.
    handle = model.model.layers[layer - 1].register_forward_hook(
        lambda _m, _i, out: captured.__setitem__(
            "hidden", out[0] if isinstance(out, tuple) else out
        )
    )
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["doc_id"], []).append(index)
    out: list[torch.Tensor | None] = [None] * len(rows)
    try:
        with torch.no_grad():
            for indices in groups.values():
                for i, vec in _doc_residuals(tok, model, rows, indices, target, captured):
                    out[i] = vec
    finally:
        handle.remove()
    return torch.stack(out)  # type: ignore[arg-type]


def record(name: str, values: dict, out: Path = PILOT) -> None:
    """Store ``values`` under ``name`` in the pilot's results file.

    Args:
        name: The key.
        values: The numbers to store.
        out: The output folder that holds ``results.json``.
    """
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = values
    path.write_text(json.dumps(data, indent=2, sort_keys=True))
