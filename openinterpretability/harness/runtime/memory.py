"""Streaming mode: run a model larger than this machine's memory, slowly.

In streaming mode the decoder layers stay in the checkpoint's safetensors files on disk.
``accelerate`` reads a layer's weights when the forward pass reaches it, and frees them
after. The embeddings, the final norm and the output head stay in memory. Peak memory is
then about one layer, those modules and one batch's activations. The cost is time: every
forward pass reads its layers from disk again.

It is never the default for a model that fits. ``--memory auto`` (the default) streams
only when the model does not fit. The model needs its weights at the chosen dtype, plus
a working margin (:func:`working_margin`). On CUDA it has the GPU's free memory, else free
RAM plus free swap. ``--memory stream`` forces
it, and ``--memory normal`` never streams.
The maths is the same, so a streamed record reproduces in normal mode.

A streamed scan reads its layers once per batch, so it uses larger batches
(:func:`stream_batch_tokens`) to read each layer fewer times.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager, suppress

import click
import torch
from torch import nn

from openinterpretability.harness.runtime.memory_helpers import (  # noqa: F401 - re-exported
    MemoryMode,
    MemoryPlan,
    OpenCheckpoint,
    _empty_model,
    _gb,
    _itemsize,
    _layers_path,
    _recompute_wrapper,
    _snapshot,
    checkpoint_bytes,
    close_checkpoint,
    keep_checkpoint_open,
    loaded,
    offload_dir,
    plan,
    stream_device,
    stream_device_map,
    total_bytes,
    weights_bytes,
)

# What a scan or review holds beyond the weights, measured on CPU in float32. It is about
# 2.5–3 GB for GPT-2 and Qwen2.5-0.5B and 1.5B (docs/experiments.md, Memory).
WORKING_MARGIN_BYTES = 3 * 2**30

# On a CUDA device, the margin is at most this many times the weights. The margin above
# includes the process's own runtime, which is not on the GPU. Stored records hold at most
# about 3.3 times the weights above the weights on the GPU, for pythia-70m (#13240).
GPU_MARGIN_PER_WEIGHT = 4

# A streamed scan's batch: as many tokens as its activations fit in, within these bounds.
# The floor is the normal scan's batch (harness/scan.py, BATCH_TOKENS).
STREAM_BATCH_TOKENS_MAX = 65536
STREAM_BATCH_DIVISOR = 2  # CPU/RAM: fit activations in half of free memory
CUDA_STREAM_BATCH_DIVISOR = 4  # CUDA: leave headroom for layer weights and allocator (#13485)

# The most rows a streamed pass of single prompts runs at once (:func:`stream_rows`).
STREAM_ROWS_MAX = 64

MEMORY_ENV = "OPENINTERPRETABILITY_MEMORY_GB"  # the memory to plan for, in place of what is free

_requested: MemoryMode = "auto"


def request(mode: MemoryMode) -> None:
    """Set the mode that the next model load uses (the ``--memory`` option).

    Args:
        mode: Memory loading strategy (``"auto"``, ``"normal"``, or ``"stream"``).

    Examples:
        >>> mp = getfixture("monkeypatch")
        >>> mp.setattr("openinterpretability.harness.runtime.memory._requested", "auto")
        >>> request("normal")
        >>> requested()
        'normal'
    """
    global _requested
    _requested = mode


def requested() -> MemoryMode:
    """The mode that ``--memory`` asked for.

    Returns:
        Active memory mode (``"auto"``, ``"normal"``, or ``"stream"``).

    Examples:
        >>> mp = getfixture("monkeypatch")
        >>> mp.setattr("openinterpretability.harness.runtime.memory._requested", "stream")
        >>> requested()
        'stream'
    """
    return _requested


def available_bytes(device: str | torch.device | None = None) -> int | None:
    """Free memory to plan for on ``device``, or ``None`` when it can't be read.

    On a CUDA device that is the GPU's free memory. Elsewhere it is free RAM plus free
    swap. ``device`` defaults to the one the last model loaded on.
    ``$OPENINTERPRETABILITY_MEMORY_GB`` overrides it, to run as if only that much were free: on a
    shared machine, or to test streaming on a large one.

    Args:
        device: Target execution device, or ``None`` to reuse the last loaded device.

    Returns:
        Available memory budget in bytes, or ``None`` when memory cannot be read.

    Examples:
        >>> mp = getfixture("monkeypatch")
        >>> mp.setenv(MEMORY_ENV, "2")
        >>> available_bytes("cpu")
        2147483648
    """
    budget = os.environ.get(MEMORY_ENV)
    if budget:
        return int(float(budget) * 2**30)
    device = torch.device(device if device is not None else _budget_device)
    try:
        if device.type == "cuda":
            return int(torch.cuda.mem_get_info(device)[0])
    except Exception:  # no CUDA
        return None
    from openinterpretability.core.heavy_lock import system_free_bytes

    return system_free_bytes()


def load_budget(model_name: str, dtype, revision: str | None, device: str):
    """What a load of ``model_name`` needs on ``device``, and all the memory of ``device``.

    The need is the one that the streaming decision uses (:func:`_plan_load`). The memory
    cap (``core/heavy_lock.py``, ``memory_slot``) reads it.

    Args:
        model_name: Local checkpoint directory or Hugging Face model repository id.
        dtype: Requested load dtype or ``"auto"``.
        revision: Optional Git revision of ``model_name``.
        device: Requested execution device string.

    Returns:
        The needed bytes and the total bytes. Each is ``None`` when it can't be read.

    Examples:
        >>> mp = getfixture("monkeypatch")
        >>> mp.setattr("openinterpretability.harness.runtime.memory._need", lambda *a: 7)
        >>> mp.setattr("openinterpretability.harness.runtime.memory.total_bytes", lambda d: 9)
        >>> load_budget("org/model", "auto", None, "cpu")
        (7, 9)
    """
    return _need(model_name, dtype, revision, device), total_bytes(device)


def _need(model_name: str, dtype, revision: str | None, device: str) -> int | None:
    """The weights of ``model_name`` at ``dtype`` plus the working margin, or ``None``.

    It is ``None`` offline or for an unknown layout.

    Args:
        model_name: Local checkpoint directory or Hugging Face model repository id.
        dtype: Requested load dtype or ``"auto"``.
        revision: Optional Git revision of ``model_name``.
        device: Requested execution device string.
    """
    with suppress(Exception):
        snapshot = _snapshot(model_name, revision)
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_name, revision=revision)
        weights = weights_bytes(snapshot, config, dtype)
        return weights + working_margin(weights, device)
    return None


_budget_device = "cpu"  # where the last model was loaded: what available_bytes plans for


def warn(memory: MemoryPlan, model_name: str) -> None:
    """Say on stderr that ``model_name`` streams from disk, and why.

    Args:
        memory: Streaming plan carrying the explanation text.
        model_name: Name or path of the model being loaded.

    Examples:
        >>> mp = getfixture("monkeypatch")
        >>> seen = []
        >>> mp.setattr(click, "echo", lambda msg, err=False: seen.append((msg, err)))
        >>> p = MemoryPlan(stream=True, reason="too large", need_bytes=10, available_bytes=5)
        >>> warn(p, "tiny-lm")
        >>> seen[0][0].startswith("Streaming tiny-lm from disk") and seen[0][1]
        True
    """
    click.echo(
        f"Streaming {model_name} from disk, because {memory.reason}. This is much "
        "slower: every forward pass reads its layers from disk. Pass --memory normal "
        "to load it whole.",
        err=True,
    )


def load_causal_lm(model_name: str, device: str, dtype, revision: str | None, **extra):
    """Load ``model_name`` whole on ``device``, or streamed from disk (see the module doc).

    A streamed model runs on the CPU. Its offloaded layers read the checkpoint files in
    place, so streaming writes no copy of them. A mixture-of-experts checkpoint that
    stores each expert apart is the exception. transformers stacks its experts as it
    loads, and streaming writes the stacks to :func:`offload_dir`.

    Args:
        model_name: Local checkpoint directory or Hugging Face model repository id.
        device: Requested execution device string.
        dtype: Torch dtype or ``"auto"`` passed to ``AutoModelForCausalLM.from_pretrained``.
        revision: Optional Git revision of ``model_name``.
        **extra: Extra keyword arguments forwarded to ``from_pretrained``.

    Returns:
        Loaded causal language model placed on ``device`` or streamed from disk.
    """
    from transformers import AutoModelForCausalLM

    from openinterpretability.harness.runtime.moe import use_openinterpretability_experts

    global _budget_device
    memory = _plan_load(model_name, dtype, revision, device)
    if not memory.stream:
        kwargs = {"dtype": dtype, "revision": revision, **extra}
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).to(device)
        use_openinterpretability_experts(model)
        _budget_device = device
        return model
    warn(memory, model_name)
    resident = stream_device(device)
    if resident != device:
        click.echo(f"Streaming runs on the CPU, not {device}.", err=True)
    empty = _empty_model(model_name, revision)
    device_map = stream_device_map(empty, _layers_path(empty, model_name), resident)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        revision=revision,
        device_map=device_map,
        offload_folder=str(offload_dir()),
        **extra,
    )
    keep_checkpoint_open(model, resident)
    use_openinterpretability_experts(model)  # reads only the routed experts (harness/moe.py)
    _budget_device = resident
    return model


def _plan_load(model_name: str, dtype, revision: str | None, device: str = "cpu") -> MemoryPlan:
    """The streaming decision for loading ``model_name`` at ``dtype`` on ``device``.

    Args:
        model_name: Local checkpoint directory or Hugging Face model repository id.
        dtype: Requested load dtype or ``"auto"``.
        revision: Optional Git revision of ``model_name``.
        device: Requested execution device string.
    """
    mode = requested()
    if mode == "normal":
        return plan(mode, None, None)
    need = _need(model_name, dtype, revision, device)  # None: don't stream unless asked
    on_gpu = torch.device(device).type == "cuda"
    return plan(mode, need, available_bytes(device), "on the GPU" if on_gpu else "RAM and swap")


def working_margin(weights: int, device: str) -> int:
    """The memory that a run holds beyond ``weights`` bytes of weights on ``device``.

    On a CUDA device it is :data:`GPU_MARGIN_PER_WEIGHT` times the weights, but not more
    than :data:`WORKING_MARGIN_BYTES`. On every other device it is
    :data:`WORKING_MARGIN_BYTES`.

    Args:
        weights: Size of the model's weights at the load dtype, in bytes.
        device: Requested execution device string.

    Returns:
        The margin in bytes.

    Examples:
        >>> working_margin(100, "cuda")
        400
    """
    if torch.device(device).type == "cuda":
        return min(WORKING_MARGIN_BYTES, GPU_MARGIN_PER_WEIGHT * weights)
    return WORKING_MARGIN_BYTES


def stream_batch_tokens(
    config,
    dtype: torch.dtype,
    have: int | None,
    floor: int,
    device: str | torch.device | None = None,
) -> int:
    """A streamed scan's batch: tokens whose activations fit in a share of ``have``.

    Uses half of ``have`` on the CPU, and a quarter on CUDA to leave headroom for streamed
    layer weights, padding and allocator fragmentation (#13485). ``device`` defaults to the
    device the last model loaded on. One token of one layer holds about 4 residual-width
    and 3 MLP-width vectors at once (the residual, attention and MLP inputs and outputs).
    The result is between ``floor`` and :data:`STREAM_BATCH_TOKENS_MAX`.

    Args:
        config: Model configuration carrying hidden and MLP widths.
        dtype: Activation tensor dtype used to estimate bytes per token.
        have: Free memory in bytes, or ``None`` when unknown.
        floor: Minimum token count returned even when memory is tight or unknown.
        device: Target execution device, or ``None`` to reuse the last loaded device.

    Returns:
        Token batch size clamped between ``floor`` and :data:`STREAM_BATCH_TOKENS_MAX`.

    Examples:
        >>> from types import SimpleNamespace
        >>> stream_batch_tokens(SimpleNamespace(hidden_size=64), torch.float32, 2**20, floor=32)
        128
        >>> stream_batch_tokens(
        ...     SimpleNamespace(hidden_size=64), torch.float32, 2**20, floor=32, device="cuda"
        ... )
        64
    """
    width = getattr(config, "hidden_size", None) or getattr(config, "n_embd", None)
    inner = getattr(config, "intermediate_size", None) or getattr(config, "n_inner", None)
    if not width or have is None:
        return floor
    per_token = _itemsize(dtype) * (4 * width + 3 * (inner or 4 * width))
    target = torch.device(device if device is not None else _budget_device)
    divisor = CUDA_STREAM_BATCH_DIVISOR if target.type == "cuda" else STREAM_BATCH_DIVISOR
    tokens = have // (divisor * per_token)
    return max(floor, min(STREAM_BATCH_TOKENS_MAX, tokens))


def stream_rows(runner, tokens_per_row: int, default: int, *, logits: bool) -> int:
    """Rows per forward pass: ``default``, or more when ``runner``'s model streams.

    Every streamed pass reads its layers from disk again. So a streamed model runs as
    many rows at once as a quarter of the planned memory holds (:func:`available_bytes`).
    A pass that returns ``logits`` holds them and one log-softmax copy: 1.2 MB a token at
    Qwen2.5's 151,936 tokens. Rows are independent, so only float rounding changes. The
    result is at least ``default`` and at most :data:`STREAM_ROWS_MAX`.

    Args:
        runner: Hook runner holding the loaded model.
        tokens_per_row: Sequence length of one batched prompt row.
        default: Row count used for non-streamed models and as the lower bound.
        logits: Whether the pass keeps full-vocabulary logits and log-probabilities.

    Returns:
        Number of prompt rows to batch per forward pass.

    Examples:
        >>> from types import SimpleNamespace
        >>> stream_rows(SimpleNamespace(model=nn.Linear(2, 2)), 8, default=4, logits=False)
        4
    """
    have = available_bytes()
    if not is_streamed(runner.model) or have is None:
        return default
    have //= _sharing  # passes that run at once share the memory (layer_major)
    config = runner.model.config
    dtype = next(runner.model.parameters()).dtype
    width = getattr(config, "hidden_size", None) or getattr(config, "n_embd", 1)
    inner = getattr(config, "intermediate_size", None) or getattr(config, "n_inner", None)
    per_token = _itemsize(dtype) * (4 * width + 3 * (inner or 4 * width))
    if logits:
        per_token += 2 * 4 * getattr(config, "vocab_size", 0)  # float32 logits and log-probs
    rows = (have // 4) // max(1, per_token * max(1, tokens_per_row))
    return int(max(default, min(STREAM_ROWS_MAX, rows)))


_sharing = 1  # how many passes run at once (openinterpretability.harness.runtime.layer_major)


@contextmanager
def shared_by(passes: int) -> Iterator[None]:
    """Plan each pass's memory as a share of the budget while ``passes`` run at once.

    Args:
        passes: Number of concurrent forward passes sharing the memory budget.

    Yields:
        ``None``. Sets the concurrent-pass divisor for the body of the ``with`` block.

    Examples:
        >>> from openinterpretability.harness.runtime import memory as mem
        >>> with shared_by(4):
        ...     mem._sharing
        4
    """
    global _sharing
    previous, _sharing = _sharing, max(1, passes)
    try:
        yield
    finally:
        _sharing = previous


@contextmanager
def recompute_below(runner, layer: int) -> Iterator[None]:
    """In a streamed model, recompute the layers below ``layer`` in a backward pass.

    Autograd keeps the weights a layer used until the backward pass. So a gradient
    through streamed layers holds all of them at once. Inside this block each layer
    below ``layer`` keeps only its input. The backward pass runs it again, which reads
    its weights from disk again. The values are the same. Take Qwen2.5-1.5B at layer
    11, with frozen weights (``cli._load``). Integrated gradients over 1,024 tokens
    peaked at 1.8 GB with this, and at 4.5 GB without. It took 5.2 s, not 4.2 s.

    ``layer`` itself isn't recomputed, since a hook there may end the forward pass. The
    key-value cache is off, since a recomputed layer would add to it twice. A model that
    isn't streamed is left as it is.

    Args:
        runner: Hook runner holding the model and decoder layer list.
        layer: Target layer index; every layer strictly below it is recomputed.

    Yields:
        ``None``. Wraps lower streamed blocks with activation checkpointing inside the block.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(model=nn.Linear(2, 2), layers=[])
        >>> with recompute_below(runner, 0):
        ...     is_streamed(runner.model)
        False
    """
    if not is_streamed(runner.model):
        yield
        return
    from torch.utils.checkpoint import checkpoint

    config = runner.model.config
    # Turn off the KV cache so recomputed layers do not append duplicate entries.
    use_cache, config.use_cache = getattr(config, "use_cache", None), False
    blocks = list(runner.layers)[:layer]
    forwards = [block.forward for block in blocks]
    for block, forward in zip(blocks, forwards, strict=True):
        block.forward = _recompute_wrapper(forward, checkpoint)
    try:
        yield
    finally:
        for block, forward in zip(blocks, forwards, strict=True):
            block.forward = forward
        config.use_cache = use_cache


def is_streamed(model: nn.Module) -> bool:
    """Whether some of ``model``'s weights stay on disk between passes.

    Args:
        model: Loaded language model to check for meta-device parameters.

    Returns:
        ``True`` when at least one parameter resides on the ``meta`` device, else ``False``.

    Examples:
        >>> is_streamed(nn.Linear(2, 2))
        False
    """
    return any(p.device.type == "meta" for p in model.parameters())
