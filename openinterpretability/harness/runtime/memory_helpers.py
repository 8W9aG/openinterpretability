"""Checkpoint sizing, device-map, and offloading helpers for :mod:`memory`."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import nn

MemoryMode = Literal["auto", "normal", "stream"]


@dataclass(frozen=True)
class MemoryPlan:
    """Whether to stream a model, and the numbers that decided it."""

    stream: bool
    need_bytes: int | None  # weights at the chosen dtype, plus the working margin
    available_bytes: int | None  # free RAM plus free swap, or free GPU memory
    reason: str


def checkpoint_bytes(snapshot: Path) -> int:
    """Total size of the safetensors (else PyTorch) weight files in a model snapshot.

    Args:
        snapshot: Local directory containing the downloaded checkpoint files.

    Returns:
        Combined byte size of the checkpoint weight files in ``snapshot``.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> with tempfile.TemporaryDirectory() as d:
        ...     _ = (Path(d) / "model.safetensors").write_bytes(b"abcd")
        ...     checkpoint_bytes(Path(d))
        4
    """
    files = list(snapshot.glob("*.safetensors")) or list(snapshot.glob("*.bin"))
    return sum(f.stat().st_size for f in files)


def weights_bytes(snapshot: Path, config, dtype: torch.dtype | str) -> int:
    """The weights' size in memory at ``dtype``: the checkpoint scaled from its own dtype.

    Args:
        snapshot: Local directory containing the checkpoint weight files.
        config: Model configuration carrying ``torch_dtype`` or ``dtype``.
        dtype: Target load dtype, or ``"auto"`` to keep the stored checkpoint dtype.

    Returns:
        Estimated byte size of the model weights when loaded at ``dtype``.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from types import SimpleNamespace
        >>> with tempfile.TemporaryDirectory() as d:
        ...     _ = (Path(d) / "model.safetensors").write_bytes(b"0" * 10)
        ...     weights_bytes(Path(d), SimpleNamespace(dtype="float16"), torch.float32)
        20
    """
    stored = getattr(config, "torch_dtype", None) or getattr(config, "dtype", None)
    size = checkpoint_bytes(snapshot)
    if dtype == "auto" or stored is None:
        return size
    stored = getattr(torch, stored) if isinstance(stored, str) else stored
    return size * _itemsize(dtype) // _itemsize(stored)


def plan(
    mode: MemoryMode, need: int | None, have: int | None, where: str = "RAM and swap"
) -> MemoryPlan:
    """Decide whether to stream: always for ``stream``, never for ``normal``.

    For ``auto``, stream only when ``need`` is known to exceed ``have``, the free
    memory ``where`` names.

    Args:
        mode: Requested memory mode (``"auto"``, ``"normal"``, or ``"stream"``).
        need: Estimated bytes needed for weights plus margin, or ``None`` if unknown.
        have: Free bytes available on the target device, or ``None`` if unknown.
        where: Short label describing the memory pool reported in ``reason``.

    Returns:
        A :class:`MemoryPlan` recording the streaming choice and explanation.

    Examples:
        >>> plan("auto", 100, 200).stream
        False
        >>> plan("stream", 100, 200).stream
        True
    """
    if mode == "stream":
        return MemoryPlan(True, need, have, "--memory stream")
    if mode == "normal" or need is None or have is None:
        return MemoryPlan(False, need, have, f"--memory {mode}")
    if need <= have:
        return MemoryPlan(False, need, have, "the model fits")
    reason = f"it needs about {_gb(need)} and {_gb(have)} is free ({where})"
    return MemoryPlan(True, need, have, reason)


def stream_device(device: str) -> str:
    """Where a streamed model runs: ``device`` if it is CUDA, else the CPU.

    On CUDA the embeddings, the final norm and the head stay on the GPU. Each layer is
    read from disk and copied to the GPU when a pass reaches it. ``from_pretrained``
    with a device map on MPS ends in a segmentation fault (transformers 5.20), so MPS
    streams on the CPU.

    Args:
        device: Requested execution device string.

    Returns:
        ``device`` for CUDA targets, or ``"cpu"`` for every other device type.

    Examples:
        >>> stream_device("cpu")
        'cpu'
        >>> stream_device("cuda:0")
        'cuda:0'
    """
    return device if torch.device(device).type == "cuda" else "cpu"


class OpenCheckpoint(Mapping):
    """``accelerate``'s offloaded weights, read from safetensors files that stay open.

    ``accelerate`` opens the checkpoint file again for each tensor it reads. On
    Qwen2.5-0.5B that took about 19 ms a tensor, and a pass reads 288 tensors. So it was
    5.6 s of a 5.9 s pass over 16 tokens. With each file opened once, the pass took
    0.18 s, and 0.14 s whole. The tensors read are the same. An open file is
    memory-mapped. The pages it reads are in the file cache, which the system can free.
    They are not the process's own memory.

    Args:
        loader: ``accelerate`` offloaded weights loader backed by checkpoint files.
        device: Execution device where read tensors are moved.
    """

    def __init__(self, loader, device: str = "cpu") -> None:
        self.loader = loader  # accelerate's OffloadedWeightsLoader
        self.files: dict[str, object] = {}
        self.device = torch.device(device)  # where the layers run: tensors are sent there

    def _locate(self, key: str) -> tuple[object, str, dict] | None:
        """Open the safetensors file for ``key`` if offloaded, else return ``None``.

        Args:
            key: Weight key to locate in ``self.loader``.

        Returns:
            ``(handle, weight_name, info)`` for an offloaded tensor, or ``None``.
        """
        info = self.loader.index.get(key)
        if key in self.loader.state_dict or not info or not info.get("safetensors_file"):
            return None
        path = info["safetensors_file"]
        if path not in self.files:
            from safetensors import safe_open

            self.files[path] = safe_open(path, framework="pt", device="cpu")
        return self.files[path], info.get("weight_name", key), info

    def __getitem__(self, key: str) -> torch.Tensor:
        """Read tensor ``key`` from an open safetensors handle or the fallback loader.

        Args:
            key: Weight name to retrieve.

        Returns:
            The loaded tensor on ``self.device`` at its configured dtype.
        """
        found = self._locate(key)
        if found is None:
            return self.loader[key]
        handle, name, info = found
        return self._sent(handle.get_tensor(name), info)

    def slice(self, key: str, index: int) -> torch.Tensor:
        """Row ``index`` of the stacked tensor ``key``, read without reading the rest.

        A mixture-of-experts layer stacks its experts in one tensor. A pass reads only
        the experts its tokens are routed to (:mod:`openinterpretability.harness.runtime.moe`).

        Args:
            key: Stacked parameter name in the checkpoint.
            index: First-dimension slice index to read.

        Returns:
            The sliced tensor row on ``self.device`` at its configured dtype.

        Examples:
            >>> class _Stub(dict):
            ...     index: dict = {}
            ...     state_dict: dict = {}
            >>> ckpt = OpenCheckpoint(_Stub(w=torch.arange(6).reshape(2, 3)))
            >>> ckpt.slice("w", 1).tolist()
            [3, 4, 5]
        """
        found = self._locate(key)
        if found is None:
            return self.loader[key][index]
        handle, name, info = found
        return self._sent(handle.get_slice(name)[index], info)

    def _sent(self, tensor: torch.Tensor, info: dict) -> torch.Tensor:
        """``tensor`` on the layers' device, then at its dtype.

        On a GPU it is sent in the checkpoint's dtype and converted there. Take a float32
        run of Qwen2.5-0.5B, whose checkpoint is bfloat16. A streamed pass then took 0.66 s
        on an RTX 4070 Ti, against 2.8 s converted on the CPU first.

        Args:
            tensor: Raw tensor read from disk.
            info: Index entry that may name the target ``"dtype"``.
        """
        tensor = tensor.to(self.device)
        return tensor.to(getattr(torch, info["dtype"])) if "dtype" in info else tensor

    def close(self) -> None:
        """Drop every cached safetensors handle so memory maps release at once.

        Examples:
            >>> class _Stub(dict):
            ...     index: dict = {}
            ...     state_dict: dict = {}
            >>> ckpt = OpenCheckpoint(_Stub())
            >>> ckpt.files["a.safetensors"] = object()
            >>> ckpt.close()
            >>> ckpt.files
            {}
        """
        self.files.clear()

    def __iter__(self) -> Iterator[str]:
        return iter(self.loader)

    def __len__(self) -> int:
        return len(self.loader)


def keep_checkpoint_open(model: nn.Module, device: str = "cpu") -> None:
    """Make every streamed module of ``model`` read through one :class:`OpenCheckpoint`.

    ``device`` is where the layers run (:func:`stream_device`).

    Args:
        model: Model loaded with ``accelerate`` disk offloading.
        device: Execution device passed to each :class:`OpenCheckpoint`.

    Examples:
        >>> keep_checkpoint_open(nn.Linear(2, 2))
    """
    from accelerate.utils import PrefixedDataset

    opened: dict[int, OpenCheckpoint] = {}
    for module in model.modules():
        weights = getattr(getattr(module, "_hf_hook", None), "weights_map", None)
        if isinstance(weights, PrefixedDataset) and hasattr(weights.dataset, "index"):
            key = id(weights.dataset)
            weights.dataset = opened.setdefault(key, OpenCheckpoint(weights.dataset, device))


def close_checkpoint(model: nn.Module) -> int:
    """Close every :class:`OpenCheckpoint` attached to ``model`` and return how many.

    Args:
        model: Model that may carry streamed ``accelerate`` hooks.

    Returns:
        Number of distinct :class:`OpenCheckpoint` instances closed.

    Examples:
        >>> close_checkpoint(nn.Linear(2, 2))
        0
    """
    closed: set[int] = set()
    for module in model.modules():
        weights = getattr(getattr(module, "_hf_hook", None), "weights_map", None)
        dataset = getattr(weights, "dataset", None)
        if isinstance(dataset, OpenCheckpoint) and id(dataset) not in closed:
            dataset.close()
            closed.add(id(dataset))
    return len(closed)


def offload_dir() -> Path:
    """Where ``accelerate`` may write weights it can't read in place (a ``.bin`` checkpoint).

    ``$XDG_CACHE_HOME/openinterpretability/offload``, else
    ``~/.cache/openinterpretability/offload``. It stays empty for a safetensors checkpoint.

    Returns:
        Path to the offload cache directory.

    Examples:
        >>> offload_dir().name
        'offload'
    """
    from openinterpretability.core.legacy_names import cache_base

    return cache_base() / "offload"


def _snapshot(model_name: str, revision: str | None) -> Path:
    """The local folder that holds ``model_name``'s weights, downloading them if needed.

    Args:
        model_name: Local checkpoint directory or Hugging Face model repository id.
        revision: Optional Git revision passed to ``snapshot_download``.
    """
    if Path(model_name).is_dir():
        return Path(model_name)
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.safetensors"]
    return Path(snapshot_download(model_name, revision=revision, allow_patterns=patterns))


def _empty_model(model_name: str, revision: str | None) -> nn.Module:
    """``model_name``'s architecture with every weight on the meta device (no memory).

    Args:
        model_name: Local checkpoint directory or Hugging Face model repository id.
        revision: Optional Git revision passed to ``AutoConfig.from_pretrained``.
    """
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_name, revision=revision)
    with init_empty_weights():
        return AutoModelForCausalLM.from_config(config)


def _layers_path(model: nn.Module, model_name: str) -> str:
    """The dotted path of ``model``'s decoder layers.

    Args:
        model: Model architecture to inspect for a non-empty decoder ``ModuleList``.
        model_name: Model name reported in the error when no layer path matches.
    """
    from openinterpretability.harness.hooks import LAYER_PATHS, _try_path

    for path in LAYER_PATHS:
        layers = _try_path(model, path)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return path
    from openinterpretability.core.exceptions import ArchitectureNotSupportedError

    raise ArchitectureNotSupportedError(f"no decoder layers found on {model_name}")


def stream_device_map(model: nn.Module, layers_path: str, resident: str = "cpu") -> dict[str, str]:
    """An ``accelerate`` device map with each decoder layer on disk, the rest on ``resident``.

    ``model`` may be on the meta device. ``layers_path`` names its decoder layers.
    ``accelerate`` runs the layers on the first device in the map that isn't the CPU or
    the disk. So they run on the GPU when ``resident`` is one.

    Args:
        model: Model (meta or real) whose top-level modules are mapped to devices.
        layers_path: Dotted attribute path to the decoder layer ``ModuleList``.
        resident: Device holding non-layer modules (embeddings, norm, head).

    Returns:
        Mapping from module paths to ``"disk"`` or ``resident``.

    Examples:
        >>> m = nn.Module()
        >>> m.embed = nn.Linear(2, 2)
        >>> m.layers = nn.ModuleList([nn.Linear(2, 2)])
        >>> stream_device_map(m, "layers")
        {'embed': 'cpu', 'layers.0': 'disk'}
    """
    device_map: dict[str, str] = {}

    def assign(module: nn.Module, prefix: str) -> None:
        """Walk child modules and map decoder layers to disk and others to ``resident``.

        Args:
            module: Current module whose direct children are visited.
            prefix: Dotted path prefix of ``module``, ending with a dot when non-empty.
        """
        for name, child in module.named_children():
            path = f"{prefix}{name}"
            if path == layers_path:
                device_map.update({f"{path}.{i}": "disk" for i in range(len(child))})
            elif layers_path.startswith(path + "."):
                # Recurse only down the container holding layers_path so siblings stay resident.
                assign(child, path + ".")
            else:
                device_map[path] = resident

    assign(model, "")
    return device_map


def loaded(module: nn.Module) -> AbstractContextManager:
    """A context in which ``module``'s own weights are real tensors, also when streamed.

    A streamed module keeps its weights on the meta device between passes. Read them
    inside this context, and copy what must outlive it. Child modules are not loaded.

    Args:
        module: Module whose direct parameters must be resident inside the context.

    Returns:
        Context manager that aligns ``module``'s parameters when offloaded, else a no-op.

    Examples:
        >>> layer = nn.Linear(2, 2)
        >>> with loaded(layer):
        ...     layer.weight.device.type
        'cpu'
    """
    if getattr(module, "_hf_hook", None) is None:
        return nullcontext()
    from accelerate.utils import align_module_device

    return align_module_device(module)


def _recompute_wrapper(forward: Callable, checkpoint_fn: Callable) -> Callable:
    """Wrap a decoder block's ``forward`` so grad-enabled passes run under ``checkpoint_fn``.

    Args:
        forward: Original decoder block forward method.
        checkpoint_fn: Activation checkpoint function (``torch.utils.checkpoint.checkpoint``).
    """

    def run(*args, **kwargs):
        """Run ``forward`` directly without grad, or through ``checkpoint_fn`` with grad.

        Args:
            *args: Positional arguments forwarded to the decoder block.
            **kwargs: Keyword arguments forwarded to the decoder block.
        """
        if not torch.is_grad_enabled():
            return forward(*args, **kwargs)
        return checkpoint_fn(forward, *args, use_reentrant=False, **kwargs)

    return run


def _itemsize(dtype: torch.dtype | str) -> int:
    """Return the byte size of one element of ``dtype``.

    Args:
        dtype: PyTorch dtype object or its attribute name on ``torch``.
    """
    dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    return torch.empty((), dtype=dtype).element_size()


def _gb(n: int) -> str:
    """Format byte count ``n`` in gibibytes to one decimal place.

    Args:
        n: Byte count to format.
    """
    return f"{n / 2**30:.1f} GB"


def total_bytes(device: str) -> int | None:
    """All the memory of ``device``, or ``None`` when it can't be read.

    On a CUDA device that is the GPU's memory. Elsewhere it is RAM plus swap, to match
    ``memory.available_bytes``.

    Args:
        device: Target execution device string.

    Returns:
        Total memory in bytes, or ``None`` when it can't be read.

    Examples:
        >>> import psutil
        >>> mp = getfixture("monkeypatch")
        >>> mp.setattr(psutil, "virtual_memory", lambda: type("M", (), {"total": 8}))
        >>> mp.setattr(psutil, "swap_memory", lambda: type("S", (), {"total": 2}))
        >>> total_bytes("cpu")
        10
    """
    try:
        if torch.device(device).type == "cuda":
            return int(torch.cuda.mem_get_info(device)[1])
        import psutil

        return int(psutil.virtual_memory().total + psutil.swap_memory().total)
    except Exception:  # psutil missing, an unsupported platform, or no CUDA
        return None
