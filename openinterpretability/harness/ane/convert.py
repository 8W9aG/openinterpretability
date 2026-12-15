"""Convert a :class:`~openinterpretability.harness.ane.forward.ToLayer` to a compiled Core ML model.

This is the only module that imports coremltools, which the project installs only on
Apple-silicon Macs. It imports coremltools when a function runs, so the rest of the
package works without it.
"""

from __future__ import annotations

import collections
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

MIN_MACOS = "macOS15"  # the deployment target: Core ML's fp16 ops for the ANE


def available() -> bool:
    """True if coremltools can be imported.

    Returns:
        True when coremltools is installed in this environment.

    Examples:
        >>> isinstance(available(), bool)
        True
    """
    try:
        import coremltools  # noqa: F401
    except ImportError:
        return False
    return True


def version() -> str | None:
    """The coremltools version, or None if it is not installed.

    Returns:
        Installed coremltools version string, or None when unavailable.

    Examples:
        >>> version() is None or isinstance(version(), str)
        True
    """
    try:
        import coremltools
    except ImportError:
        return None
    return coremltools.__version__


def _spec(name: str, tensor: torch.Tensor):
    """Build a Core ML tensor input specification from an example tensor.

    Args:
        name: Core ML input name for the tensor.
        tensor: Example tensor whose shape and numeric kind set the spec.
    """
    import coremltools as ct

    dtype = np.float16 if tensor.is_floating_point() else np.int32
    return ct.TensorType(name=name, shape=tuple(tensor.shape), dtype=dtype)


def compile_to(net, sample: torch.Tensor, dest: Path) -> None:
    """Trace ``net`` on ``sample``, convert it to fp16, and compile it to ``dest``.

    ``sample`` is token ids ``[rows, seq]`` (the input ``ids``) or the residual stream
    ``[rows, seq, d_model]`` (the input ``resid``, in fp16). The other inputs are
    ``net.extra``, by name (``forward.shape_inputs``). ``dest`` is a ``.mlmodelc``
    directory that does not exist yet.

    Args:
        net: :class:`~openinterpretability.harness.ane.forward.ToLayer` chunk to export.
        sample: Example first input tensor (token ids or residual stream) used for tracing.
        dest: Target ``.mlmodelc`` path for the compiled Core ML bundle.
    """
    import coremltools as ct

    extra = list(net.extra.items())
    with torch.no_grad():
        args = (sample, *(t for _, t in extra))
        traced = torch.jit.trace(net.eval(), args, check_trace=False)
    first = "resid" if sample.is_floating_point() else "ids"
    model = ct.convert(
        traced,
        inputs=[_spec(first, sample), *(_spec(name, t) for name, t in extra)],
        outputs=[ct.TensorType(name="acts")],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=getattr(ct.target, MIN_MACOS),
    )
    # Compile through a temporary .mlpackage so only the final .mlmodelc lands at dest.
    work = Path(tempfile.mkdtemp(prefix="openinterpretability-coreml-"))
    try:
        package = work / "to_layer.mlpackage"
        model.save(str(package))
        ct.utils.compile_model(str(package), str(dest))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def load(path: Path):
    """The compiled model at ``path``, set to run on the CPU and the ANE.

    Args:
        path: Directory path of the compiled ``.mlmodelc`` bundle.

    Returns:
        Loaded Core ML ``CompiledMLModel`` configured for CPU and Neural Engine.
    """
    import coremltools as ct

    return ct.models.CompiledMLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)


# The last input arrays given to each Core ML model. When a model is idle for about half
# a second, Core ML resets its execution stream on a background thread and releases the
# last input. coremltools 9.0 then frees that array without the interpreter's lock, and
# the process ends with a segmentation fault. An array that is still referenced here is
# not freed. Only the latest inputs of each model can be released that way, so a few are
# kept. Token ids are 8 KB a batch, and a chunk's residual input is 6 MB (Qwen2.5-1.5B).
KEEP_INPUTS = 4
_INPUTS: dict[int, collections.deque] = collections.defaultdict(
    lambda: collections.deque(maxlen=KEEP_INPUTS)
)


def feed(extra: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """``extra`` (``forward.shape_inputs``) as the arrays that Core ML takes.

    Args:
        extra: Named shape tensors (mask, positions, or rotary tables) to convert.

    Returns:
        Mapping from input name to float16 or int32 NumPy arrays.

    Examples:
        >>> arrays = feed({"mask": torch.zeros((2, 2)), "positions": torch.arange(2)})
        >>> {k: str(v.dtype) for k, v in arrays.items()}
        {'mask': 'float16', 'positions': 'int32'}
    """
    return {
        name: t.numpy().astype(np.float16 if t.is_floating_point() else np.int32)
        for name, t in extra.items()
    }


def predict(model, inputs: torch.Tensor, extra: dict[str, np.ndarray]) -> torch.Tensor:
    """Run ``model`` on token ids or the residual stream and return fp32 output.

    ``extra`` is the model's other inputs, from :func:`feed`. The output is
    ``[rows, seq, width]``: activations, or the residual stream.

    Args:
        model: Loaded Core ML ``CompiledMLModel`` instance.
        inputs: Token ids ``[rows, seq]`` or residual stream ``[rows, seq, d_model]``.
        extra: Pre-converted auxiliary input arrays keyed by Core ML input name.

    Returns:
        Float32 output tensor with shape ``[rows, seq, width]``.
    """
    if inputs.is_floating_point():
        name, array = "resid", inputs.numpy().astype(np.float16)
    else:
        name, array = "ids", inputs.numpy().astype(np.int32)
    _INPUTS[id(model)].append(array)  # see _INPUTS; extra is kept by its caller
    out = model.predict({name: array, **extra})["acts"]
    return torch.as_tensor(np.asarray(out, dtype=np.float32)).reshape(*inputs.shape[:2], -1)
