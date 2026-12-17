"""The two sides of a comparison, and the matched random changes of the noise floor (#5230).

A *side* is a runner in one state: the base model, the changed model, or a floor. The
report reads both sides of one comparison batch by batch, so a patch can be applied and
removed on the same runner between them.

- :class:`Plain` is a runner as it is: the base model, or another model of a pair.
- :class:`Patched` is a runner with a patch chain applied (#5229).
- :func:`random_patch` replaces every tensor in a patch's ops with Gaussian noise of the
  same shape and norm. It is the matched random change of a patch.
- :class:`Perturbed` adds Gaussian noise to each weight of the base. The noise is as large
  as that weight's change in the other model of the pair. The weights are restored
  afterwards. It is the matched random change of a model pair.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

import torch

SEED = 5230  # the random changes' seed, so a floor can be run again


class Plain:
    """A runner as it is.

    Args:
        runner: The model runner to expose without any patch or weight change.
        name: Label for this side in progress messages and cache keys.
    """

    def __init__(self, runner, name: str):
        self.runner, self.name = runner, name

    @contextmanager
    def entered(self):
        """The runner, unchanged.

        Yields:
            The unmodified model runner.

        Examples:
            >>> with Plain("runner", "base").entered() as runner:
            ...     runner
            'runner'
        """
        yield self.runner


class Patched:
    """A runner with ``ops`` applied (``patches.history.replay``).

    Args:
        runner: The model runner to patch on entry.
        ops: Replayed ``(ref, op)`` pairs that make up the patch chain.
        name: Label for this side in progress messages and cache keys.
        root: Optional tensor store root for loading tensors that ``ops`` reference.
    """

    def __init__(self, runner, ops: Sequence, name: str, root: Path | None = None):
        self.runner, self.ops, self.name, self.root = runner, list(ops), name, root

    def forced_open(self) -> Patched:
        """This patch with every gate forced open: the worst case, read without a forward.

        Returns:
            A copy of this :class:`Patched` side with ``force="open"`` on every gate op.

        Examples:
            >>> from openinterpretability.patches.schema import Op
            >>> gate = Op(op_id="g", type="gate",
            ...           params={"function": {"kind": "token_match", "tokens": [5]}})
            >>> side = Patched("runner", [("p:g", gate)], "patch")
            >>> side.forced_open().ops[0][1].params["force"]
            'open'
        """
        ops = [(ref, op.model_copy(update={"params": {**op.params, "force": "open"}})
                if op.type == "gate" else op) for ref, op in self.ops]  # fmt: skip
        return Patched(self.runner, ops, self.name, self.root)

    @property
    def gated(self) -> bool:
        """Whether any op of the patch is gated.

        Examples:
            >>> from openinterpretability.patches.schema import Op
            >>> op = Op(op_id="s", type="scale", targets=["blocks.0.mlp.W_in"],
            ...         gate="g", params={"factor": 1.0})
            >>> Patched("runner", [("p:s", op)], "patch").gated
            True
        """
        return any(op.gate for _, op in self.ops)

    @contextmanager
    def entered(self, observe: list | None = None):
        """The runner with the patch applied, which comes off again afterwards.

        Args:
            observe: Optional list that receives each forward pass's gate outputs.

        Yields:
            The model runner while the patch hooks stay active.
        """
        from openinterpretability.patches.apply import applied

        with applied(self.runner.model, self.ops, root=self.root, observe=observe):
            yield self.runner


def _noise_like(tensor: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Gaussian noise with the shape and the Frobenius norm of ``tensor``.

    Args:
        tensor: The tensor whose shape and Frobenius norm the noise matches.
        generator: Random number generator that makes the noise draw repeatable.
    """
    noise = torch.randn(tensor.shape, generator=generator, dtype=torch.float32)
    norm = float(noise.norm())
    return noise * (float(tensor.float().norm()) / norm) if norm > 0 else noise


def _randomised(value, generator: torch.Generator, root: Path):
    """A parameter tree with each tensor replaced by noise of its shape and norm.

    Args:
        value: A tensor ref, nested parameter dict, or plain scalar to walk.
        generator: Random number generator shared across all tensors in the patch.
        root: Tensor store directory where the generated noise tensors are written.
    """
    from openinterpretability.patches.tensors import is_tensor_ref, load, put_tensor

    if is_tensor_ref(value):
        return put_tensor(_noise_like(load(value), generator), root)
    if isinstance(value, dict):
        return {k: _randomised(v, generator, root) for k, v in value.items()}
    return value


def _kept(value, root: Path):
    """A parameter tree unchanged, with each tensor it stores copied into ``root``.

    The random patch reads every tensor from ``root``. A gate keeps its own tensors, such as
    a linear probe's weights, so they must be in ``root`` too (#5220).

    Args:
        value: A tensor ref, nested parameter dict or list, or plain scalar to walk.
        root: Tensor store directory that the random patch reads.

    Returns:
        ``value`` itself.
    """
    from openinterpretability.patches.tensors import KEY, get_bytes, is_tensor_ref, put_bytes

    if is_tensor_ref(value):
        put_bytes(get_bytes(value[KEY]), root)
    elif isinstance(value, dict):
        for v in value.values():
            _kept(v, root)
    elif isinstance(value, list):
        for v in value:
            _kept(v, root)
    return value


def random_patch(ops: Sequence, root: Path) -> tuple[list, Path]:
    """``ops`` with every stored tensor replaced by noise of the same shape and norm.

    Gates keep their parameters, so the noise acts where the patch would. A gate's stored
    tensors are copied into ``root``, which the random patch reads (#5220). Return the ops
    and the store that holds the noise, ``root``, which the caller removes (#7550).

    Args:
        ops: Replayed ``(ref, op)`` pairs whose non-gate tensor parameters are randomised.
        root: Directory where the matched random noise tensors are stored.

    Returns:
        Pair of randomised ``(ref, op)`` pairs and ``root`` as a :class:`~pathlib.Path`.

    Examples:
        >>> import tempfile
        >>> from openinterpretability.patches.schema import Op
        >>> gate = Op(op_id="g", type="gate",
        ...           params={"function": {"kind": "token_match", "tokens": [5]}})
        >>> with tempfile.TemporaryDirectory() as d:
        ...     noisy, store = random_patch([("p:g", gate)], Path(d))
        ...     noisy[0][1].params["function"]["tokens"], store == Path(d)
        ([5], True)
    """
    root = Path(root)
    generator = torch.Generator().manual_seed(SEED)
    out = []
    for ref, op in ops:
        gate = op.type == "gate"
        params = _kept(op.params, root) if gate else _randomised(op.params, generator, root)
        out.append((ref, op.model_copy(update={"params": params})))
    return out, root


class Perturbed:
    """The base runner with each weight moved by noise as large as its change in ``other``.

    Args:
        runner: The base model runner whose weights are perturbed in place and restored.
        other: The changed model runner that sets each parameter's noise norm.
        name: Label for this side in progress messages and cache keys.
    """

    def __init__(self, runner, other, name: str):
        self.runner, self.other, self.name = runner, other, name
        self._noise: dict[str, torch.Tensor] | None = None
        self._saved: dict[str, torch.Tensor] = {}

    def _prepare(self) -> None:
        """Draw the noise and copy the weights once, on first use.

        The report enters this side once per batch and once per layer. Drawing the noise
        for every weight each time took most of a run (#5230).
        """
        generator = torch.Generator().manual_seed(SEED)
        theirs = dict(self.other.model.named_parameters())
        self._noise = {}
        for name, weight in self.runner.model.named_parameters():
            change = theirs[name].detach().float().cpu() - weight.detach().float().cpu()
            self._saved[name] = weight.detach().cpu().clone()
            self._noise[name] = _noise_like(change, generator).to(weight.dtype)

    @contextmanager
    def entered(self):
        """The perturbed runner; each weight is restored from its copy afterwards.

        Yields:
            The base runner with matched Gaussian noise added to its weights.

        Examples:
            >>> from types import SimpleNamespace
            >>> base = SimpleNamespace(model=torch.nn.Linear(2, 2, bias=False))
            >>> other = SimpleNamespace(model=torch.nn.Linear(2, 2, bias=False))
            >>> _ = torch.nn.init.ones_(base.model.weight)
            >>> _ = torch.nn.init.constant_(other.model.weight, 2.0)
            >>> side = Perturbed(base, other, "random")
            >>> with side.entered() as runner:
            ...     changed = not torch.equal(runner.model.weight, torch.ones(2, 2))
            >>> changed, torch.equal(base.model.weight, torch.ones(2, 2))
            (True, True)
        """
        if self._noise is None:
            self._prepare()
        with torch.no_grad():
            for name, weight in self.runner.model.named_parameters():
                weight.add_(self._noise[name].to(weight.device))
        try:
            yield self.runner
        finally:
            with torch.no_grad():
                for name, weight in self.runner.model.named_parameters():
                    weight.copy_(self._saved[name].to(weight.device))
