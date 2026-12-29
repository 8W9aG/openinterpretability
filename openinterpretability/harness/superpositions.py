"""A superposition as an auditable unit (issue #3215, ``docs/PROTOCOL.md`` §1).

A superposition is a sparse direction over one layer's MLP hidden activations, the input
to the down projection where neurons live. Its strength is the positive part of the unit
direction ŵ: ``max(0, ŵ · a)``. That is one latent of a ``basis`` dictionary at
``mlp_hidden``. So this module builds such a dictionary in memory, and the feature code
scans, measures, ablates and patches it.

A profile whose ``site`` is ``mlp_in_normalized`` gives a direction over the MLP's input
instead (issue #7022). A change of that input reaches the output through the MLP, which is
not linear. So its dictionary has no decoder, and :func:`mlp_change` runs the MLP again.

The dictionary's latent 0 is the superposition. Latents 1 to :data:`NULLS` are null
directions for the causal metrics. Each has as many members as the superposition, on
neurons drawn at random. Its weights are the superposition's magnitudes, in a shuffled
order and with random signs. The draws are seeded by the superposition's id, so a record always
measures against the same nulls.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch
from torch import nn

from openinterpretability.core.profiles import SuperpositionProfile
from openinterpretability.core.schemas import SuperpositionIdentifier
from openinterpretability.harness.dictionaries import Dictionary
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.layout.write_directions import _gain_and_bias
from openinterpretability.harness.units import FeatureUnit

NULLS = 64  # null directions beside the superposition, for the causal metrics


def directions(ident: SuperpositionIdentifier, profile: SuperpositionProfile, width: int):
    """Build ``[width, 1 + NULLS]`` unit direction ŵ followed by seeded null directions.

    Args:
        ident: Superposition identifier whose ``superposition_id`` seeds null draws.
        profile: Superposition profile listing member neuron indices and weights.
        width: Width of the profile's site: the layer's MLP width, or the model's.

    Returns:
        Unit-norm direction matrix of shape ``[width, 1 + NULLS]`` with ŵ in column 0.

    Examples:
        >>> from openinterpretability.core.profiles import SuperpositionMember
        >>> prof = SuperpositionProfile(
        ...     members=[
        ...         SuperpositionMember(neuron_idx=0, weight=3.0),
        ...         SuperpositionMember(neuron_idx=1, weight=4.0),
        ...     ],
        ...     method="svd",
        ...     source="demo",
        ... )
        >>> ident = superposition_identifier("m", 0, prof)
        >>> q = directions(ident, prof, width=4)
        >>> (tuple(q.shape), round(float(q[0, 0]), 2), round(float(q[1, 0]), 2))
        ((4, 65), 0.6, 0.8)
    """
    rng = random.Random(int(ident.superposition_id, 16))
    columns = [[(m.neuron_idx, m.weight) for m in profile.members]]
    magnitudes = [abs(m.weight) for m in profile.members]
    for _ in range(NULLS):
        neurons = rng.sample(range(width), len(magnitudes))
        shuffled = rng.sample(magnitudes, len(magnitudes))
        col = []
        for i in range(len(magnitudes)):
            sign = rng.choice((1, -1))
            signed = shuffled[i] * sign  # pragma: no mutate, equivalent: sign is 1 or -1
            col.append((neurons[i], signed))
        columns.append(col)
    q = torch.zeros(width, len(columns))
    for j, column in enumerate(columns):
        for neuron, weight in column:
            q[neuron, j] = weight
    return q / q.norm(dim=0)


@contextmanager
def _without_hooks(*roots: nn.Module) -> Iterator[None]:
    """Lift the forward hooks of ``roots`` and their submodules, and put them back after.

    A run of the MLP inside an intervention would otherwise call that intervention again.

    Args:
        *roots: The modules to run without hooks.
    """
    tables = {id(t): t for root in roots for m in root.modules()
              for t in (m._forward_hooks, m._forward_pre_hooks)}  # fmt: skip
    kept = [(table, dict(table)) for table in tables.values()]
    for table, _ in kept:
        table.clear()
    try:
        yield
    finally:
        for table, hooks in kept:
            table.update(hooks)


def mlp_change(
    runner: NeuronHookRunner, layer: int, x: torch.Tensor, moved: torch.Tensor
) -> torch.Tensor:
    """Return how the MLP's write changes when its normalised input goes from x to x + moved.

    Both runs skip the model's hooks. The write is what the MLP adds to the residual stream,
    after the post-MLP norm where there is one.

    Args:
        runner: Model runner holding the layer.
        layer: Zero-based transformer layer index.
        x: The MLP's input at ``mlp_in_normalized``, ``[..., d_model]``.
        moved: The change of ``x``, of the same shape.

    Returns:
        The change of the write, in float32.

    Examples:
        >>> from types import SimpleNamespace
        >>> down = nn.Linear(2, 2, bias=False)
        >>> _ = nn.init.eye_(down.weight)
        >>> runner = SimpleNamespace(
        ...     mlp_norm=lambda layer: nn.LayerNorm(2, elementwise_affine=False),
        ...     mlp=lambda layer: nn.Sequential(nn.ReLU(), down),
        ...     mlp_write=lambda layer: down, down_proj=lambda layer: down,
        ... )
        >>> x, moved = torch.tensor([-1.0, 1.0]), torch.tensor([3.0, 0.0])
        >>> mlp_change(runner, 0, x, moved).tolist()  # the ReLU passes 2 of the 3
        [2.0, 0.0]
    """
    norm, mlp, post = runner.mlp_norm(layer), runner.mlp(layer), runner.mlp_write(layer)
    dtype = runner.down_proj(layer).weight.dtype
    with _without_hooks(norm, mlp, post):
        gain, bias = _gain_and_bias(norm, x.shape[-1], x.device)

        def write(value: torch.Tensor) -> torch.Tensor:
            """The MLP's write for the normalised input ``value``.

            Args:
                value: An input at ``mlp_in_normalized``.
            """
            out = mlp((value.float() * gain + bias).to(dtype))
            return (out if post is runner.down_proj(layer) else post(out)).float()

        return write(x + moved) - write(x)


def hidden_change(
    runner: NeuronHookRunner, layer: int, x: torch.Tensor, moved: torch.Tensor
) -> torch.Tensor:
    """Return how the MLP's write changes when hidden activations go from x to x + moved.

    Both runs skip the model's hooks. The write is what the MLP adds to the residual
    stream, after the post-MLP norm.

    Args:
        runner: Model runner holding the layer.
        layer: Zero-based transformer layer index.
        x: The down projection's input at ``mlp_hidden``, ``[..., d_mlp]``.
        moved: The change of ``x``, of the same shape.

    Returns:
        The change of the write, in float32.

    Examples:
        >>> from types import SimpleNamespace
        >>> down = nn.Linear(2, 2, bias=False)
        >>> _ = nn.init.eye_(down.weight)
        >>> post = nn.RMSNorm(2, eps=0.0)
        >>> runner = SimpleNamespace(down_proj=lambda layer: down, mlp_write=lambda layer: post)
        >>> x, moved = torch.tensor([3.0, 4.0]), torch.tensor([0.0, -4.0])
        >>> [round(v, 2) for v in hidden_change(runner, 0, x, moved).tolist()]
        [0.57, -1.13]
    """
    down, post = runner.down_proj(layer), runner.mlp_write(layer)
    dtype = down.weight.dtype
    with _without_hooks(down, post):
        return (post(down((x + moved).to(dtype))) - post(down(x.to(dtype)))).float()


def _input_dictionary(runner: NeuronHookRunner, ident, profile) -> Dictionary:
    """The dictionary of a direction over the MLP's input (:func:`build_dictionary`).

    Its decoder is zero, because the latents write through :func:`mlp_change`.

    Args:
        runner: Model runner holding the layer.
        ident: Superposition identifier specifying the layer and seed ID.
        profile: Superposition profile at the site ``mlp_in_normalized``.
    """
    # Any neuron does: each one writes a vector of the model's width.
    first = runner.neuron_output_direction(ident.layer, 0)  # pragma: no mutate, equivalent: any one
    width = first.shape[0]
    if max(profile.neurons) >= width:
        raise ValueError(f"{ident}: the MLP's input has {width} coordinates")
    q = directions(ident, profile, width).to(runner.device)
    n = q.shape[1]
    return Dictionary(
        w_enc=q,
        b_enc=torch.zeros(n, device=runner.device),
        w_dec=torch.zeros(n, width, device=runner.device),
        b_dec=torch.zeros(width, device=runner.device),
        threshold=None,
        activation="relu",
        subtract_decoder_bias=False,
        through=partial(mlp_change, runner, ident.layer),
    )


def build_dictionary(runner: NeuronHookRunner, ident, profile) -> Dictionary:
    """Build the in-memory ``basis`` dictionary whose latent 0 is the superposition.

    A latent's write is its activation times ``W_down q`` for its direction q. So
    ablating it removes exactly its direction's positive part from the hidden activations.

    Args:
        runner: Model runner providing the layer's MLP width and down-projection rows.
        ident: Superposition identifier specifying the layer and seed ID.
        profile: Superposition profile listing member neuron indices and weights.

    Returns:
        In-memory :class:`Dictionary` whose latent 0 is the superposition direction.

    Raises:
        ValueError: When a member's index reaches or exceeds the width of the profile's site.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.profiles import SuperpositionMember
        >>> prof = SuperpositionProfile(
        ...     members=[
        ...         SuperpositionMember(neuron_idx=0, weight=3.0),
        ...         SuperpositionMember(neuron_idx=1, weight=4.0),
        ...     ],
        ...     method="svd",
        ...     source="demo",
        ... )
        >>> ident = superposition_identifier("m", 0, prof)
        >>> runner = SimpleNamespace(
        ...     device=torch.device("cpu"),
        ...     mlp_width=lambda layer: 2,
        ...     mlp_write_norm=lambda layer: None,
        ...     neuron_write_direction=lambda layer, i: torch.tensor([1.0, float(i)]),
        ... )
        >>> tuple(build_dictionary(runner, ident, prof).w_dec.shape)
        (65, 2)
    """
    if profile.reads_input:
        return _input_dictionary(runner, ident, profile)
    width = runner.mlp_width(ident.layer)
    if max(profile.neurons) >= width:
        raise ValueError(f"{ident}: layer {ident.layer} has {width} neurons")
    q = directions(ident, profile, width)
    used = q.abs().sum(dim=1).nonzero().flatten().tolist()  # neurons some direction reads
    out = torch.stack([runner.neuron_write_direction(ident.layer, i).float().cpu() for i in used])
    w_dec = q[used].T @ out  # [n, d_model]
    device = runner.device
    through = (
        partial(hidden_change, runner, ident.layer)
        if runner.mlp_write_norm(ident.layer) is not None
        else None
    )
    return Dictionary(
        w_enc=q.to(device),
        b_enc=torch.zeros(q.shape[1], device=device),
        w_dec=w_dec.to(device),
        b_dec=torch.zeros(w_dec.shape[1], device=device),
        threshold=None,
        activation="relu",
        subtract_decoder_bias=False,
        through=through,
    )


@dataclass(frozen=True)
class SuperpositionUnit(FeatureUnit):
    """A superposition as an auditable unit: latent 0 of its in-memory dictionary.

    It is a :class:`~openinterpretability.harness.units.FeatureUnit`, so every measurement that
    reads a feature reads it the same way. ``profile`` is its
    :class:`~openinterpretability.core.profiles.SuperpositionProfile`.
    """

    _cache: dict[Any, Dictionary] = field(default_factory=dict, compare=False, repr=False)

    def dictionary(self, runner: NeuronHookRunner) -> Dictionary:
        """Return the superposition's dictionary, built once per runner.

        Args:
            runner: Model runner used to build and cache the in-memory dictionary.

        Returns:
            Cached in-memory :class:`Dictionary` for ``runner``.

        Examples:
            >>> from types import SimpleNamespace
            >>> from openinterpretability.core.profiles import SuperpositionMember
            >>> prof = SuperpositionProfile(
            ...     members=[
            ...         SuperpositionMember(neuron_idx=0, weight=3.0),
            ...         SuperpositionMember(neuron_idx=1, weight=4.0),
            ...     ],
            ...     method="svd",
            ...     source="demo",
            ... )
            >>> ident = superposition_identifier("m", 0, prof)
            >>> runner = SimpleNamespace(
            ...     device=torch.device("cpu"),
            ...     mlp_width=lambda layer: 2,
            ...     mlp_write_norm=lambda layer: None,
            ...     neuron_write_direction=lambda layer, i: torch.tensor([1.0, float(i)]),
            ... )
            >>> unit = SuperpositionUnit(ident, prof)
            >>> unit.dictionary(runner) is unit.dictionary(runner)
            True
        """
        key = id(runner)
        if key not in self._cache:
            self._cache[key] = build_dictionary(runner, self.ident, self.profile)
        return self._cache[key]


def scan_superposition(runner: NeuronHookRunner, texts, ident, profile, **options):
    """Scan a superposition as a latent, returning ``profile`` as the scan's profile.

    Args:
        runner: Model runner holding the model and tokenizer.
        texts: Corpus documents to scan.
        ident: Superposition identifier specifying the layer and ID.
        profile: Superposition profile defining members and input site.
        **options: Extra keyword arguments forwarded to :func:`scan_latent`.

    Returns:
        Scan result from :func:`scan_latent` with ``profile`` attached.
    """
    from openinterpretability.harness.features import scan_latent

    dictionary = SuperpositionUnit(ident, profile).dictionary(runner)
    return scan_latent(
        runner, texts, ident, dictionary, profile.input_site, lambda **_: profile, **options
    )


def superposition_identifier(model_name: str, layer: int, profile) -> SuperpositionIdentifier:
    """Return the identifier of the superposition that ``profile`` defines on ``layer``.

    Args:
        model_name: Canonical model identifier.
        layer: Zero-based transformer layer index.
        profile: Superposition profile whose member weights determine the ID hash.

    Returns:
        :class:`SuperpositionIdentifier` hashed from ``profile.members``.

    Examples:
        >>> from openinterpretability.core.profiles import SuperpositionMember
        >>> prof = SuperpositionProfile(
        ...     members=[
        ...         SuperpositionMember(neuron_idx=0, weight=1.0),
        ...         SuperpositionMember(neuron_idx=1, weight=-1.0),
        ...     ],
        ...     method="svd",
        ...     source="demo",
        ... )
        >>> superposition_identifier("m", 2, prof).superposition_id
        'fe0ba2567bdb'
    """
    from openinterpretability.core.profiles import superposition_id

    sid = superposition_id(profile.members, profile.site)
    return SuperpositionIdentifier(model_name=model_name, layer=layer, superposition_id=sid)


def superposition_write(runner: NeuronHookRunner, ident, profile) -> torch.Tensor:
    """Return the residual-stream direction that the superposition writes: ``W_down ŵ``.

    A direction over the MLP's input has none (``profile.reads_input``).

    Args:
        runner: Model runner providing the layer's down-projection weights.
        ident: Superposition identifier specifying the layer and ID.
        profile: Superposition profile listing member neuron indices and weights.

    Returns:
        Residual-stream write vector ``W_down ŵ`` of shape ``[d_model]``.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.profiles import SuperpositionMember
        >>> prof = SuperpositionProfile(
        ...     members=[
        ...         SuperpositionMember(neuron_idx=0, weight=3.0),
        ...         SuperpositionMember(neuron_idx=1, weight=4.0),
        ...     ],
        ...     method="svd",
        ...     source="demo",
        ... )
        >>> ident = superposition_identifier("m", 0, prof)
        >>> runner = SimpleNamespace(
        ...     device=torch.device("cpu"),
        ...     mlp_width=lambda layer: 2,
        ...     mlp_write_norm=lambda layer: None,
        ...     neuron_write_direction=lambda layer, i: torch.eye(2)[i],
        ... )
        >>> [round(v, 2) for v in superposition_write(runner, ident, prof).tolist()]
        [0.6, 0.8]
    """
    return SuperpositionUnit(ident, profile).dictionary(runner).w_dec[0]
