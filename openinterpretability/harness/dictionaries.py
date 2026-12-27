"""Published sparse dictionaries (transcoders, SAEs) whose latents can be audited.

This is the learned-basis baseline for the native-neuron premise. Audit randomly chosen
latents of a dictionary trained on the same layers, under the same protocol. Then compare
the share VERIFIED with native neurons' (Dunefsky et al., 2024, arXiv:2406.11944; Paulo
et al., 2025, arXiv:2501.18823).

A preset (:data:`DICTIONARIES`) names a dictionary family: where its per-layer weights
live and how to read them. A submission pins the exact file in its
:class:`~openinterpretability.core.schemas.DictionaryProfile`. A later measurement reads only
that, so changing a preset never changes an old record.

Weights are one safetensors or NumPy ``.npz`` file per layer. The arrays are ``W_enc``
``[d_in, n]``, ``b_enc`` ``[n]``, ``W_dec`` ``[n, d_out]`` and ``b_dec`` ``[d_out]``.
JumpReLU also has ``threshold`` ``[n]``. Matrices stored the other way round are
transposed on load. An OpenMOSS ``lm_sae`` checkpoint (``encoder.weight`` …, with
``hyperparams.json`` beside its ``checkpoints/`` directory, as Llama Scope ships) is
converted on load; see :func:`_from_lm_sae`. A skip transcoder also has ``W_skip``
``[d_out, d_in]``. This is a linear map from its input that it adds to its
reconstruction (circuit-tracer's convention). A latent's write doesn't include it.

A Stochastic Parameter Decomposition (``activation="causal_importance"``, from
``scripts/train_spd.py``) also has a causal-importance gate. A latent's activation is
``relu(g · pre)``, with ``g`` the gate's output clamped to [0, 1]. The gate is one of:

* one small GELU MLP per latent, reading only that latent's ``pre``: ``ci_w1``, ``ci_b1``,
  ``ci_w2`` ``[n, d_gate]`` and ``ci_b2`` ``[n]`` (see :func:`gate_logits`);
* one GELU MLP per layer, reading the whole input x: ``ci_in_w`` ``[d_in, d_gate]``,
  ``ci_in_b`` ``[d_gate]``, ``ci_out_w`` ``[d_gate, n]`` and ``ci_out_b`` ``[n]`` (see
  :func:`layer_gate_logits`).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from openinterpretability.core.profiles import output_site_of
from openinterpretability.core.schemas import DictionaryProfile
from openinterpretability.harness.dictionary_presets import (  # noqa: F401 - re-exported
    DICTIONARIES,
    LOCAL_REVISION,
    DictionarySpec,
    dictionary_spec,
)


def gate_logits(
    pre: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor
) -> torch.Tensor:
    """Return each latent's causal importance before clamping to ``[0, 1]``.

    Each latent's gate reads only that latent's ``pre``.

    Args:
        pre: Pre-activations ``[..., k]``, or ``[...]`` for one latent.
        w1: First-layer gate weights ``[k, d_gate]`` or ``[d_gate]``.
        b1: First-layer gate biases ``[k, d_gate]`` or ``[d_gate]``.
        w2: Second-layer gate weights ``[k, d_gate]`` or ``[d_gate]``.
        b2: Second-layer gate biases ``[k]`` or scalar for one latent.

    Returns:
        Unclamped causal-importance logits matching the shape of ``pre``.

    Examples:
        >>> z, o = torch.zeros(1, 2), torch.ones(1, 2)
        >>> gate_logits(torch.tensor([0.0]), o, z, o, torch.tensor([0.5])).tolist()
        [0.5]
    """
    return (torch.nn.functional.gelu(pre.unsqueeze(-1) * w1 + b1) * w2).sum(-1) + b2


def layer_gate_logits(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
) -> torch.Tensor:
    """Return every latent's unclamped causal importance from the whole input ``x``.

    Args:
        x: Layer input activations ``[..., d_in]``.
        w_in: Gate input projection weights ``[d_in, d_gate]``.
        b_in: Gate hidden biases ``[d_gate]``.
        w_out: Gate output projection weights ``[d_gate, k]`` for ``k`` latents.
        b_out: Gate output biases ``[k]`` for ``k`` latents.

    Returns:
        Unclamped causal-importance logits of shape ``[..., k]``.

    Examples:
        >>> out = layer_gate_logits(
        ...     torch.zeros(1, 2), torch.ones(2, 1), torch.zeros(1),
        ...     torch.ones(1, 2), torch.tensor([0.25, 0.75]),
        ... )
        >>> out.tolist()
        [[0.25, 0.75]]
    """
    return torch.nn.functional.gelu(x @ w_in + b_in) @ w_out + b_out


@dataclass(frozen=True)
class Dictionary:
    """One layer's dictionary, in float32 on one device."""

    w_enc: torch.Tensor  # [d_in, n]
    b_enc: torch.Tensor  # [n]
    w_dec: torch.Tensor  # [n, d_out]
    b_dec: torch.Tensor  # [d_out]
    threshold: torch.Tensor | None
    activation: str
    subtract_decoder_bias: bool
    w_skip: torch.Tensor | None = None  # [d_in, d_out]
    gates: tuple[torch.Tensor, ...] | None = None  # ci_w1, ci_b1, ci_w2, ci_b2
    layer_gate: tuple[torch.Tensor, ...] | None = None  # ci_in_w, ci_in_b, ci_out_w, ci_out_b
    # (x, change of x) -> change of the output, for latents that write to their input (#7022)
    through: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None

    @property
    def n_features(self) -> int:
        """The number of latents.

        Examples:
            >>> Dictionary(*[torch.eye(2)] * 4, None, "relu", False).n_features
            2
        """
        return self.w_enc.shape[1]

    def _input(self, x: torch.Tensor) -> torch.Tensor:
        """Cast ``x`` to float32 on the encoder's device and subtract ``b_dec`` if configured.

        Args:
            x: Raw input activations at the dictionary's input site.
        """
        x = x.float().to(self.w_enc.device)
        return x - self.b_dec if self.subtract_decoder_bias else x

    def _importance(self, x: torch.Tensor, pre: torch.Tensor, f) -> torch.Tensor:
        """Return the gate logits of latents ``f`` from the input and ``pre``.

        Args:
            x: Prepared input activations after optional decoder-bias subtraction.
            pre: Encoder pre-activations for latents ``f``.
            f: Latent index or index tensor, or ``None`` for all latents.
        """
        if self.layer_gate is not None:
            w_in, b_in, w_out, b_out = self.layer_gate
            if f is not None:
                w_out, b_out = w_out[:, f], b_out[f]
            return layer_gate_logits(x, w_in, b_in, w_out, b_out)
        gates = self.gates if f is None else tuple(g[f] for g in self.gates)
        return gate_logits(pre, *gates)

    def _activate(self, x: torch.Tensor, pre: torch.Tensor, f) -> torch.Tensor:
        """Apply the dictionary's nonlinearity to ``pre``.

        Args:
            x: Prepared input activations used by layer-wide causal-importance gates.
            pre: Encoder pre-activations for latents ``f``.
            f: Latent index or index tensor, or ``None`` for all latents.
        """
        if self.activation == "jumprelu":
            return pre * (pre > (self.threshold if f is None else self.threshold[f]))
        if self.activation == "causal_importance":
            return torch.relu(self._importance(x, pre, f).clamp(0.0, 1.0) * pre)
        return torch.relu(pre)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return every latent's activation ``[..., n]``.

        Args:
            x: Input activations at the dictionary's input site.

        Returns:
            Activated latent tensor of shape ``[..., n_features]``.

        Examples:
            >>> d = Dictionary(
            ...     torch.eye(2), torch.zeros(2), torch.eye(2), torch.zeros(2), None, "relu", False
            ... )
            >>> d.encode(torch.tensor([[-1.0, 2.0]])).tolist()
            [[0.0, 2.0]]
        """
        x = self._input(x)
        return self._activate(x, x @ self.w_enc + self.b_enc, None)

    def feature(self, x: torch.Tensor, f: int | torch.Tensor) -> torch.Tensor:
        """Return latent ``f``'s activation ``[...]``, without encoding the rest.

        For a tensor of k indices, it is ``[..., k]``.

        Args:
            x: Input activations at the dictionary's input site.
            f: Single latent index or tensor of latent indices to encode.

        Returns:
            Activation tensor for the requested latent or latents.

        Examples:
            >>> d = Dictionary(
            ...     torch.eye(2), torch.zeros(2), torch.eye(2), torch.zeros(2), None, "relu", False
            ... )
            >>> d.feature(torch.tensor([[-1.0, 2.0]]), 1).tolist()
            [2.0]
        """
        x = self._input(x)
        return self._activate(x, x @ self.w_enc[:, f] + self.b_enc[f], f)

    @property
    def steps(self) -> torch.Tensor:
        """What one unit of each latent moves, ``[n, d]``: the output, or x with ``through``.

        Examples:
            >>> Dictionary(*[torch.eye(1)] * 4, None, "relu", False).steps.tolist()
            [[1.0]]
        """
        return self.w_dec if self.through is None else self.w_enc.T

    def write(self, x: torch.Tensor, moved: torch.Tensor) -> torch.Tensor:
        """Return the change of the output when latents move by ``moved`` at the input ``x``.

        Args:
            x: Input activations at the dictionary's input site ``[..., d_in]``.
            moved: Each latent's change of activation times its row of :attr:`steps`, summed.

        Returns:
            The change to add to the output ``[..., d_out]``.

        Examples:
            >>> d = Dictionary(*[torch.eye(2)] * 4, None, "relu", False, through=torch.mul)
            >>> d.write(torch.tensor([3.0, 1.0]), torch.tensor([2.0, 0.0])).tolist()
            [6.0, 0.0]
        """
        return moved if self.through is None else self.through(x, moved)

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        """Return the decoder's output for ``acts``, without the skip path.

        Args:
            acts: Latent activations ``[..., n]``.

        Returns:
            Decoded output tensor of shape ``[..., d_out]``.

        Examples:
            >>> d = Dictionary(
            ...     torch.eye(2), torch.zeros(2), torch.eye(2),
            ...     torch.tensor([1.0, 0.0]), None, "relu", False,
            ... )
            >>> d.decode(torch.tensor([[2.0, 3.0]])).tolist()
            [[3.0, 3.0]]
        """
        return acts @ self.w_dec + self.b_dec

    def reconstruct(self, x: torch.Tensor, acts: torch.Tensor | None = None) -> torch.Tensor:
        """Return the dictionary's estimate of its output from its input ``x``.

        Any skip connection is included.

        Args:
            x: Input activations at the dictionary's input site.
            acts: Precomputed latent activations of ``x``, or ``None`` to encode ``x``.

        Returns:
            Reconstructed output tensor of shape ``[..., d_out]``.

        Examples:
            >>> d = Dictionary(
            ...     torch.eye(2), torch.zeros(2), torch.eye(2), torch.zeros(2), None, "relu", False
            ... )
            >>> d.reconstruct(torch.tensor([[-1.0, 2.0]])).tolist()
            [[0.0, 2.0]]
        """
        out = self.decode(self.encode(x) if acts is None else acts)
        if self.w_skip is not None:
            out = out + x.float().to(self.w_skip.device) @ self.w_skip
        return out


def load_dictionary(profile: DictionaryProfile, device: torch.device | str = "cpu") -> Dictionary:
    """Return the dictionary weights that ``profile`` pins, on ``device``.

    Args:
        profile: Submission dictionary profile pinning the repository, revision, and file.
        device: Target PyTorch device for the loaded tensors.

    Returns:
        Loaded :class:`Dictionary` with float32 weights on ``device``.

    Examples:
        >>> import numpy as np
        >>> tmp = getfixture("tmp_path")
        >>> eye, z = np.eye(2, dtype=np.float32), np.zeros(2, dtype=np.float32)
        >>> np.savez(tmp / "layer0.npz", W_enc=eye, b_enc=z, W_dec=eye, b_dec=z)
        >>> prof = DictionaryProfile(
        ...     kind="sae", repo=str(tmp), revision=LOCAL_REVISION, path="layer0.npz",
        ...     input_site="resid_post", output_site="resid_post", activation="relu",
        ...     subtract_decoder_bias=False, n_features=2, density=0.1, tokens=100,
        ... )
        >>> load_dictionary(prof).n_features
        2
    """
    reading = (profile.activation, profile.subtract_decoder_bias)
    return _load(profile.repo, profile.revision, profile.path, str(device), *reading)


def load_spec(spec: DictionarySpec, layer: int, device: torch.device | str = "cpu") -> Dictionary:
    """Return ``spec``'s dictionary for ``layer``, on ``device``.

    Args:
        spec: Dictionary family specification naming the weights layout.
        layer: Zero-based transformer layer index.
        device: Target PyTorch device for the loaded tensors.

    Returns:
        Loaded :class:`Dictionary` for ``layer`` on ``device``.

    Examples:
        >>> import numpy as np
        >>> tmp = getfixture("tmp_path")
        >>> eye, z = np.eye(2, dtype=np.float32), np.zeros(2, dtype=np.float32)
        >>> np.savez(tmp / "L0.npz", W_enc=eye, b_enc=z, W_dec=eye, b_dec=z)
        >>> spec = DictionarySpec(
        ...     "toy", "sae", str(tmp), LOCAL_REVISION, "L{layer}.npz", range(1), "resid_post"
        ... )
        >>> load_spec(spec, layer=0).n_features
        2
    """
    reading = (spec.activation, spec.subtract_decoder_bias)
    return _load(spec.repo, spec.revision, spec.file(layer), str(device), *reading)


def _read(local: Path) -> dict[str, torch.Tensor]:
    """Read a ``.npz`` or safetensors dictionary file into a tensor mapping.

    Args:
        local: Local filesystem path to the weight file.
    """
    if local.suffix == ".npz":
        import numpy as np

        with np.load(local) as arrays:
            return {k: torch.from_numpy(arrays[k]) for k in arrays.files}
    from safetensors.torch import load_file

    return load_file(str(local))


def missing_local_weights(profile: DictionaryProfile | None) -> Path | None:
    """Return the missing file path when ``profile`` names local-only weights not on disk.

    Args:
        profile: The submission's dictionary profile, or ``None``.

    Returns:
        The missing local path, or ``None`` when the weights are on the Hub or present.

    Examples:
        >>> missing_local_weights(None) is None
        True
    """
    if profile is None or profile.revision != LOCAL_REVISION:
        return None
    local = Path(profile.repo) / profile.path
    return None if local.exists() else local


def _fetch(repo: str, revision: str | None, path: str) -> Path:
    """Return the local path for a dictionary file, downloading from the Hub if needed.

    Args:
        repo: Local directory path or Hugging Face repository id.
        revision: Pinned Hub revision, ``LOCAL_REVISION``, or ``None``.
        path: Relative file path inside ``repo``.
    """
    local = Path(repo) / path
    if local.exists():  # a local directory in tests or a local-only export
        return local
    if revision == LOCAL_REVISION:
        raise FileNotFoundError(f"local dictionary weights {local} are not present here")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, path, revision=revision))


def _from_lm_sae(w: dict[str, torch.Tensor], hyperparams: dict) -> dict[str, torch.Tensor]:
    """Convert an OpenMOSS ``lm_sae`` checkpoint into plain JumpReLU weights.

    lm_sae scales its input by ``s_in = sqrt(d) / dataset_average_activation_norm["in"]``
    and its reconstruction back by ``s_out``, and has one ``jump_relu_threshold`` θ.
    Neuronpedia (through SAELens) reads a latent as active where its pre-activation
    ``h = s_in·x·W_enc + b_enc`` exceeds ``θ·s_in``. Its strength is then
    ``h·‖W_dec[f]‖ / s_in``.
    Folding those into the weights gives the same activations, so a latent here reads as
    it does there.

    Args:
        w: Raw tensor mapping from an ``lm_sae`` checkpoint.
        hyperparams: Parsed ``hyperparams.json`` dictionary beside ``checkpoints/``.
    """
    d = w["decoder.bias"].shape[0]
    norms = hyperparams["dataset_average_activation_norm"]
    s_in, s_out = d**0.5 / norms["in"], d**0.5 / norms["out"]
    w_enc, w_dec = w["encoder.weight"].T, w["decoder.weight"].T  # [d_in, n], [n, d_out]
    dec_norm = w_dec.norm(dim=1)  # [n]
    return {
        # a = h·‖W_dec[f]‖ / s_in, so a > θ·‖W_dec[f]‖ exactly where h > θ·s_in
        "W_enc": w_enc * dec_norm,
        "b_enc": w["encoder.bias"] * dec_norm / s_in,
        "threshold": hyperparams["jump_relu_threshold"] * dec_norm,
        # h·W_dec / s_out = a·W_dec·s_in / (‖W_dec[f]‖·s_out)
        "W_dec": w_dec * (s_in / s_out) / dec_norm[:, None],
        "b_dec": w["decoder.bias"] / s_out,
    }


@lru_cache(maxsize=2)  # one layer's weights can be hundreds of MB
def _load(repo, revision, path, device, activation, subtract_decoder_bias) -> Dictionary:
    """Load and cache one layer's dictionary tensors on ``device``.

    Args:
        repo: Local directory path or Hugging Face repository id.
        revision: Pinned Hub revision, ``LOCAL_REVISION``, or ``None``.
        path: Relative weight file path inside ``repo``.
        device: Target PyTorch device string for the tensors.
        activation: Dictionary nonlinearity name (such as ``relu`` or ``jumprelu``).
        subtract_decoder_bias: Whether to subtract ``b_dec`` before encoding.
    """
    local = _fetch(repo, revision, path)
    # Copied: a tensor left on the file's memory map can be misaligned (see cli._load).
    w = {k: v.to(device, torch.float32, copy=True) for k, v in _read(local).items()}
    if "encoder.weight" in w:  # lm_sae: its hyperparameters sit beside "checkpoints/"
        hyperparams_path = str(Path(path).parent.parent / "hyperparams.json")
        hyperparams = json.loads(_fetch(repo, revision, hyperparams_path).read_text())
        w = _from_lm_sae(w, hyperparams)
    n = w["b_enc"].shape[0]
    w_enc = w["W_enc"] if w["W_enc"].shape[1] == n else w["W_enc"].T
    w_dec = w["W_dec"] if w["W_dec"].shape[0] == n else w["W_dec"].T
    if activation == "jumprelu" and "threshold" not in w:
        raise ValueError(f"{path} is a JumpReLU dictionary without a threshold tensor")
    gates = layer_gate = None
    if activation == "causal_importance":
        per_latent = ("ci_w1", "ci_b1", "ci_w2", "ci_b2")
        per_layer = ("ci_in_w", "ci_in_b", "ci_out_w", "ci_out_b")
        if all(name in w for name in per_layer):
            layer_gate = tuple(w[name].contiguous() for name in per_layer)
        elif all(name in w for name in per_latent):
            gates = tuple(w[name].contiguous() for name in per_latent)
        else:
            raise ValueError(f"{path} has neither gate: {per_latent} or {per_layer}")
    return Dictionary(
        w_enc=w_enc.contiguous(),
        b_enc=w["b_enc"],
        w_dec=w_dec.contiguous(),
        b_dec=w["b_dec"],
        threshold=w.get("threshold") if activation == "jumprelu" else None,
        activation=activation,
        subtract_decoder_bias=subtract_decoder_bias,
        w_skip=w["W_skip"].T.contiguous() if "W_skip" in w else None,
        gates=gates,
        layer_gate=layer_gate,
    )


def spec_profile(spec: DictionarySpec, layer: int, **measured) -> DictionaryProfile:
    """Return a profile pinning ``spec``'s file for ``layer``, with scan fit statistics.

    Args:
        spec: Dictionary family specification naming the weights layout.
        layer: Zero-based transformer layer index.
        **measured: Fit statistics measured during the scan (such as density and L0).

    Returns:
        :class:`DictionaryProfile` pointing at ``spec.file(layer)`` with ``measured`` fields.

    Examples:
        >>> spec = DictionarySpec(
        ...     "toy", "sae", "local", LOCAL_REVISION, "L{layer}.npz", range(4), "resid_post"
        ... )
        >>> prof = spec_profile(spec, layer=3, n_features=64, density=0.1, tokens=100)
        >>> (prof.path, prof.output_site, prof.n_features)
        ('L3.npz', 'resid_post', 64)
    """
    return DictionaryProfile(
        kind=spec.kind,
        repo=spec.repo,
        revision=spec.revision,
        path=spec.file(layer),
        input_site=spec.input_site,
        output_site=output_site_of(spec.input_site),
        activation=spec.activation,
        subtract_decoder_bias=spec.subtract_decoder_bias,
        **measured,
    )
