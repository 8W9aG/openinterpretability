"""The presets of published sparse dictionaries, by name (#6048 moved them here).

A preset (:data:`DICTIONARIES`) names a dictionary family: where its per-layer weights
live and how to read them. :mod:`openinterpretability.harness.dictionaries` loads the
weights, and re-exports these names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from openinterpretability.core.schemas import DictionarySite

# Revision tag for weights stored only on local disk, not on the Hugging Face Hub.
LOCAL_REVISION = "local"


@dataclass(frozen=True)
class DictionarySpec:
    """A family of per-layer dictionaries for one model."""

    model_name: str
    kind: str  # "transcoder" | "sae" | "basis" | "spd"
    repo: str
    revision: str
    path: str | Mapping[int, str]  # file within ``repo``: ``{layer}`` is filled in, or by layer
    layers: tuple[int, ...]
    input_site: DictionarySite
    activation: str = "relu"
    subtract_decoder_bias: bool = False
    # Longest context the dictionary fits; feature scans must use windows no longer.
    context_tokens: int | None = None
    reference: str = ""
    # Neuronpedia's source for a layer (``{model}/{layer}-{set}``), where it hosts these
    # same latents under the same indices. ``None`` where it doesn't, or where unchecked.
    neuronpedia: str | None = None

    def neuronpedia_source(self, layer: int) -> str | None:
        """Neuronpedia's source for ``layer``.

        Args:
            layer: The layer.

        Returns:
            The source, or ``None`` where Neuronpedia hosts none.

        >>> DICTIONARIES["gpt2-small-transcoders"].neuronpedia_source(3)
        'gpt2-small/3-tres-dc'
        >>> DICTIONARIES["gpt2-spd-split4"].neuronpedia_source(3) is None
        True
        """
        return self.neuronpedia.format(layer=layer) if self.neuronpedia else None

    def file(self, layer: int) -> str:
        """The weights file of ``layer``.

        Args:
            layer: The layer.

        Returns:
            The file's path within the repo.

        Raises:
            ValueError: The dictionary does not cover ``layer``.

        >>> DICTIONARIES["gpt2-spd-split4"].file(2)
        'layer_2.safetensors'
        """
        if layer not in self.layers:
            raise ValueError(f"the dictionary has no layer {layer}; it covers {self.layers}")
        if isinstance(self.path, Mapping):
            return self.path[layer]
        return self.path.format(layer=layer)


DICTIONARIES: dict[str, DictionarySpec] = {
    # Checked against openai-community/gpt2 at layer 8, on 16 corpus documents. When it
    # reads the LayerNorm-standardised input, the dictionary explains 66% of the MLP
    # output's variance, with ~69 active latents per token. When it reads the MLP's
    # (affine) input, it explains nothing. That is why the site matters.
    # Read through position 128, the fit holds (layers 0–2: 45–90% of variance), then
    # falls. Past position ~200, it goes negative (−154% at layer 2 over 512-token
    # windows). So scans use 128-token windows, as if the dictionaries were trained on
    # 128-token contexts.
    # Neuronpedia's tres-dc are these latents. We took the top example of 24 latents
    # across layers 2–11. Each peaks on the same token here as there (activations
    # correlate at 0.94–1.0). The peak's size differs, because Neuronpedia's snippets are
    # cut from longer contexts.
    "gpt2-small-transcoders": DictionarySpec(
        model_name="openai-community/gpt2",
        kind="transcoder",
        repo="jacobdunefsky/gpt2small-transcoders",
        revision="8f254a3a8cda641cb078137415b6b9503e10fc6b",
        path="gpt2-small-dun-chl-mlp-tc{layer}/sae.safetensors",
        layers=tuple(range(12)),
        input_site="mlp_in_normalized",
        context_tokens=128,
        reference="Dunefsky, Chlenski & Nanda, 2024, arXiv:2406.11944",
        neuronpedia="gpt2-small/{layer}-tres-dc",
    ),
    # The checks below each read 16 corpus documents through position 1024 with the first
    # token left out, and found the fit flat with position. Each site was the only one of
    # resid_mid, mlp_in and mlp_in_normalized that fit; the others explain less than 0.
    #
    # Read at mlp_in_normalized, they explain 63% of the MLP output's variance at layer
    # 5, with 88 active latents per token (the file says 87). At layer 12 it is 32% (L0
    # 6). Gemma 2 normalises its MLP's output before adding it to the residual stream.
    # The transcoders reconstruct that normalised output. Against the down projection's
    # output, the fit is −180. These are the lowest-L0 transcoders circuit-tracer uses,
    # layer by layer.
    "gemma-scope-2b-transcoders": DictionarySpec(
        model_name="google/gemma-2-2b",
        kind="transcoder",
        repo="google/gemma-scope-2b-pt-transcoders",
        revision="50eec2f25c60545a9a74c1c3a26a0afdd0b4b872",
        path={
            layer: f"layer_{layer}/width_16k/average_l0_{l0}/params.npz"
            for layer, l0 in enumerate(
                (76, 65, 49, 54, 88, 87, 95, 70, 52, 72, 88, 5, 6)
                + (8, 8, 8, 10, 12, 13, 12, 11, 13, 15, 25, 37, 41)
            )
        },
        layers=tuple(range(26)),
        input_site="mlp_in_normalized",
        activation="jumprelu",
        context_tokens=1024,
        reference="Lieberum et al., 2024, arXiv:2408.05147",
    ),
    # An MLP-output SAE. It reads the normalised output that Gemma 2 adds to the residual
    # stream. It explains 70% of the variance at layer 5 (L0 114), 63% at layer 12 (L0
    # 113). Read
    # before that norm, the fit is −14. Each layer has Gemma Scope's canonical 16k SAE,
    # the one whose L0 is closest to 100 (Neuronpedia's gemmascope-mlp-16k).
    "gemma-scope-2b-mlp-saes": DictionarySpec(
        model_name="google/gemma-2-2b",
        kind="sae",
        repo="google/gemma-scope-2b-pt-mlp",
        revision="4c9df613baa9660b522f4c3908b13c9aee41bcad",
        path={
            layer: f"layer_{layer}/width_16k/average_l0_{l0}/params.npz"
            for layer, l0 in enumerate(
                (119, 105, 95, 95, 85, 114, 133, 60, 136, 88, 110, 98, 108)
                + (112, 97, 80, 72, 68, 106, 109, 109, 113, 121, 128, 73, 126)
            )
        },
        layers=tuple(range(26)),
        input_site="mlp_out",
        activation="jumprelu",
        context_tokens=1024,
        reference="Lieberum et al., 2024, arXiv:2408.05147",
        neuronpedia="gemma-2-2b/{layer}-gemmascope-mlp-16k",
    ),
    # A residual-stream SAE, reading and writing the residual stream after each layer
    # (hook_resid_post). It explains 76–93% of its variance at layers 0, 5, 12, 20 and 25,
    # with L0 65–116. Read one step earlier, before the MLP (resid_mid), the fit is −3 to −8.
    # Gemma Scope's canonical 16k SAEs, as for the MLP SAEs (Neuronpedia's
    # gemmascope-res-16k). A latent here isn't an MLP unit: compared with native neurons,
    # it is a different site, not only a different basis.
    "gemma-scope-2b-res-saes": DictionarySpec(
        model_name="google/gemma-2-2b",
        kind="sae",
        repo="google/gemma-scope-2b-pt-res",
        revision="fd571b47c1c64851e9b1989792367b9babb4af63",
        path={
            layer: f"layer_{layer}/width_16k/average_l0_{l0}/params.npz"
            for layer, l0 in enumerate(
                (105, 102, 141, 59, 124, 68, 70, 69, 71, 73, 77, 80, 82)
                + (84, 84, 78, 78, 77, 74, 73, 71, 70, 72, 75, 73, 116)
            )
        },
        layers=tuple(range(26)),
        input_site="resid_post",
        activation="jumprelu",
        context_tokens=1024,
        reference="Lieberum et al., 2024, arXiv:2408.05147",
        neuronpedia="gemma-2-2b/{layer}-gemmascope-res-16k",
    ),
    # Llama Scope (He et al., 2024, arXiv:2410.20526): top-k SAEs and transcoders for
    # Llama-3.1-8B, converted to JumpReLU. They are in OpenMOSS's lm_sae format (see
    # _from_lm_sae). We read them as Neuronpedia reads them. On one test sentence, L15R
    # latents 1791 and 2290 fire on the same tokens as Neuronpedia's
    # 15-llamascope-res-32k. Their values are the same, to bf16 precision. The sentence
    # is "The quick brown fox jumps over the lazy dog. Paris is the capital of France."
    # At layer 15, that reading fits 4 points worse than taking θ unscaled (residual:
    # 62.8% vs 66.5%), with L0 33 instead of 228. The scaling, measured on the corpus,
    # matches the hyperparameters' (resid_post 10.80 vs 10.81, mlp_out 5.34 vs 5.28).
    # We read layers 0, 8, 15, 24 and 31 through position 1024. The residual SAEs fit
    # 54–86%, and the MLP SAEs 30–84% (weakest mid-network). The transcoders fit 44–87%,
    # reading mlp_in_normalized as their hook_point_in says. That is the best of the three
    # input sites at every layer. Fits fall 2–8 points from the first 256 positions to
    # 512–1024.
    # The 8x (32k-latent) dictionaries, which the Llama Scope README recommends.
    "llama-scope-8b-res-saes": DictionarySpec(
        model_name="meta-llama/Llama-3.1-8B",
        kind="sae",
        repo="fnlp/Llama3_1-8B-Base-LXR-8x",
        revision="8dbc1d85edfced43081c03c38b05514dbab1368b",
        path="Llama3_1-8B-Base-L{layer}R-8x/checkpoints/final.safetensors",
        layers=tuple(range(32)),
        input_site="resid_post",
        activation="jumprelu",
        context_tokens=1024,
        reference="He et al., 2024, arXiv:2410.20526",
        neuronpedia="llama3.1-8b/{layer}-llamascope-res-32k",
    ),
    "llama-scope-8b-mlp-saes": DictionarySpec(
        model_name="meta-llama/Llama-3.1-8B",
        kind="sae",
        repo="fnlp/Llama3_1-8B-Base-LXM-8x",
        revision="69284f67f460bc42c91abe494b3166810179bbba",
        path="Llama3_1-8B-Base-L{layer}M-8x/checkpoints/final.safetensors",
        layers=tuple(range(32)),
        input_site="mlp_out",
        activation="jumprelu",
        context_tokens=1024,
        reference="He et al., 2024, arXiv:2410.20526",
    ),
    "llama-scope-8b-transcoders": DictionarySpec(
        model_name="meta-llama/Llama-3.1-8B",
        kind="transcoder",
        repo="fnlp/Llama3_1-8B-Base-LXTC-8x",
        revision="a51e5499031b69022363a73f1fd1dece523668dd",
        path="Llama3_1-8B-Base-L{layer}TC-8x/checkpoints/final.safetensors",
        layers=tuple(range(32)),
        input_site="mlp_in_normalized",
        activation="jumprelu",
        context_tokens=1024,
        reference="He et al., 2024, arXiv:2410.20526",
    ),
    # circuit-tracer's skip transcoders read the residual stream before the MLP's norm
    # (hook_resid_mid): 78% of the variance at layer 5 with L0 47. The skip term carries
    # most of it: without it, the latents alone explain 9%. Applied the other way round
    # (x @ W_skip rather than x @ W_skip.T), it explains −0.70.
    "llama-3.2-1b-transcoders": DictionarySpec(
        model_name="meta-llama/Llama-3.2-1B",
        kind="transcoder",
        repo="mntss/transcoder-Llama-3.2-1B",
        revision="c37a82c1ec4cea30d424850d159b17b720ce19e2",
        path="layer_{layer}.safetensors",
        layers=tuple(range(16)),
        input_site="resid_mid",
        context_tokens=1024,
        reference="circuit-tracer, github.com/safety-research/circuit-tracer; skip "
        "transcoders: Paulo, Shabalin & Belrose, 2025, arXiv:2501.18823",
    ),
    # Read at mlp_in, the MLP's input after its norm's gain: 60% of the variance at
    # layer 5 with L0 11.
    "qwen3-0.6b-transcoders": DictionarySpec(
        model_name="Qwen/Qwen3-0.6B",
        kind="transcoder",
        repo="mwhanna/qwen3-0.6b-transcoders-lowl0",
        revision="f28e5268fa1f3f685e028a8ba64a553e862dc7c3",
        path="layer_{layer}.safetensors",
        layers=tuple(range(28)),
        input_site="mlp_in",
        context_tokens=1024,
        reference="circuit-tracer, github.com/safety-research/circuit-tracer",
    ),
    # No public dictionary covers Qwen2.5-0.5B, so these were trained here, with
    # scripts/train_transcoders.py. They used 13.5M pile-10k tokens, without the scan
    # corpus's documents. They fit 59–93% of the scan corpus's MLP output (L0 ~32);
    # without the skip path, at most 34%. The card is in hf_models/.
    "qwen2.5-0.5b-transcoders": DictionarySpec(
        model_name="Qwen/Qwen2.5-0.5B",
        kind="transcoder",
        repo="sackfield/qwen2.5-0.5b-transcoders",
        revision="d10da828bcd803ffac8cf3db6550f5a1dff4eb13",
        path="layer_{layer}.safetensors",
        layers=tuple(range(24)),
        input_site="mlp_in",
        activation="jumprelu",
        context_tokens=1024,
        reference="openinterpretability, scripts/train_transcoders.py",
    ),
    # The same recipe on Qwen2.5-1.5B (#6043), at lr 2e-4 on one A100. The Colab notebook
    # is scripts/train_transcoders_qwen2.5-1.5b_colab.ipynb. Read at mlp_in, they fit
    # 46–81% of the scan corpus's MLP output (L0 ~29). Without the skip path, they fit
    # 7–31%, and 66% at layer 0. The card is in hf_models/.
    "qwen2.5-1.5b-transcoders": DictionarySpec(
        model_name="Qwen/Qwen2.5-1.5B",
        kind="transcoder",
        repo="sackfield/qwen2.5-1.5b-transcoders",
        revision="a03be20435969bcf76485aeaaa9e025368ff2e09",
        path="layer_{layer}.safetensors",
        layers=tuple(range(28)),
        input_site="mlp_in",
        activation="jumprelu",
        context_tokens=1024,
        reference="openinterpretability, scripts/train_transcoders.py (#6043)",
    ),
    # The same recipe on GPT-2 small (#6045), at lr 2e-4 on one RTX 4070 Ti, from
    # scripts/train_transcoders_gpt2_colab.ipynb. Unlike gpt2-small-transcoders, they were
    # trained on 1,024-token pieces. Read at mlp_in (after ln_2 with its gain and bias),
    # they fit 55–91% of the scan corpus's MLP output (L0 ~33). The fit does not fall with
    # position. Without the skip path, they fit 24–72%. Read at resid_mid or
    # mlp_in_normalized, they fit less than −11. The card is in hf_models/.
    "gpt2-small-transcoders-1024": DictionarySpec(
        model_name="openai-community/gpt2",
        kind="transcoder",
        repo="sackfield/gpt2-small-transcoders-1024",
        revision="c0bd54a15343900949e5eea878ccd0de7d71d92c",
        path="layer_{layer}.safetensors",
        layers=tuple(range(12)),
        input_site="mlp_in",
        activation="jumprelu",
        context_tokens=1024,
        reference="openinterpretability, scripts/train_transcoders.py (#6045)",
    ),
    # The same recipe on Pythia-70m (#6046), at lr 2e-4 on one RTX 4070 Ti, from
    # scripts/train_transcoders_pythia-70m_colab.ipynb. Each latent has its own JumpReLU
    # threshold (#13671). Pythia's MLP reads a parallel block's own norm. Read at mlp_in,
    # after post_attention_layernorm with its gain and bias, they fit 71–93% of the MLP
    # output. That is on the scan corpus, with L0 22–31 (8.9 at layer 5). Read at
    # resid_mid, they fit −3.2 to 0.71. Read at mlp_in_normalized, they fit −11.4 to 0.91.
    # Both are below mlp_in on every layer.
    # Without the skip path, they fit −2.8 to 0.75. The card is in hf_models/.
    "pythia-70m-transcoders": DictionarySpec(
        model_name="EleutherAI/pythia-70m",
        kind="transcoder",
        repo="sackfield/pythia-70m-transcoders",
        revision="d06810336be96af7b285b5b04c54859ba9c8e78d",
        path="layer_{layer}.safetensors",
        layers=tuple(range(6)),
        input_site="mlp_in",
        activation="jumprelu",
        context_tokens=1024,
        reference="openinterpretability, scripts/train_transcoders.py (#6046)",
    ),
    # #5233's late copy gate as one latent (#5462). It is a logistic probe on the
    # residual stream after layer 5, with its threshold: relu(w · x + b − t). The gate
    # opens where the latent is above zero. The weights are small and in the
    # repository, so CI reproduces its records. scripts/copy_gate_unit.py writes them.
    "pythia-70m-copy-gate": DictionarySpec(
        model_name="EleutherAI/pythia-70m",
        kind="sae",
        repo="docs/analyses/copy-gate-unit",
        revision=LOCAL_REVISION,
        path="layer_{layer}.npz",
        layers=(5,),
        input_site="resid_post",
        reference="openinterpretability, scripts/copy_gate_unit.py (#5462)",
    ),
    # Run F of papers/spd-input-projections/ (#6048). It is an SPD of GPT-2 small with 4
    # copies of each neuron: C = 12,288, from scripts/train_spd.py --init split. Only the
    # down projections are here, because a latent must write the MLP's output. The weights
    # are in the owner's Google Drive and in a local exchange/ folder, not on the Hub. So
    # CI does not reproduce their records: the maintainer signs them.
    "gpt2-spd-split4": DictionarySpec(
        model_name="openai-community/gpt2",
        kind="spd",
        repo="exchange/gpt2-spd-both-split4-50k",
        revision=LOCAL_REVISION,
        path="layer_{layer}.safetensors",
        layers=tuple(range(12)),
        input_site="mlp_hidden",
        activation="causal_importance",
        context_tokens=128,
        reference="openinterpretability, scripts/train_spd.py (#6048)",
    ),
}


def dictionary_spec(name: str) -> DictionarySpec:
    """The preset named ``name``.

    Args:
        name: The preset's name.

    Returns:
        The preset.

    Raises:
        ValueError: No preset has the name.

    >>> dictionary_spec("gpt2-spd-split4").kind
    'spd'
    """
    try:
        return DICTIONARIES[name]
    except KeyError:
        known = ", ".join(sorted(DICTIONARIES))
        raise ValueError(f"unknown dictionary {name!r}; known: {known}") from None
