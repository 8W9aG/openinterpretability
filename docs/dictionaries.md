# Dictionary presets and the Qwen2.5-0.5B transcoders

This explains what the sparse dictionaries in `openinterpretability/harness/dictionaries.py` are for, what the new presets add, and why Qwen2.5-0.5B needed one trained here. How a latent is audited is in docs/PROTOCOL.md §1–2. The baseline comparison is computed in `openinterpretability/builder/pages/learned_baseline.py`.

## Why dictionaries

The registry rests on a premise: a model's own MLP neurons can be explained one at a time. They can be explained about as well as the latents of a sparse dictionary trained on the same layers. Superposition argues against it. If neurons are polysemantic and dictionary latents are not, a share of neurons VERIFIED means little alone. It must be set against latents audited the same way.

The learned-basis baseline makes that comparison. Take random latents of a dictionary and random neuron poles of the same model, on the same layers, corpus and scan window. Both go through the same scan, proposer, adversarial review and gates. The two shares VERIFIED are then compared. Feature verdicts are never pooled with native units.

Until now, only one comparison could run: GPT-2 small against Dunefsky et al.'s transcoders (`docs/analyses/transcoder-baseline.md`). There, 92% of live latents were verified against 50% of positive neuron poles. That is a single model, with GELU MLPs, read through 128-token windows, so it says little about the SwiGLU models the registry is mostly about.

## What the presets add

| Preset | Model | Dictionary | Site | Fit (variance explained) |
|---|---|---|---|---|
| `gpt2-small-transcoders` | GPT-2 small | Transcoders (Dunefsky et al.) | MLP | 45–90% (layers 0–2), through position 128 only |
| `gemma-scope-2b-transcoders` | Gemma 2 2B | Transcoders (Gemma Scope) | MLP | 32–63% |
| `gemma-scope-2b-mlp-saes` | Gemma 2 2B | MLP-output SAEs (Gemma Scope) | MLP output | 63–70% |
| `gemma-scope-2b-res-saes` | Gemma 2 2B | Residual-stream SAEs (Gemma Scope) | Residual stream | 76–93% |
| `llama-3.2-1b-transcoders` | Llama 3.2 1B | Skip transcoders (circuit-tracer) | MLP | 78% (layer 5) |
| `qwen3-0.6b-transcoders` | Qwen3 0.6B | Transcoders (circuit-tracer) | MLP | 60% (layer 5) |
| `llama-scope-8b-res-saes` | Llama 3.1 8B | Residual-stream SAEs (Llama Scope) | Residual stream | 54–86% |
| `llama-scope-8b-mlp-saes` | Llama 3.1 8B | MLP-output SAEs (Llama Scope) | MLP output | 30–84% |
| `llama-scope-8b-transcoders` | Llama 3.1 8B | Transcoders (Llama Scope) | MLP | 44–87% |
| `qwen2.5-0.5b-transcoders` | Qwen2.5-0.5B | Skip transcoders (trained here) | MLP | 59–93% |
| `qwen2.5-1.5b-transcoders` | Qwen2.5-1.5B | Skip transcoders (trained here) | MLP | 46–81% |
| `gpt2-small-transcoders-1024` | GPT-2 small | Skip transcoders (trained here) | MLP | 55–91% |
| `pythia-70m-transcoders` | Pythia-70m | Skip transcoders (trained here) | MLP | 71–93% |

Except where marked, fits are measured through position 1,024 on the scan corpus, leaving out each piece's first token. The comment above each preset gives how it was checked.

The table brings three gains:

- **More model families.** The baseline can now run on Gemma 2, Llama 3 and Qwen as well as GPT-2. Whether latents beat neurons by the same margin on every family is itself a result.
- **More kinds of dictionary.** A transcoder replaces the MLP, so its latents are the most direct comparison with neurons. An MLP-output SAE decomposes what the MLP writes. A residual-stream SAE decomposes the residual stream, so a latent there differs from a neuron in site as well as basis. Comparing all three on Gemma 2 or Llama 3.1 separates how much of any gap comes from the basis and how much from the site.
- **Longer contexts.** GPT-2's transcoders stop fitting past position ~128. Every new preset holds up to position 1,024, so scans of the new presets see whole paragraphs, not fragments.

Each preset's input site was checked by reconstruction, not taken from its documentation. The right site fits. The wrong ones explain less than nothing (Gemma's transcoders score −180 against the wrong output). A preset read at the wrong site would still produce latents to audit, but they would not be the dictionary's latents. The checks also turned up two conventions that are easy to get wrong:

- **Gemma 2's post-MLP norm.** Gemma 2 normalises the MLP's output before adding it to the residual stream. Gemma Scope's dictionaries reconstruct that normalised output, not the raw MLP output.
- **Llama Scope's threshold.** Llama Scope's JumpReLU threshold has to be read as Neuronpedia reads it. With that reading, two layer-15 latents match Neuronpedia's activations to bf16 precision.

## Why train one for Qwen2.5-0.5B

Qwen2.5-0.5B is the registry's default model. It holds 913 of the 1,174 experiment records, and no public SAE or transcoder covers it. Without a dictionary, the baseline can't be run on the model where nearly all the verdicts are.

The Qwen transcoders bring several advantages over the other presets:

- **It's the model the verdicts are about.** A latent-vs-neuron comparison on Qwen2.5-0.5B sets the registry's own neuron results against a baseline directly, instead of by analogy from GPT-2.
- **CI reproduces it.** Qwen2.5-0.5B is one of the two models CI downloads and re-runs (`ALLOWED_MODELS`). Feature records on it can be reproduced by anyone, while records on Gemma or Llama must be signed by a maintainer.
- **It runs on a laptop.** A 0.5B model and 16k-latent dictionaries fit on a laptop CPU. Gemma 2 2B is slower, and Llama 3.1 8B needs bfloat16 and 16 GB just for its weights.
- **The audit text is held out.** The training data leaves out the documents the scan corpus draws from, so an audit reads text the transcoders never trained on. Public dictionaries were trained on large web corpora that may overlap with any scan.
- **Almost every latent is live.** At most 0.6% of latents per layer were dead at the end of training, and 0.06% at layer 18 on the smoke scan's 200k tokens. In the GPT-2 comparison, 21 of 61 random draws (about a third) hit dead latents. A dead draw can't be audited, which leaves the comparison open to "among the latents that fire". Here that caveat almost vanishes.
- **The weights are skip transcoders.** A dense linear skip path carries the linear part of the MLP, so the sparse latents are left with the nonlinear part. Without the skip path, the fit falls to at most 34%.
- **The pipeline is reproducible.** `scripts/train_transcoders.py`, pinned data and a fixed seed regenerate the weights. The Hub repository is pinned by commit, and its card, per-layer metadata and training log are tracked in `hf_models/`. CI keeps the Hub in line with them (`.github/workflows/hf-models.yml`, #3172). On a pull request it prints which tracked files differ from the Hub's `main`. On a push to `main`, and once a day, it uploads them in one Hub commit, with the `HF_MODELS_TOKEN` secret (`scripts/hf_models_sync.py`). The daily run covers a merge by the auto-merge workflow, which starts no push run (#8851). It never uploads weights or deletes a Hub file. The preset's pinned revision stays where it is, because the loader reads only the weights at that revision.

## The Qwen2.5-1.5B transcoders

`qwen2.5-1.5b-transcoders` applies the same recipe to Qwen2.5-1.5B, the larger sibling of the default model (#6043). The set has 28 layers of 24,576 latents, k = 32, and the same 13.5M pile-10k tokens without the scan corpus's documents. It trained on one 40 GB A100 in Colab in 3.4 hours (`scripts/train_transcoders_qwen2.5-1.5b_colab.ipynb`). Its card, per-layer metadata and training log are in `hf_models/qwen2.5-1.5b-transcoders/`.

It fits less well than the 0.5B set. On the scan corpus, the middle layers explain about half of the MLP output (0.46 at layer 13), and layers 0 and 27 explain 0.81. At most 0.52% of latents per layer were dead at the end of training. The run used the script's default learning rate of 2e-4, where the 0.5B set used 1e-3. So it is a weaker baseline, and a verdict on one of its latents should be read against the fit that its scan records.

## The GPT-2 small transcoders for 1,024 tokens

`gpt2-small-transcoders-1024` applies the same recipe to GPT-2 small (#6045). Dunefsky et al.'s transcoders fit only through position about 128, so `gpt2-small-transcoders` scans use 128-token windows. This set trained on 1,024-token pieces, so its scans can use whole windows. It has 12 layers of 24,576 latents, k = 32, the width of Dunefsky et al.'s set, and 15.1M pile-10k tokens without the scan corpus's documents. It trained on one RTX 4070 Ti in 1.0 hour (`scripts/train_transcoders_gpt2_colab.ipynb` gives the same command for Colab). Its card, per-layer metadata and training log are in `hf_models/gpt2-small-transcoders-1024/`.

On the scan corpus, it explains 55% (layer 5) to 91% (layer 0) of the MLP output, and the fit does not fall with position. At most 0.49% of latents per layer were dead at the end of training. It reads the MLP's input after `ln_2` with its gain and bias (`mlp_in`), where Dunefsky et al.'s set reads it without them.

## The Pythia-70m transcoders

`pythia-70m-transcoders` applies the same recipe to Pythia-70m (#6046). The public Pythia-70m dictionaries are for `pythia-70m-deduped`, not for this model. It has 6 layers of 8,192 latents, 16 times the MLP's input width of 512, and k = 32. It trained on 13.4M pile-10k tokens without the scan corpus's documents. The run took 11 minutes on one RTX 4070 Ti (`scripts/train_transcoders_pythia-70m_colab.ipynb` gives the same command for Colab). It is the first set with one JumpReLU threshold per latent (see below). Its card, per-layer metadata and training log are in `hf_models/pythia-70m-transcoders/`.

Pythia uses a parallel block, so its MLP reads the residual stream through its own norm. The set reads the MLP's input after that norm, with its gain and bias (`mlp_in`). There it explains 71% (layer 1) to 93% (layer 0) of the scan corpus's MLP output. The other sites fit less on every layer. At layer 2, the norm's output without its gain and bias comes close (0.91 against 0.92). At most 0.22% of latents per layer were dead at the end of training. Layer 5 is different: its best threshold scale is 3.0, the largest tried, its L0 is 8.9, and without the skip path it explains −2.8.

## The JumpReLU thresholds

The trainer trains each transcoder with top-k, and then converts it to a JumpReLU, which the harness reads one latent at a time (`Dictionary.feature`). Since #13671 each latent has its own threshold. On held-out text, each latent first fires as often as it fires under top-k. Then all thresholds get the one scale, from 1 to 3, that explains the most variance. Each layer's statistics JSON records the rule and the scale. Before, one threshold for all latents was matched to the top-k's L0. In Pythia-70m that lost up to 0.21 explained variance in layers 0, 2 and 4, and 2.35 in layer 5. The new rule loses at most 0.04, at an L0 near or below top-k's.

The two Qwen presets keep their one-threshold weights. On the trainer's held-out pile-10k text, their published thresholds lose at most 0.006 (0.5B, 7 layers) and 0.010 (1.5B, 5 layers) against top-k. The new rule is within 0.004 of them in every layer checked. The gain does not pay for new weights, and new weights would change every latent that a stored record reads.

## Parameter decompositions (SPD)

A dictionary can also be a decomposition of the MLP's weights, not of its activations. `kind: spd` reads a Stochastic Parameter Decomposition of the down projection (`scripts/train_spd.py`). Its subcomponents read the hidden activations, the same space as the neurons. Each one exports as two latents, the positive and negative parts of its inner activation scaled by its causal importance (`activation: causal_importance`). The latents give back exactly the decomposition's projection with every subcomponent at its causal importance.

No preset uses it. On GPT-2 small, SPD keeps whatever basis it starts with. From random directions its subcomponents stay mostly random, and from the neurons they stay neurons. So neither run is a second baseline (`docs/analyses/spd-baseline.md`). With the input projections included, the start from the neurons fits better, but a random start still does not find them (`papers/spd-input-projections/README.md`).

## Limits

- **The fit is modest.** These are quick dictionaries: one pass over 13.5M tokens on a laptop. The middle layers fit about 60% of the MLP output, with layer 12 lowest at 0.589. A latent from a dictionary that misses 40% of the variance is a weaker baseline than one from a dictionary that misses 10%. Each scan records the fit next to the latent (`dictionary_profile`), so a verdict can be read against it. A larger run would improve it.
- **One-step encoder against frozen-decoder sparse codes.** Replacing the one-step encoder with L0-matched FISTA on the frozen decoder changes stored latent verdicts (`papers/native-vs-learned/README.md`, 2026-12-25 addendum, #15542). On GPT-2 small, passes fall from 27/40 to 19/40 under protocol 0.13. On Qwen2.5-0.5B's skip transcoders (fitting $y - x W_{\mathrm{skip}} - b_{\mathrm{dec}}$), passes fall from 31/40 to 3/40. FISTA picks a different sparse support at the same $L_0$.
- **The native arm needs 1,024-token windows too.** The transcoders fit contexts up to 1,024 tokens, so feature scans use `--window-tokens 1024`. The comparison pairs only units scanned the same way, while the existing Qwen neuron records read whole documents. A Qwen2.5-0.5B baseline therefore needs a fresh arm of random neuron poles scanned at `--window-tokens 1024`.
- **No verdicts yet.** Every preset's site is checked by reconstruction. Smoke audits of five of them scanned a latent end to end. They are Gemma's MLP and residual SAEs, Llama 3.2 1B's and Llama Scope's transcoders, and Qwen2.5-0.5B's. No latent of the new presets has been through review yet. The shares VERIFIED, and whether the GPT-2 gap holds elsewhere, are still to be measured.

## Next steps

1. Run the Qwen2.5-0.5B baseline, about 40 random latents and 40 random neuron poles at `--window-tokens 1024`, as `docs/analyses/transcoder-baseline.md` did for GPT-2.
2. Repeat it on one Gemma 2 or Llama 3.1 dictionary of each kind (transcoder, MLP-output SAE, residual SAE). This separates the effect of the basis from that of the site.
3. Read the cross-reference (`open-interpretability crossref`, `docs/analyses/dictionary-alignment.jsonl`) against verdicts. Ask whether VERIFIED poles have aligned latents more often than rejected ones. Ask also whether aligned latents' descriptions agree with the poles' explanations. Only the GPT-2 and Qwen2.5-0.5B transcoders cover the registry's models so far. The other presets join as their models do.
