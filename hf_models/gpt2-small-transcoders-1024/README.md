---
license: mit
base_model: openai-community/gpt2
datasets:
- NeelNanda/pile-10k
tags:
- sparse-autoencoder
- transcoder
- interpretability
---

# Skip transcoders for GPT-2 small, trained on 1,024-token pieces

One skip transcoder per layer (all 12) of
[openai-community/gpt2](https://huggingface.co/openai-community/gpt2), trained for
[openinterpretability](https://github.com/8W9aG/openinterpretability). Each one maps the MLP's input
to the MLP's output through 24,576 sparse latents plus a dense linear skip path.

The public GPT-2 small transcoders
([Dunefsky et al. 2024](https://huggingface.co/jacobdunefsky/gpt2small-transcoders)) fit only up
to position about 128. These ones were trained on 1,024-token pieces, so they fit the whole
context window.

## Sites

- **Input:** the MLP's input, after `ln_2` with its gain and bias (a forward pre-hook on
  `transformer.h[L].mlp`).
- **Output:** the MLP's output (`transformer.h[L].mlp` forward output, after its dropout, which
  does nothing in eval mode), before it is added to the residual stream.

## Files

`layer_<L>.safetensors`, float32, with plain weights. No input or output scaling is left to
apply.

| Tensor | Shape |
|---|---|
| `W_enc` | [768, 24576] |
| `b_enc` | [24576] |
| `threshold` | [24576] |
| `W_dec` | [24576, 768] |
| `b_dec` | [768] |
| `W_skip` | [768, 768], stored [d_out, d_in] |

```python
pre = x @ W_enc + b_enc
acts = pre * (pre > threshold)  # JumpReLU
out = acts @ W_dec + b_dec + x @ W_skip.T
```

`layer_<L>.json` holds each layer's hyperparameters and held-out statistics. `train.jsonl` is
the training log, and `train.log` is the run's console output.

## Training

- **Architecture:** top-k (k = 32) during training. At export, the top-k activation is
  replaced by a JumpReLU with one global threshold per layer. The threshold is chosen so that,
  on a training batch, it keeps k·T activations in total. The decoder rows are unit norm.
- **Loss:** MSE plus AuxK (Gao et al. 2024), with k_aux = 256 and a coefficient of 1/32. A
  latent counts as dead once it has gone 2M tokens without firing.
- **Optimiser:** Adam, lr 2e-4, warmup then linear decay. Batches of 4,096 tokens, seed 0.
  Inputs and outputs are scaled to an average norm of √d during training. The scales are
  folded into the exported weights.
- **Data:**
  - [NeelNanda/pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k) at revision
    `127bfedc`.
  - 15,107,944 tokens, one pass, in 1,024-token pieces. Each piece's first token is skipped.
  - The 518 documents that openinterpretability's scan corpus draws from are excluded, so its
    audits run on text the transcoders never saw.
  - The last 100 documents are held out for validation.
- **Hardware:** one NVIDIA GeForce RTX 4070 Ti (12 GB), float32 model weights with TF32
  products. The run took 3,582 s (1.0 h), at about 5,000 tokens a second, with a peak GPU
  memory of 8.4 GB.

## Fit

The fit is measured on openinterpretability's scan corpus (its first 32 documents, through
position 1,024, 12,767 tokens, first token of each excluded). The weights are read through
openinterpretability's dictionary loader. The table gives the explained variance of the MLP
output under the exported JumpReLU, the mean number of active latents (L0), and the share of
latents dead at the end of training.

| Layer | EV | L0 | Dead | Layer | EV | L0 | Dead |
|---|---|---|---|---|---|---|---|
| 0 | 0.911 | 33.3 | 0.06% | 6 | 0.554 | 33.6 | 0.32% |
| 1 | 0.731 | 32.1 | 0.03% | 7 | 0.557 | 32.6 | 0.42% |
| 2 | 0.650 | 31.0 | 0.12% | 8 | 0.559 | 33.0 | 0.49% |
| 3 | 0.612 | 32.4 | 0.17% | 9 | 0.628 | 33.1 | 0.44% |
| 4 | 0.560 | 32.8 | 0.19% | 10 | 0.715 | 31.9 | 0.07% |
| 5 | 0.550 | 33.0 | 0.21% | 11 | 0.823 | 34.3 | 0.01% |

On the 100 held-out documents, explained variance ranges from 0.55 (layer 5) to 0.91
(layer 0). Without the skip path it falls to between 0.24 and 0.72 on the scan corpus.

The fit does not fall with position. On every layer it is lowest over positions 1–127 and
highest over positions 512–1,023 (for example 0.54 and 0.59 at layer 5, 0.80 and 0.88 at
layer 11). Read at `ln_2`'s input, or at its output without the gain and bias, the fit is below −11
on every layer.

The middle layers fit about half of the MLP output. The run used lr 2e-4, as the
[Qwen2.5-1.5B set](https://huggingface.co/sackfield/qwen2.5-1.5b-transcoders) did; the
[Qwen2.5-0.5B set](https://huggingface.co/sackfield/qwen2.5-0.5b-transcoders) used 1e-3 and fits
better. They serve as a learned-basis baseline for audits, not as a state-of-the-art
reconstruction.

## Use in openinterpretability

```bash
open-interpretability audit --model openai-community/gpt2 --dictionary gpt2-small-transcoders-1024 ...
```

They were trained with `scripts/train_transcoders.py`, from the notebook
`scripts/train_transcoders_gpt2_colab.ipynb`.
