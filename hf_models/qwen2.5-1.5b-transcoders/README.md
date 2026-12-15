---
license: mit
base_model: Qwen/Qwen2.5-1.5B
datasets:
- NeelNanda/pile-10k
tags:
- sparse-autoencoder
- transcoder
- interpretability
---

# Skip transcoders for Qwen2.5-1.5B

One skip transcoder per layer (all 28) of
[Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), trained for
[openinterpretability](https://github.com/8W9aG/openinterpretability). Each one maps the MLP's input
to the MLP's output through 24,576 sparse latents plus a dense linear skip path.

## Sites

- **Input:** the MLP's input, after `post_attention_layernorm` with its gain (a forward
  pre-hook on `model.layers[L].mlp`).
- **Output:** the MLP's output (`model.layers[L].mlp` forward output), before it is added to
  the residual stream.

## Files

`layer_<L>.safetensors`, float32, with plain weights. No input or output scaling is left to
apply.

| Tensor | Shape |
|---|---|
| `W_enc` | [1536, 24576] |
| `b_enc` | [24576] |
| `threshold` | [24576] |
| `W_dec` | [24576, 1536] |
| `b_dec` | [1536] |
| `W_skip` | [1536, 1536], stored [d_out, d_in] |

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
  - 13,496,316 tokens, one pass, in 1,024-token pieces. Each piece's first token is skipped.
  - The 518 documents that openinterpretability's scan corpus draws from are excluded, so its
    audits run on text the transcoders never saw.
  - The last 100 documents are held out for validation.
- **Hardware:** one NVIDIA A100-SXM4-40GB on Colab, float32 model weights with TF32 products.
  The run took 12,241 s (3.4 h). It logged one CUDA out-of-memory warning near its end and
  finished normally.

## Fit

The fit is measured on openinterpretability's scan corpus (its first 32 documents, 11,607
tokens, first token of each excluded). The weights are read through openinterpretability's
dictionary loader. The table gives the explained variance of the MLP output under the exported
JumpReLU, the mean number of active latents (L0), and the share of latents dead at the end of
training.

| Layer | EV | L0 | Dead | Layer | EV | L0 | Dead |
|---|---|---|---|---|---|---|---|
| 0 | 0.807 | 35.4 | 0.02% | 14 | 0.510 | 29.4 | 0.04% |
| 1 | 0.542 | 30.1 | 0.02% | 15 | 0.523 | 28.3 | 0.06% |
| 2 | 0.625 | 30.5 | 0.02% | 16 | 0.501 | 30.0 | 0.20% |
| 3 | 0.571 | 27.5 | 0.02% | 17 | 0.537 | 30.5 | 0.52% |
| 4 | 0.534 | 27.7 | 0.16% | 18 | 0.532 | 30.7 | 0.37% |
| 5 | 0.478 | 25.2 | 0.17% | 19 | 0.593 | 30.7 | 0.37% |
| 6 | 0.493 | 26.1 | 0.42% | 20 | 0.532 | 30.8 | 0.35% |
| 7 | 0.500 | 28.7 | 0.36% | 21 | 0.576 | 29.0 | 0.31% |
| 8 | 0.509 | 28.5 | 0.44% | 22 | 0.602 | 29.6 | 0.25% |
| 9 | 0.471 | 29.0 | 0.26% | 23 | 0.568 | 28.3 | 0.09% |
| 10 | 0.495 | 29.6 | 0.29% | 24 | 0.528 | 29.7 | 0.01% |
| 11 | 0.507 | 27.2 | 0.19% | 25 | 0.481 | 30.8 | 0.00% |
| 12 | 0.513 | 28.0 | 0.18% | 26 | 0.473 | 32.5 | 0.00% |
| 13 | 0.464 | 29.8 | 0.10% | 27 | 0.812 | 33.3 | 0.00% |

On the 100 held-out documents, explained variance ranges from 0.50 (layer 13) to 0.84
(layer 27). Without the skip path it falls to between 0.07 and 0.31 on the scan corpus, except
at layer 0 (0.66).

These dictionaries fit less well than the
[Qwen2.5-0.5B set](https://huggingface.co/sackfield/qwen2.5-0.5b-transcoders) (0.59–0.93), which
trained with lr 1e-3 on the same tokens. Most middle layers fit about half of the MLP output.
They serve as a learned-basis baseline for audits, not as a state-of-the-art reconstruction.

## Use in openinterpretability

```bash
open-interpretability audit --model Qwen/Qwen2.5-1.5B --dictionary qwen2.5-1.5b-transcoders ...
```

They were trained with `scripts/train_transcoders.py`, from the notebook
`scripts/train_transcoders_qwen2.5-1.5b_colab.ipynb`.
