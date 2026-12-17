---
license: mit
base_model: EleutherAI/pythia-70m
datasets:
- NeelNanda/pile-10k
tags:
- sparse-autoencoder
- transcoder
- interpretability
---

# Skip transcoders for Pythia-70m

One skip transcoder per layer (all 6) of
[EleutherAI/pythia-70m](https://huggingface.co/EleutherAI/pythia-70m), trained for
[openinterpretability](https://github.com/8W9aG/openinterpretability). Each one maps the MLP's input
to the MLP's output through 8,192 sparse latents plus a dense linear skip path.

The public Pythia-70m dictionaries are for `pythia-70m-deduped`, not for this model.

## Sites

Pythia uses a parallel block: the MLP reads the residual stream through its own norm, not
after the attention output is added.

- **Input:** the MLP's input, after `post_attention_layernorm` with its gain and bias (a forward
  pre-hook on `gpt_neox.layers[L].mlp`).
- **Output:** the MLP's output (the output of `gpt_neox.layers[L].mlp.dense_4h_to_h`), before it
  is added to the residual stream.

## Files

`layer_<L>.safetensors`, float32, with plain weights. No input or output scaling is left to
apply.

| Tensor | Shape |
|---|---|
| `W_enc` | [512, 8192] |
| `b_enc` | [8192] |
| `threshold` | [8192] |
| `W_dec` | [8192, 512] |
| `b_dec` | [512] |
| `W_skip` | [512, 512], stored [d_out, d_in] |

```python
pre = x @ W_enc + b_enc
acts = pre * (pre > threshold)  # JumpReLU
out = acts @ W_dec + b_dec + x @ W_skip.T
```

`layer_<L>.json` holds each layer's hyperparameters and held-out statistics. `train.jsonl` is
the training log, and `train.log` is the training run's console output.

The weights come from a second conversion of the training run's top-k checkpoint, with no new
training. The first conversion used one threshold per layer, and it lost 2.35 explained
variance in layer 5, so it wrote no weights for that layer. `train.log` ends with that first
conversion. The `layer_<L>.json` files and the weights are from the second conversion.

## Training

- **Architecture:** top-k (k = 32) during training. At export, the top-k activation is
  replaced by a JumpReLU with one threshold per latent. On held-out text, each latent first
  fires as often as it fires under top-k. Then all thresholds of a layer are multiplied by the
  one scale, from 1 to 3, that explains the most variance. Each `layer_<L>.json` records the
  scale. The decoder rows are unit norm.
- **Loss:** MSE plus AuxK (Gao et al. 2024), with k_aux = 256 and a coefficient of 1/32. A
  latent counts as dead once it has gone 2M tokens without firing.
- **Optimiser:** Adam, lr 2e-4, warmup then linear decay. Batches of 4,096 tokens, seed 0.
  Inputs and outputs are scaled to an average norm of √d during training. The scales are
  folded into the exported weights.
- **Data:**
  - [NeelNanda/pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k) at revision
    `127bfedc`.
  - 13,434,056 tokens, one pass, in 1,024-token pieces. Each piece's first token is skipped.
  - The 518 documents that openinterpretability's scan corpus draws from are excluded, so its
    audits run on text the transcoders never saw.
  - The last 100 documents are held out for validation.
- **Hardware:** one NVIDIA GeForce RTX 4070 Ti (12 GB), float32 model weights with TF32
  products. The run took 660 s (11 minutes), at about 20,000 tokens a second.

## Fit

The fit is measured on openinterpretability's scan corpus (its first 32 documents, through
position 1,024, 12,351 tokens, first token of each excluded). The weights are read through
openinterpretability's dictionary loader. The table gives the explained variance (EV) of the
MLP output under the exported JumpReLU, the mean number of active latents (L0), the threshold
scale, and the share of latents dead at the end of training.

| Layer | EV | L0 | Scale | Dead | EV without skip |
|---|---|---|---|---|---|
| 0 | 0.928 | 22.4 | 1.25 | 0.00% | 0.314 |
| 1 | 0.712 | 31.0 | 1.0 | 0.12% | 0.311 |
| 2 | 0.923 | 29.6 | 1.25 | 0.22% | 0.751 |
| 3 | 0.840 | 27.5 | 1.1 | 0.00% | 0.070 |
| 4 | 0.855 | 29.6 | 1.25 | 0.00% | 0.318 |
| 5 | 0.835 | 8.9 | 3.0 | 0.00% | −2.776 |

On the 100 held-out documents, EV ranges from 0.71 (layer 1) to 0.92 (layer 0), close to
these.

- **Position.** The fit does not fall with position, except at layer 2: there it is 0.96 over
  positions 1–127, and 0.76–0.77 over later positions.
- **Other sites.** Read at the norm's input (`resid_mid`), EV is between −3.2 and 0.71. Read at
  the norm's output without its gain and bias, EV is between −11.4 and 0.91. Each is below the
  fit at `mlp_in` on every layer. The margin is small at layer 2 (0.905 against 0.923).
- **Layer 5.** Its best threshold scale is 3.0, the largest that the trainer tries, so a
  larger scale may fit better. Only 17% of its latents fire on the held-out text, and its L0
  is 8.9. Its skip path matters most: without it, EV is −2.78.

They serve as a learned-basis baseline for audits, not as a state-of-the-art
reconstruction.

## Use in openinterpretability

```bash
open-interpretability audit --model EleutherAI/pythia-70m --dictionary pythia-70m-transcoders ...
```

They were trained with `scripts/train_transcoders.py`, from the notebook
`scripts/train_transcoders_pythia-70m_colab.ipynb`.
