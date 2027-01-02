# Softmax Linear Units

**Citation.** Nelson Elhage, Tristan Hume, Catherine Olsson, Neel Nanda, Christopher Olah and 28 co-authors (Anthropic). "Softmax Linear Units". *Transformer Circuits Thread*, 27 June 2022, [transformer-circuits.pub/2022/solu](https://transformer-circuits.pub/2022/solu/index.html). No code, weights or license text appear in the HTML.

**Status.** Planned. Open issues #16472 and #16476 study activation-level sparsity and competition during pretraining. SoLU provides a key warning about normalization smuggling superposition into small activations. No code, skill or protocol here depends on it yet.

**Read.** On 2027-01-02 a reading subagent fetched the full HTML text of `index.html`. It read Sections 1 through 8, Author Contributions, Acknowledgments, Citation Information, both post-publication update/caveat boxes and all figure captions verbatim. It did not inspect the 13 embedded PNG images, so exact plotted numbers from Figures 1, 2, 4 and 9 remain unread.

## Summary

**Claim.** Replacing MLP activations with $\text{SoLU}(x) = x \cdot \text{softmax}(x)$ plus LayerNorm keeps loss within ±0.01 nats. It raises quick-inspection interpretable neurons from ~35% to ~60% up to 40 layers. Gains shrink at 50B parameters, and LayerNorm hides superposition in small activations.

**Method.**

- **Activation.** Pure $\text{SoLU}(x) = x \cdot \text{softmax}(x)$ adds lateral inhibition across MLP neurons. To recover lost performance, the authors add a post-activation LayerNorm: $f(x) = \text{LN}(x \cdot \text{softmax}(x))$. Evaluators judge interpretability on the pre-LayerNorm activations.
- **Models and baseline.** GPT-3/Gopher-style transformers from 1 layer (~10M parameters) to 64 layers (~50B parameters) on an unnamed internal corpus (8,192 context, rotary and mixed dense/sparse attention). Interpretability evaluates 1L, 16L, 24L, 40L and 64L models plus a 16L baseline with extra LayerNorm only.
- **Evaluation.** Validation loss (expressed as equivalent model-size multiplier) and 7 downstream tasks (LAMBADA, OpenBookQA, ARC, HellaSwag, MMLU, TriviaQA, arithmetic). Three blinded authors inspect 20 top-activating snippets for 1–2 minutes across 660 neurons (60 per model/condition). They mark INTERPRETABLE when one rule explains ≥80% of strongest firings.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| Pure SoLU (no extra LN) matches a 30%–50% smaller model | Loss degradation across model sizes, worse at scale (Section 4.3) |
| SoLU + LN stays within 0.95×–1.05× model size (±0.01 nats, <1% slower) | 10M to 50B parameters, with 1.01× at 50B (Section 5) |
| Interpretable neurons rise from ~35% to ~60% (1.7×, +25 pp) | 1L, 16L, 24L and 40L models, $n = 60$ neurons each (Section 6.2) |
| Interpretable neurons at 64L (50B): 42% (SoLU) vs. 33% (baseline) | Sharp drop in gain at 50B scale, $n = 60$ each (Section 6.2) |
| 16L extra-LN-only control lands halfway between baseline and SoLU | $n = 60$ neurons. Exact number appears only in Figure 4 (Section 6.2) |

## Where the claims go beyond the evidence

- **Extra LayerNorm smuggles superposition into weak activations.** Pure SoLU loses 30%–50% effective model size. Adding LayerNorm recovers loss partly by rescaling small distributed activations, creating hidden non-neuron-aligned features (Section 6.4).
- **Top-activation inspection misses low activations and false positives.** Evaluators read only top-activating snippets for 1–2 minutes with no negative examples or causal checks. A post-publication Caveat in Section 6.1 explicitly disavows this metric for guiding architectural experiments.
- **No seeds, intervals, inter-rater kappa or untrained nulls.** Each model size is a single run with no hyperparameter sweep and no confidence intervals on $n = 60$ neuron counts. One of three annotators scored baseline much lower (~20% vs. ~40%), with no formal agreement statistic reported.
- **Gains collapse at 64L (50B) and half the 16L gain comes from LayerNorm alone.** The 16L extra-LN control reaches roughly halfway to SoLU without changing the activation function, and the 50B gap shrinks to 9 points (42% vs. 33%).
- **Proprietary models and corpus with no public code.** The authors release neither the training corpus nor model weights, preventing direct replication.

The authors candidly report the LayerNorm superposition leak, the 50B transition, the single-architecture scope and the post-publication Caveat on top-example scoring.

## Use in this repo

- **Critical warning for sparsity arms in #16476.** Any activation-sparsity or competition arm that adds post-activation normalization can look cleaner on top activations while hiding distributed computation in weak activations. That directly connects to `papers/below-the-line/`, which measures whether verified explanations hold between 0.05× and 0.25× max.
- **Supports our causal and adversarial evaluation over top-example inspection.** In #16474 and #16478, we evaluate candidate losses with SVA $k_{50}$ circuits and 64 layer-matched random nulls. We also run adversarial hard negatives rather than top-activating snippets alone.
- **Do not add SoLU without an LN-only ablation.** If #16476 tests lateral-inhibition activations, it must separate the activation change from any added normalization layer.
- **No change to the protocol.** Nothing here changes the review gates or `PROTOCOL_VERSION`.
