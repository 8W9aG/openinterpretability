# Does a fine-tune keep more neuron explanations if its update avoids the poles' input weights?

Fine-tuning changes the neurons that explanations describe, and the methods that guard a model against forgetting protect its outputs, not its hidden units. An explanation, however, names the units that it describes, so a fine-tune could be told to leave those units alone. We tested this on Qwen2.5-0.5B. Before each optimiser step of a sentiment fine-tune, we removed from the gradient of each explained pole's two input weight rows its component along the pole's own activation gradients, and we re-tested 475 passing explanations afterwards. We found that the projection does not help. Over three seeds, the fine-tune with no projection keeps 80.9% of the explanations and the projected fine-tune 81.1% (McNemar $p = 0.95$). Projecting off random neurons keeps 82.8%, and projecting off the model's output gradients keeps 81.1%. Protecting half of the poles raises the share of the protected half from 80.1% to 82.3%, which is within noise ($p = 0.20$), and the other half is unchanged. Every arm reaches the plain fine-tune's loss in the same number of steps. We conclude that the update of a narrow fine-tune does not flip explanations through the weights that it shares with their input rows, so a later protection has to name other weights.

**Status:** Published 2026-12-25. Changes since are in the addenda at the end.

## Introduction

A neuron explanation is a sentence that says when a neuron fires, and it is useful only while the model stays as it was tested. Fine-tuning does not leave it so. After one narrow fine-tune of Qwen2.5-0.5B, about a fifth of the passing explanations fail their tests again ([sequential tuning](../sequential-tuning/README.md)). Two natural predictors of which ones fail do not work. The diagonal Fisher information of the base model has an AUC of 0.475 for the poles that flip, and the base-to-instruct output KL has 0.49 to 0.54 ([Fisher and keep](../fisher-keep/README.md)). Importance scores that are computed before the change do not find the units that it breaks.

The methods that protect a model during continual learning guard its outputs. Orthogonal Gradient Descent stores the gradients of the outputs on earlier examples, and projects each new gradient to be orthogonal to them, so that the earlier outputs do not change to first order (Farajtabar et al., 2020). Gradient Episodic Memory constrains the update so that the loss on a memory of earlier examples does not rise (Lopez-Paz & Ranzato, 2017). AlphaEdit projects an edit onto the null space of the keys of knowledge that must be preserved (Fang et al., 2025). None of them keeps a hidden unit fixed, because a unit's activation can change while the outputs stay put. Farajtabar et al. (2020) note that further gradients can be added to the stored set, so the activation gradients of a unit are a possible addition. An explanation names the units that it describes. The protection can therefore name them directly, and no predictor is needed.

This paper asks whether it works: does a fine-tune keep more explanations, at the same task gain, if each update is projected off the activation gradients of the explained poles? Its contributions are these:

- A projection of the update of each explained pole's two input weight rows off a low-rank basis of that pole's activation gradients, computed in closed form on the pole's own contexts.
- A test of this projection on the sentiment stage of the sequential-tuning paper, with three seeds. It has a plain fine-tune and two controls. One control projects off the same number of random neurons from the same layers. The other is Orthogonal Gradient Descent's projection off output gradients.
- A held-out check: a projection that protects half of the poles, so that the keep share of the other half measures whether protection spreads.
- A null result with its intervals: no arm keeps reliably more than the plain fine-tune, and the task gain is the same.

The paper bears on research question 4, how far an explanation carries to a changed model ([research questions](../../docs/research-questions.md)), and on the interference reports that this repository builds on the same keep test.

## Related work

**Protecting outputs.** Orthogonal Gradient Descent stores the output gradients of earlier tasks and projects the gradient of a new task off them (Farajtabar et al., 2020). Gradient Episodic Memory keeps a memory of earlier examples and solves a small quadratic programme so that no past loss rises (Lopez-Paz & Ranzato, 2017). Both guard what the network says. Our *output* arm is the first of them, applied to the same weight rows as the other arms, so that the projection is the only difference.

**Protecting by weight space.** AlphaEdit edits a model's weights in the null space of the keys of the knowledge to preserve, so that the edit leaves those keys' outputs unchanged (Fang et al., 2025). Its protection is exact for the keys that it names, in the layer that it edits. Ours is cheaper and local: it protects one neuron's input rows against the directions along which that neuron's activation changes.

**Forgetting in sequences of fine-tunes.** Luo et al. (2023) measure the loss of benchmark skill over a sequence of instruction tasks. The sequential-tuning paper replaces the benchmarks with the tested explanations. Its first stage costs the most, which is why we test the protection on that stage alone.

## Method

**Model and poles.** The model is Qwen2.5-0.5B (Yang et al., 2024), in float32. Following Cammarata (2026), a *pole* is one sign of an MLP neuron's activation, positive or negative. An explanation is a sentence that says when the pole fires. It is *passing* when it passed our adversarial review. In that review, a second model wrote test prompts meant to break it. The explanation then had to reach a specificity of at least 0.80 on hard negatives and a sensitivity of at least 0.60 on positive prompts. The set holds 477 poles, and 475 of them pass on the unchanged model, so every share is out of 475. A pole *keeps* after a fine-tune when its explanation still passes its own test prompts, with the firing line scaled by the ratio of the pole's maximum after the fine-tune to its maximum before. The test reads one 20,000-token sample of the scan corpus. This is the keep test of the sequential-tuning paper.

**The fine-tune.** The fine-tune is the first stage of the sequential-tuning paper. It trains every weight on 2,000 pairs from SST-2 (Socher et al., 2013), a sentence and its sentiment label, for two epochs at 8 pairs a step, which is 500 steps. The optimiser is AdamW (Loshchilov & Hutter, 2019) at a constant learning rate of $2 \times 10^{-5}$, the rate of Luo et al. (2023). A *seed* sets which pairs are drawn and their order. We ran seeds 0, 1 and 2.

**The activation gradient of a pole.** The activation of a neuron in the MLP of a layer is

$$
a = \mathrm{silu}(g)\, u, \qquad g = w_g \cdot x, \quad u = w_u \cdot x,
$$

where $x$ is the MLP's input at one token, $w_g$ is the neuron's row of the gate projection and $w_u$ its row of the up projection. The gradients of the pole's strength, $s = \pm a$ with the sign of the pole, with respect to the two rows are therefore known in closed form:

$$
\frac{\partial s}{\partial w_g} = \pm\, \mathrm{silu}'(g)\, u\, x, \qquad \frac{\partial s}{\partial w_u} = \pm\, \mathrm{silu}(g)\, x.
$$

For each pole we took its contexts: up to 20 texts, namely its top examples and then its positive test prompts. In each text we kept the tokens whose strength reached a quarter of the text's peak, at most 8, and stacked their gradients for each of the two rows. We kept the top 8 right singular vectors of each stack as an orthonormal basis $B$ of the *protected directions* of that row.

**The projection.** After the gradients of a step are summed and before the optimiser step, the gradient $\nabla$ of each protected row loses its component in its basis:

$$
\nabla \leftarrow \nabla - B^\top B \nabla .
$$

This guards only each pole's own two input rows, which are 2 of the weights on which the pole depends. It leaves earlier layers' weights alone, because a gradient of one pole with respect to all weights below it has the size of the model, and the set holds 477 poles.

**The arms.** Five runs start from the same weights:

- *plain*: the fine-tune as it is.
- *projected*: the projection for all 477 poles, which is 954 rows.
- *projected half*: the projection for the half of the poles whose slug hashes to an even byte. This arm gives a held-out half, the poles that were not protected.
- *random*: the projection for 477 random neurons of the same layers, each with the contexts and the sign of the pole that it stands in for. A random neuron is not a pole of the set.
- *output*: the projection of the same 954 rows off the gradient of the model's top next-token log-probability, on 128 random contexts of the poles. This is Orthogonal Gradient Descent's projection (Farajtabar et al., 2020), with the same rank of 8.

**Measures.** Each run has four measures. They are the keep share with a 95% Wilson interval, the held-out loss on 200 SST-2 pairs, the zero-shot accuracy on all 2,376 ARC-Easy questions (Clark et al., 2018), and the steps to the plain run's final loss. The last is the first step at which the mean of the last 50 training losses is at most the plain run's mean over its last 50 steps, with the same seed. Every comparison of keep is paired by pole and seed. The test is an exact McNemar test. It is a two-sided binomial test at one half on the pairs that differ.

**Figures.** The paper has one figure. It shows the keep shares, and no quantity moves over time, so it has no animation.

## Does projecting off the poles' gradients keep more explanations?

**Setup.** Each arm ran with three seeds. The projected arms protected 954 rows, and the half arm 476.

**Result.** The plain fine-tune keeps 392, 385 and 376 of 475 explanations in the three seeds, which is 80.9% in all (Table 1, Figure 1). The projected fine-tune keeps 402, 377 and 376, which is 81.1%. Over 1,425 pole readings, 111 explanations keep with the projection only and 109 keep without it only, so the exact test gives $p = 0.95$. In no single seed does the test reach significance ($p = 0.31$, $0.42$ and $1.00$). The projection does not change which explanations keep, and it does not change how many.

| Arm | Keeps by seed (of 475) | Share | ARC-Easy | Held-out loss | Steps to the plain loss |
| --- | --- | --- | --- | --- | --- |
| plain | 392, 385, 376 | 0.809 | 0.513 | 0.231 | 275, 287, 277 |
| projected (all) | 402, 377, 376 | 0.811 | 0.534 | 0.287 | 281, 284, 289 |
| projected (half) | 389, 387, 385 | 0.815 | 0.541 | 0.201 | 277, 290, 275 |
| random neurons | 381, 402, 397 | 0.828 | 0.524 | 0.253 | 279, 288, 261 |
| output gradients | 388, 386, 382 | 0.811 | 0.522 | 0.217 | 280, 283, 275 |

**Table 1.** Each arm's keep count in each seed, its pooled keep share, its mean ARC-Easy accuracy, its mean held-out SST-2 loss in nats, and its steps to the plain run's final training loss in each seed.

![Projecting the update off the poles' input rows keeps no more explanations than a plain fine-tune. Each mark is one seed's share of the passing explanations that still pass their tests, with a 95% interval, in five rows that differ in what the update is projected off.](media/keep.svg)

**Figure 1.** Projecting the update off the poles' input rows keeps no more explanations than a plain fine-tune. Each mark is one seed's share of the passing explanations that still pass their tests, with a 95% interval. The rows differ in what the update is projected off.

**Reading.** The shares of the arms lie between 0.809 and 0.828, a spread of 27 explanations of 1,425. The sequential-tuning paper found that two seeds of one fine-tune already disagree on about one explanation in seven. The protection is therefore well inside the noise of a fine-tune. The task gain is the same: each arm reaches the plain run's final loss in 261 to 290 steps, and the held-out losses and ARC-Easy accuracies of the arms overlap across seeds. So the projection costs no task gain, and it gains no explanations.

## Do the explanations name what to leave alone?

**Setup.** If the explanations named the parts of the model that a change should leave alone, a projection off them would keep more than a projection off the same number of random neurons, and more than a projection off output gradients.

**Result.** It does not. Pooled over seeds, the projected arm keeps 100 explanations that the random control loses, and the control keeps 125 that the projected arm loses ($p = 0.11$). The seeds disagree. In seed 0 the projected arm is ahead (51 and 30, $p = 0.026$), whereas in seeds 1 and 2 the random control is ahead (47 and 22, $p = 0.004$, and 48 and 27, $p = 0.020$). So the random neurons are, if anything, slightly ahead, and the projection onto the explained poles is not better. Against the output projection the pooled counts are 116 and 117 ($p = 1.0$), and in no seed does the test reach 0.05.

**Reading.** The explained poles are not special as protected units. A projection of the same size off the output, or off neurons that have no explanation, keeps as many. Because the random control matches the layers, the contexts and the signs of the poles, the result does not come from where the neurons lie.

## Does protection spread to poles that were not protected?

**Setup.** The half arm protects one half of the poles, so the keep share of that half measures protection, and the share of the other half measures whether it spreads.

**Result.** On the protected half of 708 readings, the half arm keeps 583 explanations against 567 for the plain fine-tune. Of the poles that differ, 77 keep with protection only and 61 without it only ($p = 0.20$). On the other half, 717 readings, the half arm keeps 578 against 586 (52 and 60, $p = 0.51$). The random control, with the half's layers and contexts, keeps 585 on the protected half and 595 on the other half.

**Reading.** The protected half gains 16 explanations of 708, and the random control gains 18. That is the size of the noise, so the data give no sign that protection helps even the poles that it names, and no sign that it spreads. The direction of the protected half's gain is the one that we hoped for, but it needs a larger test than three seeds of one stage to separate from noise.

## Discussion

The results agree with two earlier findings of this repository. Importance scores computed before a change do not predict which explanations flip (Fisher and keep). Also, a random change of the same norm flips about as many explanations as a real fine-tune ([random change keep](../random-change-keep/README.md)). If the flips came from a few weights on which the explanations depend, a projection off those weights would have reduced them. It did not, so the flips do not come mainly through the pole's own input rows in the directions that the pole's activation depends on. Three routes remain. They are the weights of earlier layers that feed the pole, the changes of the residual stream's scale that move a pole across its firing line, and the firing line itself, which the keep test sets from the pole's maximum.

The null result also bears on Orthogonal Gradient Descent. Its projection off output gradients, applied to the same rows, keeps no more than the plain run, which means that a guard of the outputs does not guard these hidden units either, at the rank that we tested. A larger rank could change this, and we did not test one.

## Limitations

- The projection guards two rows for each pole: the gate row and the up row of the neuron. Earlier layers' weights are not protected, so a pole can still change through them. A projection that guards them needs gradients of the size of the model for each pole, or a low-rank sketch of them.
- The test covers one model, one task and one stage: the first stage of the sequential-tuning paper. The later stages and the instruct model are untested.
- The basis has rank 8 and is taken once, from the base weights. A basis that is renewed during the fine-tune, as Orthogonal Gradient Descent's is renewed between tasks, could follow the changing activation gradients.
- Three seeds give pooled tests on 1,425 pole readings, but the seeds are not independent draws of the poles, so the pooled $p$ values are approximate. The seed-level spread is the safer guide.
- The held-out loss differs by seed far more than by arm (0.13 to 0.53 nats). We did not tune the learning rate for any arm.
- Contexts are from the review: the poles' top examples and positive test prompts. The keep test reads the same positive prompts, so the protected poles are protected on the prompts that test them. That favours the protection, and it still did not help.

## Conclusion

A fine-tune that projects its update off the activation gradients of the explained poles' input rows keeps 81.1% of 475 explanations, against 80.9% for a plain fine-tune, at the same task gain. Projecting off random neurons or off output gradients keeps as many, and the poles that the projection protects gain no more than the noise. So, in this setting, the explanations do not name the weights whose change breaks them, and a protection has to look beyond each pole's own input rows. The follow-up that we see is to protect the upstream weights of the poles with a low-rank sketch, and to renew the basis during the fine-tune.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 reasoning challenge*. Preprint. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Fang, J., Jiang, H., Wang, K., Ma, Y., Shi, J., Wang, X., He, X., & Chua, T.-S. (2025). *AlphaEdit: Null-space constrained knowledge editing for language models*. ICLR 2025. [arXiv:2410.02355](https://arxiv.org/abs/2410.02355).
- Farajtabar, M., Azizan, N., Mott, A., & Li, A. (2020). *Orthogonal gradient descent for continual learning*. AISTATS 2020. [arXiv:1910.07104](https://arxiv.org/abs/1910.07104).
- Lopez-Paz, D., & Ranzato, M. (2017). *Gradient episodic memory for continual learning*. NeurIPS 2017. [arXiv:1706.08840](https://arxiv.org/abs/1706.08840).
- Loshchilov, I., & Hutter, F. (2019). *Decoupled weight decay regularization*. ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).
- Luo, Y., Yang, Z., Meng, F., Li, Y., Zhou, J., & Zhang, Y. (2023). *An empirical study of catastrophic forgetting in large language models during continual fine-tuning*. Preprint. [arXiv:2308.08747](https://arxiv.org/abs/2308.08747).
- Socher, R., Perelygin, A., Wu, J., Chuang, J., Manning, C. D., Ng, A., & Potts, C. (2013). *Recursive deep models for semantic compositionality over a sentiment treebank*. EMNLP 2013. [aclanthology.org/D13-1170](https://aclanthology.org/D13-1170/).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. Preprint. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### A. Reproduce

Each run reads every passing pole of Qwen2.5-0.5B from `wiki/`, and resumes from the results file after a stop.

    uv run python scripts/protected_tuning.py --out papers/protected-tuning/results.jsonl
    uv run python scripts/paper_figures.py

The seeds are 0, 1 and 2. `results.jsonl` holds a `stage` row for each arm and seed, a `pole` row for each pole, arm and seed, the per-step training losses, and the analysis rows (`keep`, `compare` and `speed`).

### B. Who did the work

A model, Claude Sonnet 5.5 in Claude Code, wrote the plan, the code, the analysis and the text. The agents of this repository wrote and reviewed the explanations and their test prompts.
