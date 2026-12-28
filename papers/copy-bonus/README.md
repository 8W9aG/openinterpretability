# A one-parameter copy bonus improves LAMBADA without a benefit from ablation matching

Can explanations of a language model's mistakes help select training examples from outside a benchmark? We studied Pythia-70m on LAMBADA, where the model must supply the last word of a passage. We used a separate diagnosis split to find errors on words already in the passage. From another corpus we selected 20 examples on which the same interventions produced similar changes in the correct token’s log probability. We compared changes to the existing network, new units and a new layer. After the first weight change reduced accuracy, we tested a simpler rule that raises the score of each token in the prefix. We found that this rule corrected 108 errors and lost nine correct answers on 4,122 held-out items. On ARC-Easy it gained 22 answers and lost 27. A random sample of 20 errors of the same kind gave exactly the same item outcomes on both benchmarks. For this model, the behaviour suggested a useful rule, but the ablations gave no further advantage in choosing examples for that rule.

**Status:** Published 2026-12-28. Changes since are in the addenda at the end.

## Introduction

A reader who misses a word already on the page might benefit from more practice copying. A language model can learn to repeat the practice words while losing correct answers elsewhere. We ask which effect wins when the practice comes from another corpus. This tests one aspect of [question 2](../../docs/research-questions.md). Does the same neuron explanation still pass review after an update?

Our contributions are

- A comparison of practice passages selected by behaviour and by the measured effects of attention-head ablations.
- A paired count of changes in both directions for changes to existing weights, extra depth and extra width.
- A check on a second benchmark, ordinary text and the original test prompts of a sample of neuron explanations.

## Related work

Hase et al. (2023) showed that a fact can change after an edit away from the site where a localisation method places it. We ask a different question. Can the response to an intervention help select the examples to train on? Our [earlier study](../explanation-guided-fixes/README.md) compared prompts from templates for errors in which the model copied the wrong unit of measure. Here the model often fails to copy at all. The evaluation uses passages from a different source than the practice passages.

## Method

We used Pythia-70m (Biderman et al., 2023) in 32-bit precision on Apple MPS. A LAMBADA item passes if the model predicts every token of the last word given the preceding true tokens. We reserved 1,031 of 5,153 items for diagnosis with seed 15498. The remaining 4,122 items include words with more than one token.

### From failures to practice passages

The [diagnosis](../../docs/analyses/lambada-failure-families.md) compared 100 errors with 100 successes on single-token words. The candidate units were attention heads and individual neuron directions. A route lists the 20 units with the largest absolute attribution to the predicted answer. Jaccard overlap divides the number of shared units by the number of distinct units in either route. We linked routes above the 95th percentile for random sets (0.081). Mean Jaccard overlap was 0.187 between errors and 0.194 between errors and successes. All errors formed one connected group. We chose one behaviour instead. On 64 errors the correct token already appeared in the passage. We call this a missed copy.

A proxy is a passage from the analysis corpus and its next token. The [proxy search](../../docs/analyses/lambada-proxies.md) found 499 passages where that token appeared earlier. In 148 the correct token ranked second through thirtieth. These 148 proxies form the missed set. To measure a match, we took the 20 units most frequent in the 64 routes. All 20 were attention heads. We set each head in turn to its corpus mean. We measured the change in the correct token's log probability. For 20 proxies the cosine with the mean vector of changes on the 64 errors exceeded 0.475, the 95th percentile over 1,000 permutations of the mean vector. These 20 proxies form the matched set. This is evidence of a shared response to those interventions. It cannot identify a unique mechanism.

The random set contains 20 proxies drawn from the missed set without the ablation test. The surface set contains 148 passages drawn without reference to rank or ablation. We rejected any prompt or completion containing a full benchmark context after normalising case and spacing. None triggered the guard. No benchmark item entered the training objective. The diagnosis split informed proxy selection.

### Weight updates

B and C add a rank-one change to each selected feed-forward output matrix. B changes layers 3 to 5 and C changes all six. Depth adds a residual feed-forward layer with 64 hidden units after layer 5. Width adds 64 units in parallel with the last feed-forward layer. Depth normalises the residual stream before the new layer. Width reads the original layer's normalised input. Each change starts with zero output. We freeze the original parameters.

Each weight update uses 40 steps of Adam on next-token cross entropy. Each step samples 16 different proxies. The constant learning rate is 0.003. The annealed rate rises from one tenth of that value to the full rate over ten steps. It stays there through step 21 and falls to one twentieth by step 40. This schedule changes the size of updates, with no output gate at evaluation. We compare both schedules on the matched set. For the three other sets we use depth at the constant rate. The seed for sampling and initialisation is 15498.

### Measures

A gain is a previously wrong item that becomes correct. A loss is the reverse. Net gain is gains less losses. We divide it by the number of training proxies for sample efficiency. Each run concerns one behaviour, so net gain is also gain per behaviour. ARC-Easy selects the option with the largest total log probability on each of 2,376 questions. A tie goes to the first option.

We measure mean token KL divergence from the original distribution to the changed distribution on two 512-token corpus windows. These windows can overlap the proxy corpus. A pole is the positive or negative direction of a neuron's activation. We drew 24 poles with verified explanations at random. We repeated two checks on their stored test prompts at the original scale. Specificity measures rejection of hard negatives. Sensitivity measures detection of examples that should activate the pole. This sample checks internal activations. A change after the last block cannot affect those activations. We show endpoint counts because we did not measure trajectories during training.

### An exploratory output correction

The first B fit reduced the LAMBADA score. After seeing this result we specified a separate test in [the study log](https://github.com/8W9aG/openinterpretability/issues/15498#issuecomment-8164525019). The rule uses the behaviour that defined the group. It increases the logit of every distinct token in the prefix by a shared amount, the copy bonus. Repetition beyond the first appearance adds nothing. For a word of several tokens the prefix grows by one true token at each prediction. The correction never reads future tokens or padding. It changes no hidden state. During ordinary inference it would need a set of the token identifiers already seen.

We took one gradient step of size one from a zero copy bonus. Let $S$ be the set of prefix tokens, $y$ the target token and $p$ the original next-token distribution. The derivative of cross entropy with respect to the copy bonus at zero is $p(S) - \mathbf{1}[y \in S]$. Each proxy target occurs in its prefix. The fitted copy bonus is therefore the mean of $1-p(S)$ on the chosen set. No benchmark item determines this value. We used one step because a set of only copies gives no counterexample to increasing the copy bonus indefinitely. One step bounds the change at one logit unit.

The copy bonus can move a previously seen token above an unseen one. It cannot change the order of two previously seen tokens. This is a test of a narrow rule suggested by the diagnosis. It does not require the model to identify the referent of a name or the right object in a story.

## Does training on copies help on new passages?

The original model answered 915 of 4,122 items correctly (22.20%). Each comparison starts from this same model. Table 1 separates the two ways the score can change. The denominators are 3,207 originally wrong answers and 915 originally correct answers. A fit can gain many answers and still lose accuracy.

| Method | Train correct | Gains | Losses | Net gain | Net gain per proxy |
| --- | --- | --- | --- | --- | --- |
| B constant | 20/20 | 104 | 684 | -580 | -29.00 |
| B annealed | 20/20 | 87 | 702 | -615 | -30.75 |
| C constant | 20/20 | 23 | 874 | -851 | -42.55 |
| C annealed | 20/20 | 18 | 879 | -861 | -43.05 |
| Depth constant | 20/20 | 10 | 877 | -867 | -43.35 |
| Depth annealed | 20/20 | 7 | 906 | -899 | -44.95 |
| Width constant | 20/20 | 2 | 890 | -888 | -44.40 |
| Width annealed | 20/20 | 1 | 899 | -898 | -44.90 |
| Depth constant random | 19/20 | 2 | 876 | -874 | -43.70 |
| Depth constant missed | 58/148 | 13 | 770 | -757 | -5.11 |
| Depth constant surface | 106/148 | 25 | 697 | -672 | -4.54 |

**Table 1.** The rank-one changes lose more correct answers than they gain. Train correct counts correct training predictions after 40 steps. Rows without a set name use the 20 matches. Net counts held-out LAMBADA answers.

B at the constant rate corrected 104 answers, but lost 684. Changing all six matrices with C left just 64 correct. Both fits answered all 20 training examples correctly. Annealing reduced the divergence on ordinary text for these two methods while reducing the LAMBADA score further. The two measures need separate checks.

Extra capacity did not prevent interference. The matched depth and width fits each answered all 20 training prompts correctly. At a constant rate they answered only 48 and 27 test items correctly. The annealed versions answered 16 and 17. All four fits retained every sampled neuron explanation. The added layer follows the original network and the extra units run in parallel with its last feed-forward layer. These methods lose 877 to 906 of the 915 previously correct last words.

The choice of examples mattered for depth, though every set lost hundreds of correct answers. With 20 random missed copies it answered 41 test items correctly, compared with 48 for the 20 matches. The full missed set raised that count to 158, and the surface set to 243. These comparisons hold the number of steps constant. A proxy in a set of 20 therefore receives more updates on average than one in a set of 148. The difference cannot be attributed solely to the diversity of the examples.

## Does the copy bonus need the ablation test?

Table 2 shows that the smallest improvement with the copy bonus came from the surface set. It contains many passages whose next token the model already predicts correctly. The mean probability outside the prefix was 0.422 on that set. It was 0.644 on the missed set, 0.700 on the matched set and 0.702 on the random set. Thus the four fits differ only in how far they move the same group of logits.

| Method | Train correct | Gains | Losses | Net gain | Net gain per proxy |
| --- | --- | --- | --- | --- | --- |
| Copy bonus matched | 1/20 | 108 | 9 | +99 | +4.95 |
| Copy bonus missed | 18/148 | 102 | 8 | +94 | +0.64 |
| Copy bonus surface | 94/148 | 69 | 5 | +64 | +0.43 |
| Copy bonus random | 2/20 | 108 | 9 | +99 | +4.95 |

**Table 2.** The copy bonus gains 99 net answers with either sample of 20. Train correct counts training predictions after one step. Net counts held-out LAMBADA answers.

The random and matched sets have two passages in common. Both yield the same pass or fail decision on every item of both benchmarks. The matched set therefore supplies no extra correct answers over the random set in this comparison. This agreement concerns correctness. It does not require identical logits or even the same wrong prediction.

Training accuracy reverses the impression given by the test. The matched copy bonus answers only one of its own 20 examples correctly. LAMBADA accuracy rose by 2.40 percentage points to 24.60%. B at the constant rate answers every training example correctly and reduces test accuracy to 8.13%. A criterion that preferred the highest training score would choose the worse of these two methods.

## What changes outside LAMBADA?

The original model answered 893 ARC-Easy questions correctly. All 24 sampled neuron explanations passed both checks again before any update. Table 3 reports how many still passed.

| Method | ARC gains | ARC losses | ARC correct | KL | Poles kept |
| --- | --- | --- | --- | --- | --- |
| B constant | 233 | 396 | 730 | 7.7153 | 20 |
| B annealed | 238 | 381 | 750 | 6.5173 | 19 |
| C constant | 257 | 446 | 704 | 14.9277 | 12 |
| C annealed | 257 | 434 | 716 | 13.8388 | 16 |
| Depth constant | 206 | 368 | 731 | 4.4972 | 24 |
| Depth annealed | 218 | 417 | 694 | 8.6345 | 24 |
| Width constant | 243 | 488 | 648 | 15.7346 | 24 |
| Width annealed | 253 | 499 | 647 | 17.6674 | 24 |
| Depth constant random | 197 | 292 | 798 | 2.5521 | 24 |
| Depth constant missed | 186 | 267 | 812 | 1.1799 | 24 |
| Depth constant surface | 177 | 286 | 784 | 1.0541 | 24 |
| Copy bonus matched | 22 | 27 | 888 | 0.0279 | 24 (implied) |
| Copy bonus missed | 19 | 26 | 886 | 0.0236 | 24 (implied) |
| Copy bonus surface | 12 | 21 | 884 | 0.0101 | 24 (implied) |
| Copy bonus random | 22 | 27 | 888 | 0.0281 | 24 (implied) |

**Table 3.** The matched copy bonus changes 49 ARC-Easy outcomes despite a net loss of only five. KL is the mean divergence in natural log units per token. Poles kept counts explanations passing both checks out of 24. The count for the copy bonus follows from the unchanged neuron activations.

ARC-Easy accuracy fell from 37.58% to 37.37% for the matched copy bonus. A small net change can hide substantial disagreement about individual questions. The 22 gains compensate for most of the 27 losses in the aggregate. They cannot restore an answer on a specific question. The same distinction matters when counting loss of explanations. An unchanged explanation is evidence about activation on its own test prompts. It is silent about what the final score does with that activation.

## Discussion

A scalar trained on 20 passages leaves almost all the information about the next word in the original network. It uses the network's ordering within each of two sets and changes only their relative scores. The weight changes have many more ways to improve a training answer. The comparison suggests that restricting the possible changes may matter more than identifying examples with similar ablation effects. It cannot separate that restriction from the different numbers of steps or the scales of the updates.

The random comparison clarifies the role of the explanations. The original diagnosis suggested looking at missed copies. The ablation test then narrowed those copies to a particular subset. The results support the usefulness of the first observation for designing a rule. They give no evidence that the second step helped estimate its one parameter. A comparison with an independently proposed rule would be needed to measure the value of doing the diagnosis at all.

Sample efficiency depends on what counts as a sample. The 4.95 net answers per matched proxy describe the final fit. Finding those examples required a search through 499 sites and measurements on 200 diagnosis items. The random set also required the model's ranks but did not use ablation scores for selection. At equal accuracy this gives a reason to prefer the cheaper selection rule for this particular correction. Ratios per fitted example alone obscure that cost.

## Limitations

- The copy bonus is exploratory. Its design followed a poor result on the held-out split. Its score needs confirmation on fresh passages. We did not tune its value on the benchmark.
- A single draw of 20 controls cannot estimate variation across draws. Two of the random examples also passed the ablation test.
- We tested one model and one behaviour. The ablation test compares responses to individual units with an average over errors. It can miss interactions and differences among errors.
- The copy bonus preserves internal activations by design. A sample of 24 explanations and two text windows cannot establish broad safety for the weight changes. The windows come from the proxy corpus.
- We did not optimise learning rates, add a penalty for changes to ordinary text or search for a stopping point. The comparison concerns these fits only.

## Conclusion

A copy bonus estimated from ordinary passages gained 99 net answers on held-out LAMBADA and lost five on ARC-Easy. Matching the ablation effects of the errors gave the same item outcomes as drawing 20 missed copies at random. The result supports testing an explicit copying rule before fitting a larger change to this failure group.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).

- Hase, P., Bansal, M., Kim, B., & Ghandeharioun, A. (2023). *Does localization inform editing? Surprising differences in causality-based localization vs. knowledge editing in language models*. NeurIPS 2023. [arXiv:2301.04213](https://arxiv.org/abs/2301.04213).

## Appendices

### Reproduce

Codex (GPT-6) implemented the experiment and wrote this paper. Pythia-70m supplied the predictions. No language model graded the benchmark answers. The diagnosis and proxy data come from the linked analyses. The model revision is `a39f36b100fe8a5377810d56c3f4789b9c53ac42`. Use the registry at `5c8e0a9d8612156d31389fb863aa597d8afff0f0` to reproduce the sampled poles. The corpus hash is in the proxy file. Run from the repository root with the corpus available as `corpus.jsonl`.

```sh
uv sync --frozen
uv run open-interpretability fix diagnose --out diagnosis
uv run open-interpretability fix proxies --diagnosis diagnosis/diagnosis.jsonl --out proxies
uv run open-interpretability fix benchmark --device mps \
  --proxies docs/analyses/lambada-proxies.jsonl --out repairs.jsonl
uv run python scripts/copy_bonus.py --device mps --out bonus.jsonl
cat repairs.jsonl bonus.jsonl > results.jsonl
```

The last two runs use the stored proxy set so that the fits have identical inputs. Each benchmark field in [the results](results.jsonl) holds one bit per item in file order after the split. A one means correct. The registry field follows sample order. The original CUDA records give 914 and 892 correct on these same subsets. The fresh MPS run differs on one item each. Hardware and batching both changed. We use the fresh baseline throughout.

### Denominators

Table 4 gives the rate of gains among original errors, the rate of losses among original successes and overall LAMBADA accuracy. The last column divides net answers by the number of changed matrices for B and C, new layers for depth, new units for width or scalars for the copy bonus. The units differ across methods. B fits 7,680 parameters and C fits 15,360. The new layer and the new units each fit 66,112 parameters.

| Method | Gain rate | Loss rate | Accuracy | Net per component |
| --- | --- | --- | --- | --- |
| B constant | 3.24% | 74.75% | 8.13% | -193.33 |
| B annealed | 2.71% | 76.72% | 7.28% | -205.00 |
| C constant | 0.72% | 95.52% | 1.55% | -141.83 |
| C annealed | 0.56% | 96.07% | 1.31% | -143.50 |
| Depth constant | 0.31% | 95.85% | 1.16% | -867.00 |
| Depth annealed | 0.22% | 99.02% | 0.39% | -899.00 |
| Width constant | 0.06% | 97.27% | 0.66% | -13.88 |
| Width annealed | 0.03% | 98.25% | 0.41% | -14.03 |
| Depth constant random | 0.06% | 95.74% | 0.99% | -874.00 |
| Depth constant missed | 0.41% | 84.15% | 3.83% | -757.00 |
| Depth constant surface | 0.78% | 76.17% | 5.90% | -672.00 |
| Copy bonus matched | 3.37% | 0.98% | 24.60% | +99.00 |
| Copy bonus missed | 3.18% | 0.87% | 24.48% | +94.00 |
| Copy bonus surface | 2.15% | 0.55% | 23.75% | +64.00 |
| Copy bonus random | 3.37% | 0.98% | 24.60% | +99.00 |

**Table 4.** The matched copy bonus corrects a larger fraction of errors than the fraction of successes it loses. All rates refer to the same 4,122 LAMBADA items.
