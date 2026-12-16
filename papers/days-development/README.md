# When Pythia-70m learns to copy the first clause's unit

Pythia-70m answers "A week has seven days and a year has twelve" with " days": it copies the first clause's unit. Olsson et al. (2022) found that in-context copying appears abruptly, at the point in training where induction heads form. We asked whether this wrong copy appears at the same point. At 25 public checkpoints of Pythia-70m, we measured the answer, every head's induction score and the effect of switching sets of heads off. Up to step 512, no head has an induction score above 0.034, and at steps 256 and 512 " months" leads " days". At step 1,000, the next checkpoint, L3/H6 has an induction score of 0.93, and " days" is the top token at probability 0.43. From then on, the copied unit leads on all six wrong prompts of its kind at every checkpoint. So the copy appears with the induction heads, inside one interval between checkpoints. The heads that carry the copy change during training. At step 1,000, switching off four induction heads of layer 3 raises the gap between " months" and " days" by 3.19 logits. Switching off the final model's three copy heads changes nothing. Those heads carry a part of the copy only from step 96,000.

**Status:** Preprint. Work left: #13609 (the same measures on the nine PolyPythias seeds of Pythia-70m).

## Introduction

An earlier study explained one wrong answer of Pythia-70m (`papers/copy-first-unit/`). The model answers "A week has seven days and a year has twelve" with " days", not " months". It copies the unit of the first clause. Three attention heads, L3/H3, L4/H0 and L4/H7, carry the copy in the final model. A route through them passed an adversarial review (#4781). That study described the model at the end of its training. It did not say when the copy appears, or whether the right answer led before it.

Olsson et al. (2022) give a prediction. In their models, in-context learning develops "abruptly in a narrow window early in training". In the same window, induction heads form. An induction head completes the pattern $[A][B] \dots [A] \to [B]$. The " days" answer is a fuzzy form of that pattern: " twelve" takes the place of " seven", and the head copies the token after it. If the copy is the work of induction heads, it should appear when they form. Pythia publishes the checkpoints of its training run (Biderman et al., 2023), so the prediction can be tested on the same model. This paper tests it. It bears on research question 7, when the parts of a model form during training ([research questions](../../docs/research-questions.md)). It also bears on question 0, because an explanation of the final model does not tell which heads carried the same behaviour earlier.

The paper's contributions are these:

1. **The copy appears with the induction heads.** Up to step 512, the highest induction score of any head is 0.034. At step 1,000, L3/H6 has 0.93 and L3/H1 has 0.90. The gap $\mathrm{logit}(\text{months}) - \mathrm{logit}(\text{days})$ goes from +0.78 at step 512 to −1.42 at step 1,000. *Limit:* Pythia has no checkpoint between steps 512 and 1,000, so the two events are placed only to within that interval.
2. **The right unit led before the copy, on five prompts of six.** At steps 256 and 512, " months" leads " days". Before step 1,000, the right unit leads at one checkpoint or more on five of the six wrong prompts. From step 1,000, the copied unit leads on all six at every checkpoint. *Limit:* before step 256 the model's top tokens are punctuation, so a lead there compares two improbable tokens.
3. **The heads that carry the copy change.** At step 1,000, switching off L3/H6, L3/H5, L3/H1 and L3/H0 raises the gap by 3.19. Switching off the three copy heads changes it by 0.00. From step 96,000, the copy heads raise it by 1.22 to 1.32, and L4/H7 gives at least 0.98 of its attention to the copied unit. *Limit:* to switch a head off, we set its output to zero, which is not a mean ablation.
4. **Olsson et al.'s in-context learning score does not show the change here.** Its value is −0.21 at step 1,000, but it is −0.19 at step 128 and +0.13 at step 32. *Limit:* we measured it on 200 documents, and its noise is as large as the change.

## Related work

Olsson et al. (2022) define induction heads and give six arguments that they carry most in-context learning. In their models, the heads form in a phase change, at roughly 2.5 to 5 billion training tokens. For their small models, the paper's Model Details section puts the change at 1 to 3 billion tokens. Their score of in-context learning is the loss at the 500th token of a context minus the loss at the 50th. Biderman et al. (2023) released the Pythia suite with 154 checkpoints for each model: step 0, the powers of two up to step 512, and then each 1,000th step to 143,000. van der Wal et al. (2025) trained nine more runs of each small Pythia model, with other seeds. Kotha et al. (2024) study how training replaces one solution with another. In their Appendix C.3, a model trained on one regression task first behaves like ridge regression, near step 500. By step 5,000 it changes to the task's own solution.

## Method

**Model.** EleutherAI/pythia-70m, in float32 on the CPU, with eager attention. We read 25 checkpoints: steps 0, 16, 32, 64, 128, 256, 512 and 1,000, each 1,000th step from 2,000 to 10,000, and steps 12,000, 16,000, 24,000, 32,000, 64,000, 96,000, 128,000 and 143,000. The steps between 1,000 and 10,000 are dense, because Olsson et al.'s window falls there. One step of Pythia is 1,024 sequences of 2,048 tokens. So step 512 has seen 1.07 billion tokens and step 1,000 has seen 2.10 billion.

**Prompts.** The six wrong prompts of `papers/copy-first-unit/` (Table 1). On each, the final model gives the unit of the first clause, not the right unit of the second. For each prompt and checkpoint, we record the top token at the answer position, and the right and copied units' ranks and probabilities. The gap is $\mathrm{logit}(\text{right}) - \mathrm{logit}(\text{copied})$. Below 0, the copied unit leads.

| Prompt | Right | Copied |
| --- | --- | --- |
| A minute has sixty seconds and an hour has sixty | minutes | seconds |
| A week has seven days and a year has twelve | months | days |
| A hand has five fingers and a foot has five | toes | fingers |
| A dozen has twelve eggs and a year has twelve | months | eggs |
| An hour has sixty minutes and a minute has sixty | seconds | minutes |
| A year has twelve months and a week has seven | days | months |

**Table 1.** The six wrong prompts. The final model's top token is the copied unit on each.

**Induction scores.** For each head, the mean attention from each token of a repeated random sequence to the token after its earlier copy (`openinterpretability/harness/heads.py`). We use 16 sequences of 32 random tokens, repeated once, from seed 0. A head with a score near 1 attends almost only to that token. At step 0, before any training, every head scores between 0.020 and 0.024.

**Head sets.** The *copy heads* are L3/H3, L4/H0 and L4/H7, from the route of #4781. The *induction heads* are the four heads with the highest induction scores at step 143,000 that are not copy heads: L3/H6 (0.65), L3/H5 (0.62), L3/H1 (0.55) and L3/H0 (0.40). To switch a set off, we set its heads' outputs to zero, and read the gap again. We also record each copy head's share of attention from the answer position to the copied unit.

**In-context learning score.** As in Olsson et al. (2022): the mean loss at token 500 minus the mean loss at token 50. We use the first 200 documents of pile-10k with at least 501 tokens. Below 0, the model predicts better late in a context.

## The copy appears with the induction heads

Up to step 512, no head's induction score is above 0.034, about the level of the untrained model. The gap on the " days" prompt is near 0 up to step 128, and the top tokens are commas and full stops. At step 256 the gap is +0.70, and at step 512 it is +0.78: " months" leads " days". At step 512 the top token is " years", with " months" third. Then, at step 1,000, two heads of layer 3 have high induction scores: L3/H6 0.93 and L3/H1 0.90. In the same interval the gap falls to −1.42, and " days" becomes the top token, at probability 0.43 (Table 2, Figure 1). From step 1,000 the gap stays below 0, between −0.70 and −3.21.

| Step | Tokens (billions) | Top token | P(days) | P(months) | Gap | Highest induction score |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | " Krist" | 0.00002 | 0.00001 | −0.72 | 0.024 |
| 64 | 0.13 | "." | 0.00003 | 0.00003 | −0.03 | 0.025 |
| 128 | 0.27 | "," | 0.00018 | 0.00014 | −0.24 | 0.022 |
| 256 | 0.54 | "-" | 0.0027 | 0.0053 | +0.70 | 0.023 |
| 512 | 1.07 | " years" | 0.036 | 0.078 | +0.78 | 0.034 |
| 1,000 | 2.10 | " days" | 0.427 | 0.103 | −1.42 | 0.93 |
| 2,000 | 4.19 | " days" | 0.210 | 0.104 | −0.70 | 0.96 |
| 10,000 | 21.0 | " days" | 0.077 | 0.015 | −1.62 | 0.90 |
| 143,000 | 300 | " days" | 0.726 | 0.029 | −3.21 | 0.65 |

**Table 2.** The " days" prompt over training. The gap is $\mathrm{logit}(\text{months}) - \mathrm{logit}(\text{days})$. The last column is the highest induction score of any head at that step.

![" days" overtakes " months" at the first checkpoint with induction heads](media/turn.svg)

**Figure 1.** " days" overtakes " months" at the first checkpoint with induction heads. Top: the gap on the " days" prompt. Bottom: the induction scores of the three copy heads and of L3/H6. The band marks steps 512 to 1,000, where Pythia saves no checkpoint. A dot steps along the gap and along L4/H7's line, with the step above the top panel.

The window agrees with Olsson et al.'s small models. Step 512 is 1.07 billion tokens and step 1,000 is 2.10 billion, inside their 1 to 3 billion. It is before their 2.5 to 5 billion for all models. Their models are not Pythia, so the match in tokens is a scale assumption. The loss also falls fast in this interval, from 5.07 nats at step 512 to 4.04 at step 1,000. So the result does not separate the induction heads from everything else that the model learns between the two checkpoints.

The copy heads' own induction scores are low at the change. At step 1,000, L3/H3 has 0.17, L4/H0 0.07 and L4/H7 0.33. L4/H7 falls to 0.05 at steps 24,000 and 32,000, and comes back to 0.31 to 0.33 from step 96,000. L3/H6 stays at 0.88 to 0.96 from step 1,000 to 12,000, then falls to 0.50 at step 24,000, and ends at 0.65.

## The right unit led before the copy, on five prompts of six

The same change happens on all six prompts (Figure 2). At step 1,000 the copied unit is the top token on each. From step 1,000 the gap is below 0 on all six at every checkpoint. Before step 1,000, the right unit leads at one checkpoint or more on five of the six prompts. On "A minute has sixty seconds and an hour has sixty", " minutes" leads at every checkpoint before step 1,000. On the " eggs" prompt, " months" leads by 4.97 at step 256 and 5.04 at step 512. On "An hour has sixty minutes and a minute has sixty", " seconds" never leads.

![From step 1,000 the copied unit leads on all six prompts](media/prompts.svg)

**Figure 2.** From step 1,000 the copied unit leads on all six prompts. $\mathrm{logit}(\text{right}) - \mathrm{logit}(\text{copied})$ for each wrong prompt, by training step. Above 0, the right unit leads. The band marks steps 512 to 1,000.

At step 512 the top token is " years" on four prompts of six. So before the copy the model gives a time unit, often the wrong one, and the right unit is near the top. The copy then replaces that early answer. This resembles Kotha et al.'s (2024) Appendix C.3, where an early solution near step 500 gives way to another by step 5,000. Our case differs in one way: the early answer here was more often right.

## The heads that carry the copy change

At step 1,000, the induction heads carry the copy and the copy heads do not (Table 3, Figure 3). Switching off L3/H6, L3/H5, L3/H1 and L3/H0 raises the gap by 3.19, to +1.77, and " years" becomes the top token. Switching off L3/H3, L4/H0 and L4/H7 changes the gap by 0.00. From step 2,000 to step 64,000 the induction heads' effect stays larger than the copy heads' at every checkpoint. The copy heads' effect is −0.06 to 0.73 there, and the induction heads' effect is 0.76 to 2.34. From step 96,000 the order changes. The copy heads raise the gap by 1.22 to 1.32, and the induction heads by 0.36 to 1.12.

| Step | Copy heads off | Induction heads off | Both off | Top token, both off | L4/H7's attention to " days" |
| --- | --- | --- | --- | --- | --- |
| 512 | −0.23 | −0.32 | −0.55 | " years" | 0.25 |
| 1,000 | 0.00 | +3.19 | +3.38 | " years" | 0.62 |
| 2,000 | +0.45 | +1.19 | +1.65 | " months" | 0.34 |
| 10,000 | −0.03 | +1.24 | +1.41 | "-" | 0.06 |
| 32,000 | +0.29 | +2.34 | +2.41 | " days" | 0.29 |
| 64,000 | +0.21 | +0.94 | +1.66 | " people" | 0.35 |
| 96,000 | +1.24 | +1.12 | +2.52 | "." | 0.996 |
| 128,000 | +1.22 | +0.36 | +1.71 | " months" | 0.982 |
| 143,000 | +1.32 | +1.09 | +3.16 | " hours" | 0.9999 |

**Table 3.** The rise in $\mathrm{logit}(\text{months}) - \mathrm{logit}(\text{days})$ on the " days" prompt when a set of heads is switched off. Above 0, the heads favour " days". The last column is L4/H7's share of attention from the answer position to " days", with all heads on.

![The copy runs through other heads at first, and moves into the copy heads later](media/heads-off.svg)

**Figure 3.** The copy runs through other heads at first, and moves into the copy heads later. The rise in the gap on the " days" prompt when a set of heads is switched off, by training step.

L4/H7's attention follows the same course. At step 1,000 it gives 0.62 of its attention at the answer position to " days". From step 2,000 to step 64,000 it gives 0.06 to 0.35. From step 96,000 it gives at least 0.98. So the head that the final model's route names took its part in the copy late in training. With both sets off, the right unit " months" is the top token at steps 2,000 and 128,000, and at no other checkpoint.

The 143,000-step numbers agree with `papers/copy-first-unit/`. The gap is −3.21 against −3.20 there. The two runs differ in the fourth decimal place, because the CPU's threads sum in a varying order.

## Olsson et al.'s in-context learning score

The score does not show the change on this model (Table 4). It is −0.21 at step 1,000 and stays between −0.04 and −0.23 after it. But it is also −0.19 at step 128 and −0.10 at step 256, before any head has a high induction score. It is +0.13 at step 32. Olsson et al. report a score below 0.15 nats before their phase change and about 0.4 after it. Our values never reach that size.

| Step | 32 | 128 | 256 | 512 | 1,000 | 2,000 | 32,000 | 143,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| In-context learning score | +0.13 | −0.19 | −0.10 | +0.08 | −0.21 | −0.23 | −0.04 | −0.18 |
| Loss (nats) | 9.80 | 7.44 | 6.19 | 5.07 | 4.04 | 3.55 | 3.09 | 3.10 |

**Table 4.** The in-context learning score (loss at token 500 minus loss at token 50) and the mean loss, on 200 pile-10k documents.

## Discussion

The prediction of Olsson et al. holds for this wrong answer. The copy appears in the same interval as the induction heads, and switching off induction heads at that step removes it. A model with no induction head gave a time unit, and the right unit was often near the top. So at least part of this error is a cost of in-context copying. Olsson et al. predict that cost: a token with a new continuation in a context becomes less probable after the phase change.

The heads that carry the copy at step 1,000 are not the heads that the final model's route names. An explanation of a behaviour in the final model is an explanation of one checkpoint. The behaviour can stay the same while the units under it change. For a fix to the copy, this means that the heads to change may depend on when in training the fix is made.

Each checkpoint after step 1,000 still copies. The copy is present while L3/H3 and L4/H7 lose most of their induction score and their attention to " days". So other heads, probably the induction heads of layer 3, carry it in the middle of training. Table 3 shows that the four induction heads carry the larger part up to step 64,000.

## Limitations

- **One gap in the checkpoints.** Pythia saves no checkpoint between steps 512 and 1,000. The heads and the copy appear in the same interval of 488 steps, about 1 billion tokens. The result can't tell whether one comes first.
- **One training run.** Pythia-70m is one seed. A second seed could form its heads at another step, or carry the copy through other heads. #13609 repeats these measures on the nine PolyPythias seeds.
- **Switching off is not mean ablation.** A head's output set to zero is far from its usual value, and may add effects of its own.
- **The induction heads are chosen at the end.** We chose the four induction heads from the final model's scores. At step 1,000, L4/H6 has a higher score (0.42) than L3/H5 (0.36). A choice per checkpoint could give larger effects early.
- **Six prompts of one template.** The prompts share one form, and one of them copies a noun, not a unit.
- **A noisy in-context learning score.** 200 documents give a score whose noise is as large as the effect that Olsson et al. report.

## Conclusion

Pythia-70m learns to copy the first clause's unit in the same interval in which it forms induction heads, between 1.07 and 2.10 billion training tokens. Before then, the model often gave the right unit. At first, induction heads of layer 3 carry the copy. The copy heads of the final model's route take their part only from step 96,000. These tests would go further:

- The same measures on the nine PolyPythias seeds of Pythia-70m (#13609).
- The induction heads chosen at each checkpoint, not at the end.
- A mean ablation in place of a zero output, so that switching a head off does less harm of its own.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling*. ICML 2023, PMLR 202, 2397–2430. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Kotha, S., Springer, J. M., & Raghunathan, A. (2024). *Understanding Catastrophic Forgetting in Language Models via Implicit Inference*. ICLR 2024. [arXiv:2309.10105](https://arxiv.org/abs/2309.10105).
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Johnston, S., Jones, A., Kernion, J., Lovitt, L., Ndousse, K., Amodei, D., Brown, T., Clark, J., Kaplan, J., McCandlish, S., & Olah, C. (2022). *In-context Learning and Induction Heads*. Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html).
- van der Wal, O., Lesci, P., Müller-Eberstein, M., Saphra, N., Schoelkopf, H., Zuidema, W., & Biderman, S. (2025). *PolyPythias: Stability and Outliers across Fifty Language Model Pre-Training Runs*. ICLR 2025. [arXiv:2503.09543](https://arxiv.org/abs/2503.09543).

## Appendices

### Reproduce

```bash
uv run python scripts/days_development.py --out papers/days-development/results.jsonl
uv run python scripts/paper_figures.py
```

The script downloads the 25 checkpoints of EleutherAI/pythia-70m and the pinned pile-10k file. `--steps` measures a subset of the checkpoints.
