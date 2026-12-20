# Does an answer route's patching effect vanish where the claim predicts none?

Activation patching tests a route, a set of attention heads and neuron poles said to produce one answer, by copying its activations from a corrupted prompt into the clean run. Our review compares that effect with random unit sets of the same size, which is a null over units. Uprety et al. (2026) show a second way that patching can mislead: an intervention can respond as strongly in a control condition, where theory predicts no effect. We added that control to the three answer routes that passed our review, on Pythia-70m and Qwen2.5-0.5B. For each route, we patched from the prompts where the claim says the answer stays the top token, and compared the change in the answer's log-probability with the change from the corrupted prompt. No route moved the answer by half as much from a kept prompt: the largest ratio was 0.41, and for two routes it was below 0.07. But the ratio hides a difference between the routes. The " ball" and " days" routes carry at most 0.38 of a kept prompt's own difference in the answer, against 0.75 and more from the corrupted prompt. The " sky" route carries 0.65 to 1.38 of it, as much as from the corrupted prompt. So that route passes the control only because its kept prompts differ less.

**Status:** Preprint. Work left: #14921 (more routes, a carry-share null and the gate decision).

## Introduction

A causal claim about a set of model components is only as strong as its controls. Activation patching, which copies a component's activations from one input into a run on another, is the field's standard test of such claims (Zhang & Nanda, 2024). Its usual null swaps the components for random ones of the same size, and keeps the two inputs. That null asks whether these components, and not others, carry the effect. It does not ask whether the effect is the one the claim names.

Uprety et al. (2026) make this second point in a study of order effects in model judgements. A patching sweep there separates the theory's condition from its control less than it first seems to, because the same layers also respond in a control where theory predicts no effect. Their remedy is a condition control: the same intervention, between two inputs where the claim says that nothing should change.

We ask whether the answer routes that passed our review survive this control. Each route comes with a claim about which changes to the prompt keep the answer and which change it. The prompts that keep it are a ready condition control. Our contributions are these:

- A condition control for answer-route patching: the same route, patched from each prompt where the claim says the answer stays, with the matched random sets on the same prompts.
- A measurement on all three answer routes that passed our review, on two models.
- A second reading of the same data, the share of each prompt's own difference that the route carries, which separates a route that tracks the claimed difference from one that tracks any difference.

The question belongs to research question 2 of `docs/research-questions.md`, which asks how far a single verdict can be trusted.

## Related work

**Patching and its nulls.** Zhang and Nanda (2024) show that the choice of corruption and of metric changes which components activation patching finds. Our review uses token replacement, which they recommend, although its metric is the answer's log-probability, not the logit difference that they prefer. Makelov et al. (2023) show that patching a subspace can change the output through a pathway that the model does not use on clean inputs, so a patching effect alone does not show that a component carries a feature. Both lines of work vary the components, the metric or the subspace. Neither varies the condition while the components stay the same.

**A condition control.** Uprety et al. (2026) patch the residual stream between the two orders of a pair, and score a band of depths by how much more it recovers on pairs where theory predicts an asymmetry than on control pairs where it predicts none. They argue that a localisation needs such a control, because a generic effect of order otherwise looks like a specific mechanism. The idea is older: Hewitt and Liang (2019) call a linear probe of activations selective when it is accurate on the real task and poor on a control task, and our carry share asks the same of a route. We take the control to a different setting: one answer of one prompt, a route of units rather than a layer of the residual stream, and controls that the claim itself names.

**Routes in this repo.** The three routes are the answer records that passed the review (`wiki/answers/`). One of them, the " ball" route on Qwen2.5-0.5B, no longer passes on the instruct model (`papers/route-keep/`). This paper uses the base model only.

## Method

**Routes.** An answer claim names a prompt, its answer, one corrupted prompt with the same number of tokens, and a route: a set of attention heads and neuron poles. Following Cammarata (2026), a *pole* is one sign of a neuron's activation. The claim also lists counterfactual prompts, each marked as keeping the answer as the top token or changing it. The model that writes the test prompts adds its own, each with the same mark. Six records passed the review. Four of them measure one claim again, so there are three distinct claims:

- " sky" after "The sun rises in the", on Pythia-70m (Biderman et al., 2023), with a 13-unit route.
- " days" after "A week has seven days and a year has twelve", on Pythia-70m, with a 32-unit route.
- " ball" after "Mary has a red ball and John has a blue kite. Mary has a red", on Qwen2.5-0.5B (Yang et al., 2024), with a 33-unit route.

**Patching.** For a source prompt $s$ with the clean prompt's token count, we record each route unit's activation on $s$ at every position after the first, and write it into the clean run. Let $\ell(x)$ be the answer's log-probability in nats on the clean prompt, and $\ell_s$ the same with the route patched from $s$. The route's change from $s$ is

$$
\Delta(s) = \ell(x) - \ell_s ,
$$

so a positive $\Delta$ means the patch lowers the answer. This is the measure that the review's patching test reads, before it divides by a gap.

**The condition control.** The kept prompts are the claim's counterfactuals that keep the answer, and, as a second set, the test prompts that expect the same. A prompt with another token count is left out, because the patch copies position by position. That leaves 11 of the claim's 12 kept prompts and 10 of the 32 test prompts. Two of the dropped test prompts repeat the clean prompt. For each kept prompt $k$, the control's ratio is $\Delta(k) / \Delta(c)$, with $c$ the claim's corrupted prompt. Following #14907, we call the control large when $|\Delta(k)| \geq 0.5\,|\Delta(c)|$.

**Carry share.** The ratio depends on how different the kept prompt is. So we also read the route's change against the prompt's own gap $g(s) = \ell(x) - \ell(s)$, the change in the answer with the whole prompt swapped:

$$
\mathrm{carry}(s) = \Delta(s) / g(s) .
$$

A carry share near 1 means the route passes the whole difference between the prompts to the answer. We report it only where $|g(s)| \geq 0.3$ nats, because a smaller gap makes the share noisy.

**Random sets.** The review draws 8 random unit sets, matched to the route by layer and kind, with the record's seed (0 for the Pythia records, and 2112625968 for the Qwen record). We patched the same sets from every source prompt.

**Figures.** Figure 1 is animated: the claim's own kept prompts appear first, then the test prompts.

## Does a kept prompt move the answer by half as much?

The question is the one that #14907 asks: on what share of routes does patching from a kept prompt move the answer by at least half as much as patching from the corrupted prompt? Figure 1 gives every ratio, and Table 1 gives the largest per route.

![No kept prompt moves the answer by half as much as the corrupted prompt does](media/ratios.svg)

**Figure 1.** No kept prompt moves the answer by half as much as the corrupted prompt does. Each mark is the route's patching change from one prompt that keeps the answer, divided by its change from the corrupted prompt, which sits at 1.0. Triangles are the claim's own kept prompts and diamonds are test prompts. The grey lines mark −0.5 and 0.5.

**Table 1.** Each route's change from its corrupted prompt, and its largest absolute ratio from a kept prompt.

| Answer | Model | Corrupted change (nats) | Kept prompts | Largest ratio, claim's | Largest ratio, test prompts |
| --- | --- | ---: | ---: | ---: | ---: |
| " sky" | Pythia-70m | 2.56 | 4 + 1 | 0.41 | 0.27 |
| " days" | Pythia-70m | 6.08 | 3 + 3 | 0.02 | 0.003 |
| " ball" | Qwen2.5-0.5B | 4.13 | 4 + 6 | 0.01 | 0.06 |

No route reaches half, so the share is 0 of 3 routes, and 0 of the 6 records. The " days" and " ball" routes are far from the line: no kept prompt moves either answer by more than 0.062 of the corrupted change. The " sky" route is closer. Patching from "The clouds float in the" changes its answer by −1.06 nats, 0.41 of the corrupted change, and from "The sun sets in the" by −0.82 nats. Both are negative: the patch makes " sky" more likely, not less. By the test that #14907 sets, every route passes the condition control.

## What does the ratio hide?

The ratio divides by the corrupted change, so a kept prompt that barely changes the answer cannot reach half, whatever the route does. Table 2 reads the same patches against each prompt's own gap.

**Table 2.** The carry share, for every source prompt whose own gap is at least 0.3 nats. A share near 1 means the route passes the whole difference between the prompts to the answer.

| Answer | Source | Prompt | Own gap (nats) | Carry share |
| --- | --- | --- | ---: | ---: |
| " sky" | corrupted | The price rises in the | 2.96 | 0.86 |
| " sky" | kept | The sun sets in the | −0.59 | 1.38 |
| " sky" | kept | The clouds float in the | −1.64 | 0.65 |
| " sky" | kept | The stars shine in the | −0.52 | 0.73 |
| " days" | corrupted | A week has seven days and a year has the | 8.12 | 0.75 |
| " days" | kept | A month has thirty days and a year has twelve | 0.78 | 0.15 |
| " days" | test | A week has seven days while a century has twelve | 0.33 | 0.06 |
| " days" | test | A week has seven days and a year has twenty | 0.88 | 0.02 |
| " ball" | corrupted | Mary has a red book and John has a blue kite. Mary has a red | 5.13 | 0.81 |
| " ball" | test | … kite. Mary has a blue | 0.32 | 0.31 |
| " ball" | test | … kite. John has a blue | 0.68 | 0.38 |

The routes split in two. The " days" route carries 0.75 of the corrupted prompt's gap but at most 0.15 of a kept prompt's, so it passes the claimed change to the answer and little else. The " ball" route is similar, at 0.81 against at most 0.38. The " sky" route carries 0.65 to 1.38 of each kept prompt's gap, as much as the 0.86 it carries from the corrupted prompt. That route passes on to the answer whatever the prompts differ in, and it passes the condition control only because its kept prompts differ from the clean prompt by less.

The random sets point the same way. On the " sky" route's kept prompts, a random set changes the answer by up to 1.67 nats in absolute size, more than the route does from the same prompt. In absolute size, the route's change exceeds that of only 1 to 8 of the 8 sets. From the corrupted prompt, the route exceeds every set on all three routes. So on the kept prompts of " sky", the route's change is not specific to the route either.

## Discussion

By the test that #14907 sets, the control finds nothing: no route moves the answer from a kept prompt by half as much as from the corrupted prompt. The carry share, though, separates the routes. Two routes respond to the difference that their claim names and hardly to other differences. The third responds to any difference between the prompts in proportion to its size, which is what a route would do if it carried the whole answer rather than one cause of it.

This is close to what Uprety et al. (2026) warn of. Their control asks whether an effect is specific to the condition that theory names, and for the " sky" route the patching effect is not. Its kept prompts swap the subject or the verb, and the route carries those swaps to the answer as fully as the swap of "sun" for "price". The ratio of #14907 cannot show this. It is small whenever the kept prompt's own gap is small, which the claim's own definition of a kept prompt tends to make true.

Other readings remain. A carry share above 1, as for "The sun sets in the", means the patch moves the answer further than the whole prompt does. That fits other paths that partly cancel the route on the source prompt, as in self-repair (McGrath et al., 2023), where later components make up for a change upstream (Rushing & Nanda, 2024). The " sky" route has 13 units on a small model, and its random sets also move the kept prompts, so part of what it carries may be a generic effect of patching early units in a short prompt. And a route that carries the answer's whole log-probability may be the right account of " sky", if the claim is read as a route for the answer rather than for one feature of the prompt.

A condition control that a review could use would therefore read the carry share, not only the ratio. One form would ask that the route carry clearly less of a kept prompt's gap than of the corrupted prompt's, on kept prompts with a gap large enough to measure. That changes the answer rule, and it is the maintainer's decision, from these data (#14907).

## Limitations

- **Three routes.** Six records, but only three distinct claims, so this is a set of cases, not a rate.
- **Few kept prompts with a gap.** Only 3 kept or test prompts of the " sky" route, 3 of " days" and 2 of " ball" have a gap of at least 0.3 nats.
- **Token counts.** Kept prompts of another length were left out, and those include most of the test prompts that change the wording most.
- **One seed.** The random sets use the record's seed only.
- **All positions at once.** The patch copies every position after the first, as the review does, so the control cannot say where in the prompt the route carries a difference.

## Conclusion

None of the three answer routes moves its answer, when patched from a prompt that the claim says keeps the answer, by half as much as from its corrupted prompt. The largest ratio is 0.41. But that ratio is small whenever the kept prompt differs little, and the share of each prompt's own difference that the route carries tells the routes apart. The " days" and " ball" routes carry the claimed difference and little else. The " sky" route carries every difference as fully as the claimed one. A condition control for route patching should read that share.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. ICML 2023. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Hewitt, J., & Liang, P. (2019). *Designing and interpreting probes with control tasks*. EMNLP-IJCNLP 2019, pp. 2733–2743. [ACL Anthology](https://aclanthology.org/D19-1275/).
- Makelov, A., Lange, G., & Nanda, N. (2023). *Is this the subspace you are looking for? An interpretability illusion for subspace activation patching*. NeurIPS 2023 Workshop on Attributing Model Behavior at Scale. [arXiv:2311.17030](https://arxiv.org/abs/2311.17030).
- McGrath, T., Rahtz, M., Kramár, J., Mikulik, V., & Legg, S. (2023). *The Hydra effect: Emergent self-repair in language model computations*. Preprint. [arXiv:2307.15771](https://arxiv.org/abs/2307.15771).
- Rushing, C., & Nanda, N. (2024). *Explorations of self-repair in language models*. ICML 2024. [arXiv:2402.15390](https://arxiv.org/abs/2402.15390).
- Uprety, S., Jaiswal, A. K., Tiwari, P., Liu, H., & Song, D. (2026). *Specific or generic? Localising order effects in LLM judgements across two cognitive paradigms*. Preprint. [arXiv:2612.29082](https://arxiv.org/abs/2612.29082).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. Preprint. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).
- Zhang, F., & Nanda, N. (2024). *Towards best practices of activation patching in language models: Metrics and methods*. ICLR 2024. [arXiv:2309.16042](https://arxiv.org/abs/2309.16042).

## Appendices

### A. Reproduce

The run takes about 4 minutes on a laptop CPU:

```bash
uv run python scripts/kept_patching.py --out papers/patching-condition-null/results.jsonl
uv run python scripts/paper_figures.py
```

The script reads every record under `wiki/answers/` that passed the review. The unit means use the first 20,000 tokens of `corpus.jsonl`. The random sets use each record's seed, or 0 when the record has none, as the review did. Each row of `results.jsonl` is one source prompt and one unit set (`route`, or `null` with its index), with the answer's clean log-probability, the prompt's own gap and the patched change, all in nats.

### B. Who did the work

Claude Opus 5.5 ran the measurement and wrote this paper. The routes come from earlier records, whose claims and test prompts were written by Claude models (`wiki/answers/`). The maintainer set the question in #14907.
