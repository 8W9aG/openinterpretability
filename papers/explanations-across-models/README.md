# Do explanations carry across models?

When a neuron pole in one model has a passing explanation, does the same explanation describe a matched pole in another model? We test this on 209 poles of GPT-2 small, Qwen2.5-0.5B and Qwen2.5-1.5B. Each pole is audited with another model's passing explanation, unchanged, and every verdict is measured again under one protocol. A designed control pairs 30 source explanations each with their closest match and with a random pole of the same model, under the same agents. In all 30 pairs, the explanation scores a higher balanced accuracy on the closest match, by a median of 0.41 (sign test $p = 1.9 \times 10^{-9}$). It passes on 10 of 30 closest matches and on none of 30 random poles. Over all 209 poles, it passes on 31 of 113 closest matches (27%), 6 of 60 other close matches and none of 36 random poles. Most closest matches pass only in part, with a median balanced accuracy of 0.78. So matching finds poles where an explanation largely carries over, but it seldom carries over whole. Closest matches across tokenizers, GPT-2 to Qwen, pass somewhat less often than closest matches within the Qwen family. For the 31 closest matches that pass, we also compare what the two poles do to the next token. When each pole is ablated in its own model, the two changes correlate with a median $r$ of 0.19, against 0.002 for random poles of the tested model. In 26 of 31 pairs, the closest match beats its control's median (sign test $p = 1.9 \times 10^{-4}$). In one pole, the shared trigger comes with the opposite effect on the next token.

**Status:** Published 2026-12-13. Changes since are in the addenda at the end.

## Introduction

Interpretability research often explains a trained network one unit at a time. Such an explanation describes one model. A second model, trained on other data or at another size, gets its own audit from the start. If units in different models learned the same features, an explanation written for one model could describe its counterpart in another. The cost of explaining a new model would then fall, and a shared explanation would be evidence that the feature is universal.

Earlier work asks whether units recur across networks, but it measures recurrence by correlated activity. Li et al. (2016) match the units of two vision networks, trained from different random starts, by the correlation of their activations. Gurnee et al. (2024) do the same for GPT-2 models trained from five random seeds, against a baseline from a random rotation of each layer. Both studies find that some units have a close counterpart and others do not. Neither study asks whether a natural-language explanation of one unit, written and tested on its own model, predicts what its counterpart does. Tigges et al. (2026) name this gap for their own results on neuron poles: "We must also establish how far these findings generalize across models and behaviors."

Our set of tested explanations, which this paper draws on, is in a position to measure this. It holds explanations of single neuron poles, each tested by an adversarial review, in GPT-2 small, Qwen2.5-0.5B and Qwen2.5-1.5B. A search matches each passing pole with the poles of another model. A *transfer study* then audits a matched pole with the source pole's explanation, unchanged, under the same review. A first reading of 80 such poles found that an explanation carries in part to its closest match, but it had only 4 random poles as a control, and its studies ran under three protocols. This revision adds a designed control of 30 matched pairs and measures every study again under one protocol.

This paper asks whether a passing explanation describes a matched pole in another model, and whether it does so more often than on a random pole. It also asks how much of an explanation carries when the whole of it does not, and whether a change of tokenizer matters. Last, it asks whether two poles that share an explanation also do the same thing to the next token. It is research question 4, *Do explanations carry across models?* ([research questions](../../docs/research-questions.md)).

The paper's contributions are these:

- A designed control: 30 source explanations, each tested on its closest match and on a random pole of the same model, with the same agents and protocol.
- A measurement of how often a passing explanation passes the same review on another model's pole, over 209 poles under one protocol. It compares the source pole's closest match, its other close matches and random poles.
- Evidence that an explanation mostly carries in part. On a closest match, it predicts most test prompts but seldom all of them.
- A comparison of closest matches within one tokenizer (Qwen2.5-0.5B and Qwen2.5-1.5B) and across two tokenizers (GPT-2 and Qwen2.5).
- Evidence that a higher correlation between the two poles goes with an explanation that carries over, within each class of match as well as across them.
- A comparison of what the two poles of 31 passing pairs do to the next token, through the direct path and by ablation, each against random poles of the tested model.
- Per-study tables of the 209 tested poles, the 30 designed pairs and the 31 compared pairs (Appendices B, C and D).

## Related work

**Matching units across networks.** Li et al. (2016) compute the correlation of every unit in one network with every unit in another. They match units in two ways. A *semi-matching* pairs each unit with the most correlated unit of the other network. A *bipartite matching* pairs the units one to one, so that each unit has a unique partner. They find good one-to-one matches for some units, best in the first and last convolutional layers, and no good match for others. This paper's *mutual best match* is a strict form of their one-to-one pairing. A pair is mutual only when each unit is the other's semi-matching partner, so mutual pairs are always one to one. The matching step is therefore not new. What this paper adds is the use of a match to choose poles on which to test an explanation.

**Universal neurons.** Gurnee et al. (2024) compute the maximum correlation of each GPT-2 neuron with every neuron of four other seeds. For a baseline, they correlate each neuron with the elements of "a random (approximate) rotation of a layer of neurons". They call the gap between the two the *excess correlation*, and they find 1–5% of neurons universal. Our search follows them in both steps, the maximum correlation and the rotated baseline. It differs in two ways. It compares models of different families, sizes and tokenizers, not seeds of one model. And it tests explanations, where Gurnee et al. interpret the universal neurons from their activations and weights. Dravid et al. (2026) do match across families, sizes and tokenizers. They pair neurons of Pythia, GPT-2, OPT and Qwen2.5 when each is the other's nearest neighbour by Pearson correlation, and align tokenizers "at shared byte boundaries". They find that the number of matched neurons grows with model size as a sublinear power law. Their mutual step is close to ours, but they use no rotated baseline, and they do not test explanations of the matched neurons.

**The neuron basis.** Shabalin and Piotrowski (2026) split each gated MLP neuron by the sign of its activation, and treat the two signs as different units. Our pole is the same unit. They also find that only the transcoder features aligned with a single neuron match the MLP the same way across training runs. Their runs are dictionaries for one model, not two models, so their result does not test transfer between models. It does suggest that features aligned with neurons are the stable ones, which makes the neuron basis a sensible place to look for matches. Tigges et al. (2026) also read each pole apart, and report that a pole's positive and negative values "usually (but not always)" have unrelated roles. They split each pole's function into a few *modes*, and find that most neurons have one mode, or one that dominates. They tested one model, and name the question across models as open work.

**Matching layers by depth.** Faumi and Sumanathilaka (2026) compare GPT-2 with DistilGPT-2, its six-layer distilled student. They pair the two models' layers either by index or by relative depth, which they call proportional mapping. The similarity of the residual streams, measured as CKA, is 0.921 under proportional mapping and 0.752 under the same index. In the late layers, it is 0.790 under proportional mapping, and at the student's layer 5 it is 0.314 under the same index. Our search does not assume a layer, because it compares every layer. Its closest matches nonetheless sit at about the same relative depth ([matching neurons](../../docs/analyses/sister-neurons.md)). Our review of their paper proposes DistilGPT-2, which shares GPT-2's tokenizer, as a further sibling for the search (#3853, [review](../../docs/literature/what-survives-distillation.md)).

**Evaluating explanations.** Oikarinen et al. (2025) frame an explanation's score as a metric over two vectors, the unit's activations and the concept's presence. They test each metric with two sanity tests. One removes positive labels at random, and the other adds extra positive labels. Balanced accuracy fails the extra-labels test on rare concepts, because it cannot tell an exact concept from a too generic one. In their theory, the extra labels lower balanced accuracy by $\gamma / (2(1 - \gamma))$, where $\gamma$ is the share of inputs on which the concept is active: by 0.498 at $\gamma = 0.499$, but only by 0.0056 at $\gamma = 0.1$. So the test can catch a too generic explanation only when the concept is common. This paper reports balanced accuracy, so it relies on a common concept (*Method*). Yan et al. (2025) ask whether an explanation is stable, that is, whether the choice of explanation holds across probing sets. They resample the probing set to measure it. Each transfer study in this paper reads one test prompt set from one reviewer. So their kind of instability limits the trust that one verdict deserves (*Limitations*).

## Method

**Terms.** A neuron in a transformer's MLP layer can carry a different meaning when it is strongly positive and when it is strongly negative. Following Cammarata (2026), we study one side at a time, and call it a *pole*. We write L5/N3833+ for the positive pole of neuron 3833 in layer 5, and N3833− for its negative pole. An *explanation* of a pole is a sentence that says on which text the pole fires. It must be precise enough that a third party can label new text as active or inactive.

**The review.** A second model writes test prompts meant to break the explanation, without access to the pole's activations. *Hard negatives* are near misses that the explanation says should not activate the pole. *Positive test prompts* are new texts that it says should activate the pole. A test prompt activates the pole when the pole's peak on it reaches 0.25 of the pole's maximum, which we call the *firing threshold*. Near-duplicate test prompts are clustered, and each cluster counts as one observation. *Specificity* is the share of hard negatives that stay below the threshold. *Sensitivity* is the share of positive test prompts that reach it.

**Verdicts.** An explanation *passes* when every test of the review passes. The main tests are specificity of at least 0.80 and sensitivity of at least 0.60, with enough distinct test prompts of each kind. Other tests ask that the explanation writer's predicted counterfactuals reproduce, and that the explanation beats trivial baselines such as token identity. A last test asks that the pole is not on for most tokens. An explanation *fails* when the set of test prompts is adequate and its balanced accuracy is below 0.60, which is close to chance. Every other outcome is a *partial pass*. The explanation then passes many test prompts and fails some, or fails a test other than the test prompts.

**Balanced accuracy.** The balanced accuracy of an explanation on a test prompt set is the mean of its sensitivity and its specificity. It is thus the mean of the true-positive and true-negative rates. A random guess scores 0.5, whatever the share of each kind of test prompt. Oikarinen et al. (2025) show that balanced accuracy fails one of their sanity tests when the concept is rare. In our studies, positive test prompts make up about a third of the hard negatives and positive test prompts together. With $\gamma$ near a third, the extra-labels test lowers balanced accuracy by about a quarter, so the score can tell an exact explanation from a too generic one.

**The models.** We use three models. GPT-2 small (Radford et al., 2019) has 12 layers, and its byte-level vocabulary "is expanded to 50,257" tokens (their Section 2.3). [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) and [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) have 24 and 28 layers, and a SwiGLU MLP (Yang et al., 2024, Section 2). Both use Qwen's byte-level tokenizer, with 151,643 regular tokens. Yang et al. (2024) state that this "establishes a unified vocabulary across all Qwen2.5 models". So the two Qwen models share a tokenizer, and GPT-2 to Qwen crosses tokenizers. Our set also holds transfer studies to and from Pythia-70m, whose tokenizer is a third one. This paper leaves those 63 studies out, because the tokenizer comparison does not cover them.

**Matching.** A search matches each passing pole with the poles of another model. Both models read the same corpus of 500 documents. They are compared at *shared boundaries*, the character offsets where a token ends in both tokenizations. Both models are causal, so at a shared boundary each has read the same text. The search correlates the pole's activation, by Pearson's $r$, with every pole of every layer of the other model, and keeps the 5 best matches. A second pass correlates each match with every pole of the first model.

- **Closest match.** A match whose own best partner is the source pole is a *mutual* best match. A mutual best match is the *closest match* when its correlation also beats the best that a random rotation of the matched layer reaches.
- **Our steps.** The maximum correlation across models and the rotated baseline follow Gurnee et al. (2024). The mutual step is a strict form of the one-to-one matching of Li et al. (2016). Our own step is the use of the match to pick poles for a transfer study.

**Transfer studies.** A transfer study takes a source pole's passing explanation as the hypothesis for a pole of another model. The explanation is not changed. A second model writes new test prompts against it for the tested pole, and the pole is judged by the review above.

**Classes.** Each tested pole falls in one of three classes, by its relation to the source pole:

- **Closest match:** the source's closest match in the tested model.
- **Another top match:** one of the source's 5 best matches that is not its closest match.
- **Random pole:** any other pole of the tested model.

For a closest match or another match, $r$ is the correlation between the two poles that the search recorded. We call a study *within a tokenizer* when both models are Qwen2.5, and *across tokenizers* when one is GPT-2.

**The designed control.** Our planner draws transfer studies as follow-ups, with random poles at a low weight, so the first reading had few random controls. We therefore ran a designed control in 15 batches of 2 pairs. Each batch drew one source within the Qwen family and one across tokenizers, by a seeded random draw among the passing poles that have a closest match in another model, and skipped the sources of earlier batches. Each source was then tested twice: on its closest match, and on a random pole of the same model that the planner's seeded rule drew. A random pole that is on for most tokens cannot be audited, so it stopped, and the next seed of the same rule drew another. The 30 pairs give 30 closest matches and 30 random poles. Every study of the control used the same three models: Claude Opus 5.5 wrote the explanation's counterfactuals, Claude Sonnet 5.5 wrote the test prompts, and Claude Haiku 5.5 judged the scores. From the fifth batch on, each explanation writer fixed its predicted counterfactual effects before it measured them, and replaced no failed pair. In the first four batches, one random pole's writer set its predicted effects to the measured ones, and one closest match's writer replaced a failed pair. The batches ran on 2026-12-12 on the weekly corpus of that week.

**One protocol.** Our review has changed over time, and the first reading mixed studies under protocols 0.8 to 0.10. Every study is now measured again from its stored test prompts under protocol 0.12, with no new test prompt and no model call other than the tested model. Of 202 such studies, 2 change their verdict, both from protocol 0.8. The 36 studies of the control that do not name their source in the record are already under protocol 0.12, so the paper reads their stored verdicts. That gives 238 studies on 209 distinct poles. In the reading of all studies, each tested pole counts once, by its first study. The control's 60 studies are all first studies, so they are among the 209 poles.

**Intervals and tests.** For each share, we give a 95% Wilson score interval. For $k$ successes in $n$ trials, with $\hat{p} = k/n$ and $z = 1.96$, the interval is

$$
\frac{\hat{p} + \frac{z^2}{2n}}{1 + \frac{z^2}{n}} \pm \frac{z}{1 + \frac{z^2}{n}} \sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}
$$

Unlike the normal interval, it stays within 0 and 1 and does not collapse to a point at $k = 0$. To compare two shares, we use the two-sided Fisher exact test on the $2 \times 2$ table of the two classes and the two outcomes. With the margins of the table fixed, the counts follow a hypergeometric distribution. The p-value is the sum of the probabilities of all tables no more likely than the one observed. For the designed pairs, we also use the two-sided exact sign test on the differences $d_i$ in balanced accuracy, closest match minus random pole. Under the null hypothesis, $d_i > 0$ and $d_i < 0$ are equally likely, so with $m$ nonzero differences and $u$ of them positive,

$$
p = \min\left(1,\, 2 \sum_{k=0}^{\min(u,\, m-u)} \binom{m}{k} 2^{-m}\right)
$$

**Setup.** The match search follows `docs/PROTOCOL.md` §4, and its rows are in the repository's analysis files. A transfer study is an ordinary audit whose hypothesis is the source record's explanation. `scripts/explanation_transfer_reevaluate.py` measures each study again, and `scripts/explanation_transfer.py` reads those rows and the control's list (`control.jsonl`), and assigns each class. The intervals and the Fisher test are in `openinterpretability/builder/learned_baseline.py`, and the sign test in `openinterpretability/baseline.py`. `scripts/explanation_transfer_roles.py` compares what the two poles of each passing pair do to the next token (*Do matched poles do the same thing?*). Appendix A gives the commands.

**Figures.** Both figures move. Figure 1 shows each pair's closest match, then its random pole, then the line between them and each pair's gap, so that a reader sees the contrast build within each pair. Figure 2 reveals the three classes in turn, each with its median.

## Does a closest match beat a random pole?

The first question is whether a closest match is a better target for an explanation than a random pole of the same model. If the match search finds poles that share a feature with their source, the explanation should score higher on the closest match. The designed control answers this directly, because each source is its own comparison. Table 1 gives the counts.

| Tested pole | Tokenizer | Studies | Passed (95% CI) | Failed (95% CI) | Median balanced accuracy |
| --- | --- | --- | --- | --- | --- |
| Closest match | all | 30 | 10 (19–51%) | 4 (5–30%) | 0.83 |
| Random pole | all | 30 | 0 (0–11%) | 30 (89–100%) | 0.39 |
| Closest match | the same (Qwen ↔ Qwen) | 15 | 7 | 1 | 0.85 |
| Closest match | across (GPT-2 ↔ Qwen) | 15 | 3 | 3 | 0.75 |
| Random pole | the same | 15 | 0 | 15 | 0.38 |
| Random pole | across | 15 | 0 | 15 | 0.43 |

**Table 1.** The designed control: 30 sources, each tested on its closest match and on a random pole of the same model, with the same agents. The intervals are 95% Wilson score intervals. A failed study has balanced accuracy below 0.60 on an adequate test prompt set.

The contrast is complete. In all 30 pairs, the explanation has a higher balanced accuracy on the closest match than on the random pole (Figure 1). The median gap is 0.41, and the smallest gap is about 0.1. The sign test gives $p = 1.9 \times 10^{-9}$. The explanation passes on 10 of 30 closest matches and on none of 30 random poles (Fisher $p = 0.0008$). It fails on 4 of 30 closest matches and on all 30 random poles.

![In 30 of 30 designed pairs, the explanation carries better to the closest match than to a random pole](media/control.svg)

**Figure 1.** In 30 of 30 designed pairs, the explanation carries better to the closest match than to a random pole. Left: each line joins one source's closest match (circle) and its random pole (triangle), both in the same model, at the explanation's balanced accuracy on each. The line across the panel marks chance, 0.5. Right: the gap in balanced accuracy for each pair, closest match minus random pole, largest first. The closest matches appear first, then the random poles, then the lines and the gaps.

The random poles behave as a control should. Their balanced accuracies run from 0.23 to 0.53, and only 2 of 30 are above chance. An explanation that fits a random pole would suggest that the review passes vague explanations, and none does. The closest matches, by contrast, run from 0.55 to 0.95.

The draw of random poles also gave a result of its own. Of 18 random poles drawn in GPT-2 small, 11 were on for 66% to 88% of tokens, so they could not be audited and a new pole was drawn. All 11 were negative poles. None of 23 random poles drawn in the two Qwen models was of this kind. A random negative pole of GPT-2's GELU MLP is thus often a pole that is on almost everywhere, whereas the SwiGLU MLP of Qwen2.5 has few such poles among our draws.

The control is small and its pairs are not spread evenly over the models: 20 pairs test a pole of Qwen2.5-0.5B, 7 of GPT-2 small and 3 of Qwen2.5-1.5B. It shows that the match search picks better targets than chance, by a wide margin. It cannot by itself show how often a whole explanation carries over in general, which is the next question.

## How often does an explanation verify on another model's pole?

The second question is whether a passing explanation passes the full review on a matched pole, over every study that we have. If poles in two models learned the same feature, a closest match would often pass. Table 2 gives the counts over the 209 tested poles, under one protocol. The explanation passes on 31 of 113 closest matches, which is 27% (95% CI 20–36%). It passes on 6 of 60 other top matches, which is 10% (5–20%), and on none of 36 random poles (0–10%).

| Tested pole | Studies | Passed (95% CI) | Failed (95% CI) | Median balanced accuracy |
| --- | --- | --- | --- | --- |
| The source's closest match | 113 | 31 (20–36%) | 21 (12–27%) | 0.78 |
| Another top match | 60 | 6 (5–20%) | 27 (33–58%) | 0.61 |
| A random pole | 36 | 0 (0–10%) | 36 (90–100%) | 0.42 |

**Table 2.** How far each explanation carries, by the tested pole's relation to the source pole, over all studies under protocol 0.12. Each tested pole counts once, by its first study. The intervals are 95% Wilson score intervals. A failed study has balanced accuracy below 0.60 on an adequate test prompt set.

Closest matches pass almost three times as often as other matches, and the difference is significant (Fisher $p = 0.011$). The first reading, with 50 closest matches and 26 other matches, found the same direction but could not separate the two classes ($p = 0.15$). The larger set now can. A whole explanation still passes on only about a quarter of closest matches.

The rate of passing is higher than in the first reading, 27% against 16%, partly because the designed control's closest matches pass more often (10 of 30). Those studies ran with one set of agents and with predicted counterfactual effects fixed in advance, whereas the earlier studies ran with whatever agents each draw had. The studies outside the control are still not a designed experiment. Our planner drew them, so their rate is a rate over the studies that the planner chose to run, not over all matched poles.

## How much of an explanation carries over?

A pass needs every test to pass, so it hides how much of an explanation holds. The third question is how well the explanation predicts the test prompts when it does not pass. Balanced accuracy answers it, and so does the share that fails.

![A pole's explanation carries better to its closest match than to another match or a random pole](media/transfer.svg)

**Figure 2.** A pole's explanation carries better to its closest match than to another match or a random pole. Left: the balanced accuracy of each of the 209 studies, in one column per class, with each class's median as a short line. The line across the panel marks chance, 0.5. Right: balanced accuracy against the correlation $r$ between the source pole and the tested pole, for closest matches and other matches. Random poles have no recorded $r$, so the right panel leaves them out. Each class has its own shape and colour: circles for closest matches, squares for other matches and triangles for random poles. The classes appear in turn, closest matches first, in both panels.

On closest matches, the explanation mostly carries in part. The median balanced accuracy is 0.78 on closest matches, 0.61 on other matches and 0.42 on random poles (Table 2). In Figure 2, left, the middle half of closest matches lies between 0.64 and 0.85, other matches spread from 0.33 to 0.93, and random poles stay below 0.53. Closest matches fail 21 of 113 times (19%), and other matches 27 of 60 times (45%). That difference is significant (Fisher $p = 0.0003$).

Most closest matches end as partial passes: 61 of the 113. In these, the explanation passes many test prompts and misses some. In 27 of the 61, its balanced accuracy is 0.80 or more, and no partial pass scores below 0.60. One closest match scores 1.00 and still ends as a partial pass, because a test other than the test prompts failed. So the review's other tests, as well as the test prompts, keep closest matches from passing.

Taken together, the results suggest that a closest match often shares the core of its source's feature, but not every detail. The search finds poles where an explanation largely holds. A whole explanation seldom holds.

## Does crossing tokenizers matter?

The fourth question is whether an explanation carries less well when the two models split text into different tokens. Many explanations name tokens or parts of words. A change of tokenizer could therefore break an explanation even when the two poles track the same feature. Table 3 splits each class by tokenizer.

| Tested pole | Tokenizer | Studies | Passed | Failed | Median balanced accuracy |
| --- | --- | --- | --- | --- | --- |
| Closest match | the same (Qwen ↔ Qwen) | 55 | 17 | 8 | 0.79 |
| Closest match | across (GPT-2 ↔ Qwen) | 58 | 14 | 13 | 0.75 |
| Other match | the same | 29 | 3 | 13 | 0.63 |
| Other match | across | 31 | 3 | 14 | 0.60 |
| Random pole | the same | 17 | 0 | 17 | 0.41 |
| Random pole | across | 19 | 0 | 19 | 0.43 |

**Table 3.** All studies within one tokenizer and across two, by class. The same tokenizer means Qwen2.5-0.5B and Qwen2.5-1.5B. Across means GPT-2 small and either Qwen2.5 model.

For closest matches, the tokenizer matters a little. Within the Qwen family, which shares a tokenizer, 17 of 55 closest matches pass and 8 fail, with a median balanced accuracy of 0.79. Across tokenizers, GPT-2 to Qwen, 14 of 58 pass and 13 fail, with a median of 0.75. The designed control shows the same tilt: 7 of 15 passes within the family against 3 of 15 across (Table 1). Neither difference is large for its sample, so a closest match found across tokenizers is a good target, perhaps a slightly weaker one than a match within a family.

Other matches gain little from a shared tokenizer. They pass 3 times in each group, and their medians are 0.63 and 0.60. The first reading saw a larger gap for other matches across tokenizers, with a median of 0.53 on 13 studies, but the larger set does not keep it. Random poles score the same with either tokenizer, as a control should.

## Does a higher correlation predict transfer?

The fifth question is whether the correlation between two poles predicts that an explanation carries over. If the correlation measures a shared feature, studies with a higher $r$ should pass more often. Of the 209 studies, 173 have a recorded $r$: the closest matches and the other matches.

The median $r$ is 0.49 for the 37 studies that passed, and 0.37 for the other 136. A higher correlation thus goes with an explanation that carries over. The first reading could not tell whether this was only because closest matches have a higher $r$ than other matches, which they do: a median of 0.45 against 0.29. The larger set can split the two. Within closest matches, the median $r$ is 0.51 for the 31 that passed and 0.43 for the other 82. Within other matches, it is 0.42 for the 6 that passed and 0.29 for the other 54. So $r$ predicts transfer within each class too, and not only through the class.

The trend is loose. Figure 2, right, shows the spread around it. Four closest matches with $r$ below 0.4 score above 0.9. Five studies with $r$ of 0.58 or more fail, among them a closest match with $r = 0.75$. A correlation over one corpus is thus a useful pointer, not a guarantee.

## Do matched poles do the same thing?

The sixth question is whether two poles that share an explanation also share a role. An explanation says on which text a pole fires. It says nothing about what the pole then does to the model's output. Two poles could fire on the same text and push the next token in different directions. We therefore compare what the two poles of each pair do to the next token, for the 31 closest matches that passed under protocol 0.12: 17 within the Qwen family and 14 across tokenizers.

**Two measures.** Each measure gives a vector with one value per token, for each pole in its own model. We compare the two vectors over the tokens that both vocabularies have, matched by their decoded text: 150,208 tokens within the Qwen family and 41,950 across tokenizers.

- **The direct path.** The pole's output direction, read through the unembedding, gives a score for each token. The score's sign follows the pole, so a negative pole's scores change sign. This is a logit lens that skips the final norm. We compare the two poles' scores by Spearman's rank correlation.
- **Ablation.** We zero-ablate the pole on the pair's texts and take, for each token, the clean next-token probability minus the ablated one, averaged over every position. A positive value means that the pole supports the token. The texts are the positive test prompts of the source pole's review and of the transfer study, 11 to 20 texts per pair. Both models read the same texts. We compare the two poles' changes by Pearson's $r$.

**Controls.** Each pair has its own control, drawn from the tested model with a seed fixed by the pole. For the direct path, the source pole is compared with 100 random poles of the tested model. For ablation, it is compared with 20 random poles of the tested model, ablated on the same texts. A random pole that moves the output by less than a KL divergence of $10^{-6}$ gives a vector of rounding noise, so the draw skips it and takes another, up to 40 draws. Every pair got at least 18 such poles. The pair's *percentile* is the share of its control poles that score below the closest match. Over the 31 pairs, we count the pairs whose closest match beats its control's median, and test that count with the sign test of *Method*.

| Measure | Tokenizer | Pairs | Median, closest match | Median, control | Above the control's median | At or above the 95th percentile | Sign test $p$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct path (Spearman) | all | 31 | 0.046 | 0.000 | 26 | 16 | $1.9 \times 10^{-4}$ |
| Direct path (Spearman) | the same | 17 | 0.064 | 0.000 | 15 | 11 | 0.002 |
| Direct path (Spearman) | across | 14 | 0.033 | 0.001 | 11 | 5 | 0.06 |
| Ablation (Pearson) | all | 31 | 0.19 | 0.002 | 26 | 20 | $1.9 \times 10^{-4}$ |
| Ablation (Pearson) | the same | 17 | 0.16 | 0.001 | 15 | 10 | 0.002 |
| Ablation (Pearson) | across | 14 | 0.22 | 0.006 | 11 | 10 | 0.06 |

**Table 4.** What two matched poles do to the next token, for the 31 closest matches that passed, against random poles of the tested model. The control's median is the median over pairs of each pair's control median. Appendix D lists each pair.

Most matched poles do the same thing (Table 4). When each pole is ablated, the two changes in the next token correlate with a median $r$ of 0.19, against 0.002 for random poles. In 26 of 31 pairs, the closest match beats its control's median, and in 20 it beats at least 95% of its control. The direct paths agree too, but weakly: the median Spearman correlation is 0.046, against 0.000 for random poles, and 26 of 31 pairs beat their control's median. Most tokens get a score near zero from both poles, so a rank correlation over the whole shared vocabulary stays small even when the two poles' top tokens agree. Across tokenizers, both measures show the same direction on fewer pairs, and with 14 pairs the sign test does not reach 0.05.

The two measures can disagree, and ablation is the closer match to the explanation. GPT-2 L3/N3040+ and its closest match Qwen-0.5B L4/N3019+ fire on text about women. Their direct paths promote unrelated tokens: "maid" and "Anne" in GPT-2, fragments in Qwen. Ablation shows a shared role: in both models, the pole supports " she", " her" and " She", with $r = 0.63$. These are early poles, so their effect on the next token goes through later layers, which the direct path does not see. Where the two measures agree, the agreement is plain. Qwen-1.5B L26/N641− and Qwen-0.5B L22/N2613+ both promote " sequence" and " sequences" through the direct path, and their ablations correlate at $r = 0.79$.

Five pairs fall below their control's median on ablation. Two of them share a pole, Qwen-1.5B L24/N2075+, and they show the clearest difference of role. All three poles pass one explanation: each is on inside an unclosed round bracket, up to the token before the bracket closes. Both of N2075's partners, GPT-2 L9/N340+ and Qwen-0.5B L20/N2412+, support the closing bracket, ")", and tokens such as ")." and "),". N2075's ablation correlates with its partners' at $r = -0.85$ and $-0.54$. Where one pole supports a token, the other works against it. So N2075 fires on the same text as its partners and pushes the next token the other way. Gurnee et al. (2024) describe late-layer neurons that raise the probability of a set of tokens and others that lower it, which they call prediction and suppression neurons. N2075 sits in layer 24 of 28, and its pair looks like a prediction pole matched with a suppression pole. In the other three pairs, the roles differ less clearly. GPT-2 L9/N1357+ supports " attention" and " respect", and its closest match Qwen-1.5B L26/N884+ supports " approval" and " praise": related words, but not the same tokens.

So a shared explanation mostly comes with a shared role, but not always. In 26 of 31 passing pairs, the two poles move the next token the same way more than random poles do. In at least one pole, the shared trigger comes with the opposite effect.

## Discussion

The results fit one picture. A mutual best match is a good target for an explanation, far better than a random pole and better than another close match. In the designed control, the closest match wins all 30 pairs. Over all studies, the median balanced accuracy is 0.78 on closest matches, and fewer than a fifth fail. On other matches, the median is 0.61, and almost half fail. Yet the whole explanation seldom passes: 31 of 113 closest matches. This suggests that a closest match and its source tend to share the core of a feature, but differ at its edges.

**Why partial transfer is the common outcome.** There are at least three readings, and the data do not choose between them. First, the two poles may encode the same feature with different boundaries. One model may treat a token as an instance of the feature and the other may not. The first transfer studies give an example ([matching neurons](../../docs/analyses/sister-neurons.md)). A Qwen explanation of a separator detector passed every hard negative on its GPT-2 closest match, but two of its positive test prompts failed. Second, a pole may have more than one mode, in the sense of Tigges et al. (2026), and only some modes may recur. An explanation that covers two modes would then pass the test prompts of the shared mode and fail those of the other. This would show as a partial pass, which is the most common verdict on closest matches. Third, the review is noisy, and an explanation near a threshold can fail by chance (*Limitations*). The designed control adds a fourth, narrower reading. Several closest matches failed only on the predicted counterfactuals, because the effect went the predicted way but was larger than predicted. The core of the explanation carried, and its magnitude did not.

**Relation to universality.** Gurnee et al. (2024) find 1–5% of GPT-2 neurons universal across seeds of one model. Li et al. (2016) find that "some features are learned reliably in multiple networks, yet other features are not consistently learned". Gurnee et al. chose seeds of one architecture, trained on the same data, as "the most favorable experimental conditions for measuring universality". Our models differ far more than seeds do: they differ in family, size, data and tokenizer. That closest matches exist across them at all, and that their explanations carry in part, extends the picture of partial universality to a harder case. It also adds a test that correlation alone does not give. A high correlation over one corpus does not imply that an explanation transfers. Five studies with $r$ of 0.58 or more fail (Figure 2, right).

**Relation to the neuron basis.** Shabalin and Piotrowski (2026) find that features aligned with neurons recur across training runs of a dictionary. Tigges et al. (2026) find that a pole's two signs usually have unrelated roles. Both support matching poles, not whole neurons. The search agrees: 24 of 53 closest matches between the two Qwen models join a positive pole to a negative one ([matching neurons](../../docs/analyses/sister-neurons.md)). Our results add that the neuron basis also supports some transfer of explanations across models, though seldom of a whole explanation. The draw of random poles adds a caution for GPT-2: most of its random negative poles are on for most tokens, so a random pole of GPT-2 is a weak picture of a typical unit.

**Relation to depth.** Faumi and Sumanathilaka (2026) show that layers correspond better by relative depth than by index. The match search compares every layer, so it does not need this assumption. It nonetheless finds closest matches at about the same relative depth. DistilGPT-2 would test the search on a pair of models that share a tokenizer and a width, and differ in depth (#3853). If distillation keeps early structure and loses late structure, closest matches of GPT-2's passing poles should be common early and rare late.

**Balanced accuracy suits these test prompt sets.** The headline medians are balanced accuracies. Oikarinen et al. (2025) show that balanced accuracy can mislead on rare concepts, where it cannot tell an exact explanation from a too generic one. Our sets of test prompts are not of that kind. Positive test prompts make up about a third of each set, where the theory of Oikarinen et al. has the score fall clearly for a too generic explanation. On these test prompt sets, balanced accuracy therefore separates explanations that carry from those that do not.

**A shared trigger mostly comes with a shared role.** A transfer study tests on which text a pole fires. The comparison of roles adds what the pole then does. For 26 of 31 passing pairs, the two poles move the next token the same way, more than random poles of the tested model do. So the match search and the review find poles that mostly share both a trigger and an effect. The exceptions matter as much. Qwen-1.5B L24/N2075+ fires inside an unclosed bracket, as its two partners do, but it works against the tokens that they support. An explanation of what makes a pole fire can therefore carry over whole while the pole's role reverses. A claim that two models share a unit needs both tests.

**What this does not show.** Whether two poles that share an explanation represent the same feature in the same way inside their models. The comparison of roles reads only the next token, through the direct path and through zero-ablation on a few texts. It does not trace the effect through later layers, and it does not patch one model's pole into the other.

## Limitations

- **A small designed control.** The control has 30 pairs, and most test a pole of Qwen2.5-0.5B (20 pairs). Its result is decisive for the contrast with random poles, but its rate of passing rests on 30 closest matches.
- **The other studies are not a designed experiment.** The 179 poles outside the control are those that agents tested when the planner drew them. Their class sizes, models and agents were not balanced in advance.
- **One protocol, but measured again.** Every verdict is under protocol 0.12, but most were measured again from test prompts written under earlier protocols. The test prompts themselves are those of the original review. Of the Qwen2.5-1.5B studies, 79 were measured again in bfloat16, because the shared GPU had no room for float32. On 85 studies measured both ways, 84 verdicts agree.
- **Records without their source.** 36 studies of the control do not name their source in the record. This paper takes their sources from the control's list, in which each study names its source and its record.
- **One review per study.** First readings of one hypothesis agree on a pass about 71% of the time ([statistics of our explanations](../../docs/analyses/registry-stats.md)), so a study's verdict is noisy. Yan et al. (2025) frame this as the stability of an explanation across probing sets. Each study here reads one test prompt set, so it gives no measure of that stability.
- **One corpus.** The search correlates poles over one corpus of 500 documents, with one random rotation per layer. A match on that corpus may not hold on other text.
- **Three models.** The paper leaves out 63 studies to and from Pythia-70m, whose tokenizer the comparison does not cover.
- **The ablation control is weaker than the matched poles.** Random poles seldom fire on the pairs' texts. Ablating one moves the next token by a median KL divergence of $5 \times 10^{-6}$, against $1.6 \times 10^{-3}$ for the closest matches. The control skips poles below $10^{-6}$, but it does not match the size of the effect. So part of the ablation result may only show that a closest match has an effect on these texts at all. The direct-path control does not depend on firing, and it points the same way.
- **Roles only for passing pairs.** The comparison of roles covers the 31 closest matches that passed. It cannot say whether a shared role goes with an explanation that carries over, because it has no failed pairs to compare.
- **A few texts, and a simple lens.** Each pair's ablation reads 11 to 20 texts, all of them positive test prompts from the reviews. The direct path skips the final norm, and the comparison keeps only the tokens whose decoded text both vocabularies share. All of it ran once, in float32 on a CPU.

## Conclusion

A passing explanation describes a matched pole in another model in part much more often than in full. In a designed control of 30 pairs, it carries better to the source's closest match than to a random pole of the same model every time. It passes on 10 of the 30 closest matches and on none of the random poles. Over 209 poles under one protocol, it passes on 27% of closest matches, 10% of other matches and none of 36 random poles. On closest matches, its median balanced accuracy is 0.78, and only 19% fail. A closest match across tokenizers is a slightly weaker target than one within the Qwen family, and a higher correlation predicts transfer within each class. For 26 of the 31 closest matches that pass, the two poles also move the next token the same way, more than random poles do. But one pole shares its partners' trigger and has the opposite effect. So a mutual best match is a useful start for explaining a pole of a new model, but its explanation still needs a review of its own, and a claim of a shared role needs a test of its own. Patching one model's pole into the other would test that role more directly than ablation does.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Dravid, A., Bahri, Y., Efros, A. A., & Gandelsman, Y. (2026). *Neuron populations exhibit divergent selectivity with scale*. [arXiv:2606.03990](https://arxiv.org/abs/2606.03990).
- Faumi, N., & Sumanathilaka, D. (2026). *What survives distillation? A mechanistic interpretability study of GPT-2 and DistilGPT-2*. Preprint. [arXiv:2610.37157](https://arxiv.org/abs/2610.37157).
- Gurnee, W., Horsley, T., Guo, Z. C., Kheirkhah, T. R., Sun, Q., Hathaway, W., Nanda, N., & Bertsimas, D. (2024). *Universal neurons in GPT2 language models*. Transactions on Machine Learning Research. [OpenReview](https://openreview.net/forum?id=ZeI104QZ8I). [arXiv:2401.12181](https://arxiv.org/abs/2401.12181).
- Li, Y., Yosinski, J., Clune, J., Lipson, H., & Hopcroft, J. (2016). *Convergent learning: Do different neural networks learn the same representations?* ICLR 2016. [arXiv:1511.07543](https://arxiv.org/abs/1511.07543).
- Oikarinen, T., Yan, G., & Weng, T.-W. (2025). *Evaluating neuron explanations: A unified framework with sanity checks*. ICML 2025. [arXiv:2506.05774](https://arxiv.org/abs/2506.05774).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. [OpenAI](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Shabalin, S., & Piotrowski, M. (2026). *Comparing sparsified MLPs and transcoders: Many transcoder features are neurons in disguise*. NeurIPS 2026 workshop on interpretability as a science. [arXiv:2610.24521](https://arxiv.org/abs/2610.24521).
- Tigges, C., Kowal, M., McGrath, T., Lewis, O., & Cammarata, N. (2026). *Neurons as an interpretable basis*. Goodfire Research. [goodfire.com](https://www.goodfire.com/research/neurons-as-an-interpretable-basis).
- Yan, G., Oikarinen, T., & Weng, T.-W. (2025). *Faithful and stable neuron explanations for trustworthy mechanistic interpretability*. Mechanistic Interpretability Workshop at NeurIPS 2025. [arXiv:2512.18092](https://arxiv.org/abs/2512.18092).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### A. Reproduce

The first command measures every transfer study again from its stored probes under the current protocol. It loads each tested model, so it needs a GPU for Qwen2.5-1.5B in reasonable time, and its rows are already in `docs/analyses/explanation-transfer-reevaluated.jsonl`. The second command reads those rows, the sister search's rows in `docs/analyses/sister-neurons.jsonl` and the designed control's list in `control.jsonl`, and writes `results.jsonl`. It reads the stored verdicts of the control records that have no `sister_of` link. It draws no random numbers. The rotated baseline of the sister search is seeded by model and layer. The third command draws both figures.

    uv run python scripts/explanation_transfer_reevaluate.py
    uv run python scripts/explanation_transfer.py \
        --out papers/explanations-across-models/results.jsonl
    uv run python scripts/paper_figures.py

The control's batches drew their sources with `random.Random(3817)` for batch 1 and `random.Random(3817N)` for batch N after it, skipping the sources of earlier batches, and drew each random pole with `audit --random --sister-of`, whose draw is seeded. Each `study` row of `results.jsonl` names its experiment, and each row of `control.jsonl` names its record and the pull request that added it, so a reader can find each record in `wiki/experiments/`. The draws that stopped are in `wiki/draws/`.

The next command compares the roles of the passing pairs and writes `roles.jsonl`: one row per pair, then one summary row per measure and tokenizer group. It reads `results.jsonl`, the measured rows and `control.jsonl`, and the texts of each pair's two records. It loads one model at a time. Each pair's random poles are drawn with `random.Random("3817/<tested pole>")`, so a run gives the same controls. A run appends each pair's row as it ends, and a new run skips the pairs that the file already has. `--model` limits a run to the pairs that test a pole of one model, and `--shard K/N` to every Nth pair, so that several runs can share the work. Then one last run with no option writes the summary rows. The rows in `roles.jsonl` came from CPU runs in float32.

    uv run python scripts/explanation_transfer_roles.py \
        --out papers/explanations-across-models/roles.jsonl --device cpu

### B. All 209 tested poles

Table 5 lists the 209 tested poles, from `results.jsonl`. Each row is the first study of its tested pole, and rows are sorted by class, then by balanced accuracy. A pole is named by its model, its layer and its neuron, with + for the positive pole and − for the negative one. Qwen-0.5B and Qwen-1.5B stand for Qwen2.5-0.5B and Qwen2.5-1.5B. The column $r$ is the correlation between the two poles that the match search recorded. Random poles have none.

| Tested pole | Class | Source pole | Tokenizer | $r$ | Outcome | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen-0.5B L0/N848− | Closest match | GPT-2 L0/N2874+ | cross | 0.91 | passed | 1.00 |
| Qwen-1.5B L16/N4458− | Closest match | Qwen-0.5B L6/N1189+ | same | 0.33 | partial | 1.00 |
| Qwen-1.5B L22/N2260− | Closest match | Qwen-0.5B L22/N2511− | same | 0.92 | partial | 0.99 |
| Qwen-1.5B L2/N7146− | Closest match | Qwen-0.5B L1/N2217− | same | 0.55 | passed | 0.97 |
| Qwen-0.5B L7/N573+ | Closest match | GPT-2 L6/N1739+ | cross | 0.67 | partial | 0.95 |
| Qwen-0.5B L4/N2829+ | Closest match | Qwen-1.5B L2/N351− | same | 0.69 | passed | 0.94 |
| Qwen-0.5B L1/N3190+ | Closest match | GPT-2 L3/N720+ | cross | 0.36 | partial | 0.93 |
| Qwen-1.5B L24/N6717− | Closest match | Qwen-0.5B L21/N2536− | same | 0.27 | partial | 0.93 |
| Qwen-1.5B L19/N7272− | Closest match | Qwen-0.5B L17/N1742+ | same | 0.52 | partial | 0.92 |
| Qwen-1.5B L26/N6260− | Closest match | Qwen-0.5B L22/N1068− | same | 0.28 | partial | 0.92 |
| Qwen-0.5B L0/N2011+ | Closest match | GPT-2 L0/N2549+ | cross | 0.89 | partial | 0.90 |
| Qwen-0.5B L19/N1707− | Closest match | Qwen-1.5B L24/N3825− | same | 0.32 | partial | 0.90 |
| Qwen-0.5B L20/N2412+ | Closest match | Qwen-1.5B L24/N2075+ | same | 0.74 | passed | 0.90 |
| GPT-2 L0/N1291+ | Closest match | Qwen-0.5B L0/N1330+ | cross | 0.88 | passed | 0.90 |
| Qwen-0.5B L5/N3833+ | Closest match | GPT-2 L3/N1037+ | cross | 0.73 | passed | 0.89 |
| Qwen-1.5B L1/N444− | Closest match | GPT-2 L1/N1435+ | cross | 0.49 | passed | 0.89 |
| Qwen-0.5B L4/N859− | Closest match | Qwen-1.5B L2/N8544+ | same | 0.66 | passed | 0.89 |
| Qwen-1.5B L19/N6120+ | Closest match | Qwen-0.5B L16/N1584− | same | 0.37 | partial | 0.88 |
| GPT-2 L8/N1096+ | Closest match | Qwen-0.5B L15/N61− | cross | 0.56 | partial | 0.88 |
| Qwen-0.5B L15/N3293− | Closest match | Qwen-1.5B L19/N6223− | same | 0.65 | partial | 0.88 |
| Qwen-0.5B L4/N3019+ | Closest match | GPT-2 L3/N3040+ | cross | 0.62 | passed | 0.88 |
| Qwen-1.5B L3/N4190− | Closest match | Qwen-0.5B L7/N1438+ | same | 0.77 | partial | 0.88 |
| Qwen-0.5B L0/N965+ | Closest match | Qwen-1.5B L22/N5737− | same | 0.83 | partial | 0.87 |
| Qwen-0.5B L20/N2392− | Closest match | GPT-2 L7/N1101+ | cross | 0.47 | partial | 0.86 |
| Qwen-0.5B L9/N4045− | Closest match | Qwen-1.5B L13/N7836− | same | 0.36 | passed | 0.86 |
| Qwen-1.5B L22/N7894+ | Closest match | Qwen-0.5B L16/N2128+ | same | 0.75 | partial | 0.86 |
| GPT-2 L0/N2495+ | Closest match | Qwen-0.5B L0/N4325− | cross | 0.77 | partial | 0.86 |
| Qwen-1.5B L5/N5356+ | Closest match | Qwen-0.5B L5/N151− | same | 0.53 | passed | 0.85 |
| GPT-2 L0/N754+ | Closest match | Qwen-0.5B L0/N3199+ | cross | 0.60 | passed | 0.85 |
| Qwen-0.5B L10/N3260+ | Closest match | Qwen-1.5B L13/N4792+ | same | 0.30 | partial | 0.85 |
| Qwen-0.5B L20/N2184− | Closest match | GPT-2 L6/N763+ | cross | 0.66 | partial | 0.85 |
| Qwen-0.5B L20/N315− | Closest match | GPT-2 L10/N2954+ | cross | 0.53 | partial | 0.85 |
| Qwen-1.5B L0/N7279+ | Closest match | Qwen-0.5B L1/N1675− | same | 0.40 | partial | 0.85 |
| Qwen-1.5B L1/N1414+ | Closest match | Qwen-0.5B L0/N996− | same | 0.41 | passed | 0.85 |
| GPT-2 L2/N1230+ | Closest match | Qwen-1.5B L0/N5531+ | cross | 0.38 | passed | 0.85 |
| Qwen-1.5B L21/N2033− | Closest match | Qwen-0.5B L17/N4749− | same | 0.77 | passed | 0.85 |
| GPT-2 L6/N1314+ | Closest match | Qwen-0.5B L4/N2436− | cross | 0.33 | partial | 0.83 |
| Qwen-0.5B L1/N837− | Closest match | GPT-2 L0/N908+ | cross | 0.88 | partial | 0.82 |
| Qwen-0.5B L22/N2613+ | Closest match | Qwen-1.5B L26/N641− | same | 0.42 | passed | 0.82 |
| Qwen-1.5B L11/N8340+ | Closest match | GPT-2 L7/N2530+ | cross | 0.28 | partial | 0.82 |
| Qwen-1.5B L3/N5957+ | Closest match | Qwen-0.5B L5/N4458− | same | 0.51 | passed | 0.82 |
| GPT-2 L2/N2259+ | Closest match | Qwen-0.5B L0/N2709− | cross | 0.22 | partial | 0.82 |
| Qwen-0.5B L0/N3838+ | Closest match | GPT-2 L0/N1832+ | cross | 0.54 | passed | 0.82 |
| Qwen-1.5B L0/N1370+ | Closest match | Qwen-0.5B L0/N869+ | same | 0.76 | partial | 0.82 |
| Qwen-1.5B L27/N4346+ | Closest match | GPT-2 L8/N689+ | cross | 0.62 | partial | 0.81 |
| Qwen-1.5B L22/N5737− | Closest match | GPT-2 L0/N504+ | cross | 0.86 | passed | 0.81 |
| Qwen-1.5B L18/N5828+ | Closest match | Qwen-0.5B L15/N3882+ | same | 0.37 | passed | 0.81 |
| Qwen-1.5B L24/N2075+ | Closest match | GPT-2 L9/N340+ | cross | 0.72 | passed | 0.80 |
| Qwen-0.5B L3/N3573− | Closest match | GPT-2 L1/N1435+ | cross | 0.55 | partial | 0.80 |
| Qwen-1.5B L4/N6041+ | Closest match | Qwen-0.5B L5/N2106− | same | 0.49 | passed | 0.80 |
| Qwen-0.5B L6/N18− | Closest match | Qwen-1.5B L7/N587+ | same | 0.31 | passed | 0.79 |
| Qwen-0.5B L6/N794− | Closest match | GPT-2 L6/N62+ | cross | 0.42 | partial | 0.79 |
| Qwen-0.5B L7/N2313− | Closest match | GPT-2 L6/N1828+ | cross | 0.45 | partial | 0.79 |
| Qwen-1.5B L0/N935− | Closest match | Qwen-0.5B L0/N3199+ | same | 0.79 | partial | 0.79 |
| Qwen-1.5B L6/N6675− | Closest match | Qwen-0.5B L2/N414− | same | 0.59 | partial | 0.79 |
| Qwen-1.5B L26/N884+ | Closest match | GPT-2 L9/N1357+ | cross | 0.28 | passed | 0.78 |
| Qwen-0.5B L23/N3732− | Closest match | Qwen-1.5B L27/N5752+ | same | 0.60 | partial | 0.78 |
| Qwen-1.5B L0/N5531+ | Closest match | Qwen-0.5B L0/N532+ | same | 0.33 | passed | 0.78 |
| Qwen-1.5B L3/N1356+ | Closest match | GPT-2 L5/N11+ | cross | 0.38 | passed | 0.78 |
| Qwen-0.5B L15/N3882+ | Closest match | GPT-2 L7/N2392+ | cross | 0.44 | passed | 0.75 |
| Qwen-0.5B L3/N1281+ | Closest match | GPT-2 L2/N1835+ | cross | 0.56 | partial | 0.75 |
| Qwen-1.5B L20/N260+ | Closest match | Qwen-0.5B L17/N2593+ | same | 0.30 | partial | 0.75 |
| Qwen-1.5B L5/N4927− | Closest match | Qwen-0.5B L5/N33− | same | 0.39 | partial | 0.75 |
| GPT-2 L9/N2558+ | Closest match | Qwen-0.5B L21/N4307+ | cross | 0.68 | partial | 0.75 |
| Qwen-0.5B L16/N2802+ | Closest match | Qwen-1.5B L20/N6271+ | same | 0.60 | passed | 0.75 |
| Qwen-1.5B L9/N6519+ | Closest match | Qwen-0.5B L11/N805+ | same | 0.20 | partial | 0.75 |
| Qwen-0.5B L16/N2557+ | Closest match | GPT-2 L5/N11+ | cross | 0.44 | passed | 0.72 |
| Qwen-0.5B L16/N2682+ | Closest match | GPT-2 L6/N1993+ | cross | 0.43 | partial | 0.72 |
| Qwen-1.5B L19/N1057+ | Closest match | Qwen-0.5B L17/N3673+ | same | 0.33 | passed | 0.72 |
| Qwen-1.5B L23/N5776+ | Closest match | GPT-2 L6/N763+ | cross | 0.66 | partial | 0.72 |
| Qwen-1.5B L3/N317− | Closest match | GPT-2 L1/N185+ | cross | 0.34 | partial | 0.72 |
| Qwen-0.5B L8/N4284− | Closest match | GPT-2 L4/N961+ | cross | 0.33 | partial | 0.71 |
| Qwen-0.5B L13/N2735− | Closest match | GPT-2 L0/N1310+ | cross | 0.31 | partial | 0.70 |
| Qwen-0.5B L14/N4242+ | Closest match | Qwen-1.5B L16/N8418− | same | 0.19 | passed | 0.70 |
| Qwen-1.5B L22/N5178+ | Closest match | GPT-2 L11/N932+ | cross | 0.68 | partial | 0.70 |
| GPT-2 L5/N771+ | Closest match | Qwen-0.5B L7/N1141+ | cross | 0.55 | partial | 0.70 |
| Qwen-1.5B L20/N8151− | Closest match | GPT-2 L4/N1350+ | cross | 0.51 | partial | 0.70 |
| Qwen-0.5B L7/N4449− | Closest match | Qwen-1.5B L3/N1356+ | same | 0.58 | partial | 0.68 |
| Qwen-1.5B L21/N5043− | Closest match | Qwen-0.5B L16/N2557+ | same | 0.63 | partial | 0.68 |
| Qwen-1.5B L12/N4276+ | Closest match | GPT-2 L3/N2656+ | cross | 0.34 | partial | 0.67 |
| Qwen-1.5B L2/N3369− | Closest match | Qwen-0.5B L4/N429+ | same | 0.77 | partial | 0.67 |
| Qwen-0.5B L11/N2180− | Closest match | Qwen-1.5B L15/N8886+ | same | 0.20 | partial | 0.65 |
| Qwen-1.5B L18/N853+ | Closest match | GPT-2 L7/N2392+ | cross | 0.39 | partial | 0.65 |
| Qwen-1.5B L26/N1671− | Closest match | Qwen-0.5B L23/N726− | same | 0.34 | partial | 0.65 |
| Qwen-1.5B L12/N4721+ | Closest match | Qwen-0.5B L7/N3902+ | same | 0.39 | partial | 0.64 |
| Qwen-1.5B L12/N5590+ | Closest match | Qwen-0.5B L11/N3129− | same | 0.27 | partial | 0.64 |
| Qwen-1.5B L17/N1567+ | Closest match | GPT-2 L5/N239+ | cross | 0.37 | partial | 0.64 |
| Qwen-1.5B L4/N6041− | Closest match | Qwen-0.5B L5/N2106+ | same | 0.23 | partial | 0.63 |
| Qwen-1.5B L6/N8549+ | Closest match | Qwen-0.5B L4/N3740− | same | 0.20 | partial | 0.63 |
| Qwen-1.5B L2/N2198+ | Closest match | GPT-2 L3/N830+ | cross | 0.31 | partial | 0.60 |
| Qwen-1.5B L20/N2500+ | Closest match | Qwen-0.5B L16/N4681+ | same | 0.36 | partial | 0.60 |
| GPT-2 L2/N1448+ | Closest match | Qwen-0.5B L16/N1502− | cross | 0.77 | partial | 0.60 |
| Qwen-1.5B L20/N5477+ | Closest match | Qwen-0.5B L16/N671− | same | 0.18 | failed | 0.60 |
| Qwen-0.5B L8/N2491+ | Closest match | Qwen-1.5B L11/N868+ | same | 0.28 | failed | 0.57 |
| Qwen-1.5B L4/N8374+ | Closest match | GPT-2 L7/N1020+ | cross | 0.40 | failed | 0.57 |
| GPT-2 L6/N1444+ | Closest match | Qwen-0.5B L19/N1375+ | cross | 0.50 | failed | 0.57 |
| GPT-2 L8/N1871+ | Closest match | Qwen-0.5B L6/N2978− | cross | 0.39 | failed | 0.57 |
| Qwen-1.5B L3/N1989− | Closest match | Qwen-0.5B L4/N52− | same | 0.43 | failed | 0.57 |
| Qwen-0.5B L19/N404+ | Closest match | GPT-2 L9/N1357+ | cross | 0.36 | failed | 0.55 |
| GPT-2 L11/N3051+ | Closest match | Qwen-0.5B L23/N4102− | cross | 0.75 | failed | 0.55 |
| Qwen-0.5B L9/N25+ | Closest match | GPT-2 L5/N428+ | cross | 0.49 | failed | 0.53 |
| Qwen-1.5B L23/N5941− | Closest match | GPT-2 L7/N1101+ | cross | 0.47 | failed | 0.52 |
| Qwen-0.5B L1/N1782+ | Closest match | GPT-2 L7/N1020+ | cross | 0.34 | failed | 0.50 |
| Qwen-1.5B L15/N8847+ | Closest match | Qwen-0.5B L9/N1458− | same | 0.26 | failed | 0.50 |
| Qwen-1.5B L25/N3013− | Closest match | Qwen-0.5B L20/N3207− | same | 0.60 | failed | 0.50 |
| Qwen-1.5B L7/N7802+ | Closest match | GPT-2 L8/N129+ | cross | 0.50 | failed | 0.50 |
| Qwen-1.5B L18/N8891− | Closest match | Qwen-0.5B L15/N946− | same | 0.28 | failed | 0.49 |
| Qwen-1.5B L25/N214+ | Closest match | Qwen-0.5B L21/N1368− | same | 0.58 | failed | 0.49 |
| GPT-2 L0/N996+ | Closest match | Qwen-0.5B L0/N430+ | cross | 0.53 | failed | 0.47 |
| Qwen-0.5B L19/N1656+ | Closest match | GPT-2 L8/N129+ | cross | 0.40 | failed | 0.46 |
| Qwen-0.5B L3/N2347− | Closest match | GPT-2 L6/N1711+ | cross | 0.35 | failed | 0.43 |
| Qwen-1.5B L4/N6256+ | Closest match | Qwen-0.5B L3/N3824+ | same | 0.27 | failed | 0.43 |
| Qwen-1.5B L0/N2596+ | Closest match | GPT-2 L1/N493+ | cross | 0.42 | failed | 0.42 |
| Qwen-1.5B L23/N7919− | Other match | Qwen-0.5B L20/N3989− | same | 0.24 | partial | 0.93 |
| Qwen-1.5B L4/N2879+ | Other match | Qwen-0.5B L1/N2217− | same | 0.27 | partial | 0.93 |
| Qwen-0.5B L20/N4295− | Other match | GPT-2 L11/N1568+ | cross | 0.45 | passed | 0.90 |
| Qwen-1.5B L17/N1630− | Other match | Qwen-0.5B L17/N2515− | same | 0.29 | partial | 0.86 |
| Qwen-0.5B L17/N2256− | Other match | Qwen-1.5B L11/N2249− | same | 0.22 | partial | 0.85 |
| Qwen-0.5B L20/N35− | Other match | GPT-2 L9/N2409+ | cross | 0.73 | passed | 0.85 |
| GPT-2 L11/N2228+ | Other match | Qwen-0.5B L22/N1629− | cross | 0.20 | partial | 0.85 |
| Qwen-1.5B L27/N5752+ | Other match | GPT-2 L7/N1981+ | cross | 0.26 | passed | 0.83 |
| Qwen-1.5B L19/N6223− | Other match | Qwen-0.5B L7/N1438+ | same | 0.55 | passed | 0.82 |
| Qwen-1.5B L22/N2284+ | Other match | Qwen-0.5B L17/N2593+ | same | 0.16 | passed | 0.82 |
| Qwen-1.5B L11/N3576− | Other match | Qwen-0.5B L12/N3560+ | same | 0.39 | passed | 0.82 |
| GPT-2 L11/N2215+ | Other match | Qwen-0.5B L20/N4378− | cross | 0.43 | partial | 0.82 |
| GPT-2 L8/N893+ | Other match | Qwen-1.5B L3/N1356+ | cross | 0.21 | partial | 0.80 |
| GPT-2 L10/N657+ | Other match | Qwen-0.5B L23/N3660+ | cross | 0.58 | partial | 0.78 |
| Qwen-0.5B L22/N4206− | Other match | Qwen-1.5B L25/N3445− | same | 0.58 | partial | 0.75 |
| Qwen-1.5B L27/N1526− | Other match | Qwen-0.5B L23/N3967− | same | 0.14 | partial | 0.75 |
| GPT-2 L8/N2754+ | Other match | Qwen-1.5B L22/N5737− | cross | 0.77 | partial | 0.72 |
| Qwen-1.5B L18/N7662− | Other match | Qwen-0.5B L13/N3426+ | same | 0.22 | partial | 0.71 |
| GPT-2 L3/N358+ | Other match | Qwen-0.5B L15/N366+ | cross | 0.33 | partial | 0.71 |
| Qwen-1.5B L25/N5907+ | Other match | GPT-2 L4/N3028+ | cross | 0.29 | partial | 0.70 |
| Qwen-1.5B L17/N8924+ | Other match | GPT-2 L4/N2866+ | cross | 0.39 | partial | 0.70 |
| Qwen-1.5B L5/N6511− | Other match | Qwen-0.5B L5/N2368+ | same | 0.52 | partial | 0.70 |
| Qwen-1.5B L9/N7242+ | Other match | Qwen-0.5B L16/N2641− | same | 0.24 | partial | 0.68 |
| Qwen-1.5B L4/N187− | Other match | Qwen-0.5B L7/N4652− | same | 0.27 | partial | 0.65 |
| Qwen-0.5B L23/N2135+ | Other match | GPT-2 L11/N438+ | cross | 0.52 | partial | 0.64 |
| Qwen-1.5B L23/N6981+ | Other match | Qwen-0.5B L22/N337+ | same | 0.31 | partial | 0.64 |
| GPT-2 L6/N2173+ | Other match | Qwen-0.5B L5/N3833+ | cross | 0.51 | partial | 0.64 |
| Qwen-0.5B L18/N3157− | Other match | Qwen-1.5B L4/N6256+ | same | 0.17 | partial | 0.62 |
| Qwen-0.5B L6/N4305+ | Other match | GPT-2 L7/N1020+ | cross | 0.29 | partial | 0.62 |
| GPT-2 L0/N1861+ | Other match | Qwen-0.5B L4/N2436− | cross | 0.19 | partial | 0.62 |
| Qwen-0.5B L16/N2177+ | Other match | GPT-2 L6/N2981+ | cross | 0.41 | partial | 0.60 |
| Qwen-0.5B L20/N2009− | Other match | Qwen-1.5B L23/N2474+ | same | 0.32 | partial | 0.60 |
| GPT-2 L5/N2265+ | Other match | Qwen-0.5B L3/N2179+ | cross | 0.10 | partial | 0.60 |
| Qwen-1.5B L27/N5611+ | Other match | GPT-2 L11/N830+ | cross | 0.43 | failed | 0.57 |
| Qwen-0.5B L16/N1147+ | Other match | GPT-2 L0/N675+ | cross | 0.35 | failed | 0.55 |
| Qwen-0.5B L21/N1785− | Other match | GPT-2 L10/N2400+ | cross | 0.49 | failed | 0.55 |
| Qwen-1.5B L12/N195− | Other match | Qwen-0.5B L4/N4339+ | same | 0.23 | failed | 0.55 |
| Qwen-1.5B L17/N5841+ | Other match | Qwen-0.5B L12/N2218− | same | 0.18 | failed | 0.54 |
| Qwen-0.5B L17/N177+ | Other match | GPT-2 L0/N1310+ | cross | 0.28 | failed | 0.53 |
| Qwen-0.5B L3/N2280+ | Other match | Qwen-1.5B L1/N987− | same | 0.13 | failed | 0.51 |
| Qwen-0.5B L16/N4004− | Other match | GPT-2 L8/N1343+ | cross | 0.42 | failed | 0.50 |
| Qwen-1.5B L25/N3445− | Other match | Qwen-0.5B L12/N4099− | same | 0.38 | failed | 0.50 |
| Qwen-1.5B L27/N6147− | Other match | GPT-2 L11/N438+ | cross | 0.60 | failed | 0.50 |
| Qwen-1.5B L27/N6169− | Other match | GPT-2 L10/N849+ | cross | 0.43 | failed | 0.50 |
| Qwen-0.5B L15/N2337+ | Other match | Qwen-1.5B L5/N560− | same | 0.15 | failed | 0.48 |
| Qwen-0.5B L23/N3791+ | Other match | GPT-2 L2/N522+ | cross | 0.18 | failed | 0.48 |
| Qwen-1.5B L24/N4642+ | Other match | Qwen-0.5B L21/N2858+ | same | 0.64 | failed | 0.48 |
| Qwen-0.5B L3/N1961+ | Other match | Qwen-1.5B L6/N497− | same | 0.14 | failed | 0.47 |
| Qwen-1.5B L1/N34− | Other match | Qwen-0.5B L21/N567− | same | 0.14 | failed | 0.47 |
| Qwen-1.5B L3/N893− | Other match | GPT-2 L9/N1217+ | cross | 0.23 | failed | 0.47 |
| GPT-2 L10/N552+ | Other match | Qwen-0.5B L22/N2126+ | cross | 0.23 | failed | 0.47 |
| Qwen-0.5B L23/N2817+ | Other match | GPT-2 L11/N2411+ | cross | 0.26 | failed | 0.46 |
| Qwen-1.5B L26/N7101+ | Other match | Qwen-0.5B L21/N953− | same | 0.47 | failed | 0.46 |
| Qwen-1.5B L10/N4725− | Other match | Qwen-0.5B L9/N618− | same | 0.13 | failed | 0.46 |
| Qwen-1.5B L13/N7895+ | Other match | GPT-2 L4/N2930+ | cross | 0.44 | failed | 0.46 |
| Qwen-1.5B L1/N7738− | Other match | Qwen-0.5B L2/N3729+ | same | 0.14 | failed | 0.45 |
| GPT-2 L2/N2673+ | Other match | Qwen-1.5B L5/N5356+ | cross | 0.20 | failed | 0.45 |
| Qwen-1.5B L23/N6314− | Other match | Qwen-0.5B L22/N2126+ | same | 0.29 | failed | 0.42 |
| Qwen-0.5B L0/N3685− | Other match | GPT-2 L5/N942+ | cross | 0.31 | failed | 0.33 |
| Qwen-0.5B L21/N661− | Other match | Qwen-1.5B L17/N6653+ | same | 0.10 | failed | 0.33 |
| GPT-2 L5/N736− | Random pole | Qwen-0.5B L7/N1141+ | cross | – | failed | 0.53 |
| Qwen-0.5B L13/N2841− | Random pole | GPT-2 L4/N961+ | cross | – | failed | 0.53 |
| Qwen-1.5B L2/N8308− | Random pole | Qwen-0.5B L0/N996− | same | – | failed | 0.50 |
| Qwen-1.5B L24/N3755− | Random pole | Qwen-0.5B L16/N706+ | same | – | failed | 0.50 |
| GPT-2 L6/N2145− | Random pole | Qwen-0.5B L0/N1330+ | cross | – | failed | 0.50 |
| GPT-2 L7/N2400+ | Random pole | Qwen-0.5B L0/N2709− | cross | – | failed | 0.47 |
| Qwen-0.5B L15/N3539− | Random pole | GPT-2 L6/N1739+ | cross | – | failed | 0.47 |
| Qwen-0.5B L21/N1004+ | Random pole | GPT-2 L3/N1242+ | cross | – | failed | 0.46 |
| Qwen-0.5B L10/N3268+ | Random pole | GPT-2 L6/N1993+ | cross | – | failed | 0.45 |
| Qwen-0.5B L11/N1345− | Random pole | Qwen-1.5B L24/N3825− | same | – | failed | 0.45 |
| Qwen-0.5B L12/N167+ | Random pole | Qwen-1.5B L13/N4792+ | same | – | failed | 0.45 |
| Qwen-0.5B L15/N377− | Random pole | GPT-2 L9/N1357+ | cross | – | failed | 0.45 |
| Qwen-1.5B L18/N6936+ | Random pole | Qwen-0.5B L6/N693+ | same | – | failed | 0.45 |
| Qwen-1.5B L17/N8865− | Random pole | GPT-2 L11/N2133+ | cross | – | failed | 0.44 |
| Qwen-0.5B L19/N1663− | Random pole | Qwen-1.5B L2/N8544+ | same | – | failed | 0.44 |
| Qwen-0.5B L14/N4575+ | Random pole | Qwen-1.5B L11/N868+ | same | – | failed | 0.42 |
| Qwen-0.5B L5/N2240+ | Random pole | GPT-2 L0/N1832+ | cross | – | failed | 0.42 |
| Qwen-0.5B L8/N2055+ | Random pole | Qwen-1.5B L26/N641− | same | – | failed | 0.42 |
| Qwen-0.5B L15/N740− | Random pole | Qwen-1.5B L22/N5737− | same | – | failed | 0.41 |
| Qwen-1.5B L0/N1525− | Random pole | GPT-2 L11/N481+ | cross | – | failed | 0.40 |
| Qwen-0.5B L20/N3589+ | Random pole | Qwen-1.5B L3/N1356+ | same | – | failed | 0.38 |
| Qwen-1.5B L24/N4811− | Random pole | Qwen-0.5B L15/N3882+ | same | – | failed | 0.38 |
| Qwen-0.5B L15/N4699+ | Random pole | Qwen-1.5B L16/N8418− | same | – | failed | 0.35 |
| Qwen-0.5B L19/N3026− | Random pole | GPT-2 L6/N763+ | cross | – | failed | 0.35 |
| Qwen-1.5B L9/N3874+ | Random pole | Qwen-0.5B L7/N1438+ | same | – | failed | 0.35 |
| Qwen-0.5B L10/N3513+ | Random pole | Qwen-1.5B L24/N2075+ | same | – | failed | 0.33 |
| GPT-2 L6/N16+ | Random pole | Qwen-1.5B L0/N5531+ | cross | – | failed | 0.33 |
| Qwen-0.5B L3/N1083− | Random pole | GPT-2 L2/N1835+ | cross | – | failed | 0.32 |
| Qwen-0.5B L8/N2780− | Random pole | Qwen-1.5B L2/N351− | same | – | failed | 0.32 |
| Qwen-0.5B L2/N3598− | Random pole | Qwen-1.5B L19/N6223− | same | – | failed | 0.30 |
| Qwen-0.5B L3/N1010− | Random pole | GPT-2 L0/N908+ | cross | – | failed | 0.30 |
| Qwen-0.5B L6/N2529− | Random pole | Qwen-1.5B L27/N5752+ | same | – | failed | 0.30 |
| GPT-2 L0/N16+ | Random pole | Qwen-0.5B L6/N2978− | cross | – | failed | 0.30 |
| GPT-2 L10/N1137+ | Random pole | Qwen-0.5B L21/N4307+ | cross | – | failed | 0.25 |
| GPT-2 L4/N941+ | Random pole | Qwen-0.5B L8/N4149− | cross | – | failed | 0.25 |
| GPT-2 L5/N2815+ | Random pole | Qwen-0.5B L19/N1375+ | cross | – | failed | 0.23 |

**Table 5.** All 209 tested poles, each by its first study, under protocol 0.12.

### C. The 30 designed pairs

Table 6 lists the 30 pairs of the designed control, by batch. Each row is one source pole, its closest match and the random pole drawn in the same model. Poles are named as in Table 5.

| Batch | Source pole | Closest match | Outcome | Balanced accuracy | Random pole | Outcome | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Qwen-0.5B L7/N1141+ | GPT-2 L5/N771+ | partial | 0.70 | GPT-2 L5/N736− | failed | 0.53 |
| 1 | Qwen-1.5B L27/N5752+ | Qwen-0.5B L23/N3732− | partial | 0.78 | Qwen-0.5B L6/N2529− | failed | 0.30 |
| 2 | Qwen-1.5B L2/N351− | Qwen-0.5B L4/N2829+ | passed | 0.94 | Qwen-0.5B L8/N2780− | failed | 0.32 |
| 2 | GPT-2 L0/N908+ | Qwen-0.5B L1/N837− | partial | 0.82 | Qwen-0.5B L3/N1010− | failed | 0.30 |
| 3 | Qwen-0.5B L0/N1330+ | GPT-2 L0/N1291+ | passed | 0.90 | GPT-2 L6/N2145− | failed | 0.50 |
| 3 | Qwen-1.5B L2/N8544+ | Qwen-0.5B L4/N859− | passed | 0.89 | Qwen-0.5B L19/N1663− | failed | 0.44 |
| 4 | Qwen-1.5B L26/N641− | Qwen-0.5B L22/N2613+ | passed | 0.82 | Qwen-0.5B L8/N2055+ | failed | 0.42 |
| 4 | GPT-2 L2/N1835+ | Qwen-0.5B L3/N1281+ | partial | 0.75 | Qwen-0.5B L3/N1083− | failed | 0.32 |
| 5 | Qwen-1.5B L0/N5531+ | GPT-2 L2/N1230+ | passed | 0.85 | GPT-2 L6/N16+ | failed | 0.33 |
| 5 | Qwen-1.5B L24/N2075+ | Qwen-0.5B L20/N2412+ | passed | 0.90 | Qwen-0.5B L10/N3513+ | failed | 0.33 |
| 6 | Qwen-1.5B L3/N1356+ | Qwen-0.5B L7/N4449− | partial | 0.68 | Qwen-0.5B L20/N3589+ | failed | 0.38 |
| 6 | GPT-2 L6/N763+ | Qwen-0.5B L20/N2184− | partial | 0.85 | Qwen-0.5B L19/N3026− | failed | 0.35 |
| 7 | Qwen-1.5B L19/N6223− | Qwen-0.5B L15/N3293− | partial | 0.88 | Qwen-0.5B L2/N3598− | failed | 0.30 |
| 7 | GPT-2 L6/N1739+ | Qwen-0.5B L7/N573+ | partial | 0.95 | Qwen-0.5B L15/N3539− | failed | 0.47 |
| 8 | Qwen-1.5B L22/N5737− | Qwen-0.5B L0/N965+ | partial | 0.87 | Qwen-0.5B L15/N740− | failed | 0.41 |
| 8 | GPT-2 L4/N961+ | Qwen-0.5B L8/N4284− | partial | 0.71 | Qwen-0.5B L13/N2841− | failed | 0.53 |
| 9 | Qwen-0.5B L19/N1375+ | GPT-2 L6/N1444+ | failed | 0.57 | GPT-2 L5/N2815+ | failed | 0.23 |
| 9 | Qwen-1.5B L13/N4792+ | Qwen-0.5B L10/N3260+ | partial | 0.85 | Qwen-0.5B L12/N167+ | failed | 0.45 |
| 10 | Qwen-0.5B L21/N4307+ | GPT-2 L9/N2558+ | partial | 0.75 | GPT-2 L10/N1137+ | failed | 0.25 |
| 10 | Qwen-1.5B L11/N868+ | Qwen-0.5B L8/N2491+ | failed | 0.57 | Qwen-0.5B L14/N4575+ | failed | 0.42 |
| 11 | Qwen-1.5B L24/N3825− | Qwen-0.5B L19/N1707− | partial | 0.90 | Qwen-0.5B L11/N1345− | failed | 0.45 |
| 11 | GPT-2 L0/N1832+ | Qwen-0.5B L0/N3838+ | passed | 0.82 | Qwen-0.5B L5/N2240+ | failed | 0.42 |
| 12 | Qwen-0.5B L0/N2709− | GPT-2 L2/N2259+ | partial | 0.82 | GPT-2 L7/N2400+ | failed | 0.47 |
| 12 | Qwen-1.5B L16/N8418− | Qwen-0.5B L14/N4242+ | passed | 0.70 | Qwen-0.5B L15/N4699+ | failed | 0.35 |
| 13 | Qwen-0.5B L0/N996− | Qwen-1.5B L1/N1414+ | passed | 0.85 | Qwen-1.5B L2/N8308− | failed | 0.50 |
| 13 | GPT-2 L6/N1993+ | Qwen-0.5B L16/N2682+ | partial | 0.72 | Qwen-0.5B L10/N3268+ | failed | 0.45 |
| 14 | Qwen-0.5B L6/N2978− | GPT-2 L8/N1871+ | failed | 0.57 | GPT-2 L0/N16+ | failed | 0.30 |
| 14 | Qwen-0.5B L7/N1438+ | Qwen-1.5B L3/N4190− | partial | 0.88 | Qwen-1.5B L9/N3874+ | failed | 0.35 |
| 15 | Qwen-0.5B L15/N3882+ | Qwen-1.5B L18/N5828+ | passed | 0.81 | Qwen-1.5B L24/N4811− | failed | 0.38 |
| 15 | GPT-2 L9/N1357+ | Qwen-0.5B L19/N404+ | failed | 0.55 | Qwen-0.5B L15/N377− | failed | 0.45 |

**Table 6.** The designed control, one row per source pole.

### D. The 31 compared pairs

Table 7 lists the 31 passing closest matches whose roles *Do matched poles do the same thing?* compares, from `roles.jsonl`. Rows are sorted by the ablation percentile, then by the ablation correlation. Poles are named as in Table 5. The direct path is the Spearman correlation of the two poles' scores through the unembedding, and ablation is the Pearson correlation of the two changes in next-token probability. Each percentile is the share of the pair's random poles that score below the closest match. *Controls* is the number of random poles in the ablation control.

| Source pole | Closest match | Tokenizer | Direct path | Percentile | Ablation | Percentile | Controls |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen-0.5B L15/N3882+ | Qwen-1.5B L18/N5828+ | same | 0.07 | 1.00 | 0.82 | 1.00 | 20 |
| Qwen-1.5B L26/N641− | Qwen-0.5B L22/N2613+ | same | 0.10 | 1.00 | 0.79 | 1.00 | 20 |
| Qwen-0.5B L1/N2217− | Qwen-1.5B L2/N7146− | same | 0.00 | 0.49 | 0.63 | 1.00 | 20 |
| GPT-2 L3/N3040+ | Qwen-0.5B L4/N3019+ | cross | 0.10 | 1.00 | 0.63 | 1.00 | 20 |
| Qwen-1.5B L13/N7836− | Qwen-0.5B L9/N4045− | same | 0.05 | 1.00 | 0.53 | 1.00 | 20 |
| GPT-2 L0/N504+ | Qwen-1.5B L22/N5737− | cross | 0.09 | 1.00 | 0.49 | 1.00 | 20 |
| Qwen-1.5B L20/N6271+ | Qwen-0.5B L16/N2802+ | same | 0.09 | 0.98 | 0.47 | 1.00 | 20 |
| Qwen-1.5B L0/N5531+ | GPT-2 L2/N1230+ | cross | 0.09 | 1.00 | 0.40 | 1.00 | 20 |
| Qwen-0.5B L17/N4749− | Qwen-1.5B L21/N2033− | same | 0.08 | 1.00 | 0.40 | 1.00 | 20 |
| Qwen-0.5B L5/N4458− | Qwen-1.5B L3/N5957+ | same | −0.05 | 0.07 | 0.36 | 1.00 | 20 |
| GPT-2 L5/N11+ | Qwen-0.5B L16/N2557+ | cross | 0.03 | 0.89 | 0.34 | 1.00 | 20 |
| GPT-2 L0/N2874+ | Qwen-0.5B L0/N848− | cross | 0.03 | 0.92 | 0.32 | 1.00 | 20 |
| GPT-2 L7/N2392+ | Qwen-0.5B L15/N3882+ | cross | 0.03 | 0.71 | 0.31 | 1.00 | 20 |
| Qwen-0.5B L0/N1330+ | GPT-2 L0/N1291+ | cross | 0.08 | 0.98 | 0.24 | 1.00 | 20 |
| Qwen-1.5B L7/N587+ | Qwen-0.5B L6/N18− | same | 0.01 | 0.66 | 0.23 | 1.00 | 20 |
| GPT-2 L5/N11+ | Qwen-1.5B L3/N1356+ | cross | 0.05 | 0.97 | 0.19 | 1.00 | 20 |
| GPT-2 L1/N1435+ | Qwen-1.5B L1/N444− | cross | 0.01 | 0.62 | 0.14 | 1.00 | 18 |
| GPT-2 L3/N1037+ | Qwen-0.5B L5/N3833+ | cross | −0.06 | 0.03 | 0.19 | 0.95 | 20 |
| Qwen-0.5B L5/N151− | Qwen-1.5B L5/N5356+ | same | 0.09 | 0.99 | 0.14 | 0.95 | 20 |
| Qwen-1.5B L2/N351− | Qwen-0.5B L4/N2829+ | same | 0.02 | 0.90 | 0.09 | 0.95 | 20 |
| Qwen-0.5B L5/N2106− | Qwen-1.5B L4/N6041+ | same | 0.09 | 1.00 | 0.16 | 0.90 | 20 |
| Qwen-0.5B L17/N3673+ | Qwen-1.5B L19/N1057+ | same | 0.07 | 0.99 | 0.07 | 0.90 | 20 |
| Qwen-0.5B L0/N996− | Qwen-1.5B L1/N1414+ | same | 0.03 | 0.94 | 0.16 | 0.85 | 20 |
| Qwen-1.5B L2/N8544+ | Qwen-0.5B L4/N859− | same | 0.06 | 1.00 | 0.07 | 0.80 | 20 |
| Qwen-1.5B L16/N8418− | Qwen-0.5B L14/N4242+ | same | 0.09 | 1.00 | 0.09 | 0.75 | 20 |
| GPT-2 L0/N1832+ | Qwen-0.5B L0/N3838+ | cross | 0.02 | 0.70 | 0.06 | 0.65 | 20 |
| Qwen-0.5B L0/N3199+ | GPT-2 L0/N754+ | cross | 0.00 | 0.45 | 0.05 | 0.45 | 20 |
| Qwen-0.5B L0/N532+ | Qwen-1.5B L0/N5531+ | same | 0.06 | 1.00 | −0.09 | 0.15 | 20 |
| GPT-2 L9/N1357+ | Qwen-1.5B L26/N884+ | cross | 0.03 | 0.88 | −0.03 | 0.10 | 20 |
| Qwen-1.5B L24/N2075+ | Qwen-0.5B L20/N2412+ | same | 0.02 | 0.84 | −0.54 | 0.00 | 20 |
| GPT-2 L9/N340+ | Qwen-1.5B L24/N2075+ | cross | −0.03 | 0.09 | −0.85 | 0.00 | 20 |

**Table 7.** What the two poles of each passing pair do to the next token.
