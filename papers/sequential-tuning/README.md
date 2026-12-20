# Do neuron explanations survive a sequence of narrow fine-tunes?

Language models are often fine-tuned repeatedly, which may break what is known about their units. We fine-tuned Qwen2.5-0.5B and its instruct model on three narrow tasks in turn: sentiment labels, news summaries and school maths. After each stage, we re-tested 362 explanations of single neurons that had passed an adversarial review on the base model. After three stages, about 74% still pass on the base model and 71% on the instruct model. The loss is stable in size, not in membership. Across three seeds, the count moves by at most 16 of 354, while two seeds disagree on about one explanation in seven after one stage. A change of rounding alone gives about as much. The first stage costs the base model the most in either order of the tasks, and the cost does not need narrow data. As many plain-text steps break at least as many, and the same sentiment data without an instruction template breaks 1.8 times as many. Failed explanations often pass again later, but on average no more often than in another seed. A short retraining on the first task restores the task, not the explanations. Benchmark accuracy rises again at the second stage while more explanations fail. Explanations need a new test on each fine-tuned model, and claims about one unit need several runs.

**Status:** Preprint. Work left: #14989 (a second size, frozen MLP weights, a learning-rate sweep and a KL-regularised stage).

## Introduction

A neuron explanation is useful only while the model it describes stays the same. Deployed models do not stay the same. They are fine-tuned, often more than once, on narrow data for one product after another. If explanations break at each such step, a set of tested explanations describes a model that no one runs.

Benchmarks have measured this setting. Luo et al. (2023) fine-tuned models of 1 to 7 billion parameters on five instruction tasks in turn, and found that general knowledge, reasoning and reading comprehension fell. They also found that a general instruction tune before the sequence reduced the fall, for one of the two pairs that they compared. Benchmark scores do not say which internal units changed.

We have measured one step. An earlier analysis re-tested the passing explanations of Qwen2.5-0.5B on its instruct model, and found that 81% keep ([`docs/analyses/base-instruct.md`](../../docs/analyses/base-instruct.md)). A companion paper showed that most of the further loss inside the chat template comes from the template, not the tuning ([template or tuning](../template-or-tuning/README.md)). Neither asked what a *sequence* of narrow fine-tunes does, or whether instruction tuning changes it.

This paper's contributions are these:

- A re-test of every passing explanation of Qwen2.5-0.5B after each of three narrow fine-tunes, in the base model and in its instruct model, with paired tests at each stage.
- Evidence that the first narrow fine-tune of the base model costs about as many explanations as instruction tuning does, on an overlapping set of poles, and that the instruction tune does not protect explanations from later stages.
- A noise floor. Over three seeds, the number of explanations that keep is stable. Two runs with other training pairs disagree on about one explanation in seven after one stage and one in four after three, and a change of arithmetic alone gives about as much after one stage.
- Two controls for the first stage, a reverse order of the tasks, and a short retraining on the first task.
- Evidence that neither a general benchmark nor the KL on a stage's own data can stand in for a new test of the explanations.

The paper bears on research question 4, *Do explanations carry across models?* ([research questions](../../docs/research-questions.md)).

## Related work

**Forgetting in sequences of fine-tunes.** Luo et al. (2023) give the benchmark version of this paper's question. Their sequence is five generation tasks with 100,000 samples each, at a learning rate of $2 \times 10^{-5}$, and they read general skill from benchmarks such as MMLU and the reasoning sets of lm-evaluation-harness. We keep their learning rate and their form of a fixed sequence, and replace the benchmarks with our tested explanations, beside one benchmark. Remedies such as elastic weight consolidation (Kirkpatrick et al., 2017) slow learning on the weights that matter to earlier tasks. We do not test one. In a related design, von Oswald et al. (2020) compare each task's accuracy right after it is learned with its accuracy after all tasks. We take that comparison to single units.

**Forgetting that is not lost knowledge.** Zheng et al. (2025) split a language model's score on a task into its alignment to the task's format and the knowledge beneath it. They show that training on a new task can undo the alignment while the knowledge stays, and that a further epoch on half of the old task's data restores the score, in a synthetic setting. Kotha et al. (2024) propose that fine-tuning moves the model's inference of which task a prompt poses, more than it changes capabilities. Jain et al. (2024) find that fine-tuning at a small learning rate mostly adds a thin wrapper over a capability that stays. Their small rates are $10^{-5}$ and $10^{-6}$, below this paper's $2 \times 10^{-5}$. Their evidence is mostly from models of about 3 million parameters. All three suggest that a benchmark can fall while the capability beneath it stays. This paper extends the question to units, and asks the converse as well: whether units can fail while the benchmark does not fall.

**Which layers change.** Ramasesh et al. (2021) trained image networks on two tasks in turn, and found that the layers nearest the output change most and cause most of the forgetting. A single-author preprint on continual fine-tuning of language models reports instead that the MLP blocks of the middle layers change their representations most (Laitinen-Fredriksson Lundstrom-Imanov, 2026). Several of its references do not support their claims, so we cite its result as a report, not a finding. Chen et al. (2026) propose a mechanism at the level of features: narrow supervised fine-tuning pushes correlated features in superposition onto a shared direction, so that general inputs give spurious activations. Biderman et al. (2024) find that LoRA forgets less than full fine-tuning, so we expect the full fine-tune of this paper to be the harder case for explanations.

**Seeds, controls and relearning.** Van der Wal et al. (2025) trained Pythia models at five sizes from nine further seeds each. Accuracy and representations are mostly similar across seeds, whereas the answers to single questions agree only moderately (Cohen's $\kappa$ of about 0.5). They do not report single units. Betley et al. (2025) fine-tuned models on insecure code, and on the same code with a request that gives it a benign purpose. In GPT-4o, only the first was misaligned on their main evaluations, so the prompt around the same data changed how far the fine-tune spread. Hinton and Plaut (1987) found in a small network with fast and slow weights that retraining on a tenth of the old associations also improved the others, at first almost as much. We test whether a short retraining does this for explanations.

**What predicts forgetting.** Shenfeld et al. (2026) find that forgetting after fine-tuning is predicted by the KL divergence between the old and new models, measured on inputs from the new task. Their strongest evidence is from a toy setting, and the fit is weaker on language models. We read this KL for each stage, on the stage's own held-out data, and compare it with the explanations that the stage costs.

## Method

**Models and units.** The two starting models are Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct (Yang et al., 2024). Both have 24 layers of MLP neurons at the same positions. Following Cammarata (2026), a *pole* is one sign of a neuron's activation, positive or negative. A pole is *passing* when its natural-language explanation passed our adversarial review. In that review, a second model wrote 10 to 30 test prompts meant to break the explanation: *hard negatives*, which should not fire the pole, and *positive test prompts*, which should. A test prompt fires the pole when its activation reaches 0.25 of the pole's scale. The pole passes when its *specificity*, the share of hard negatives that stay quiet, is at least 0.80, and its *sensitivity*, the share of positive test prompts that fire, is at least 0.60. On 2026-11-23, Qwen2.5-0.5B had 363 passing poles.

**The keep test.** After each stage, each pole's own test prompts are read on the stage's model, as plain text, and the pole *keeps* when it passes both tests. The pole's scale on a changed model is its recorded scale times a ratio: the pole's largest activation on the changed model over its largest on the base model, on the same 20,000 tokens of our scan corpus. This is the keep test of the earlier analysis. Only poles that keep on the base model before any stage count. That is 362 of the 363, so every share in this paper is out of 362. The same sample gives Pearson's $r$ between each pole's activations on the base model and on the stage's model.

**The sequence.** Each model is fine-tuned on three narrow tasks, in one fixed order:

1. SST-2, the sentiment of a movie-review sentence or phrase, answered "positive" or "negative" (Socher et al., 2013). Its training split also holds the labelled phrases of the training sentences, so most training pairs are phrases, with a median of 7 words. The held-out pairs are whole sentences, with a median of 19 words.
2. XSum, a one-sentence summary of a news article, cut to its first 1,500 characters (Narayan et al., 2018).
3. GSM8K, a grade-school maths problem, answered with the dataset's worked solution (Cobbe et al., 2021).

The order puts a classification task, a generation task and a reasoning task in turn. Each task uses one instruction template with an instruction, an input and a response, the same for both models. So the two models' sequences differ only in where they start. Each dataset is read at one fixed Hub commit (Appendix A).

**Training.** Each stage draws 2,000 training pairs with a fixed seed and trains every weight for two epochs. The optimiser is AdamW (Loshchilov & Hutter, 2019) at a constant learning rate of $2 \times 10^{-5}$, the rate of Luo et al. (2023), with no weight decay. Each step takes 8 pairs, so each stage is 500 steps. The loss is the cross-entropy of the response tokens only, with an end token after each response. An SST-2 response is thus two tokens, so its 2,000 pairs hold 4,000 trained tokens, against about 55,000 for XSum and 247,000 for GSM8K. Training ran in bfloat16 autocast with float32 weights on one GPU.

**Measures at each stage.** Beside the keep test, each stage gives three measures:

- *ARC-Easy accuracy.* All 2,376 test questions of ARC-Easy (Clark et al., 2018), zero-shot. Each question is a prompt, and the model's answer is the choice with the highest mean log-probability per token. The interval is the 95% Wilson interval.
- *Task losses.* The mean loss on the response tokens of 200 held-out pairs of each task, in nats.
- *Stage KL.* For each fine-tune stage, the mean KL divergence from the model before the stage to the model after it,

$$
\mathrm{KL}^{(s)} = \frac{1}{|T|} \sum\limits_{t \in T} \sum\nolimits_{v} p^{(s-1)}(v \mid x^{<t}) \log \frac{p^{(s-1)}(v \mid x^{<t})}{p^{(s)}(v \mid x^{<t})},
$$

where $p^{(s)}$ is the model after stage $s$, $x^{<t}$ the tokens before $t$, $v$ runs over the vocabulary, and $T$ is the set of response tokens of 50 held-out pairs of the stage's own task. The responses are the dataset's references, not samples from either model.

**Tests.** Every comparison is paired by pole. For keep, the test is an exact McNemar test: a two-sided binomial test at one half on the poles that change outcome. The overlap of two sets of failing poles is tested with the upper tail of the hypergeometric distribution.

**The repeated runs.** The run described so far is called the *first run*. It has one seed, one task order and no control, so a second set of runs repeats and varies it. A *seed* here sets which 2,000 training pairs are drawn and the order in which they are read. The held-out pairs and the starting weights stay the same. The second set has five parts:

- *Seeds.* The same three stages with seeds 0, 1 and 2, for both models. Seed 0 draws the same pairs in the same order as the first run.
- *Plain text.* One stage of 500 steps on 2,000 documents of pile-10k, a sample of the Pile (Gao et al., 2020), each cut to 1,000 characters. The loss is on every token but the first. It uses three seeds on the base model and one on the instruct model.
- *No template.* The first stage's own sentences and labels without the instruction template, so that the label follows the sentence directly. It uses three seeds on the base model. Like the matched data sets of Betley et al. (2025), it keeps the data and changes the prompt around them.
- *Reverse order.* GSM8K, then XSum, then SST-2, with three seeds on the base model and one on the instruct model.
- *Recovery.* From the weights after the third stage, a half stage of 250 steps on 1,000 SST-2 pairs that the first stage did not draw. Its control is a half stage of plain text from the same weights.

By the time of the second set, 356 of the 363 poles still had a passing explanation on record, and 354 of these reproduce on the base model. Every share from the second set is therefore out of 354. The library versions and the attention routine had also changed (Appendix D), so the two sets are never pooled. The first run and seed 0 of the second set differ only in the arithmetic that these changes bring, and their comparison uses the 345 explanations that read the same on the base model in both sets. Two seeds of one stage give a *noise floor*: the number of poles that keep in one seed and fail in the other.

The first run took about 4 hours on one consumer GPU, and the second set about 12 hours.

## Does a sequence of narrow fine-tunes cost explanations?

The question is how many of the 362 explanations still pass their own test prompts after each stage. Figure 1 gives the share at each stage for both models, and Table 1 gives the paired changes.

![Figure 1](media/stages.svg)

**Figure 1.** After three narrow fine-tunes, a quarter of the explanations fail, and ARC-Easy ends near its start. The share of the 362 reproduced explanations that keep (left), and zero-shot ARC-Easy accuracy (right), at the start and after each of three narrow fine-tunes, in the first run. Circles are the base model and triangles the instruct model. Bars are 95% Wilson intervals.

**Table 1.** The explanations that stop keeping (lost) and start keeping (gained) at each stage, with an exact McNemar p, and the mean change of each share over the 362 poles.

| Model | Stage | Keep after | Lost | Gained | p | Mean Δ specificity | Mean Δ sensitivity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | SST-2 | 296 | 66 | 0 | $2.7 \times 10^{-20}$ | −0.014 | −0.034 |
| base | XSum | 277 | 48 | 29 | 0.040 | +0.002 | −0.029 |
| base | GSM8K | 267 | 31 | 21 | 0.21 | −0.008 | −0.003 |
| instruct | SST-2 | 291 | 36 | 27 | 0.31 | −0.007 | −0.012 |
| instruct | XSum | 274 | 43 | 26 | 0.053 | +0.001 | −0.026 |
| instruct | GSM8K | 257 | 35 | 18 | 0.027 | −0.007 | −0.013 |

The number of explanations that keep falls at every stage. The first stage costs the base model by far the most, whereas no stage is clearly the costliest for the instruct model. On the base model, the keep share falls from 100% to 81.8% after SST-2, to 76.5% after XSum and to 73.8% after GSM8K (95% interval 69.0–78.0%). The instruct model starts at 82.9%, the cost of its instruction tune, and falls to 80.4%, 75.7% and 71.0% (66.1–75.4%). After three stages, 95 explanations fail on the base model and 105 on the instruct model.

The two tests show how the explanations fail. After the base model's first stage, the failures split almost evenly: 35 explanations miss sensitivity only, 27 specificity only, and 4 both. Later failures are mostly of one kind. After the third stage, 69 of the 95 failures on the base model and 71 of the 105 on the instruct model miss sensitivity. So a narrow fine-tune first changes both where a pole fires and where it stays quiet, and the sequence then mostly removes responses that the explanation predicts.

Each stage did learn its task (Table C1). The held-out loss of each task falls at its own stage: SST-2 from 2.31 to 0.20 nats on the base model, XSum from 3.12 to 2.54 and GSM8K from 1.15 to 0.57. For XSum on the base model, this only undoes most of the rise at the SST-2 stage, because the loss before any stage is 2.37.

## Does instruction tuning protect explanations, or spend them first?

Luo et al. (2023) found, for one of the two pairs that they compared, that a general instruction tune before the sequence reduced forgetting on benchmarks. The question here is whether it does the same for explanations. Table 2 compares the two models stage by stage, on the poles that keep on one model only.

**Table 2.** At each stage, the explanations that keep on the base model only and on the instruct model only, with an exact McNemar p.

| Stage | Base only | Instruct only | p |
| --- | --- | --- | --- |
| start | 62 | 0 | $4.3 \times 10^{-19}$ |
| after SST-2 | 37 | 32 | 0.63 |
| after XSum | 35 | 32 | 0.81 |
| after GSM8K | 44 | 34 | 0.31 |

The instruct model starts 62 explanations behind, which is the cost of its instruction tune. After the first narrow stage, the gap is almost gone, and no later test comes near significance. The repeated runs (Table 3) refine this. In each of the three seeds and after each of the three stages, the instruct model keeps fewer explanations than the base model, by 1 to 15 of 354. No paired test at these stages separates the two (p from 0.096 to 1). So the instruction tune does not protect explanations through the sequence, and at most makes them slightly more fragile. It spends its share before the sequence starts, and the base model spends about the same share at its first stage.

The two first costs fall on the same poles more often than chance. The first stage costs the base model 66 explanations, and the instruction tune costs 62. 28 poles are in both sets, against 11.3 expected if the sets were independent (hypergeometric $p = 3.8 \times 10^{-8}$). This suggests a set of fragile explanations that the first update of any kind breaks. The instruct model's own first narrow stage costs only a net 9 (36 lost, 27 gained, p = 0.31), and a net 2 to 18 in the repeated runs. One possible reason is that its fragile explanations had already failed.

## How much of the loss is noise?

One run gives one keep count for each stage. The question is how far the count, and the set of poles behind it, would move in another run.

**Table 3.** The explanations that keep after each stage, of 354, for each seed. *Differ* is the number of poles that keep in one seed and fail in another, as a range over the pairs of seeds. The last two columns count the poles that fail in every seed and in at least one.

| Model | Stage | Seed 0 | Seed 1 | Seed 2 | Differ | Fail in all | Fail in any |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | SST-2 | 292 | 290 | 293 | 51–55 | 27 | 107 |
| base | XSum | 281 | 275 | 269 | 66–76 | 28 | 135 |
| base | GSM8K | 259 | 260 | 267 | 76–91 | 36 | 159 |
| instruct | SST-2 | 291 | 275 | 283 | 48–58 | 32 | 112 |
| instruct | XSum | 266 | 272 | 263 | 60–75 | 41 | 144 |
| instruct | GSM8K | 251 | 246 | 260 | 79–94 | 43 | 171 |

The counts are stable. At each stage, the three seeds lie within 16 explanations of each other. Of the 18 paired tests between two seeds of one stage, one falls below 0.05 (instruct model, first stage, p = 0.040), as chance would give. The sets of poles are not stable. Two seeds disagree on 48 to 58 poles after the first stage, about one in seven, and on 76 to 94 after the third, about one in four.

Even another draw of the data is not needed. The first run and its repeat share the data, the order and the starting weights, and differ only in the arithmetic of the training. After the first stage, they disagree on 53 of 345 poles on the base model and 45 on the instruct model, about as many as two seeds do. After later stages they disagree on 47 to 73, somewhat fewer than two seeds do. Training thus amplifies a rounding difference into another final model.

The failures are not random either. After the base model's first stage, two seeds share 35 or 36 failures, against about 11 expected if they were independent ($p < 10^{-14}$ for each pair), and 27 poles fail in all three seeds. The failures of one run are thus a mix of a fixed set of fragile explanations and a set that another run would replace. Van der Wal et al. (2025) report a related pattern for pre-training seeds.

## Does the first stage's loss come from narrow instruction data?

The first stage differs from ordinary training in its narrow task and in its instruction template. The question is which of these the explanations fail from. Figure 2 compares the stage with its two controls.

![Figure 2](media/control.svg)

**Figure 2.** Plain text costs at least as many explanations as a narrow task, and the same task without its template costs far more. The share of the 354 explanations that keep after one stage of 500 steps. Each mark is one seed, and the line is their mean. Circles are the base model and triangles the instruct model. The dashed line is the instruct model before any stage.

Plain text costs at least as much as the narrow task. On the base model it keeps 282, 279 and 283 explanations, against 292, 290 and 293 for SST-2 in its template. The direction is the same in all three seeds, but no paired test separates the two (p from 0.24 to 0.31). On the instruct model, the one seed of plain text keeps 272, against 291 for SST-2 with the same seed (p = 0.045). So the loss does not need narrow data or an instruction format. The two stages break partly the same explanations: within a seed of the base model, plain text and SST-2 share 26 to 34 failures, against 12 to 14 expected.

The two stages are not matched in size. A plain-text step trains on about 100 times as many tokens, and after 500 steps its weights have moved about twice as far (a relative change of 0.016 against 0.008). At an equal change of the weights, plain text could therefore cost less than SST-2.

Without its template, the same SST-2 data cost much more. The base model keeps only 244, 257 and 228 explanations, and each seed differs from its templated twin (p = $5 \times 10^{-7}$, $2 \times 10^{-4}$ and $7 \times 10^{-12}$). The weights move as far as with the template, so the size of the change does not explain the gap. What the stage teaches may explain it. With the template, the model learns to answer with a label after one fixed instruction, and its behaviour on other text can stay. Without it, the label follows ordinary text directly, so the stage changes how the model continues any text. The held-out XSum loss shows that the second stage spreads further: it rises from 2.37 to between 6.6 and 7.3 nats without the template, and to at most 3.2 with it. The test prompts of the explanations are ordinary text too, so the template may shield them, although no run here tests that directly. Betley et al. (2025) report a related effect on behaviour.

## Does the order of the tasks matter?

In the sequence, SST-2 is both the first stage and the one with the shortest responses. The reverse order separates the place of a stage from its task. Figure 3 shows both orders.

![Figure 3](media/orders.svg)

**Figure 3.** Both orders of the tasks end with a similar number of explanations. The share of the 354 explanations that keep after each stage. Each line is one seed. Circles are the base model and triangles the instruct model. The left panel has the paper's order, and the right panel the reverse order.

The final counts are similar. The base model ends at 253, 256 and 248 explanations in the reverse order, against 259, 260 and 267 in the paper's order. The instruct model ends at 245 against 251. The reverse order ends lower in all four pairs, by 4 to 19, but no paired test separates the two orders (p from 0.056 to 0.74). A small cost of the reverse order is therefore possible. Within a seed, the two orders disagree on 70 to 89 poles, about as many as two seeds of one order do.

The cost of a stage depends on its place more than on its task. As the first stage of the base model, GSM8K costs 53 to 59 explanations and SST-2 costs 61 to 64. As the third, GSM8K costs 2 to 22 and SST-2 costs 13 to 40. The benchmark behaves in the opposite way and follows the last task. The two orders end at similar counts, but the base model's ARC-Easy accuracy ends at 0.463 to 0.494 when SST-2 is last, and at 0.575 to 0.591 when GSM8K is last.

## Do failed explanations stay failed?

The question here is whether an explanation that fails stays failed. Figure 4 steps through each model's stages, one pole per mark.

![Figure 4](media/grid.svg)

**Figure 4.** Explanations fail in every layer, most in the middle, and many come back at a later stage. Every reproduced pole, in the column of its layer, at each stage of each model in turn. A filled mark passes its own test prompts, and an open mark fails. Circles are the base model and triangles the instruct model. The animation rests on the instruct model after the last stage. Each frame is a measured stage.

The losses churn. On the base model, 136 explanations fail at some stage, but only 95 fail at the end, because 50 of those that fail come back at a later stage. Some fail again after that. On the instruct model, 151 fail at some stage, 105 at the end, and 70 come back. Table 1 shows the churn within each stage. Apart from the base model's first stage, every stage both loses and gains explanations, from 18 to 29 gains a stage.

The middle third of the layers loses the most (Appendix E), and the first failures concentrate early. On the base model, 66 of the 136 poles that ever fail do so first at SST-2, 48 at XSum and 22 at GSM8K. On the instruct model, 62 fail before any narrow stage, then 36, 33 and 20. So each later update finds fewer new ones.

The thresholds are on shares of 10 to 30 test prompts, so one test prompt that crosses the pole's firing level can flip a pole. The repeated runs show how much of the churn such noise explains. If a later stage restored explanations, a failed one would pass at the next stage more often than it passes at the same stage of another seed. Figure 5 compares the two shares.

![Figure 5](media/returns.svg)

**Figure 5.** On average, a failed explanation passes in another seed about as often as at the next stage, or more often. Of the explanations that fail at a stage, the share that keeps at the next stage of the same run, and the share that keeps at the same stage of another seed, as a mean over the two other seeds. Each mark is one run, and the line is their mean. Circles are the base model and triangles the instruct model.

On average it does not. Of the base model's SST-2 failures, 43% pass after XSum, and 43% pass in another seed after the same SST-2 stage. On the instruct model the shares are 34% and 37%. For the XSum failures, the next stage revives fewer than another seed does in every run: 30% against 45% on the base model, and 24% against 39% on the instruct model. The next stage also does new damage, which could hide a recovery. But the same poles pass at the next stage of another seed just as often or more often, at 44% and 39% for the SST-2 failures and 45% and 37% for the XSum failures. So noise is enough to explain the returns, and a failure after XSum tends to persist within its run.

## Does a short retraining bring explanations back?

The question is whether a half stage of SST-2 after the sequence brings back explanations, as retraining restores a forgotten task (Zheng et al., 2025). Table 4 compares it with a half stage of plain text.

**Table 4.** The explanations that keep after the third stage, and after a further half stage of SST-2 or of plain text from the same weights, of 354, with an exact McNemar p between the two. The last columns take the poles that failed after both the first and the third stage, and count those that keep after each half stage.

| Model | Seed | Stage 3 | + SST-2 | + plain text | p | Failed twice | Back, SST-2 | Back, plain text |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 0 | 259 | 252 | 267 | 0.10 | 39 | 6 | 13 |
| base | 1 | 260 | 259 | 263 | 0.74 | 39 | 6 | 13 |
| base | 2 | 267 | 248 | 256 | 0.46 | 35 | 2 | 9 |
| instruct | 0 | 251 | 246 | 273 | 0.0021 | 42 | 5 | 10 |
| instruct | 1 | 246 | 230 | 255 | 0.011 | 53 | 5 | 14 |
| instruct | 2 | 260 | 225 | 262 | $1.9 \times 10^{-4}$ | 49 | 8 | 11 |

The task comes back and the explanations do not. The half stage of SST-2 returns the held-out SST-2 loss to between 0.18 and 0.30 nats, close to its level after the first stage. Yet it leaves fewer explanations than the third stage did in all six runs, by 1 to 35, and by more than chance in three (p = 0.025, 0.048 and $10^{-4}$). The half stage of plain text leaves more than SST-2 does in all six, and the paired test separates the two on the instruct model only. Of the poles that failed twice, plain text also brings back more, 9 to 14 against 2 to 8, although only one run separates these small counts (p = 0.012).

So the retraining result for task scores does not carry over to units here. Training on text like the test prompts may move units back toward their old behaviour. Plain text gains on the third stage in five runs of six, but the gain is significant in only one (p = 0.0071), so these runs do not establish it.

## Does the benchmark score track the explanations?

A general benchmark is the usual measure of forgetting. The question is whether it moves with the explanations. Figure 1 shows ARC-Easy beside the keep share.

It does not, but one run gives a misleading picture of the benchmark too. In the first run, the base model's ARC-Easy accuracy ends at 0.614, 3.5 points above its start of 0.578. The repeated runs end at 0.575, 0.591 and 0.577, so there is no gain to explain. The interval of one reading, about two points on each side, covers the sampling of the questions but not the noise of the training. The first run and its repeat, on the same data, end 3.8 points apart.

Two patterns hold in every run of the paper's order. First, accuracy falls at the SST-2 stage, from 0.578 to between 0.498 and 0.561 on the base model and from 0.593 to between 0.499 and 0.538 on the instruct model. Second, it rises again at the XSum stage. It reaches 0.581 to 0.599 on the base model, at or above its start. On the instruct model it reaches 0.574 to 0.613, within two points of its start or above it. Over those same two stages, fewer and fewer explanations keep. After the plain-text stage, accuracy is 0.588 to 0.611 on the base model, at or above its start, while about a fifth of the explanations fail. So a benchmark that has recovered, or that never fell, does not show that the explanations are intact.

The reverse order shows that the rise is a recovery from SST-2, not a gain from XSum. Before SST-2, the XSum stage lowers the base model's accuracy by 0.5 to 1.7 points. The GSM8K stage leaves it within half a point of its start, while 53 to 59 explanations fail.

The fall and recovery fit the account of Zheng et al. (2025). A stage that teaches a one-word answer can disturb the zero-shot answers of ARC, and the next stage, with a longer free-text response, can undo it. The recovery runs agree: a half stage of SST-2 after the sequence lowers accuracy again, to between 0.488 and 0.523 on the base model.

## Does the stage's KL predict the explanations it costs?

Shenfeld et al. (2026) find that the KL divergence on the new task's inputs predicts forgetting. The question is whether it predicts the explanations that a stage costs. Figure 6 gives the task losses, and Figure 7 plots each stage's KL against its net loss of explanations.

![Figure 6](media/losses.svg)

**Figure 6.** Each stage lowers its own task's loss, and the later stages undo part of the earlier ones. The mean loss on the response tokens of 200 held-out pairs of each task, after each stage. Each task's loss falls at its own stage, and the SST-2 loss rises again after it.

![Figure 7](media/kl.svg)

**Figure 7.** The stage that moves its own data most is not the stage that costs the most explanations. Each stage of each model: the KL divergence from the model before the stage to the model after it, on the stage's own held-out responses, against the net number of explanations lost at that stage (lost minus gained).

The KL does not order the stages by their cost. The instruct model's SST-2 stage has by far the largest KL, 18.6 nats, and costs a net 9 explanations. The base model's SST-2 stage has a KL of 6.3 and costs 66. The other four stages have KLs from 1.3 to 2.9 and cost a net 10 to 19. The first stages of the repeated runs on the base model agree only in part. SST-2 without its template has both the largest KL, 11.2 to 17.9 nats, and the largest cost, 97 to 126 explanations. But plain text has the smallest KL, 0.38 to 0.39 nats, and costs 71 to 75. SST-2 in its template has a KL of 5.9 to 6.8 and costs 61 to 64, whereas GSM8K has a KL of about 0.75 and costs 53 to 59.

With few stages and one model size, this is not a test of the law of Shenfeld et al. (2026), which concerns forgetting of earlier tasks, not internal units. The KL on a stage's own data measures how far the outputs move on that data. It does not measure how far the explained units move.

## Discussion

Four findings bear on how a set of tested explanations should treat fine-tuned models. First, an explanation of a base model carries to its fine-tuned descendants at a rate that falls along the sequence, to about 70–75% after three narrow fine-tunes here, in every seed. So every explanation needs a new test on such a model. Second, the cost is front-loaded, and it does not need narrow data. The base model's first update costs the most, whether it is an instruction tune, either of two narrow tasks or plain text. Third, the prompt around the data matters. The same sentences and labels cost about 60 explanations inside an instruction template and about 110 outside it. Fourth, a pass or a fail on one fine-tuned model is a noisy reading. The share of explanations that keep moves by only a few points between seeds, so it can be compared between models. The outcome of one pole changes with the seed for about one pole in seven, so a claim about one pole needs several seeds.

The noise floor also limits what a single run can show about a method. A list of the units that a fine-tune broke, taken from one run, is partly a list of the units that this run happened to break. The poles that fail in every seed are the better object of study. After SST-2 on the base model, they are 27 of the 107 that fail in any seed.

The results also bear on how forgetting is measured. Luo et al. (2023) found with benchmarks that forgetting grows along a sequence. The losses of explanations grow in the same way, but ARC-Easy ends close to where it started. This fits the split of Zheng et al. (2025) between format and knowledge, and the wrapper account of Jain et al. (2024). A benchmark reads the model through its answer format, whereas a keep test reads a unit's activations.

Other readings remain. The template paper found that the template alone costs the base model explanations, so a keep test inside the template would likely show more failures. The scale ratio comes from one corpus sample per stage, so a pole whose largest activation moves on rare tokens could pass or fail on the ratio alone. Finally, the stages are short, at a fiftieth of the 100,000 samples that Luo et al. (2023) used for each task.

## Limitations

- **Three seeds at most.** The seed sets the training pairs and their order. Three seeds show that the counts are stable, but they give only a rough estimate of the spread. On the instruct model, the plain-text stage and the reverse order have one seed each.
- **The controls are not matched in size.** The plain-text stage has the same number of steps as the narrow one, but about 100 times as many trained tokens, and it moves the weights twice as far. A stage of equal weight change would be a closer control. The companion paper on random changes matches that size ([random change](../random-change-keep/README.md)).
- **The no-template control ran on the base model only.** An instruct model could react in another way.
- **One size and one family.** Qwen2.5-0.5B only. The base-instruct analysis found a higher keep share on Qwen2.5-1.5B. Issue #14989 plans a second size, frozen MLP weights, a sweep of the learning rate and a stage with a KL penalty.
- **Short stages.** 2,000 pairs for two epochs. Longer stages could cost more.
- **One benchmark.** ARC-Easy, zero-shot, with a per-token mean of log-probabilities. This differs from lm-evaluation-harness's normalised accuracy, which divides by characters, so our ARC numbers are not comparable with theirs.
- **Plain-text test prompts.** The keep test does not read the test prompts inside the instruction template.
- **KL on references.** The stage KL reads the dataset's responses, not samples from either model.

## Conclusion

A sequence of narrow fine-tunes costs a growing share of neuron explanations. After three stages, about three quarters keep on Qwen2.5-0.5B and slightly fewer on its instruct model, and the counts repeat across seeds. The base model's first update costs the most, whatever it is: a broad instruction tune, sentiment labels, school maths and plain text break similar numbers of explanations. Both orders of the tasks end at similar counts. The same sentiment task without its instruction template costs 1.8 times as many on average. Which explanations fail is partly noise. After one stage, two runs that differ only in their training pairs, or only in rounding, disagree on about one explanation in seven. This noise is enough to explain why failed explanations come back. A short retraining on the first task restores its loss and not the explanations. Neither ARC-Easy accuracy nor the KL on a stage's own data can stand in for a new test. A set of tested explanations therefore has to be re-tested on each fine-tuned model, and a claim about a single unit needs more than one run.

## References

- Betley, J., Tan, D., Warncke, N., Sztyber-Betley, A., Bao, X., Soto, M., Labenz, N., & Evans, O. (2025). *Emergent misalignment: Narrow finetuning can produce broadly misaligned LLMs*. ICML 2025. [arXiv:2502.17424](https://arxiv.org/abs/2502.17424).
- Biderman, D., Portes, J., Gonzalez Ortiz, J. J., Paul, M., Greengard, P., Jennings, C., King, D., Havens, S., Chiley, V., Frankle, J., Blakeney, C., & Cunningham, J. P. (2024). *LoRA learns less and forgets less*. Transactions on Machine Learning Research. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Chen, H., Zhu, J., & Wang, W. (2026). *Unifying and beyond the theory of pervasive capability degradation in LLM post-training SFT from feature interference*. Preprint. [arXiv:2611.05003](https://arxiv.org/abs/2611.05003).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 reasoning challenge*. Preprint. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., & Schulman, J. (2021). *Training verifiers to solve math word problems*. Preprint. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168).
- Gao, L., Biderman, S., Black, S., Golding, L., Hoppe, T., Foster, C., Phang, J., He, H., Thite, A., Nabeshima, N., Presser, S., & Leahy, C. (2020). *The Pile: An 800GB dataset of diverse text for language modeling*. Preprint. [arXiv:2101.00027](https://arxiv.org/abs/2101.00027).
- Hinton, G. E., & Plaut, D. C. (1987). *Using fast weights to deblur old memories*. Proceedings of the 9th Annual Conference of the Cognitive Science Society, 177–186. [scanned PDF](https://www.cnbc.cmu.edu/~plaut/papers/pdf/HintonPlaut87CogSciConf.fastWeights.pdf).
- Jain, S., Kirk, R., Lubana, E. S., Dick, R. P., Tanaka, H., Grefenstette, E., Rocktäschel, T., & Krueger, D. (2024). *Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks*. ICLR 2024. [arXiv:2311.12786](https://arxiv.org/abs/2311.12786).
- Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., Milan, K., Quan, J., Ramalho, T., Grabska-Barwinska, A., Hassabis, D., Clopath, C., Kumaran, D., & Hadsell, R. (2017). *Overcoming catastrophic forgetting in neural networks*. Proceedings of the National Academy of Sciences, 114(13), 3521–3526. [doi:10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114). [arXiv:1612.00796](https://arxiv.org/abs/1612.00796).
- Kotha, S., Springer, J. M., & Raghunathan, A. (2024). *Understanding catastrophic forgetting in language models via implicit inference*. ICLR 2024. [arXiv:2309.10105](https://arxiv.org/abs/2309.10105).
- Laitinen-Fredriksson Lundstrom-Imanov, G. O. Y. (2026). *Mechanistic analysis of catastrophic forgetting in large language models during continual fine-tuning*. Preprint. [arXiv:2601.18699](https://arxiv.org/abs/2601.18699).
- Loshchilov, I., & Hutter, F. (2019). *Decoupled weight decay regularization*. ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).
- Luo, Y., Yang, Z., Meng, F., Li, Y., Zhou, J., & Zhang, Y. (2023). *An empirical study of catastrophic forgetting in large language models during continual fine-tuning*. Preprint. [arXiv:2308.08747](https://arxiv.org/abs/2308.08747).
- Narayan, S., Cohen, S. B., & Lapata, M. (2018). *Don't give me the details, just the summary! Topic-aware convolutional neural networks for extreme summarization*. EMNLP 2018. [arXiv:1808.08745](https://arxiv.org/abs/1808.08745).
- Ramasesh, V. V., Dyer, E., & Raghu, M. (2021). *Anatomy of catastrophic forgetting: Hidden representations and task semantics*. ICLR 2021. [arXiv:2007.07400](https://arxiv.org/abs/2007.07400).
- Shenfeld, I., Pari, J., & Agrawal, P. (2026). *RL's razor: Why online reinforcement learning forgets less*. ICLR 2026. [arXiv:2509.04259](https://arxiv.org/abs/2509.04259).
- Socher, R., Perelygin, A., Wu, J., Chuang, J., Manning, C. D., Ng, A., & Potts, C. (2013). *Recursive deep models for semantic compositionality over a sentiment treebank*. EMNLP 2013. [aclanthology.org/D13-1170](https://aclanthology.org/D13-1170/).
- van der Wal, O., Lesci, P., Müller-Eberstein, M., Saphra, N., Schoelkopf, H., Zuidema, W., & Biderman, S. (2025). *PolyPythias: Stability and outliers across fifty language model pre-training runs*. ICLR 2025. [arXiv:2503.09543](https://arxiv.org/abs/2503.09543).
- von Oswald, J., Henning, C., Grewe, B. F., & Sacramento, J. (2020). *Continual learning with hypernetworks*. ICLR 2020. [arXiv:1906.00695](https://arxiv.org/abs/1906.00695).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. Preprint. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).
- Zheng, J., Cai, X., Qiu, S., & Ma, Q. (2025). *Spurious forgetting in continual learning of language models*. ICLR 2025. [arXiv:2501.13453](https://arxiv.org/abs/2501.13453).

## Appendices

### A. Reproduce

The run needs a CUDA GPU with 12 GB of memory, and took about 4 hours on an RTX 4070 Ti shared with other jobs. The seed is 0 for the samples and the training order. In the first run, stage $s$ shuffles its pairs with seed $s$. In the repeated runs with seed $k$, it uses $1000k + s$.

```bash
uv run python scripts/sequential_tuning.py --device cuda \
    --out papers/sequential-tuning/results.jsonl
uv run python scripts/sequential_tuning.py --analyse \
    --out papers/sequential-tuning/results.jsonl   # the paired tests only, from the pole rows
uv run python scripts/sequential_seeds.py --device cuda --cells /tmp/cells   # the repeated runs
uv run python scripts/sequential_seeds_report.py --cells /tmp/cells   # joined in seeds.jsonl
uv run python scripts/paper_figures.py
```

The datasets are read from the Hugging Face Hub at these commits:

| Dataset | Repository | Commit | Licence on its card |
| --- | --- | --- | --- |
| SST-2 | `stanfordnlp/sst2` | `8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb` | unknown |
| XSum | `EdinburghNLP/xsum` | `7d4d486c2f8ef850b1a11aead99b894ff3dd7da9` | unknown |
| Plain text | `NeelNanda/pile-10k` | `127bfedcd5047750df5ccf3a12979a47bfa0bafa` | BigScience BLOOM RAIL 1.0 |
| GSM8K | `openai/gsm8k` (main) | `740312add88f781978c0658806c59bc2815b9866` | MIT |
| ARC-Easy | `allenai/ai2_arc` | `210d026faf9955653af8916fad021475a3f00453` | CC BY-SA 4.0 |

The SST-2 and XSum cards name no licence. The run reads them for measurement only, and the repository stores no text from them.

### B. Each stage

**Table B1.** Each stage of each model: the keep share with its 95% interval, the median Pearson $r$ of the poles' activations with the base model's, ARC-Easy accuracy with its interval, and the stage KL.

| Model | Stage | Keep | Keep 95% CI | Median $r$ | ARC-Easy | ARC 95% CI | KL (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | start | 1.000 | 0.990–1.000 | 1.000 | 0.578 | 0.558–0.598 | – |
| base | SST-2 | 0.818 | 0.775–0.854 | 0.935 | 0.561 | 0.541–0.581 | 6.30 |
| base | XSum | 0.765 | 0.719–0.806 | 0.897 | 0.596 | 0.576–0.616 | 2.55 |
| base | GSM8K | 0.738 | 0.690–0.780 | 0.879 | 0.614 | 0.594–0.633 | 1.32 |
| instruct | start | 0.829 | 0.787–0.864 | 0.975 | 0.593 | 0.573–0.613 | – |
| instruct | SST-2 | 0.804 | 0.760–0.842 | 0.920 | 0.499 | 0.479–0.519 | 18.63 |
| instruct | XSum | 0.757 | 0.710–0.798 | 0.885 | 0.595 | 0.575–0.615 | 2.87 |
| instruct | GSM8K | 0.710 | 0.661–0.754 | 0.863 | 0.580 | 0.560–0.600 | 1.29 |

### C. Training

**Table C1.** The training loss of the first and the last step of each stage, in nats per response token, and the held-out loss of each task after the stage.

| Model | Stage | First step | Last step | SST-2 | XSum | GSM8K |
| --- | --- | --- | --- | --- | --- | --- |
| base | start | – | – | 2.31 | 2.37 | 0.71 |
| base | SST-2 | 2.04 | 0.22 | 0.20 | 3.12 | 1.54 |
| base | XSum | 3.06 | 1.15 | 2.00 | 2.54 | 1.15 |
| base | GSM8K | 1.10 | 0.27 | 2.19 | 2.65 | 0.57 |
| instruct | start | – | – | 8.78 | 2.84 | 0.94 |
| instruct | SST-2 | 8.72 | 0.07 | 0.16 | 3.36 | 1.78 |
| instruct | XSum | 3.29 | 1.17 | 3.10 | 2.54 | 1.24 |
| instruct | GSM8K | 1.18 | 0.26 | 2.99 | 2.70 | 0.58 |

### D. What differs between the first run and the repeated runs

The repeated runs use the same scripts for the data, the training and the keep test. Three things changed between the two sets, and none was a choice of this study:

- *The explanations.* Of the 363 passing poles of the first run, 356 still had a passing explanation, and 354 of these reproduce on the base model. Nine of the 354 have other values of specificity or sensitivity on the unchanged base model than in the first run, because their records were revised. Comparisons with the first run leave them out.
- *The attention routine.* The first run trained with the fused attention routine of PyTorch. The repeated runs train with the plain mathematical one, which this repository adopted after it found that the fused routine can give wrong gradients on another model ([`docs/analyses/cuda-attention-gradients.md`](../../docs/analyses/cuda-attention-gradients.md)). On Qwen2.5-0.5B, the gradients of the two agree within 0.01%, so the first run had no fault.
- *The libraries.* Transformers moved from 5.23.0 to 5.27.1 and Accelerate from 1.15.0 to 1.16.0. PyTorch stayed at 2.15.0.

The change of routine accounts for the whole difference at the start. On the first training batch, the fused routine gives the first run's loss of 2.044 nats exactly, and the mathematical routine gives the repeated run's 2.064. The unchanged models' ARC-Easy counts and task losses are equal in the two sets.

### E. Where in the model explanations fail

**Table E1.** The explanations of the first run that keep after the last stage, by thirds of the 24 layers.

| Layers | Poles | Base keeps | Instruct keeps |
| --- | --- | --- | --- |
| 0–7 | 133 | 115 (86%) | 109 (82%) |
| 8–15 | 101 | 57 (56%) | 56 (55%) |
| 16–23 | 128 | 95 (74%) | 92 (72%) |

The middle layers lose the most, in both models and at almost the same shares (Table E1). One reading is that early-layer explanations are more often about single tokens, whose inputs a short fine-tune barely changes. Another is that representations change more in the middle layers, as Laitinen-Fredriksson Lundstrom-Imanov (2026) reports for continual fine-tuning. The pattern differs from that of Ramasesh et al. (2021), who found that the layers nearest the output change most. These runs measured neither, so they cannot choose between the two readings.
