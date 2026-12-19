# Is it the template or the tuning? Why neuron explanations fail inside a chat model's prompt format

When the test prompts of a verified neuron explanation are read by an instruct model inside its chat template, fewer explanations pass than on plain text. An earlier analysis could not say whether the template or the tuning caused the fall, because it read only the instruct model inside the template. We read all 361 neuron poles of Qwen2.5-0.5B whose explanations passed an adversarial review, in four conditions: the base and the instruct model, each on plain text and inside the same chat template. 360 poles pass on the base model with plain text. The template alone costs the base model 76 of them, and the tuning alone costs 61 on plain text. Inside the template, the tuning costs only a net 19. Qwen2.5-1.5B repeats the pattern: the template costs 30 of 120, and the tuning gains a net 2 inside it. So instruction tuning does not move these explanations more on chat-formatted text. A firing threshold set inside the template brings back almost none of them, because the poles' maxima there hardly change. On the same contexts with and without the template, the base-to-instruct correlation of Qwen2.5-0.5B is lower inside the template for 339 of 352 poles, by a median of 0.014. The fall inside the template is mostly a format effect that the base model shows too.

**Status:** Preprint. Work left: #14872 (whether the cost comes from the template or from any prefix before a short prompt).

## Introduction

An explanation of a neuron is useful only where it holds. Most deployed language models are instruct models, tuned from a base model and run inside a chat template: a fixed frame of system and role tokens around every user turn. If the explanations of a base model's neurons are to serve its instruct model, they must hold for text inside that frame.

An earlier analysis of ours tested this directly ([`docs/analyses/base-instruct.md`](../../docs/analyses/base-instruct.md)). It took each passing neuron pole of Qwen2.5-0.5B, re-ran the pole's own test prompts on Qwen2.5-0.5B-Instruct, and recorded whether the explanation still passes. With plain test prompts, 252 of 311 passed (81%). With the test prompts inside the instruct model's chat template, 225 of 312 passed (72%). The analysis read the base model only on plain text, so the fall mixes two causes. The template text could change how the neurons respond, in any model. Or the tuning could have changed the neurons most on inputs like its training data, which are chat-formatted.

The second cause is what theory predicts. Kumar et al. (2022) prove that, in a two-layer linear model, fine-tuning leaves the feature directions orthogonal to the span of the tuning data unchanged. Instruction tuning presumably trains on chat-formatted text, so our extension of their result to a transformer's neurons predicts that the neurons move most inside the template. We call the first cause a *format effect*: a loss that comes from the form of the input, not from a loss of what the model computes. It is close to the split of Zheng et al. (2025) between a model's alignment to a task's format and its knowledge. This paper separates the two with the missing control: the base model read inside the same template.

The paper's contributions are these:

- A reading of every passing pole of Qwen2.5-0.5B on its own test prompts in four conditions, base and instruct, plain and inside one shared chat template, with paired tests of the three changes between them.
- Evidence that the template, not the tuning, causes most of the fall inside the template. The template costs the base model 76 explanations, and the tuning costs only a net 19 inside the template.
- Evidence that the tuning moves the test-prompt readings further inside the template, but in both directions, so that it undoes about as much as it breaks.
- Each pole's base-to-instruct activation correlation on a chat-formatted sample beside a plain one, and its mean activation on the template's own tokens in both models.
- A repeat of the design on Qwen2.5-1.5B, which gives the same answer.
- Two controls. One reads the correlation on the same contexts with and without the template. The other sets each pole's firing threshold from its maximum inside the template.

The paper bears on research question 4, *Do explanations carry across models?* ([research questions](../../docs/research-questions.md)).

## Related work

**Where fine-tuning moves features.** Kumar et al. (2022) compare fine-tuning with linear probing under a distribution shift. Their theory, for a two-layer linear network with a random or zero head, shows that the gradient to the features is zero in every direction orthogonal to the span of the training data. So the head and the features of other inputs fall out of step. Their review also records a case where the out-of-distribution features moved more than the in-distribution ones. Our earlier analysis read correlations on plain web text, which is nearer to the theory's out-of-distribution inputs than chat text is. Their prediction for this paper is that the tuning moves the poles more inside the template. The theory concerns a linear model and a random head, so the step to the neurons of a pretrained transformer is ours.

**Format and knowledge.** Zheng et al. (2025) split a language model's performance on a task into its alignment to the task's format and the knowledge beneath it. They show that training on a new task can undo the first while the second stays, and that retraining on part of the old task brings the performance back. Their alignment is lost through training, whereas the template effect here appears in a base model that was never trained on the template. So we borrow their split by analogy, at the grain of one neuron.

**Chat-specific features.** Minder et al. (2025) compare Gemma 2 2B with its chat model through a crosscoder, a sparse dictionary over both models' activations. They find that 40% of the latents specific to the chat model in their BatchTopK crosscoder fire mostly on the template's tokens. Patching in the chat model's activations on the template tokens alone brings the base model's outputs as close to the chat model's as patching in the top half of the chat-specific latents. Their units are dictionary latents, chosen because they differ between the models. Ours are base-model neurons with tested explanations, so we read the template tokens as a third measure, not as the paper's question.

**Which inputs to measure on.** Shenfeld et al. (2026) find, in a toy setting, that the forgetting of a fine-tuned model is predicted best by the KL divergence between the old and new models on the new task's own inputs. The fit is weaker on language models. For instruction tuning, those inputs are chat-formatted. A companion paper found that a neuron's Fisher importance on plain text does not predict whether its explanation keeps ([Fisher keep](../fisher-keep/README.md)). This paper asks the prior question: whether the tuning's effect on the explanations differs between plain and chat inputs at all.

## Method

**Models and units.** The base model is Qwen2.5-0.5B and the tuned model is Qwen2.5-0.5B-Instruct (Yang et al., 2024). Both have 24 layers (Yang et al., 2024) of 4,864 MLP neurons, the intermediate size in the released model configurations, at the same positions. Following Cammarata (2026), a *pole* is one sign of a neuron's activation, positive or negative. A pole is *passing* when its natural-language explanation passed our adversarial review. In that review, a second model wrote 10 to 30 test prompts meant to break the explanation: *hard negatives*, which should not fire the pole, and *positive test prompts*, which should. A test prompt counts as firing when the pole's activation reaches 0.25 of its maximum on the base model. The pole passes when its *specificity*, the share of hard negatives that stay quiet, is at least 0.80, and its *sensitivity*, the share of positive test prompts that fire, is at least 0.60. On 2026-11-22, Qwen2.5-0.5B had 361 passing poles.

**Four conditions.** Each pole's own test prompts are read in four conditions:

- *base, plain*: the base model reads each test prompt as plain text, as in the review.
- *base, chat*: the base model reads each test prompt as one user turn of the chat template.
- *instruct, plain*: the instruct model reads each test prompt as plain text.
- *instruct, chat*: the instruct model reads each test prompt inside the template.

Both models read one template, the instruct model's own, rendered with no generation prompt. The two tokenizers' released templates differ in their default system prompt, so a shared template keeps the text the same. Inside the template, the pole is read only on the tokens that overlap the test prompt's own characters, so a template token cannot fire it. The instruct model's activation scale is the base scale times the ratio of the pole's maxima in the two models on a plain sample, as in the earlier analysis. A pole *keeps* in a condition when it passes both tests there.

**Three changes.** For each pole and each measure (keep, specificity, sensitivity), three paired changes follow:

$$
\Delta_{\text{template}} = m_{\text{base, chat}} - m_{\text{base, plain}}, \quad
\Delta_{\text{tuning, plain}} = m_{\text{instruct, plain}} - m_{\text{base, plain}}, \quad
\Delta_{\text{tuning, chat}} = m_{\text{instruct, chat}} - m_{\text{base, chat}},
$$

where $m$ is the measure in a condition. $\Delta_{\text{tuning, chat}}$ is the tuning's effect with the template's own effect removed. The issue's question is whether $\Delta_{\text{tuning, chat}}$ is larger than $\Delta_{\text{tuning, plain}}$. Their difference is the interaction of the template and the tuning in the two-by-two design.

**Tests.** Every comparison is paired by pole. For keep, the test is an exact McNemar test: a two-sided binomial test at one half on the poles that change outcome. For the rates, the test is an exact two-sided sign test on the poles whose rate rises or falls, and we give the mean change beside it. The rates are shares of 10 to 30 test prompts, so many changes are ties or a few equal steps, and a sign test handles ties more simply than a signed-rank test. Only the 360 poles that pass on the base model with plain text count, because a pole that fails there has no explanation to lose.

**Activations on text.** Each pole's activations are also read on two corpus samples, about 20,000 tokens each, from the start of our scan corpus. The *plain* sample is the corpus as one stream of tokens in windows of 512. The *chat* sample is each document, cut at 2,000 characters, as one user turn of the template. For each pole, Pearson's $r$ between the two models' activations is read over the plain sample, and over the document tokens of the chat sample. On the chat sample, each pole's mean strength on the template's own tokens is read in both models: the activation clamped at zero from below, with the sign flipped for a negative pole.

**Matched contexts.** The plain and chat samples differ in more than the template, so a third sample removes the other differences. Each 512-token window of the plain sample is decoded to text and placed as one user turn of the template. The *matched* correlation is Pearson's $r$ between the two models' activations over the window's own tokens on this sample. It differs from the plain correlation only by the template around each window. The text is tokenized again inside the turn, so the first or last token of a window can differ from the plain one.

**A threshold set inside the template.** The firing threshold of the four conditions comes from plain text. For each pole and each model, a second scale is read on the matched sample:

$$
s_{\text{template}} = \frac{\max_{t \in \text{matched}} a(t)}{\max_{t \in \text{plain}} a_{\text{base}}(t)},
$$

where $a(t)$ is the pole's activation, sign-flipped for a negative pole, at token $t$ of the window text, and $a_{\text{base}}$ is the base model's. The test prompts are then read inside the template again with the base scale times $s_{\text{template}}$. These are two more conditions, *base, chat, own threshold* and *instruct, chat, own threshold*. A pole that the template costs only because the template lowers its whole range passes again in them.

**A second size.** The same design runs on Qwen2.5-1.5B and Qwen2.5-1.5B-Instruct, with 28 layers (Yang et al., 2024) of 8,960 MLP neurons, the intermediate size in the released model configuration. On 2026-12-19 it had 120 passing poles. The Qwen2.5-0.5B poles were read again with the two controls, on the 354 of the earlier 361 that still passed on that day.

**The animated figure.** The order of the four conditions is the argument, so Figure 2 steps through them.

## Does the template alone cost explanations?

Yes, and it costs more than the tuning does. On the base model, putting the test prompts inside the template takes the keeps from 360 to 284 (Figure 1). No pole that fails on plain text can gain, so all 76 changes are losses ($p < 10^{-6}$). The fall is in sensitivity, not specificity (Table 1). Mean sensitivity drops by 0.060, and 117 poles lose sensitivity against 34 that gain it. Specificity barely moves, by −0.009, with 68 poles down and 74 up (p = 0.67). Of the 76 poles that fail, 55 fail on sensitivity alone, 20 on specificity alone and 1 on both.

![Two line charts: keeps and mean sensitivity on plain text and inside the chat template, for the base and the instruct model.](media/square.svg)

**Figure 1.** The chat template costs the base model more explanations than instruction tuning does. The 360 poles that pass on the base model with plain text, in the four conditions. Circles are the base model and triangles the instruct model. Left: the poles that pass both tests. Right: the mean sensitivity of their test prompts. The base model's line falls more steeply than the instruct model's.

So the template makes the neurons fire less on the text that their explanations describe, in a model that was never tuned on it. The explanations still say when the poles stay quiet, but the poles fire less often where they should. This is the pattern that the earlier analysis found for the instruct model inside the template, and it is already present in the base model.

**Table 1.** The three paired changes, over the 360 poles that pass on the base model with plain text. Keep: the poles that lose and gain, with an exact McNemar p. Rates: the poles whose rate falls and rises, with a sign-test p, and the mean change.

| Change | Keeps | Lost | Gained | p | Sensitivity: down, up | p | Mean | Specificity: down, up | p | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Template, base model | 360 → 284 | 76 | 0 | $< 10^{-6}$ | 117, 34 | $< 10^{-6}$ | −0.060 | 68, 74 | 0.67 | −0.009 |
| Tuning, plain text | 360 → 299 | 61 | 0 | $< 10^{-6}$ | 73, 33 | 0.0001 | −0.024 | 60, 44 | 0.14 | −0.012 |
| Tuning, chat text | 284 → 265 | 41 | 22 | 0.023 | 76, 76 | 1.0 | −0.003 | 64, 53 | 0.36 | −0.003 |

## Does the tuning move explanations more inside the template?

No. On plain text, the tuning costs 61 of the 360 explanations, and gains none. Inside the template, it costs 41 of 284 and gains 22, a net loss of 19 (Table 1). Its effect on mean sensitivity is −0.024 on plain text and −0.003 inside the template, where as many poles rise as fall (76 each). The interaction is in the opposite direction to the prediction. For 59 poles, the tuning does better inside the template than on plain text, and for 19 it does worse ($p = 6 \times 10^{-6}$). Mean sensitivity gives the same sign: the tuning's change is 0.021 higher inside the template (98 poles up, 67 down, p = 0.019).

Part of that interaction is a floor. A pole that the template already cost on the base model cannot lose again under the tuning. But the 22 gains are not a floor effect. They are poles that fail inside the template on the base model and pass inside it on the instruct model. Of the 76 poles that the template cost, 22 come back on the instruct model inside the template.

The same pattern shows when the template is added to the instruct model. There, it costs 45 explanations and gains 11, a net 34, against 76 on the base model. Mean sensitivity falls by 0.039 on the instruct model and by 0.060 on the base model. The template harms the model that was tuned on it less than the model that was not.

![A grid of 360 marks, one per pole, in 24 columns by layer, stepping through the four conditions.](media/grid.svg)

**Figure 2.** Most of the explanations that fail inside the chat template fail on the base model already. Each mark is one pole, in the column of its layer. A filled mark passes its own test prompts and an open mark fails. The frames step through the four conditions, and the last frame rests on the instruct model inside the template. Circles are the base model and triangles the instruct model. Most of the open marks of the last frame are already open in the second frame.

The figure shows where the failures come from. Of the 95 poles that fail on the instruct model inside the template, 54 already fail on the base model inside the template. The template's losses spread across all depths. In the first third of the layers it costs 19 of 132, in the middle third 30 of 101, and in the last third 27 of 127. It costs positive and negative poles alike: 35 of 177 positive and 41 of 183 negative.

## Does the tuning move the readings further inside the template?

It does, but in both directions. A pole's change can be large and still leave it on the same side of a gate, so we compare the size of each pole's tuning change on chat and on plain text. The tuning changes sensitivity by a mean absolute 0.086 inside the template and 0.058 on plain text. For 107 poles the change is larger inside the template, and for 52 it is smaller ($p = 2 \times 10^{-5}$). Specificity shows no clear difference (68 against 52, p = 0.17).

![A scatter plot of each pole's change in sensitivity under the tuning: on plain text across, inside the chat template up.](media/tuning.svg)

**Figure 3.** Inside the template, the tuning moves sensitivity further, and it moves it up as often as down. Each mark is one pole. Across: the instruct model's sensitivity minus the base model's, on plain text. Up: the same inside the chat template. Open marks are the poles that failed inside the template on the base model. The marks spread further up and down than across, and many open marks sit above zero.

The changes inside the template go up about as often as down (Figure 3). The poles that the template hurt most on the base model are the ones whose sensitivity the tuning raises most inside it. Across poles, the template's change in sensitivity and the tuning's change inside the template have Spearman $\rho$ = −0.42. Part of that relation is arithmetic. The base model's reading inside the template appears in both changes with opposite signs, so any noise in it gives a negative correlation. The 22 poles that come back show that the relation is not only noise.

So the tuning moves the test-prompt readings more inside the template, as our extension of Kumar et al. (2022) predicts, but the net effect is not a loss. It partly undoes what the template does to the base model.

## Do the activations move more on chat text?

They do, slightly. Across the 360 poles, the base-to-instruct correlation has a median of 0.974 on the plain sample and 0.963 on the chat sample (Figure 4). It is lower on the chat sample for 343 poles and higher for 15, with 2 ties. The median drop is 0.011. The lowest correlation is 0.927 on plain text and 0.872 on chat text. A pole that moves more on one sample moves more on the other: the two values of $1 - r$ have Spearman $\rho$ = 0.95.

![A scatter plot of each pole's base-to-instruct correlation on plain text against chat text, with the line of equal correlation.](media/pearson.svg)

**Figure 4.** On chat text, 343 of 360 poles correlate less between the base and instruct models. Each mark is one pole: Pearson's $r$ between its activations in the base and instruct models, on the plain corpus sample (across) and on the document tokens of the chat sample (up). The line marks equal correlation. Nearly every mark is below it.

The two samples differ in more than the template. The plain sample reads windows of 512 tokens across document boundaries, and the chat sample reads each document as one turn of up to 2,000 characters. So the drop mixes the template with the length and the starts of the contexts. The matched sample separates them, and it shows that the template alone gives the drop (see *Is the lower correlation the template's own effect?*).

On the template's own tokens, the poles fire weakly and about equally in both models. The mean strength there has a median of 0.036 on the base model and 0.040 on the instruct model. It is higher on the instruct model for 199 poles and lower for 161 (p = 0.051). A pole's strength on the template does not predict how much the template costs its sensitivity ($\rho$ = 0.005). The template tokens that Minder et al. (2025) found to carry chat-specific latents do not engage these base-model poles in either model.

## Does the answer hold at a second size?

It does. On Qwen2.5-1.5B, all 120 passing poles pass on the base model with plain text, and the three changes have the same signs as on Qwen2.5-0.5B (Table 2). The template costs the base model 30 explanations, again through sensitivity: the mean falls by 0.069, with 48 poles down and 19 up, whereas specificity rises slightly. The tuning costs 11 on plain text and gains none. Inside the template, it loses 10 and gains 12, a net gain of 2 (p = 0.83). For 20 poles the tuning does better inside the template than on plain text, and for 7 it does worse (p = 0.019).

**Table 2.** The three paired changes on Qwen2.5-1.5B, over the 120 poles that pass on the base model with plain text, in the form of Table 1.

| Change | Keeps | Lost | Gained | p | Sensitivity: down, up | p | Mean | Specificity: down, up | p | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Template, base model | 120 → 90 | 30 | 0 | $< 10^{-6}$ | 48, 19 | 0.0005 | −0.069 | 27, 37 | 0.26 | +0.004 |
| Tuning, plain text | 120 → 109 | 11 | 0 | 0.001 | 14, 9 | 0.40 | −0.011 | 14, 11 | 0.69 | −0.003 |
| Tuning, chat text | 90 → 92 | 10 | 12 | 0.83 | 29, 33 | 0.70 | +0.003 | 23, 20 | 0.76 | −0.005 |

The template is about as large a cause at this size as at the smaller one. It costs 25% of the explanations on the base model, against 21% on Qwen2.5-0.5B (Fisher's exact p = 0.37), whereas the tuning on plain text costs 9% against 17% (p = 0.039). As on the smaller model, the template harms the instruct model less: on it, the template costs 19 and gains 2, a net 17 against 30 on the base model. Of the 28 poles that fail on the instruct model inside the template, 18 already fail on the base model there. The earlier analysis found a fall from 88% to 70% for this model on 43 poles. The present sample is nearly three times larger, and it puts most of that fall on the template.

## Is the lower correlation the template's own effect?

It is. On the matched sample, the template is the only difference from the plain sample. There the base-to-instruct correlation is lower than on plain text for 339 of 352 Qwen2.5-0.5B poles, higher for 2, and equal at four decimal places for 11 ($p < 10^{-6}$). It is lower for all 120 Qwen2.5-1.5B poles. The median falls from 0.974 to 0.959 on the smaller model and from 0.988 to 0.969 on the larger one. The median drop is 0.014 and 0.018.

The matched correlation is, if anything, slightly lower than the correlation on whole documents as user turns. It is lower for 243 of 352 poles on Qwen2.5-0.5B and 83 of 120 on Qwen2.5-1.5B, by a median of 0.003 and 0.004. So the differences of window length and context start, which the earlier comparison could not separate, do not explain the drop. The template itself makes the two models' activations agree less on the same text. The effect is small, but it is in the direction that our extension of Kumar et al. (2022) predicts.

## Does a threshold set inside the template bring the explanations back?

It does not. If the template lowered a pole's whole range of activation, a threshold set from the pole's maximum inside the template would restore the keeps. The template barely moves that maximum, however. The ratio $s_{\text{template}}$ for the base model has a median of 1.00 on both sizes, with a quartile range of 0.97–1.02 on Qwen2.5-0.5B, and it is within 10% of 1 for 304 of 352 poles and 105 of 120.

So the new threshold changes few outcomes (Figure 5). On Qwen2.5-0.5B, the base model keeps 277 inside the template with its own threshold, against 278 with the plain one. Of the 74 poles that the template costs, 5 come back, and 6 others fail instead. On Qwen2.5-1.5B the keeps are 91 against 90, with 4 of the 30 back. The instruct model is the same: 259 against 259 on the smaller model and 93 against 92 on the larger. A pole's scale ratio also does not predict how much the template costs its sensitivity (Spearman $\rho$ = 0.09 and 0.06).

![Two line charts, one per model size: the share of poles that keep on plain text, inside the template, and inside the template with their own threshold, for the base and instruct models.](media/threshold.svg)

**Figure 5.** A firing line set inside the template brings back almost none of the poles that the template costs. The share of passing poles that still pass both tests, on Qwen2.5-0.5B (left) and Qwen2.5-1.5B (right). Circles are the base model and triangles the instruct model. The firing line inside the template is set from the plain-text maximum (middle) or from the maximum inside the template (right). Both lines stay flat from the middle to the right.

The template therefore does not scale the poles down on text in general. On corpus windows of 512 tokens, the poles reach nearly the same maxima with or without the template around them (median ratio 1.00, within 10% for 304 of 352 and 105 of 120). The loss is on the test prompts, which are a few tokens to a sentence long. One reading is that the template's tokens in front of a short prompt change the context that the prompt's first tokens see, in the way any prefix would. Another is that the template's tokens matter in particular. This paper does not separate the two.

## Discussion

The question was whether instruction tuning moves passing explanations more on chat-formatted text than on plain text. The answer for Qwen2.5-0.5B and Qwen2.5-1.5B is no. The fall in the keep share inside the template is mostly a format effect. The base model shows it too, and it shows it more strongly than the instruct model. The tuning costs explanations on plain text (61 of 360 and 11 of 120), whereas inside the template it costs a net 19 on the smaller model and gains a net 2 on the larger one.

This is analogous to the split of Zheng et al. (2025) between format and knowledge, here a loss that comes from the format beside a smaller loss from what the tuning changed. Kotha et al. (2024) argue that fine-tuning changes which task a model infers from a prompt's form more than its capabilities, and that a prompt reshaped to look less like the tuning data brings old behaviour back. At the level of one neuron, the format effect is a fall in sensitivity. The template frame lowers the poles' activations on the test prompts' own tokens, so fewer positive test prompts reach the line at 0.25 of the maximum. The explanations' hard negatives still stay quiet, which suggests that the poles still compute the same thing, at a lower level. That fits the view of Jain et al. (2024) that fine-tuning at a small learning rate mostly adds a small transform on top of unchanged capabilities, although their capabilities are linear readouts, not single neurons. The lower level is local, however. A threshold set from the pole's maximum inside the template recovers almost none of these poles, because on long contexts the template leaves that maximum nearly unchanged. This suggests that the format effect acts on the short test prompts, not on the pole's range as a whole.

The tuning moves the test-prompt readings further inside the template than on plain text, as our extension of Kumar et al. (2022) predicts. The activations also correlate less across the tuning on the same text inside the template, at both sizes. But the larger movement is not a larger loss. On the instruct model, the template costs 34 explanations net, against 76 on the base model. One reading is that the tuning adapted the model to its own template, so that text inside the frame looks more like plain text to the instruct model than to the base model. Another reading is regression: the poles that the template hurt most on the base model have the most room to rise. The 22 poles that come back fit both readings.

For an interpreter, the practical result is that a base-model explanation should be tested inside the template on the base model before the tuning is blamed for a failure. In this sample, more than half of the failures inside the template on the instruct model (54 of 95) are already failures inside the template on the base model. For our earlier analysis, the keep share inside the template measures the format as much as the tuning.

## Limitations

- **One family.** The test uses two sizes of Qwen2.5 and their instruct models. Another family, with another template and other tuning data, could split differently.
- **One template, one turn.** Each test prompt is one user turn of one template, with the instruct model's default system prompt. Other system prompts, earlier turns and the assistant's side of the template were not tested. Nor was a plain prefix of the template's length, which would tell the template's tokens from any prefix (#14872).
- **The second threshold comes from corpus windows.** The threshold inside the template is set from the maximum on 512-token windows. A threshold set on short texts inside the template could differ.
- **Test prompts from the review.** The test prompts were written to test the explanation on plain text. Test prompts written for chat use could behave differently.
- **Two devices.** The readings are deterministic for a given model and device. The first run used a CUDA GPU in float32, and the controls and the second size used an Apple GPU in float32. On the 354 Qwen2.5-0.5B poles that both runs read, the two disagree on whether a pole keeps for 1 to 3 poles in each condition. Two poles did not pass on the base model with plain text in the second run, and one in the first.

## Conclusion

Instruction tuning does not move the passing explanations of Qwen2.5-0.5B or Qwen2.5-1.5B more on chat-formatted text than on plain text. The chat template itself costs the base model 76 of 360 and 30 of 120 explanations, mostly through lost sensitivity. Inside the template, the tuning moves the readings further but in both directions, for a net loss of 19 against 61 on plain text on the smaller model. A threshold set from corpus windows inside the template does not restore the lost explanations. The fall in the keep share inside the template is mostly a format effect, which the template's prefix appears to exert on the short test prompts.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Jain, S., Kirk, R., Lubana, E. S., Dick, R. P., Tanaka, H., Grefenstette, E., Rocktäschel, T., & Krueger, D. (2024). *Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks*. ICLR 2024. [arXiv:2311.12786](https://arxiv.org/abs/2311.12786).
- Kotha, S., Springer, J. M., & Raghunathan, A. (2024). *Understanding catastrophic forgetting in language models via implicit inference*. ICLR 2024. [arXiv:2309.10105](https://arxiv.org/abs/2309.10105).
- Kumar, A., Raghunathan, A., Jones, R., Ma, T., & Liang, P. (2022). *Fine-tuning can distort pretrained features and underperform out-of-distribution*. ICLR 2022. [arXiv:2202.10054](https://arxiv.org/abs/2202.10054).
- Minder, J., Dumas, C., Juang, C., Chughtai, B., & Nanda, N. (2025). *Overcoming sparsity artifacts in crosscoders to interpret chat-tuning*. NeurIPS 2025. [arXiv:2504.02922](https://arxiv.org/abs/2504.02922).
- Shenfeld, I., Pari, J., & Agrawal, P. (2026). *RL's razor: Why online reinforcement learning forgets less*. ICLR 2026. [arXiv:2509.04259](https://arxiv.org/abs/2509.04259).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).
- Zheng, J., Cai, X., Qiu, S., & Ma, Q. (2025). *Spurious forgetting in continual learning of language models*. ICLR 2025. [arXiv:2501.13453](https://arxiv.org/abs/2501.13453).

## Appendices

### A. Reproduce

The script reads the registry's VERIFIED records of Qwen2.5-0.5B from `wiki/`, loads both models in float32, and writes the rows. It uses no random numbers. On a CUDA GPU it took 84 minutes for the 361 poles, on a machine that other jobs also loaded. On a laptop CPU it was on course for about 35 hours. `--limit N` reads only the first N poles, as a timing test.

    uv run python scripts/template_tuning.py --device cuda \
        --out papers/template-or-tuning/results.jsonl
    uv run python scripts/paper_figures.py

The rows are in `results.jsonl`. The first row is the `summary`: the keeps in each condition with 95% Wilson intervals. The next three are the `change` rows of Table 1. Each `pole` row gives the four readings of one pole (specificity, sensitivity, whether it passes and which gate fails), its scale ratio, its correlations on the two samples and its strength on the template's tokens in both models. The code is `scripts/template_tuning.py` and `openinterpretability/interference/template.py`.

The controls and the second size (#6285) ran on an Apple GPU, with the code at the commit that added them. The script now reads six conditions, the matched sample and the two template scales. `--slugs` limits a run to the poles of an earlier results file, here the 354 of the first run's that were still passing:

    uv run python scripts/template_tuning.py --device mps \
        --slugs papers/template-or-tuning/results.jsonl \
        --out papers/template-or-tuning/extension-0.5b.jsonl
    uv run python scripts/template_tuning.py --device mps --base Qwen/Qwen2.5-1.5B \
        --out papers/template-or-tuning/extension-1.5b.jsonl

The Qwen2.5-0.5B run took 7.3 hours on a machine that other jobs loaded heavily, and the Qwen2.5-1.5B run took 30 minutes on a quieter one. In `extension-0.5b.jsonl` and `extension-1.5b.jsonl`, the `summary` row gives the six conditions and five `change` rows follow: the three of Table 1 and the two with the template's own threshold (`template_tset`, `tuning_chat_tset`). Each `pole` row adds `pearson_matched`, `tset_base` and `tset_instruct`: the ratio $s_{\text{template}}$ for each model, or null when the plain maximum is 0.

### B. Keeps by depth and sign

**Table 3.** The poles that keep in each condition, by third of the layers and by sign.

| Group | Poles | Base, plain | Base, chat | Instruct, plain | Instruct, chat |
| --- | --- | --- | --- | --- | --- |
| Layers 0–7 | 132 | 132 | 113 | 124 | 112 |
| Layers 8–15 | 101 | 101 | 71 | 70 | 62 |
| Layers 16–23 | 127 | 127 | 100 | 105 | 91 |
| Positive poles | 177 | 177 | 142 | 145 | 136 |
| Negative poles | 183 | 183 | 142 | 154 | 129 |
| All | 360 | 360 | 284 | 299 | 265 |

The middle third loses the most to both causes, as in the earlier analysis. There the tuning on plain text costs about as much as the template (31 against 30).
