# A perfect ARC-Easy fit transfers to one in five paired errors under revised wording

An edit to a language model can correct an answer for a particular question. It remains unclear how often the correction survives a change in wording when the edit must also preserve other correct answers. We tested this question on Pythia-70M with all 2,376 ARC-Easy test questions available for fitting. We ranked edits first by the number of correct answers they lost, then by fitted accuracy, and finally by accuracy on revised questions. We found that the edit achieved a perfect fit and corrected 227 of 1,099 paired errors under revised wording. These were questions the original model missed under both wordings. The perfect fit required a final newline in the answer score. The edit preserved every success used to select it, yet lost three answers on ARC-Challenge. These results show why evaluations of model editing should track the same errors across wordings and measure losses on questions outside selection.

**Status:** Published 2027-01-02. Changes since are in the addenda at the end.

## Introduction

Consider a model that gives the wrong answer to a science question. An editor changes the model and the answer becomes correct. A teacher then asks the question in different words. If the edited model answers correctly again, how much credit should the editor receive? The original model might already have answered the revised question correctly. To measure transfer we need both models’ predictions on both forms of the question.

A similar ambiguity affects claims about preserving knowledge. If an edit gains six answers and loses one, the number of correct answers rises by five. That increase conceals the failure on a question the model previously answered correctly. In a selection procedure that gives priority to preserving answers, a single loss can decide whether an edit is acceptable. A further difficulty arises when the same questions guide the choice of edit and support the claim of preservation.

An [earlier study of Pythia-70M](../arc-annealing/README.md) fitted the entire ARC-Easy test set with 708 additional neurons. Each of three fits lost between one and four successes on nearby science questions. Those fits provide a controlled starting point. We can change how the neurons respond to other questions while preserving their output weights. We can also ask whether evidence of transfer depends on which questions we count.

We address the [reliability of a conclusion drawn from one evaluation](../../docs/research-questions.md#2-how-reliable-is-one-verdict-3187) with three contributions.

- We compare the same twelve edits before and after a constraint on the input weights of their added neurons.
- We separate corrections that survive revised wording from answers that were already correct under that wording.
- We compare losses during selection with losses on other science questions and on a word prediction task.

![Two bars show 1,099 corrections on fitted questions and 227 on revised questions](media/transfer.svg)

**Figure 1.** One in five corrections survives a change in wording. Both bars use the same 1,099 questions that the original model missed twice. Each answer score includes a final newline.

## Related work

Meng et al. (2023) evaluate edits to factual associations with separate measures for the requested change, its generalisation to paraphrases and its specificity on neighbouring prompts. These distinctions matter for multiple choice questions as well. A correct answer can depend on the relative scores of several options, including the scores of the wrong options. Our intervention adds neurons to a final layer and measures changes in whole answers. We do not assume that an individual correction identifies a factual association inside the model.

Yang et al. (2025) restricted their single edit evaluation on QAEdit to questions the original model answered incorrectly. We apply this condition to both wordings of each question. This excludes apparent successes when the original model can already answer the revised question.

Clark et al. (2018) constructed the Challenge set of the AI2 Reasoning Challenge (ARC) from questions that defeated both a retrieval method and a word co-occurrence method. This split gives us a second collection of science questions. Its construction does not match each Easy question with another test of the same fact. A change on Challenge therefore measures behaviour on other science questions. It cannot by itself establish that the model used the particular facts required by the fitted questions.

Paperno et al. (2016) introduced LAMBADA as a task in which a model predicts the final word of a passage. The task lets us test whether an edit to multiple choice answers also affects a different kind of prediction. We compare those results with performance on science questions because a system can preserve word prediction while losing correct answers in its original domain.

## Method

### Model and answer scores

We used the 70 million parameter model from the Pythia suite (Biderman et al., 2023). We retained its original weights. We call the 2,376 ARC-Easy test questions whose answers were available during training the fitted questions. The edit starts from three sets of weights from the earlier study. The designation of these questions as a test split in the source data gives them no independence from this edit.

The model scored each option separately after the same question. Let $q$ denote the question prompt and let $a$ denote the sequence of $m$ tokens in an option. Let $a_{<t}$ be the tokens before position $t$ and let $p$ denote the model's conditional probability. We define the standard score as the sum of the token log probabilities.

$$
S(q,a)=\sum_{t=1}^{m}\log p(a_t\mid q,a_{<t}).
$$

We define the newline score by adding the log probability that a newline follows the option. We use $n$ for the newline token.

$$
S_n(q,a)=S(q,a)+\log p(n\mid q,a).
$$

We chose the highest scoring option. The newline score governed the earlier fit and all selection in this study. We report the standard score separately. The added term can change the ranking because each option supplies a different context for predicting the newline. Neither rule divides by the length of the option. Reversing the list of scores tests the effect of resolving ties in a different order. The model never reads the whole list in one prompt.

### What we changed

We call a group of 708 neurons from one earlier fit a bank. Each bank reads the same input as the last feedforward layer and adds its output to that layer's output. Let $x$ be the input vector, $k$ a neuron's input weight vector and $b$ its bias. For bias shift $s$, the input to the activation function is $z=k^\top x+b+s$. We use the [earlier study’s JumpReLU activation](../arc-annealing/README.md#can-708-neurons-store-all-2376-answers).

$$
h(z)=(z+1)\mathbf{1}_{z>0}.
$$

An active neuron has a positive value of $z$. It contributes its activation times half the output vector from the earlier rectified linear fit. Thus $z=1$ gives the same contribution under the two rules. We used each bank alone and the mean of the contributions from all three banks. Each configuration used shifts of $-0.2$, $0$ and $0.2$. This gave twelve edits and the unchanged control. The combined edit uses 2,124 neurons. The exported model needs only the widened layer and its other original layers to answer a question.

### Selection and projection

A loss occurs when the original model answers correctly and the edited model answers incorrectly. A gain is the reverse transition. We call the 1,411 ARC-Easy training and validation questions reserved by the earlier study nearby questions. Our first criterion minimised total losses on the fitted questions, the nearby questions and the first 1,000 LAMBADA examples. For LAMBADA we required the most probable next token to match each successive answer token given the correct preceding tokens.

The unchanged control has zero losses by definition. An edit therefore needed zero losses to compete on the second criterion, which maximised the number of fitted questions answered correctly. The third criterion maximised correct answers on the first 500 revised questions in the earlier study's order. We broke remaining ties by preferring fewer banks, then smaller absolute shifts, then the first entry in the search order. This hierarchy expresses a preference over the candidates tested. It supplies no guarantee about other possible edits.

After the first search rejected all edits, we introduced a second search. We used nearby questions to adjust the weights, so they became development data. We call this adjustment projection. We applied it separately to every neuron active on any nearby input. For each such neuron, let $F$ contain one row per fitted input on which it was active. Let $N$ contain the corresponding nearby inputs and let $v$ contain their original values of $z$. We chose the minimum length vector $d$ among the solutions of the least squares problem

$$
\min_d\left(\lVert Fd\rVert_2^2+\lVert Nd+v+0.05\mathbf{1}\rVert_2^2\right).
$$

We replaced $k$ with $k+d$. The first term asks for zero change at active fitted inputs. The second asks for a value of $-0.05$ at active nearby inputs. The calculation uses the inputs to the neurons without the nearby answer key. The choice among the resulting edits uses the answer key. Neither term constrains an input where the neuron was inactive. We therefore repeated the full selection procedure after projection.

### Transfer and retention

We froze the selected edit before scoring the remaining 1,876 revised questions, 24 additional paraphrases, ARC-Challenge, 24 physics questions and the remaining 4,153 LAMBADA examples. The earlier revisions included short substitutions and an instruction prefix where no substitution applied. We wrote the additional paraphrases from the stems of the first 24 of those 1,876 questions without consulting the answer keys. Both sets retained the answer options. The two samples overlap.

We call a question a paired error if the original model missed both its fitted and its revised form. Our measure of transfer is the fraction of paired errors the edit corrected under revised wording. Every original form was correct after editing in this trial. We calculated this descriptive measure after selection. The third selection criterion used total correct on the development revisions.

We excluded three Challenge questions with stems matching an ARC-Easy split after removing case, punctuation, spaces and underscores. This left 1,169 questions. We also reused [a physics comparison](../../scripts/arc_anneal/physics_testbed.py) that reverses the roles of the quantities given and requested in twelve relations, with two directions of change per relation. The [earlier transfer study](../../scripts/arc_anneal/transfer_run/README.md) had already examined these science tasks. Independence here concerns the current selection procedure.

## Did projection preserve every development success?

The first search gave the unchanged control a decisive advantage. Seven edits fitted all 2,376 questions. Each of the twelve edits lost either one or four of the 524 nearby successes. The best complete fit among the edits under our ordering gained six nearby answers and lost one. Ranking by the net change on nearby questions would have counted that result as an improvement.

![Fitted errors and nearby losses for twelve configurations before and after projection](media/search.svg)

**Figure 2.** Projection preserved seven complete fits and removed their losses. The columns match identical banks and shifts across searches. The second row of each pair counts nearby losses. The combined edit averages the contributions of the three banks.

Projection eliminated all observed nearby losses in all twelve configurations (Figure 2). Each configuration retained its original count of correct fitted answers. Seven edits therefore reached the third criterion with all fitted questions correct and no losses. Table 1 shows how the wording comparison selected among them.

| Bank | Bias shift | Nearby losses before projection | Correct on 500 revisions before | Correct on 500 revisions after |
| --- | ---: | ---: | ---: | ---: |
| 162630 | −0.2 | 1 | 239 | 239 |
| 162630 | 0 | 1 | 244 | 244 |
| 162631 | 0 | 4 | 243 | 243 |
| 162632 | 0 | 1 | 236 | 235 |
| Combined | −0.2 | 4 | 257 | 257 |
| Combined | 0 | 4 | 262 | 261 |
| Combined | +0.2 | 4 | 272 | 271 |

**Table 1.** The combined edit at a shift of +0.2 answered 27 more development revisions correctly than the best complete single bank after projection. All seven rows retained every nearby success after projection.

The selected edit gained two nearby answers and kept the 221 correct LAMBADA answers used for selection. It also kept all 186 successes on the development revisions. We count a scored prefix as changed when the added neurons contribute a nonzero vector to the residual at that prefix. The edit changed three nearby prefixes without losing an answer. This distinction follows from the level at which we imposed the constraint. Projection acts on individual neuron inputs. A loss depends on the relative scores of whole answers.

## How much of the fit survived a change in scoring?

The unedited model answered 890 fitted questions correctly with the newline score. The selected edit retained those successes and corrected the remaining 1,486. Under the standard score, accuracy increased from 893 to 2,294 out of 2,376. Thus the edited model missed 82 questions when the score omitted the final token. A perfect fit under one rule leaves room for errors under a closely related rule.

We saved the full model and tokenizer and loaded them into a separate inference run. The reloaded model reproduced every fitted correctness decision with the newline score. It also reproduced the number correct under the standard score. Reversing the option scores left the fitted count unchanged. Removing the added neurons from the reloaded model restored the original token log probabilities exactly across all scored fitted inputs. This check isolates the effect of the added layer for these inputs.

## Which errors did the edit correct under revised wording?

On the 1,876 revisions outside selection (Table 2), the number correct under the newline score rose from 713 to 940, with 227 gains and no losses. The edited accuracy of 50.1% includes 713 successes that did not require intervention. The number correct under the standard score rose from 718 to 939. The two edited totals differ by only one, but the totals alone cannot tell us how often the rules agreed on individual questions.

| Original model on fitted form | Original model on revision | Questions | Edited model correct on revision |
| --- | --- | ---: | ---: |
| Correct | Correct | 638 | 638 |
| Correct | Wrong | 64 | 0 |
| Wrong | Correct | 75 | 75 |
| Wrong | Wrong | 1,099 | 227 |

**Table 2.** All 227 gains on revised questions came from paired errors. The four rows partition the same 1,876 questions by the two predictions before editing.

Among the 1,174 questions originally missed on the fitted form, a change in wording alone gave the original model 75 correct answers. Counting these as successful transfers would have credited the edit for 302 correct responses. Conditioning on paired errors instead gives 227 corrections in 1,099 opportunities, or 20.7% (Figure 1). The edit left the other 872 paired errors unresolved. It also failed to correct any of the 64 questions on which the original model succeeded only with the fitted wording.

The 24 additional paraphrases test how much this result depends on the way we revised questions. The original model answered six correctly. The edit changed no scored prefix and left all eighteen errors intact. We counted sixteen paired errors under this new wording. Only one of these same 24 source questions gained an answer on the earlier revisions. The sample therefore provides little evidence about the difference between the two rewriting procedures. It does show that a complete fit can coexist with no response to a fresh set of paraphrases.

## Did the edit preserve answers outside selection?

The edited model lost three correct answers and gained one on ARC-Challenge (Table 3). The net decrease of two understates the number of regressions. The three losses violate a strict requirement to preserve every correct answer on this sample. Four changes in correctness provide limited evidence about the direction or size of an effect on a wider population.

| Questions outside selection | Total | Original correct | Edited correct | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge | 1,169 | 206 | 204 | 1 | 3 |
| Reversed physics questions | 24 | 12 | 12 | 0 | 0 |
| Remaining LAMBADA | 4,153 | 950 | 950 | 0 | 0 |

**Table 3.** The three losses occurred on science questions in ARC-Challenge. LAMBADA uses greedy word prediction. Both science tasks use the newline score.

The added neurons changed fourteen scored prefixes on Challenge. They changed none on the physics questions or on either LAMBADA split. An edit that makes no contribution to these inputs preserves the original successes and the original errors together. The identical counts on the physics questions therefore give no evidence that the model learned to reverse a relation. The absence of losses on LAMBADA also gives little assurance about other science questions.

## Discussion

The three criteria answered different questions. Prioritising losses first rejected every initial edit even though several achieved a complete fit. Projection changed which candidates qualified. Once seven complete fits survived, the development revisions favoured combining all three banks. A reduction of one correct answer on those revisions for the winning configuration accompanied the elimination of four nearby losses. This comparison uses the same configuration in both searches.

The distinction between an input constraint and an answer constraint helps explain the limits of this result. The projection has access to the nearby inputs that originally activated a neuron. It has no direct information about a different input that may activate the same neuron after projection. Even exact satisfaction of every constraint would therefore leave room for interference elsewhere. Observing three Challenge losses is consistent with this limitation. We did not isolate the contribution of projection to those losses by evaluating every candidate on Challenge.

The paired comparison also clarifies which kinds of generalisation we can claim. A small wording change may preserve many token sequences in the question and all tokens in an option. A correction can then persist through overlap in those sequences. A correction could also reflect a response to the meaning of the question. Our paired counts establish that an edit affected an answer across two forms. They do not distinguish the two explanations. The restricted response to additional paraphrases warrants particular caution about a semantic interpretation.

This distinction extends the separation of efficacy, generalisation and specificity in Meng et al. (2023). For a multiple choice task, the unedited answer can itself change when the wording changes. Tracking that answer makes the number of opportunities for correction visible. The 75 successes under revised wording alone and the 64 failures introduced by the wording change illustrate why one baseline per source question is insufficient.

## Limitations

We studied a single checkpoint and one family of added neurons. The fitted questions supplied the answer keys. The result measures the capacity to store and recover those answers under particular scoring rules. It cannot estimate performance on unseen science questions from the fitted score.

The projection was an adaptive response to the first search. The nearby questions influenced the resulting weights, and 500 revisions determined which complete fit we selected. The additional paraphrases came from a small consecutive sample. They received no independent review for equivalence. None of these samples supports an estimate across all possible ways to ask each question.

We counted transitions between correct and incorrect answers. A change from one wrong option to another leaves both counts unchanged. The rollback comparison covers scored prefixes of the fitted questions. It does not establish that the edited model preserves unrestricted text generation, or that other tasks would meet the same retention requirement.

## Conclusion

The edit fitted all 2,376 answers with a final newline and preserved all successes used for selection. It corrected 20.7% of paired errors under revised wording and lost three correct answers on other science questions. An evaluation of benchmark editing should report fitted accuracy, corrections on paired errors and losses outside selection separately.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q. G., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge*. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., & Bau, D. (2023). *Mass-editing memory in a transformer*. International Conference on Learning Representations. [arXiv:2210.07229](https://arxiv.org/abs/2210.07229).
- Paperno, D., Kruszewski, G., Lazaridou, A., Pham, Q. N., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., & Fernández, R. (2016). *The LAMBADA dataset: Word prediction requiring a broad discourse context*. In Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (pp. 1525–1534). [arXiv:1606.06031](https://arxiv.org/abs/1606.06031).
- Yang, W., Sun, F., Tan, J., Ma, X., Cao, Q., Yin, D., Shen, H., & Cheng, X. (2025). *The mirage of model editing: Revisiting evaluation in the wild*. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics. [arXiv:2502.11177](https://arxiv.org/abs/2502.11177).

## Appendices

### Reproduce

The [archived records](results.jsonl) contain the initial search, the projected search and the paired evaluation, in that order. They reproduce the JSON objects from the [trial](https://github.com/8W9aG/openinterpretability/tree/ffae47c52e070ae194524688f460af998c207c81/scripts/arc_anneal/priority_run). The [first search](https://github.com/8W9aG/openinterpretability/commit/0a3a36979) preceded the [frozen selection](https://github.com/8W9aG/openinterpretability/commit/5580e26ae). We used seeds 162630, 162631 and 162632 from the [saved weights](../arc-annealing/guard.safetensors).

We used [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42) in float32 on Apple MPS. The [ARC card](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md) cites Clark et al. (2018). Its metadata lists CC BY-SA 4.0. Its licensing section requests more information. The revised questions adapt ARC stems from the Allen Institute for AI. The [LAMBADA OpenAI card](https://huggingface.co/datasets/EleutherAI/lambada_openai/blob/900124bf3b8235c6daf21033af9948b3f07346c4/README.md) lists MIT in its metadata and Modified MIT in the text. It cites the LAMBADA dataset.

Run the following commands from the repository root in the project environment. Use a fresh directory so the two searches share only states computed for this run.

```bash
export work=$(mktemp -d)
url=https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453
curl -fLsS "$url/ARC-Challenge/test-00000-of-00001.parquet" -o "$work/test.parquet"
python - <<'PY'
import os
from pathlib import Path
from openinterpretability.cli import _load_runner
from scripts.arc_anneal.data import MODEL
from scripts.arc_anneal.priority import select
from scripts.arc_anneal.priority_eval import validate

folder = Path(os.environ["work"])
runner = _load_runner(MODEL, "mps", "float32")
runner.model.eval().requires_grad_(False)
select(runner, folder)
(folder / "selection.json").rename(folder / "initial.json")
select(runner, folder, project=True)
validate(runner, folder)
PY
```

### Reconstruct Table 2

The first 500 questions in the stored order supplied the development revisions. Each remaining bit pairs with the revised question at the same offset. The code prints the number of questions and correct edited responses in each row.

```python
from pathlib import Path
import json

records = Path("papers/arc-retention/results.jsonl").read_text().splitlines()
data = json.loads(records[2])["evaluation"]
word = data["word"]
rows = list(zip(data["target"]["before"][500:], word["before"], word["after"], strict=True))
for a, b in ("11", "10", "01", "00"):
    hits = [int(z) for x, y, z in rows if (x, y) == (a, b)]
    print(a, b, len(hits), sum(hits))
```

### Tools

OpenAI GPT-6 in Codex implemented and ran the trial, wrote the additional paraphrases and drafted the paper. Separate Codex agents checked citation coverage and terminology. The scoring code used the answer keys. No language model graded responses.
