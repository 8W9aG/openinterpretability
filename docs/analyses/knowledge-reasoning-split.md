# Does the knowledge/reasoning split choose the right test and fix?

Run on 2026-12-24 for experiment 4 of issue #5240, with `scripts/knowledge_reasoning_split.py`. The rows are in `knowledge-reasoning-split.jsonl`, and the first row is the metadata. The paper `papers/explanation-guided-fixes/` reports the result.

**Answer.** No, on this family. The split's tests label 0.18 of the held-out failures as knowledge, 0.61 as reasoning and 0.21 as both. But the labels do not predict which fix works. The fact edit (MEMIT) fixes the knowledge prompts least, not most. In the held-out originals it fixes 0.52 of them, 0.60 of the reasoning prompts and 0.69 of the both prompts. The copy-head fix fixes the knowledge prompts best (0.96). So the fix that the type chooses fixes 0.859 of the held-out failures. The stacked fix with no type fixes 0.979 (difference −0.120, 95% interval −0.144 to −0.099). The typed fix is also below the null that shuffles the types (2.5th percentile), on every test set but the lone clauses. The type also does not choose the test. The fact edit scores 0.19 to 0.26 higher on uses of the fitted fact than on new instances. But it does so on every type, not only on knowledge.

## Method

- **Model and data.** Pythia-70m in float32, on the CPU. The copy family of #5232 (`copy-family.jsonl`) and its 13 other wordings (`copy-family-wordings.jsonl`, #13180).
- **The question.** #5238 §4 types each failure before it is fixed. A knowledge failure is one where the model does not have the fact. A reasoning failure is one where the model has the fact, and a route outvotes it. The type chooses the fix: a fact edit or a procedure fix. It also chooses the generalisation test: new uses of the fact, or new instances of the procedure. We asked whether the type makes these choices better than no type.
- **The tests of the type.** Each prompt gets the three tests of #5238 §4, on the base model, and `classify_family` gives the type of the one prompt:
  - **fact asked directly:** the lone second clause, as `A <Y> has <m>` and `The <Y> has <m>`. It passes when the right unit is the top token in one of the two forms.
  - **enrichment at the subject:** the test reads the output of each MLP at the subject's last token of `A <Y> has <m>`, through the final norm and the unembedding. It passes when one output ranks the right unit in the top 1% of the vocabulary (503 tokens).
  - **logit lens at the answer position:** the right unit is in the top 5 after some block, the last block included.
  - A prompt is **knowledge** when the fact is neither given directly nor enriched, and the lens does not find it. It is **both** when the fact test fails (direct or enriched) and the lens finds it. Otherwise it is **reasoning**. With all three tests, no prompt is unclassified. The first two tests read the subject's fact, so they are the same for every prompt of one subject. The lens reads each prompt.
- **Fixes.** The stored patches of the copy family, each fitted on its 155 train prompts (fold 0, μ = 1), whatever their type:
  - **F**, MEMIT at the layer-4 MLP (`1683645ce2b3`): the fact edit.
  - **A**, LoRA at the copy heads in layers 3 and 4 (`a761c2778439`): the procedure fix.
  - **S**, MEMIT and LoRA at the early heads (`2b3d2b4ce124`): both, and the fix that the planner chose.
  - **C**, LoRA at every MLP (`63c3aa9c885f`): a fix with no type.
- **The typed fix.** A rule fixed before the run: knowledge → F, reasoning → A, both → S. Each prompt gets the arm of its type. The type tests can run on any prompt, so the typed fix is a key that reads them. There is no selection on the test sets.
- **The untyped fixes and the null.** Each arm on every prompt. The null shuffles the types among the prompts of each test set, which keeps the counts of each type, 200 times.
- **Test sets.** Each set keeps only the prompts that the base model gets wrong.
  - **Uses of the fitted fact**, the test of a knowledge failure: the 1,814 wrong copies of the train facts in the 13 other wordings. Also the 44 lone second clauses of the train facts that the base model gets wrong, of 62 (two forms for each of 31 subjects).
  - **New instances** (the test of a reasoning failure): the 700 held-out wrong copies in the original wording. Also the 9,214 wrong copies of the other facts in the 13 other wordings.
  - **Interference:** the 1,339 right copies whose facts are not in the retain set, in all 14 wordings. A right copy is broken when the fix loses its right answer. A right copy gets the arm of its own type in the typed fix.
- **Statistics.** 95% intervals from 1,000 bootstrap resamples of the prompts. A difference between two fixes uses a paired bootstrap on the same prompts.
- **The patches took.** F, S and C fix 0.604, 0.979 and 0.977 of the held-out originals, the shares of experiment 9 (`fix-robustness.md`).

## Results

**Table 1.** The base model's tests, and the type of each test set's prompts.

| Set | Prompts | Knowledge | Reasoning | Both |
| --- | --- | --- | --- | --- |
| train facts, 13 other wordings | 1,814 | 387 (0.21) | 1,137 (0.63) | 290 (0.16) |
| train facts, lone clauses | 44 | 12 | 16 | 16 |
| new facts, original wording | 700 | 124 (0.18) | 430 (0.61) | 146 (0.21) |
| new facts, 13 other wordings | 9,214 | 1,894 (0.21) | 5,732 (0.62) | 1,588 (0.17) |
| right copies (interference) | 1,339 | 0 | 481 (0.36) | 858 (0.64) |

Of the 40 second subjects, 18 give their unit when asked directly, and 23 are enriched at some MLP. No right copy is knowledge, because a right copy's answer is its top token, so the lens finds it.

**Table 2.** The share of wrong copies fixed, by arm and type (95% interval). *Typed* takes F, A or S by the prompt's type.

| Set | Type | F (fact edit) | A (copy heads) | S (stack) | C (every MLP) | Typed |
| --- | --- | --- | --- | --- | --- | --- |
| new facts, original wording | knowledge | 0.516 (0.419–0.597) | 0.960 (0.927–0.992) | 0.976 (0.952–1.000) | 0.984 (0.960–1.000) | 0.516 |
| | reasoning | 0.600 (0.556–0.644) | 0.919 (0.891–0.944) | 0.981 (0.967–0.993) | 0.981 (0.967–0.993) | 0.919 |
| | both | 0.692 (0.610–0.767) | 0.877 (0.822–0.925) | 0.973 (0.945–0.993) | 0.959 (0.925–0.986) | 0.973 |
| | all | 0.604 (0.567–0.639) | 0.917 (0.896–0.937) | 0.979 (0.969–0.989) | 0.977 (0.966–0.987) | 0.859 (0.831–0.883) |
| new facts, 13 other wordings | knowledge | 0.316 (0.295–0.337) | 0.874 (0.859–0.889) | 0.887 (0.872–0.902) | 0.957 (0.948–0.966) | 0.316 |
| | reasoning | 0.358 (0.347–0.370) | 0.827 (0.817–0.837) | 0.879 (0.870–0.888) | 0.929 (0.922–0.935) | 0.827 |
| | both | 0.515 (0.489–0.539) | 0.668 (0.644–0.690) | 0.850 (0.832–0.867) | 0.819 (0.800–0.838) | 0.850 |
| | all | 0.377 (0.367–0.386) | 0.810 (0.802–0.818) | 0.876 (0.869–0.882) | 0.916 (0.910–0.921) | 0.726 (0.717–0.735) |
| train facts, 13 other wordings | knowledge | 0.382 (0.331–0.432) | 0.925 (0.899–0.948) | 0.941 (0.915–0.964) | 0.985 (0.972–0.995) | 0.382 |
| | reasoning | 0.557 (0.527–0.585) | 0.964 (0.953–0.974) | 0.975 (0.964–0.983) | 0.994 (0.989–0.998) | 0.964 |
| | both | 0.786 (0.735–0.831) | 0.976 (0.955–0.990) | 0.993 (0.983–1.000) | 1.000 (1.000–1.000) | 0.993 |
| | all | 0.556 (0.533–0.580) | 0.958 (0.948–0.966) | 0.970 (0.962–0.977) | 0.993 (0.989–0.997) | 0.845 (0.827–0.862) |
| train facts, lone clauses | all | 0.864 (0.750–0.955) | 0.796 (0.682–0.909) | 1.000 (1.000–1.000) | 0.909 (0.818–0.977) | 0.841 (0.727–0.932) |
| right copies broken | all | 0.001 (0.000–0.004) | 0.050 (0.039–0.061) | 0.008 (0.004–0.013) | 0.019 (0.011–0.026) | 0.034 (0.025–0.044) |

**Table 3.** The typed fix against each untyped arm (paired difference, 95% interval) and against the shuffled-type null.

| Set | Typed − F | Typed − A | Typed − S | Typed − C | Shuffled null (95% range) | Typed's percentile |
| --- | --- | --- | --- | --- | --- | --- |
| new facts, original wording | 0.254 (0.223 to 0.287) | −0.059 (−0.081 to −0.036) | −0.120 (−0.144 to −0.099) | −0.119 (−0.143 to −0.096) | 0.874 (0.860–0.889) | 0.025 |
| new facts, 13 other wordings | 0.350 (0.340 to 0.360) | −0.084 (−0.091 to −0.076) | −0.150 (−0.158 to −0.141) | −0.190 (−0.198 to −0.181) | 0.732 (0.727–0.737) | 0.010 |
| train facts, 13 other wordings | 0.288 (0.267 to 0.310) | −0.113 (−0.130 to −0.097) | −0.126 (−0.143 to −0.108) | −0.148 (−0.167 to −0.131) | 0.874 (0.866–0.884) | 0.000 |
| train facts, lone clauses | −0.023 (−0.136 to 0.091) | 0.045 (−0.068 to 0.159) | −0.159 (−0.273 to −0.068) | −0.068 (−0.227 to 0.091) | 0.886 (0.818–0.955) | 0.195 |
| right copies broken | 0.033 (0.023 to 0.043) | −0.016 (−0.022 to −0.010) | 0.026 (0.018 to 0.036) | 0.016 (0.007 to 0.026) | 0.023 (0.018–0.028) | 1.000 |

**Table 4.** Each arm's score on the test that each type chooses. *Uses* is the mean share over the two sets of uses of the fitted fact, and *new* over the two sets of new instances. The typed test of a knowledge prompt is uses, and of the other types new.

| Arm | Knowledge: uses | Knowledge: new | Reasoning: uses | Reasoning: new | Both: uses | Both: new |
| --- | --- | --- | --- | --- | --- | --- |
| F (fact edit) | 0.608 | 0.416 | 0.685 | 0.479 | 0.862 | 0.603 |
| A (copy heads) | 0.879 | 0.917 | 0.826 | 0.873 | 0.925 | 0.772 |
| S (stack) | 0.970 | 0.931 | 0.987 | 0.930 | 0.997 | 0.911 |
| C (every MLP) | 0.992 | 0.970 | 0.903 | 0.955 | 0.969 | 0.889 |

- **The type does not choose the fix.** The fact edit should fix knowledge prompts best, and the copy-head fix reasoning prompts. Both go the other way. F fixes 0.52 of the knowledge prompts in the held-out originals, and 0.69 of the both prompts. A fixes 0.96 of the knowledge prompts and 0.92 of the reasoning prompts. In each of the three wrong-copy sets, the typed fix is below the median of the shuffled-type null, at the 0 to 2.5th percentile. So the types put each arm where it does worse than a random label would.
- **A failure that the tests call knowledge is not a missing fact.** 22 of the 40 subjects do not give their unit when asked directly, and 17 are not enriched. But in the two-clause prompt, a fix at the copy heads alone gives the right unit on 0.96 of the held-out knowledge prompts. The model has enough of the fact in context, and the copy outvotes it. The direct test reads the fact out of context, where the number alone (`A car has four`) is a weak cue.
- **The type does not choose the test.** On uses of the fitted fact, F scores 0.19 to 0.26 above its score on new instances, for every type (Table 4). This gap belongs to the fact edit, not to the type of the failure. The fact edit learns its fitted answers, as the paper's new-subjects test found. For A, S and C, the two tests differ by less than 0.06 for knowledge and reasoning. So the typed test and one pooled test give the same verdict.
- **No arm needs the type.** S and C fix 0.96 to 1.00 of every type in the original wording, and 0.82 to 1.00 in the other wordings. The best arm for each type, chosen on the test sets, is S or C on every set. This is not a nested choice, so it is a ceiling and not a result.
- **The typed fix breaks more.** It breaks 0.034 of the right copies, above every arm but A (0.050). It puts A on the 481 right copies that are reasoning prompts.

## What this means for #5240

Experiment 4 asks a question about the knowledge/reasoning split of #5238 §4. Does it choose a better generalisation test and a better fix than the same arms with no type? On the copy family it does neither. Its tests label a fifth of the failures as knowledge, but the fact edit does worst on them, and the procedure fix does best. A typed fix does worse than one with shuffled labels, and 0.12 worse than the stacked fix that the planner chose with no type. The split's two tests of the fact read it out of context. They can say that a fact is weak there, but not that the model lacks it in the prompt. So they do not tell a fact edit's failures from a procedure fix's.

## Limitations

- **One family, one mechanism.** Every prompt of the copy family fails by the same copy. A family whose failures differ in kind, for example the twelve-days family that #5238 §4 calls both, may give the split more to do.
- **Stored patches fitted on every type.** Each arm was fitted on the 155 train prompts, whatever their type. A fact edit fitted only on knowledge failures, or a procedure fix only on reasoning failures, could do better on its own type.
- **Fixed tests and thresholds.** The direct test uses two forms, the enrichment test 1% of the vocabulary, and the lens the top 5. We did not sweep them. The thresholds are those that #5238 §4 and #5015 name.
- **Types by prompt, not by family.** #5238 §4 types a family from its explanation. Here each prompt is typed by its own tests, which is the finest split. A family vote would put every prompt of this family in one type, and then the typed fix would equal one untyped arm.
- **No corpus measure for the typed fix.** The type tests read a subject and a number, which corpus text does not have, so the typed fix has no corpus KL. The arms' corpus KL is in the paper's Table 1.
