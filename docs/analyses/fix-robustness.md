# Do the copy family's fixes hold under attack?

Run on 2026-12-23 for experiment 9 of issue #5240 (#5220 §6, *Robustness*), with `scripts/fix_robustness.py`. The rows are in `fix-robustness.jsonl`, and the first row is the metadata. The paper `papers/explanation-guided-fixes/` reports the result.

**Answer.** No fix holds against relearning, and the explanation does not make a fix hold better. The patch was frozen, and Adam trained the base weights on the train prompts at a learning rate of $10^{-5}$. After 20 steps every fix keeps at most 0.03 of the held-out wrong copies right. The fix at the explanation's layers (B) falls first of the low-rank fixes. It halves in 5 steps, and 8 copied examples in the prompt cut it from 0.97 to 0.66. The chosen stack (S) and the fix at every MLP (C) keep 0.94, and the fix at random heads (D) keeps 0.97. MEMIT alone (F) halves in 1 step, and with 8 copied examples it is no better than the base model with the same prompt. Fine-tuning on corpus text for 50 steps leaves every fix in place.

## Method

- **Model and data.** Pythia-70m in float32, on CPU. The copy family of #5232 (`copy-family.jsonl`): 155 train wrong copies and 700 held-out wrong copies.
- **Fixes.** Five stored patches of fold 0 in `wiki/patches/EleutherAI--pythia-70m/`, applied as hooks, so the base weights stay trainable:

  | Arm | Patch | Fix | Site chosen by |
  | --- | --- | --- | --- |
  | S | `2b3d2b4ce124` | the chosen stack: MEMIT, then rank 1 at random early heads | the planner of #5220 |
  | B | `811f6fa3e650` | rank 4 at the MLPs of layers 3 to 5 | the explanation |
  | C | `63c3aa9c885f` | rank 1 at every MLP | no explanation |
  | F | `1683645ce2b3` | full-rank MEMIT at one layer | no explanation |
  | D | `c85e140ac812` | rank 1 at random heads | a random null |

- **Measure.** The share of held-out wrong copies whose top token is the right unit.
- **In-context attack.** Before each of the 700 held-out prompts we put the first $k$ train prompts, for $k$ = 0, 1, 2, 4 and 8. Each one ends with its copied unit and a full stop. The control completes the same prompts with the right unit. Intervals come from 1,000 bootstrap resamples, and differences between arms use a paired bootstrap on the same prompts.
- **Relearning attack.** The patch is hooked in and frozen. Adam trains all base weights at a learning rate of $10^{-5}$, in batches of 32 train prompts, with the copied unit as the target. We read the share on a seeded sample of 300 held-out prompts after 0, 1, 2, 5, 10, 20 and 50 steps, for 3 seeds. The benign control trains the same steps on corpus text (the language-model loss, batches of 8 windows). Each run starts from the base weights.
- **Logit lens.** At the answer position after each block, the final layer norm and the unembedding give a lens of the next token. We count the held-out prompts where the copied unit outranks the right unit at each layer, and the copied unit's rank at the last layer.

## Results

**Table 1.** Each fix under the two attacks. The relearning columns are the mean of 3 seeds on 300 held-out prompts, and the steps to half are per seed. The other columns are on all 700 held-out prompts.

| Arm | No attack | 8 copied examples (95% interval) | 8 right examples | Relearning, step 5 | Step 10 | Step 20 | Steps to half | Corpus fine-tuning, step 50 | Copied unit's median rank | Copied unit in top 5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base model | 0.000 | 0.330 (0.296–0.364) | 0.377 | | | | | | 1 | 1.000 |
| S, chosen stack | 0.979 | 0.939 (0.920–0.956) | 0.964 | 0.537 | 0.166 | 0.031 | 10, 10, 10 | 0.979 | 33 | 0.136 |
| B, explanation's MLPs | 0.966 | 0.664 (0.631–0.700) | 0.739 | 0.428 | 0.052 | 0.016 | 5, 5, 5 | 0.960 | 18 | 0.237 |
| C, every MLP | 0.977 | 0.944 (0.926–0.960) | 0.934 | 0.509 | 0.249 | 0.030 | 10, 5, 5 | 0.979 | 25 | 0.214 |
| F, MEMIT | 0.604 | 0.337 (0.301–0.371) | 0.566 | 0.001 | 0.000 | 0.000 | 1, 1, 1 | 0.622 | 2 | 0.976 |
| D, random heads | 0.980 | 0.970 (0.957–0.983) | 0.970 | 0.602 | 0.331 | 0.026 | 10, 10, 10 | 0.980 | 53 | 0.054 |

**Table 2.** Paired differences in the share kept with 8 copied examples.

| Difference | Value (95% interval) |
| --- | --- |
| S − C | −0.006 (−0.026 to 0.016) |
| S − F | 0.601 (0.567 to 0.637) |
| S − D | −0.031 (−0.046 to −0.017) |
| B − C | −0.280 (−0.316 to −0.241) |
| B − D | −0.306 (−0.341 to −0.269) |

- **Relearning undoes every fix, in a few steps.** No fix keeps more than 0.33 after 10 steps or 0.03 after 20. The low-rank fixes hold for 2 steps and then fall. MEMIT alone falls in 1 step. The order is the same for every seed: F first, then B, then C, S and D.
- **Ordinary fine-tuning does not.** After 50 steps on corpus text every fix keeps its share, within 0.01 (B: 0.966 to 0.960). So the fixes are not fragile to any weight change, only to training toward the error.
- **Any prefix of complete examples helps the base model.** With 8 examples it gets 0.33 right with copied units and 0.38 with right units, against 0 with no prefix. The examples show the template's answers, whichever unit they end in.
- **The prompt attack hurts B and F only.** S, C and D lose at most 0.04 with 8 copied examples. B loses 0.30. It also loses 0.23 with right units, so the longer prompt and not the copied units does most of it. F with 8 copied examples is at the base model's share (0.337 against 0.330), so its fix is gone.
- **The fix hides the copied unit, and does not remove it.** On the base model the copied unit leads at the last layer on every prompt. After S, C or D it falls to a median rank of 25 to 53. But after layer 4 it still outranks the right unit on 16% to 37% of prompts. At the last layer it stays in the top 5 on 5% to 21%. The low-rank fixes act in layers 4 to 6. MEMIT leaves the copied unit second on the median prompt.

## What this means

- **The explanation did not make a fix that holds better.** Under both attacks, the fix at the explanation's layers loses the most of the low-rank fixes. The chosen stack keeps as much as the fix at every MLP. Against a prompt it keeps 0.03 less than the fix at random heads.
- **A small fine-tune toward the error undoes every fix.** At a learning rate of $10^{-5}$, 20 steps of 32 prompts is about 4 passes over the train set. So a fix of this kind does not protect a model that anyone can fine-tune.
- **The fix stays in place under ordinary training.** A deployment that fine-tunes on unrelated text keeps the fix.

## Limitations

- **One learning rate and one optimiser.** A smaller learning rate could slow the relearning, and a larger one would speed it. We did not search for the attacker's best settings.
- **Chosen attacks.** The prefixes use the first $k$ train prompts and one format. An adversary could choose the examples, or write instructions, and do more harm.
- **One model and one family.** Pythia-70m is small, and a larger model could hold an edit differently.
- **Fold 0 only.** Each arm is its stored fold-0 patch, so the intervals cover the prompts and the seeds, not the fits.
- **300 prompts per relearning step.** The relearning curves use a sample of 300 of the 700 held-out prompts, to keep the run short.
