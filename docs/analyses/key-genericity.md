# Does a more generic key generalise better at equal interference?

Run on 2026-12-23 for experiment 5 of issue #5240, with `scripts/key_genericity.py`. The rows are in `key-genericity.jsonl`, and the first row is the metadata. The paper `papers/explanation-guided-fixes/` reports the result.

**Answer.** Yes for the fact key, and no for the mechanism key. Take 1,814 wrong copies of the fitted facts in 13 new wordings. In front of the same corrector, a key on the fitted facts lets it fix 0.605 of them. The exact-text key and the template key fix none of them. The fact key breaks no right copy in any wording. It fixes 0.193 to 0.251 more than the linear probe on each test set. The key on the copy mechanism fixes 0.03 to 0.09, so it is the least general of the keys that open.

## Method

- **Model and data.** Pythia-70m in float32, on the CPU. The copy family of #5232 (`copy-family.jsonl`) and its 13 other wordings (`copy-family-wordings.jsonl`, #13180).
- **One corrector.** Experiment 6's corrector (`mechanism-gate-fix.md`): a residual MLP block after the last block. It was fitted on the 155 train prompts in the original wording, with the gate held open. The settings are λ = 0.1, μ = 1 and 200 steps. The corrector changes only the logits at the position where it acts. So a key in front of it gives the base logits where it is shut. Where it opens, it gives the fixed logits, with no new fit.
- **Keys.**
  - **exact:** the prompt is one of the 155 train prompts.
  - **template:** the prompt has the original wording's form, `A <X> has <n> <unit> and a <Y> has <m>`.
  - **fact:** the second subject is in the table of the train facts (40 subjects, each with one unit). Also, the first clause's unit is not that subject's unit. The subjects and the units come from the prompt's row, not from the model.
  - **mechanism:** experiment 6's logistic gate on the copy heads' attention to the first clause's unit and the subject cosine after layer 2. The positions come from the prompt's character offsets, so the gate reads every wording. On the original wording, its features are the same as those of `copy_gate.measure`.
  - **probe:** arm I's linear probe on the last block's output.
  - **open:** no key.
- **Test sets.**
  - **heldout:** the 700 held-out wrong copies in the original wording. Their fact pairs are new, and 656 of their second subjects are in the fact table.
  - **train_facts_reworded:** the 1,814 wrong copies of the train fact pairs in the 13 other wordings. This is the direct test of a key's genericity: the same facts in new text.
  - **new_facts_reworded:** the 9,214 wrong copies of the other fact pairs in the 13 other wordings.
  - Interference: the 1,339 right copies off the retain pairs (97 in the original wording), and 18,000 corpus tokens. A right copy is broken when the key opens and the corrector removes the right unit.
- **Corpus reading.** The exact and template keys read the text up to each token. The fact key opens when a subject from its table is in the last 10 words. Corpus text has no first clause's unit, so this is an upper bound on its false opens. The mechanism key needs the template's subjects and unit, so it has no corpus reading.
- Intervals come from 1,000 bootstrap resamples. The difference between two keys uses a paired bootstrap on the same prompts.

## Results

**Table 1.** Each key in front of the same corrector: the share of wrong copies fixed (95% interval), and its interference.

| Key | New facts, original wording (700) | Fitted facts, new wordings (1,814) | New facts, new wordings (9,214) | Right copies broken, original | Right copies broken, new wordings | Corpus tokens open | Corpus KL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no key | 0.610 (0.573–0.644) | 0.605 (0.583–0.625) | 0.473 (0.463–0.484) | 0.237 | 0.211 | 1.000 | 0.0781 |
| exact text | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0000 |
| template | 0.610 (0.573–0.644) | 0.000 | 0.000 | 0.237 | 0.000 | 0.000 | 0.0000 |
| fact | 0.583 (0.546–0.619) | 0.605 (0.583–0.625) | 0.454 (0.444–0.465) | 0.000 | 0.000 | 0.007 | 0.0009 |
| mechanism | 0.086 (0.066–0.107) | 0.034 (0.025–0.042) | 0.034 (0.030–0.037) | 0.000 | 0.007 | no reading | no reading |
| linear probe | 0.390 (0.353–0.426) | 0.353 (0.331–0.374) | 0.227 (0.218–0.235) | 0.000 | 0.011 | 0.000 | 0.0000 |

**Table 2.** Paired differences of the share fixed, with 95% intervals.

| Difference | New facts, original wording | Fitted facts, new wordings | New facts, new wordings |
| --- | --- | --- | --- |
| fact − template | −0.027 (−0.040 to −0.016) | 0.605 (0.583 to 0.625) | 0.454 (0.444 to 0.465) |
| fact − exact | 0.583 (0.546 to 0.619) | 0.605 (0.583 to 0.625) | 0.454 (0.444 to 0.465) |
| mechanism − template | −0.524 (−0.560 to −0.484) | 0.034 (0.025 to 0.042) | 0.034 (0.030 to 0.037) |
| fact − linear probe | 0.193 (0.163 to 0.223) | 0.251 (0.231 to 0.272) | 0.227 (0.218 to 0.236) |

- **The exact-text key does not generalise.** No test prompt is a train prompt, so it never opens. It has no interference, and no fixes.
- **The template key generalises only inside its wording.** It opens on every prompt in the original wording, so it fixes as much as no key there (0.610). But it also opens on every right copy in that wording, and lets the corrector break 0.237 of them. In the 13 other wordings it never opens.
- **The fact key generalises across wordings with no right copy broken.** It keeps all the corrector's fixes on the fitted facts in new wordings (0.605). On new facts it opens where the second subject is in its table. That is 0.937 of the original wording's held-out prompts, and 0.888 in the other wordings. In the original wording it loses 0.027 against the template key. The loss is on the 44 held-out prompts whose subject is new. It breaks no right copy, because a right copy's first unit is its second subject's unit.
- **The mechanism key is the least general key that opens.** It opens on 6% of the fitted facts in new wordings, and fixes 0.034.
- **At equal interference, the fact key beats the learned probe.** Both break almost no right copies. The fact key fixes 0.19 to 0.25 more on each set. On the corpus, the fact key's upper bound opens on 0.7% of tokens, at a KL of 0.0009, and the probe opens on none.

## What this means for #5240

Experiment 5 asks whether a more generic key generalises better at equal interference. Here it does. The fact key is as general as the corrector on the facts it has, in every wording. It breaks no right copy, and the template key breaks 0.237 of them in the original wording. The explanation helps through what it says the error is: a known fact outvoted by a copy. The key that reads that fact generalises. The key that reads the copy mechanism does not, because the copy heads act on right copies too (experiment 6).

## Limitations

- The fact key reads the subjects and the units from each prompt's row. A deployed key would need a parser or a probe to read them from text. The comparison with the probe is therefore with a key that is given its parse.
- The fact key can only open on subjects that the fit saw. On 44 held-out prompts with a new subject it stays shut. A fact key cannot generalise to new facts. That needs a fix that learns the relation, which the fixed patch did not (the paper's section on the unit of a subject, #13748).
- One corrector, fitted on the original wording only, with one seed. So a key that opens in a new wording can fix only what the corrector carries over (0.605 and 0.473 with no key).
- The corpus reading of the fact key is an upper bound, and the mechanism key has none.
