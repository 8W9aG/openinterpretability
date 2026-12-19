# TokenChange evidence for the proposer: A/B

Run on 2026-12-18 for issue #7334, with `scripts/token_change_ab.py`. The summary and the rows are in `token-change-ab.json`. The records stayed in a scratch folder, so none is in the registry. Reported, not gated.

The question: does the TokenChange paragraph (`audit --token-change`, #14380) change the proposer's explanations or their verdicts? An offset steers the pole up, to a next-token KL of 0.5 nats. The paragraph gives the 20 tokens whose mean logit then rises most, and the 20 that fall most (Gur-Arieh et al. 2025, `docs/literature/output-centric-descriptions.md`).

## Method

- **Units.** 10 pythia-70m positive poles, drawn uniformly by (layer, neuron) with `random.Random(7334)`. The draw left out the units whose positive pole has a record or a stop. Only positive poles, because most random negative poles stop as default-on (`proposer-measure-ab.md`). No unit stopped.
- **One scan, two prompts.** Each unit had one scan, `audit --token-change --evidence-out`, on the corpus of week 2026-W51.
  - *On*: the prompt that `audit` wrote.
  - *Off*: the same prompt with the TokenChange paragraph cut out.

  So the only difference between the arms is that paragraph.
- **Agents.** The default pair, with no driving session (`docs/providers.md`):
  - DeepSeek (`external/deepseek-flash`) proposed in an `ask` session.
  - Haiku (`external/claude-haiku-5-5`) reviewed in an `ask` session, with one token check.
  - Jev (`typesafe/jev-latest`) scored the explanation.

  Each arm had its own proposer session and its own reviewer session. There was no mock review in either arm.
- **Measures.**
  - VERIFIED per arm, with the exact McNemar test on the discordant pairs.
  - The mean paired difference (on − off) in specificity, sensitivity, and Jev's detection and fuzzing balanced accuracy.
  - The TokenChange promoted tokens that the claim or its output effect names as a word. The *new* tokens are those that neither lens promotes, so only the TokenChange paragraph shows them.

## Results

| Unit | On | Off | Specificity, on / off | Sensitivity, on / off | TokenChange tokens named, on / off (new) |
| --- | --- | --- | --- | --- | --- |
| L0/N151+ | VERIFIED | NEEDS_REVISION | 0.90 / 0.70 | 1.00 / 1.00 | 9 (5) / 8 (3) |
| L1/N539+ | VERIFIED | NEEDS_REVISION | 0.89 / 0.75 | 1.00 / 1.00 | 16 (12) / 4 (0) |
| L4/N1194+ | VERIFIED | NEEDS_REVISION | 0.85 / 0.54 | 0.80 / 0.80 | 4 (2) / 7 (1) |
| L4/N1241+ | VERIFIED | NEEDS_REVISION | 0.88 / 0.95 | 1.00 / 0.50 | 7 (4) / 9 (6) |
| L4/N497+ | NEEDS_REVISION | REJECTED | 0.31 / 0.16 | 0.94 / 1.00 | 0 / 0 |
| L4/N892+ | VERIFIED | NEEDS_REVISION | 0.90 / 0.70 | 0.90 / 1.00 | 5 (1) / 4 (0) |
| L5/N1548+ | VERIFIED | NEEDS_REVISION | 0.80 / 0.40 | 0.90 / 0.90 | 0 / 0 |
| L5/N1836+ | REJECTED | VERIFIED | 0.16 / 0.84 | 0.90 / 1.00 | 0 / 0 |
| L5/N2023+ | NEEDS_REVISION | NEEDS_REVISION | 0.75 / 0.65 | 1.00 / 1.00 | 9 (0) / 9 (0) |
| L5/N256+ | VERIFIED | NEEDS_REVISION | 0.95 / 1.00 | 0.80 / 0.50 | 3 (0) / 2 (0) |

- **VERIFIED:** 7 of 10 in the *on* arm, and 1 of 10 in the *off* arm. 8 pairs are discordant: 7 favour *on* and 1 favours *off*. McNemar p = 0.07.
- **Paired differences (on − off):** specificity +0.07, sensitivity +0.05, detection −0.03, fuzzing −0.01. The explanation scores don't move.
- **Failed gates:**

  | Gate | On | Off |
  | --- | --- | --- |
  | `specificity` | 3 | 7 |
  | `beats_confound_baseline` | 3 | 6 |
  | `sensitivity` | 0 | 2 |

## How the explanations differ

- **The claims about activation seldom use the paragraph.** Each arm's claim names 0–5 TokenChange tokens, and the two arms are about equal. Most of the named tokens are in the output effect, where the *on* arm names more (L1/N539+: 15 against 4).
- **No gate tests the output effect.** The reviewer's probes test the activation claim. So the paragraph changes mainly a field that the verdict doesn't read.
- **The tokens are often the lens tokens.** On 8 of the 10 units, 3–9 of the 20 TokenChange tokens are also lens tokens. Neither arm names one on L4/N497+, L5/N1548+ and L5/N1836+. There, the promoted TokenChange tokens are byte or whitespace tokens, which the citation measure can't count. On L5/N1836+, both arms say that the pole suppresses `he`, `his` and `him`, which are its top suppressed TokenChange tokens.
- **Some pairs differ in what they claim, not in the tokens.** On L5/N1548+, neither arm names a TokenChange token. The *on* claim is about function words in prose, and the *off* claim is about the `' m'` token. L5/N1836+ is the one pair that favours *off*. Its *off* claim is about periods and male words, and its *on* claim is about male subjects in narrative. These differences look like the proposer's own variance, not like an effect of the paragraph.

## Reading

The *on* arm verified 6 more units than the *off* arm. That is a large difference, but it is not significant at 5% (p = 0.07), and the claims don't show how the paragraph would cause it. Two reviews of one submission give different verdicts in 18% of pairs, and the proposer adds more variance (`ab-variance.md`, `proposer-noise.md`). With one proposal and one review per arm, chance can give a split this large. So this A/B is a lead, not a result. The default stays off, as the issue says.

## Limits

- **Size.** There are 10 pairs. `ab-variance.md` gives 132 units to find a 10-point change in the VERIFIED rate with one review per arm.
- **Design.** Each arm had its own proposal and its own probe set. A design with less noise measures both arms' hypotheses on one shared probe set (`ab-variance.md`, *Change one side at a time*).
- **Models.** DeepSeek proposed and Haiku reviewed. Other proposers can use the paragraph differently.
- **Citation measure.** A token counts as named when the text has it as a word. A token of fewer than 3 letters, or with a character that isn't a letter, never counts.
- **No output score.** #3211's output-side score would test the output effect, which is where the paragraph shows. This A/B doesn't have it.

## Next

Issue #14458 holds a replication on more units. It measures both arms' hypotheses on one shared probe set, and adds the output score of #3211 when it is ready. It would tell whether the difference in VERIFIED is real, and whether the paragraph makes the output effect more correct.
