# Audits of Qwen2.5-0.5B transcoder latents that read VERIFIED poles: layers 6 to 12

Run on 2026-12-24 and 2026-12-25 for issue #15467 (group 3 of 5 of #8580), with `scripts/latent_audits.py`. The rows are in `latent-audits-qwen-layers-6-12.jsonl`, one per latent. Reported, not gated.

The questions are those of `latent-audits-qwen-layers-1-4.md`. Does each latent hold up when it is audited with its own explanation? Is that explanation the pole's, or a wider one? Which other neurons does the latent read?

## Method

- **Latents.** The audit covers the 6 latents of layers 6, 7 and 12 that the listing keeps. L6 F12351, L7 F3494 and L12 F2921 agree with the probes of their pole. The other 3 disagree.
- **Audit.** `open-interpretability audit --dictionary qwen2.5-0.5b-transcoders` on CPU, with a 512-token window and the corpus of the other groups. The proposer was `claude-opus-5-6`, the reviewer `claude-sonnet-5-6` and the judges `claude-haiku-5-5`, all as Claude Code subagents. Each record is in `wiki/experiments/Qwen--Qwen2.5-0.5B/L<layer>/qwen2.5-0.5b-transcoders/F<latent>/`.
- **Mock review.** Each hypothesis had a mock review by `claude-haiku-5-5` first. L6 F12528, L7 F3494 and L7 F12688 passed the first round. L6 F12940 and L12 F2921 failed it, and passed the second round after a revision. L6 F12351 failed both rounds. It was revised once more, and then it went to the real review.
- **Protocol.** These records use protocol 0.13, as layer 5 does. The groups of layers 1 to 4 and 20 to 22 used 0.12, whose lookahead gate could not fail a retrospective claim (#15528). So the verdicts of those groups don't compare directly.
- **Other poles.** `neuron_mixes.batched` fits each latent with the best 1, 2 and 3 poles of its layer.

## Result

All 6 latents are VERIFIED with their own explanation, and all 6 pass every gate. But two of the explanations say little about where the latent fires in ordinary text (L6 F12351 and L12 F2921).

| Latent | Fires on | Verdict | Quiet probes passed | Active probes passed |
|---|---|---|---|---|
| L6 F12351 | names of laws, treaties and court cases | VERIFIED | 19 of 20 | 10 of 10 |
| L6 F12528 | how something seems to an observer | VERIFIED | 17 of 20 | 8 of 10 |
| L6 F12940 | a place given as a location or a market | VERIFIED | 19 of 20 | 9 of 10 |
| L7 F3494 | the separator between listed items | VERIFIED | 19 of 20 | 8 of 10 |
| L7 F12688 | the connector that completes an announced pair | VERIFIED | 19 of 20 | 9 of 10 |
| L12 F2921 | the mark that closes an aside | VERIFIED | 18 of 20 | 9 of 10 |

### How well the explanations predict the latents

A judge reads the explanation and picks the held-out windows where the latent fires (detection), or the windows whose marked tokens are right (fuzzing). A score of 0.5 is chance. There were 4,000 held-out windows for each latent.

| Latent | Active windows | Detection | Fuzzing | Active windows found (detection) |
|---|---|---|---|---|
| L6 F12528 | 44 | 0.94 | 1.00 | 88% |
| L7 F12688 | 109 | 0.80 | 0.85 | 60% |
| L7 F3494 | 466 | 0.76 | 0.75 | 64% |
| L6 F12940 | 258 | 0.72 | 0.69 | 44% |
| L12 F2921 | 296 | 0.58 | 0.50 | 16% |
| L6 F12351 | 49 | 0.50 | 0.50 | 0% |

### A VERIFIED explanation that predicts nothing in ordinary text

L6 F12351 has the highest confidence of the group, 0.97, and the lowest prediction scores. The judge picked none of the 25 active windows that it saw.

A reading of those 25 windows shows why. In 14 of them, the latent peaks on the surname of a person in ordinary prose. Examples are "according to Patel" and "Simpson said". About 4 are about law or regulation. The explanation says that people's names in everyday text are inactive. So the explanation is wrong about the most common case in this corpus.

The peaks in those windows are at most half of the latent's maximum. The names of laws, treaties and cases are where the latent fires most. The reviewer's 20 quiet probes did not show the problem, because only one of them fired. The verdict stays as recorded. It supports the claim about legal names, and not the claim that other names are quiet.

### An explanation that became too narrow

L12 F2921 finds only 16% of its active windows. Of the 25 active windows that the judge saw, 10 peak at the end of a short bracket, such as "(MAC)" or "(born 1959)". Another 8 peak on a comma, often one that closes a phrase. The explanation calls both classes inactive.

The first draft of the explanation did claim the commas that close a long description. It failed the mock review on sensitivity, and the revision dropped them. The revised claim then passed the probes, but it covers less of what the latent does. The fuzzing judge was also strict. It rejected two brackets that fit the claim, because the marks covered the line break after them too.

## Is the explanation the pole's?

This is a reading of the two explanations side by side, not a measurement.

- **Wider than the pole (2 latents).**
  - L6 F12351 fires on named laws, treaties and cases, as N4021+ does. It adds numbered sections of a law, and the surname of a litigant.
  - L6 F12528 fires on the verbs of N2573-, such as "seem", "look" and "sound". It adds "smell", "taste", "turned out to be" and a horn that sounds.
- **Narrower than the pole (2 latents).**
  - L7 F3494 fires on the separators of a list, as N1756+ does. It leaves out unannounced pairs and lists of everyday nouns, which are weak for the pole.
  - L7 F12688 fires only on "and", "or", "nor", "but" and "to" after an opener such as "both" or "between". N1141+ also fires on "into" after a verb of change, and on pairs of numbers or arguments.
- **The same concept (1 latent).** L12 F2921 and N2305- both fire on the bracket, dash or line break that closes an aside.
- **A different concept (1 latent).** L6 F12940 and N66+ both fire on place names, but in different contexts. N66+ needs a formal construction, such as a postal address or a legal caption, and it is quiet in casual prose. The latent fires on a place where something is located, sold or made, also in casual prose.

The listing calls 3 of these latents a disagreement. Two of them (L6 F12528 and L7 F12688) have the concept of their pole with other limits. Only L6 F12940 has a different one.

## What the latents read

| Latent | Listed pole | Second pole | Third pole | Fit with 1 / 2 / 3 poles |
|---|---|---|---|---|
| L6 F12351 | N4021+ | N1591- | N323- | 0.735 / 0.746 / 0.752 |
| L6 F12528 | N2573- | N1172+ | N1789+ | 0.658 / 0.667 / 0.673 |
| L6 F12940 | N66+ | N3456- | N4132- | 0.600 / 0.708 / 0.747 |
| L7 F3494 | N1756+ | N4019- | N29+ | 0.702 / 0.722 / 0.734 |
| L7 F12688 | N1141+ | N1031- | N733- | 0.644 / 0.655 / 0.664 |
| L12 F2921 | N2305- | N2293- | N4546+ | 0.769 / 0.781 / 0.791 |

For 5 of the 6 latents, the second and third poles together add 0.02 to 0.03, so the listed pole carries most of the fit. L6 F12940 is the exception. Two more poles raise its fit from 0.600 to 0.747. It is also the latent whose concept differs from its pole's. So this latent looks like a mix of neurons and not a copy of one. None of the second and third poles has a record in the registry, so this page can't say what they add.

## Limits

- One real review for each latent.
- The proposers changed their claims and their self-check texts after they saw measurements. So the self-check scores in the records are optimistic. The reviewer's probes don't have this problem.
- The counts over the 25 active windows of L6 F12351 and L12 F2921 are one reader's counts, not a gate.
- Six latents are too few for a share. The summary over all groups is #15470.
- The fit is a cone fit over at most 3 poles, so it is a lower bound on what the neurons hold.
