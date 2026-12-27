# Audits of Qwen2.5-0.5B transcoder latents that read VERIFIED poles: layers 15 to 18

Run on 2026-12-25 for issue #15468 (group 4 of 5 of #8580), with `scripts/latent_audits.py`. The rows are in `latent-audits-qwen-layers-15-18.jsonl`, one per latent. Reported, not gated.

The questions are those of `latent-audits-qwen-layers-1-4.md`. Does each latent hold up when it is audited with its own explanation? Is that explanation the pole's, or a wider one? Which other neurons does the latent read?

## Method

- **Latents.** The audit covers the 8 latents of layers 15 to 18 that the listing keeps. L15 F14514, L18 F6430, L18 F8926 and L18 F10957 agree with the probes of their pole. The other 4 disagree.
- **Audit.** `open-interpretability audit --dictionary qwen2.5-0.5b-transcoders` on CPU, with a 512-token window and the corpus of the other groups. The proposer was `claude-opus-5-6`, the reviewer `claude-sonnet-5-6` and the judges `claude-haiku-5-5`, all as Claude Code subagents. Each record is in `wiki/experiments/Qwen--Qwen2.5-0.5B/L<layer>/qwen2.5-0.5b-transcoders/F<latent>/`.
- **Mock review.** Each hypothesis had a mock review by `claude-haiku-5-5` first, and all 8 passed the first round. L17 F10688 passed with no margin (specificity 0.80, the gate).
- **Protocol.** These records use protocol 0.13, as layers 5 to 12 do. The groups of layers 1 to 4 and 20 to 22 used 0.12, whose lookahead gate could not fail a retrospective claim (#15528). So the verdicts of those groups don't compare directly.
- **Other poles.** `neuron_mixes.batched` fits each latent with the best 1, 2 and 3 poles of its layer.

## Result

2 of the 8 latents are VERIFIED with their own explanation, and 6 are NEEDS_REVISION. Each of the 6 fails one gate. For 3 of them that gate is lookahead, and the claim about what the latent fires on passed.

| Latent | Fires on | Verdict | Failed gate | Quiet probes passed | Active probes passed |
|---|---|---|---|---|---|
| L15 F14514 | software names and version numbers | VERIFIED | none | 19 of 20 | 6 of 10 |
| L16 F766 | names of command-line programs | NEEDS_REVISION | lookahead | 20 of 20 | 8 of 10 |
| L16 F4531 | names of news outlets, websites and apps | VERIFIED | none | 20 of 20 | 7 of 10 |
| L16 F9865 | organised warfare | NEEDS_REVISION | confound baseline | 18 of 20 | 8 of 10 |
| L17 F10688 | "single" and other words for one unit | NEEDS_REVISION | specificity | 15 of 20 | 6 of 10 |
| L18 F6430 | the root of a regular a-class verb | NEEDS_REVISION | sensitivity | 19 of 20 | 5 of 10 |
| L18 F8926 | verbs of effort | NEEDS_REVISION | lookahead | 19 of 20 | 8 of 10 |
| L18 F10957 | a Latinate stem before its ending | NEEDS_REVISION | lookahead | 20 of 20 | 9 of 10 |

### The lookahead failures go both ways

- **Claimed retrospective, measured lookahead (2 latents).** For L16 F766, the ablation moves tokens such as " -", " --" and " commit", which follow a command name (KL 0.0248). For L18 F8926, it moves " hard", " very" and " their", which follow a verb of effort (KL 0.0020).
- **Claimed lookahead, measured retrospective (1 latent).** The proposer of L18 F10957 claimed that the latent prepares the ending of the word. The ablation does move endings such as "ada" and "ating". But the effect is small (KL 0.0006) and spread over many of them.

The effects for the two latents of layer 18 are small, so their label could change with other texts.

### The other failures

- **L16 F9865: probe length does better than the claim.** The rule "the probe has 19 tokens or more" gets 0.875 of the labels right. The claim gets 0.85. The reviewer's active probes were longer than the quiet ones, so part of this failure comes from the probes. Two active probes stayed quiet, and both test the weak part of the claim. One is about the government of a conflict state, and one about blood cells that repel bacteria.
- **L17 F10688: the exceptions are wrong.** The latent fires on "dual", "singular", "solitary animal", "monochrome" and a "hit single". The claim names all five as inactive.
- **L18 F6430: rare English words are a poor guide.** The latent stays at zero on "exacerbated", "obfuscated" and "coagulation". The claim says that less common words of this kind are active.

### How well the explanations predict the latents

A judge reads the explanation and picks the held-out windows where the latent fires (detection), or the windows whose marked tokens are right (fuzzing). A score of 0.5 is chance. There were 4,000 held-out windows for each latent.

| Latent | Active windows | Detection | Fuzzing | Active windows found (detection) |
|---|---|---|---|---|
| L15 F14514 | 249 | 0.84 | 0.74 | 72% |
| L18 F8926 | 106 | 0.72 | 0.81 | 48% |
| L16 F4531 | 172 | 0.68 | 0.73 | 36% |
| L17 F10688 | 71 | 0.68 | 0.77 | 36% |
| L18 F6430 | 46 | 0.68 | 0.77 | 36% |
| L16 F9865 | 103 | 0.52 | 0.50 | 4% |
| L16 F766 | 10 | 0.50 | 0.50 | 0% |
| L18 F10957 | 196 | 0.50 | 0.71 | 0% |

The judges almost never call a quiet window active: at most 1 of 25 for each latent. So the explanations are too narrow, not too wide. The missed windows show what they leave out:

- **L17 F10688** misses 7 windows that peak on "one" as a separate word, which the claim calls inactive.
- **L18 F8926** misses 6 windows that peak on a verb of searching or hoping, such as "looking for". The claim calls these inactive too.
- **L18 F10957** misses split English words with other endings, such as "estimators" (3 windows), "compensatory" and "cultivars". The claim covers these only as a weak case.
- **L16 F9865** misses 24 of 25 windows. A few are about conflict, such as "foe" and "enemies". Three are arithmetic questions, and peak on "factor" in "highest common factor".
- **L16 F766** has only 10 active windows, and the judge saw 5 of them. Its scores say little.

## Is the explanation the pole's?

This is a reading of the two explanations side by side, not a measurement.

- **Wider than the pole (4 latents).**
  - L15 F14514 fires on version numbers and names of software, as N61- does. It adds programming languages, and phrases such as "operating system".
  - L16 F4531 fires on the names of outlets and websites. N2802+ needs the outlet to be cited as a source. The latent also fires on an app or a website as a product.
  - L16 F9865 fires on warfare, as N3775- does. It adds military service and equipment, and more weakly the history of rulers and empires.
  - L18 F8926 fires on verbs of trying and working, as N637+ does. It adds verbs of cooperating and practising.
- **Narrower than the pole (3 latents).**
  - L16 F766 fires on command-line programs. N2557+ also fires on function calls, operators and other parts of program code.
  - L18 F6430 and L18 F10957 both read N2794-, which fires on the last piece of any Latinate stem before its ending. The claims limit this to verbs of one class, and to the stems of such verbs. The missed windows above suggest that the claim for F10957 is narrower than the latent.
- **The same concept (1 latent).** L17 F10688 and N4749- both fire on "single". The pole's explanation says that "double", "dual" and "one" fire weakly. The latent's claim calls them inactive, and the review showed that "dual" is active.

The listing calls 4 of these latents a disagreement: L16 F766, F4531 and F9865, and L17 F10688. All 4 have the concept of their pole, with other limits.

## What the latents read

| Latent | Listed pole | Second pole | Third pole | Fit with 1 / 2 / 3 poles |
|---|---|---|---|---|
| L15 F14514 | N61- | N2851+ | N2331- | 0.749 / 0.772 / 0.776 |
| L16 F766 | N2557+ | N466- | N476- | 0.705 / 0.728 / 0.741 |
| L16 F4531 | N2802+ | N506+ | N149+ | 0.661 / 0.679 / 0.692 |
| L16 F9865 | N3775- | N959+ | N3495- | 0.799 / 0.814 / 0.824 |
| L17 F10688 | N4749- | N4544+ | N2138- | 0.698 / 0.706 / 0.712 |
| L18 F6430 | N2794- | N281+ | N3032+ | 0.713 / 0.720 / 0.727 |
| L18 F8926 | N637+ | N529+ | N1360- | 0.720 / 0.726 / 0.731 |
| L18 F10957 | N2794- | N234- | N379- | 0.803 / 0.813 / 0.819 |

The second and third poles together add 0.01 to 0.04. So the listed pole carries most of the fit for all 8 latents. None of these second and third poles has a record in the registry, so this page can't say what they add.

## Limits

- One real review for each latent. The verdicts stay as recorded, and no claim was changed after its verdict.
- The proposers changed their claims and their self-check texts after they saw measurements. So the self-check scores in the records are optimistic. The reviewer's probes don't have this problem.
- The claim for L18 F10957 says that "hallucinating" and "inoculated" are kept whole. The tokenizer splits both.
- The counts of missed windows are one reader's counts, not a gate.
- Eight latents are too few for a share. The summary over all groups is #15470.
- The fit is a cone fit over at most 3 poles, so it is a lower bound on what the neurons hold.
