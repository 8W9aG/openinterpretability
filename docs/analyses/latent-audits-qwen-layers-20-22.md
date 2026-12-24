# Audits of Qwen2.5-0.5B transcoder latents that read VERIFIED poles: layers 20 to 22

Run on 2026-12-24 for issue #15469 (group 5 of 5 of #8580), with `scripts/latent_audits.py`. The rows are in `latent-audits-qwen-layers-20-22.jsonl`, one per latent. Reported, not gated.

The questions are those of `latent-audits-qwen-layers-1-4.md`. Does each latent hold up when it is audited with its own explanation? Is that explanation the pole's, or a wider one? Which other neurons does the latent read?

## Method

- **Latents.** The audit covers the 5 latents of layers 20, 21 and 22 that the listing keeps. All 5 disagree with the probes of their pole.
- **Audit.** `open-interpretability audit --dictionary qwen2.5-0.5b-transcoders` on CPU, with a 512-token window and the corpus of the layers 1 to 4 group. The proposer was `claude-opus-5-6`, the reviewer `claude-sonnet-5-6` and the judges `claude-haiku-5-5`, all as Claude Code subagents. Each record is in `wiki/experiments/Qwen--Qwen2.5-0.5B/L<layer>/qwen2.5-0.5b-transcoders/F<latent>/`.
- **Mock review.** Each hypothesis had one mock-reviewer round (`claude-haiku-5-5`), and each passed it with no revision. The layers 1 to 4 group skipped this round, so its pass rate doesn't compare exactly with this one.
- **Other poles.** `neuron_mixes.batched` fits each latent with the best 1, 2 and 3 poles of its layer.

## Result

2 of the 5 latents are VERIFIED with their own explanation. The other 3 are NEEDS_REVISION. Each of the 3 passed the probe and counterfactual gates, and failed only the gate `lookahead_consistent`.

| Latent | Verdict | Quiet probes passed | Active probes passed | Failed gate |
|---|---|---|---|---|
| L20 F294 | VERIFIED | 16 of 20 | 10 of 10 | none |
| L20 F1785 | NEEDS_REVISION | 19 of 20 | 9 of 10 | `lookahead_consistent` |
| L20 F2510 | VERIFIED | 20 of 20 | 9 of 10 | none |
| L21 F396 | NEEDS_REVISION | 20 of 20 | 10 of 10 | `lookahead_consistent` |
| L22 F4766 | NEEDS_REVISION | 20 of 20 | 9 of 10 | `lookahead_consistent` |

L20 F294 is the weakest pass. Its specificity is 0.80, which is exactly the gate.

### Why three latents failed one gate

The three hypotheses claim that the latent prepares upcoming tokens (lookahead). The harness measured each one as retrospective. This result says little about the latents, because the gate can't pass for a lookahead claim (#15528). The gate needs the top 10 losing tokens to hold at least half of all the probability that moves. Lost probability equals gained probability, so half is the most that this share can be. In the records of Qwen2.5-0.5B and pythia-70m, 0 of 8,235 checks measured lookahead, and all 72 lookahead claims failed.

The effect of each ablation is above the other threshold of the gate, a KL of 0.001. It is 0.0082 for L20 F1785, 0.0189 for L21 F396 and 0.0128 for L22 F4766. The verdicts stay as recorded.

### How well the explanations predict the latents

A judge reads the explanation and picks the held-out windows where the latent fires (detection), or the windows whose marked tokens are right (fuzzing). A score of 0.5 is chance.

| Latent | Detection | Fuzzing | Active windows found (detection) |
|---|---|---|---|
| L20 F294 | 0.66 | 0.65 | 40% |
| L20 F1785 | 0.88 | 0.85 | 80% |
| L20 F2510 | 0.70 | 0.65 | 40% |
| L21 F396 | 0.60 | 0.58 | 20% |
| L22 F4766 | 0.76 | 0.65 | 60% |

L20 F1785 has the best explanation of the group, although it is not VERIFIED. The explanation of L21 F396 passes every probe, but it finds only 20% of the active windows. It is right where it applies, and it misses most of what the latent does.

## Is the explanation the pole's?

This is a reading of the two explanations side by side, not a measurement.

- **Same concept, wider latent (3 latents).**
  - L20 F1785 fires on a plural subject just before its verb. N4662+ is a third-person plural subject detector that is strong mainly in Romance languages. The latent also fires on English subjects, and on "we" and "you".
  - L20 F2510 fires on a past, perfect or future form of "be" with a person, animal, team, company or vehicle as the subject. N4378- fires on a form of "be" with an animate subject, and only weakly for an animal. The latent adds teams, companies and vehicles.
  - L21 F396 fires on the start point of a range, such as "Monday" in "Monday through Friday". N1368- fires on the first endpoint of a bounded span. The latent also fires, more weakly, on a day when something is open, closed or held.
- **Same concept (1 latent).** L22 F4766 fires on the last word before a likely blank line, most on titles, headings and list items. N1629- fires on the last word of a short line that is not prose, where the model expects a line break.
- **Different concept (1 latent).** L20 F294 fires at the slot just before a named subject is mentioned again. N4066- fires on the token that completes a frame set up by the words before it.

So a latent can disagree with the probes of its pole and still share the pole's concept. The listing calls all 5 latents a disagreement, and 4 of them have an explanation close to the pole's.

## What the latents read

| Latent | Listed pole | Second pole | Third pole | Fit with 1 / 2 / 3 poles |
|---|---|---|---|---|
| L20 F294 | N4066- | N2058- | N3877+ | 0.641 / 0.735 / 0.780 |
| L20 F1785 | N4662+ | N3855+ | N3016+ | 0.682 / 0.712 / 0.742 |
| L20 F2510 | N4378- | N2454+ | N3266+ | 0.625 / 0.676 / 0.690 |
| L21 F396 | N1368- | N435+ | N2831+ | 0.753 / 0.759 / 0.764 |
| L22 F4766 | N1629- | N2809- | N3485+ | 0.839 / 0.847 / 0.857 |

L20 F294 is the one latent that gains much from other neurons: the second and third poles add 0.14. It is also the one latent whose concept differs from its pole's. For L21 F396 and L22 F4766, the other poles add 0.02 or less. None of the second and third poles has a record in the registry, so this page can't say what they add.

## Limits

- One real review for each latent.
- The proposers changed their claims and their self-check texts after they saw measurements. So the self-check scores in the records are optimistic. This matters most for L20 F294, whose self-check passed only after a change to its mix of texts. The reviewer's probes don't have this problem.
- Five latents are too few for a share. The summary over all groups is #15470.
- The fit is a cone fit over at most 3 poles, so it is a lower bound on what the neurons hold.
