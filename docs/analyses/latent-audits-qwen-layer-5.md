# Audits of Qwen2.5-0.5B transcoder latents that read VERIFIED poles: layer 5

Run on 2026-12-24 for issue #15466 (group 2 of 5 of #8580), with `scripts/latent_audits.py`. The rows are in `latent-audits-qwen-layer-5.jsonl`, one per latent. Reported, not gated.

The questions are those of `latent-audits-qwen-layers-1-4.md`. Does each latent hold up when it is audited with its own explanation? Is that explanation the pole's, or a wider one? Which other neurons does the latent read?

## Method

- **Latents.** The audit covers the 6 latents of layer 5 that the listing keeps. F9455 and F14425 agree with the probes of their pole. The other 4 disagree.
- **Audit.** `open-interpretability audit --dictionary qwen2.5-0.5b-transcoders` on CPU, with a 512-token window and the corpus of the other groups. The proposer was `claude-opus-5-6`, the reviewer `claude-sonnet-5-6` and the judges `claude-haiku-5-5`, all as Claude Code subagents. Each record is in `wiki/experiments/Qwen--Qwen2.5-0.5B/L5/qwen2.5-0.5b-transcoders/F<latent>/`.
- **Mock review.** Each hypothesis had one mock-reviewer round (`claude-haiku-5-5`), and each passed it with no revision.
- **Protocol.** These records use protocol 0.13. The groups of layers 1 to 4 and 20 to 22 used 0.12, whose lookahead gate could not fail a retrospective claim (#15528). So the verdicts of the groups don't compare directly.
- **Other poles.** `neuron_mixes.batched` fits each latent with the best 1, 2 and 3 poles of its layer.

## Result

4 of the 6 latents are VERIFIED with their own explanation. The other 2 are NEEDS_REVISION. Both passed the probe and counterfactual gates, and failed only the gate `lookahead_consistent`.

| Latent | Fires on | Verdict | Quiet probes passed | Active probes passed | Failed gate |
|---|---|---|---|---|---|
| F1850 | court rulings and court names | NEEDS_REVISION | 19 of 20 | 7 of 10 | `lookahead_consistent` |
| F8930 | periodicals and print publishing | VERIFIED | 19 of 20 | 7 of 10 | none |
| F9455 | an invisible force, physical or supernatural | VERIFIED | 19 of 20 | 7 of 10 | none |
| F12540 | events still to come or not settled | VERIFIED | 17 of 20 | 8 of 10 | none |
| F14425 | demonstrative "that" and "those" | NEEDS_REVISION | 17 of 20 | 9 of 10 | `lookahead_consistent` |
| F14447 | demonstrative and degree "that" | VERIFIED | 19 of 20 | 10 of 10 | none |

### Why two latents failed one gate

All six hypotheses claim that the latent reacts to earlier text (retrospective). The harness ablates the latent and looks at the next-token predictions. It measured lookahead for two of them.

- **F1850** has a KL of 0.0144. The tokens that lose the most probability include ` court`, ` Court` and ` appeal`. They fit the concept, so the latent can really prepare court words.
- **F14425** has a KL of 0.00105, just over the threshold of 0.001. The tokens include ` butter`, ` rules` and ` key`, and some of them are words of the test sentences. This measurement is weak evidence of lookahead.

The verdicts stay as recorded. #15535 counts how often retrospective claims fail this gate.

### How well the explanations predict the latents

A judge reads the explanation and picks the held-out windows where the latent fires (detection), or the windows whose marked tokens are right (fuzzing). A score of 0.5 is chance. There were 4,000 held-out windows for each latent.

| Latent | Active windows | Detection | Fuzzing | Active windows found (detection) |
|---|---|---|---|---|
| F14425 | 150 | 0.88 | 0.85 | 76% |
| F14447 | 111 | 0.70 | 0.77 | 44% |
| F12540 | 163 | 0.64 | 0.69 | 28% |
| F8930 | 12 | 0.71 | 0.50 | 43% |
| F9455 | 2 | 0.25 | none | 0% |
| F1850 | 1 | 0.50 | none | 0% |

Only the first three rows have enough active windows to mean much. The other three latents fire on rare topics. The held-out draw also leaves out the texts of the top examples, which hold much of the rare topic. Their scores say almost nothing about the explanations.

F14425 has the best explanation of the group by these scores, although it is not VERIFIED. The explanation of F12540 is right where it applies, but it misses most of the windows where the latent fires.

## Is the explanation the pole's?

This is a reading of the two explanations side by side, not a measurement. Each of the 6 latents shares the concept of its pole.

- **Wider than the pole (3 latents).**
  - F9455 fires on physical fields, magnets and currents, and also on spells, mana and telepathy. N33- is an electromagnetic field and force detector.
  - F8930 fires on newspapers and magazines, and also on editors and book publishers. N4579- fires on the periodical itself.
  - F12540 fires on future events, and also on matters that are pending or in progress. N4458- tracks forward-looking time reference.
- **Narrower than the pole (1 latent).** F1850 fires on rulings and on court names. N2368+ fires on legal proceedings in general, such as pleas, sentences and prison.
- **The same concept (2 latents).** F14425 and F14447 both read N3833+, the detector of the demonstrative "that" and "those". F14425 covers "that" and "those". F14447 covers only "that", and adds "that simple" and "I'm glad that". So two latents share the work of one pole.

The listing calls 4 of these latents a disagreement (F1850, F8930, F12540 and F14447). All 4 have the concept of their pole.

## What the latents read

| Latent | Listed pole | Second pole | Third pole | Fit with 1 / 2 / 3 poles |
|---|---|---|---|---|
| F1850 | N2368+ | N436- | N1345+ | 0.634 / 0.639 / 0.644 |
| F8930 | N4579- | N2960- | N1116- | 0.672 / 0.685 / 0.693 |
| F9455 | N33- | N4217+ | N1652- | 0.718 / 0.724 / 0.730 |
| F12540 | N4458- | N3441- | N3178- | 0.677 / 0.700 / 0.716 |
| F14425 | N3833+ | N291+ | N2237- | 0.717 / 0.724 / 0.728 |
| F14447 | N3833+ | N3586+ | N2589+ | 0.757 / 0.764 / 0.770 |

The second and third poles together add 0.01 to 0.04. The listed pole carries most of the fit in every case, as in layers 1 to 4. F12540 gains the most, 0.039. None of the second and third poles has a record in the registry, so this page can't say what they add.

## Limits

- One real review for each latent.
- The proposers changed their claims and their self-check texts after they saw measurements. So the self-check scores in the records are optimistic. The reviewer's probes don't have this problem.
- Six latents are too few for a share. The summary over all groups is #15470.
- The fit is a cone fit over at most 3 poles, so it is a lower bound on what the neurons hold.
