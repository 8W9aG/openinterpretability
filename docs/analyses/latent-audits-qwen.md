# Audits of Qwen2.5-0.5B transcoder latents that read VERIFIED poles: summary

Written on 2026-12-25 for issue #15470, the last part of #8580. It joins the five group audits, which cover 33 latents of layers 1 to 22. The rows are in `latent-audits-qwen.jsonl`, one per latent. Reported, not gated.

| Group | Latents | Page |
|---|---|---|
| Layers 1 to 4 | 8 | `latent-audits-qwen-layers-1-4.md` |
| Layer 5 | 6 | `latent-audits-qwen-layer-5.md` |
| Layers 6 to 12 | 6 | `latent-audits-qwen-layers-6-12.md` |
| Layers 15 to 18 | 8 | `latent-audits-qwen-layers-15-18.md` |
| Layers 20 to 22 | 5 | `latent-audits-qwen-layers-20-22.md` |

## Answers

- **Are the aligned latents VERIFIED with their own explanation?** Mostly. A latent is aligned when its score with a pole is 0.7 or more. Of the 20 aligned latents, 11 have a VERIFIED record. Measured again under one protocol, 13 of the 20 are VERIFIED.
- **Is the explanation the pole's, or a wider one?** 28 of the 33 latents have the concept of their pole. For 12 of them the explanation is wider, for 7 it is narrower and for 9 it is about the same. The other 5 have a different concept.
- **Which other neurons do the disagreeing latents read?** Mostly none that matter. For 18 of the 20 disagreeing latents, two more poles add less than 0.07 to the fit. The exceptions are L6 F12940 and L20 F294, which gain 0.15 and 0.14.

A fourth result is a warning. A VERIFIED explanation did not predict ordinary text better than one that needs revision.

## Two protocols, two counts

The 13 records of layers 1 to 4 and 20 to 22 used protocol 0.12. Its lookahead gate could not pass a claim of lookahead (#15528). The other 20 records used 0.13, which corrects this. So the recorded verdicts don't compare directly.

`open-interpretability reevaluate` measured the 13 older records again under 0.13, with the same claims and probes. The registry has no new records from this, and the recorded verdicts stay (#15535).

| Count | VERIFIED | NEEDS_REVISION |
|---|---|---|
| As recorded | 21 | 12 |
| All under protocol 0.13 | 24 | 9 |

The 3 verdicts that change are L20 F1785, L21 F396 and L22 F4766. All 3 claim lookahead, and all 3 become VERIFIED. No VERIFIED verdict was lost. The rest of this page uses the counts under 0.13, unless it says "recorded".

## Verdicts

| Latents | Total | VERIFIED (recorded) | VERIFIED (0.13) |
|---|---|---|---|
| Aligned: score of 0.7 or more | 20 | 11 | 13 |
| Not aligned: score below 0.7 | 13 | 10 | 11 |
| Agrees with the probes of its pole | 13 | 8 | 8 |
| Disagrees with the probes of its pole | 20 | 13 | 16 |
| Layers 1 to 12 | 20 | 17 | 17 |
| Layers 15 to 22 | 13 | 4 | 7 |

A higher score with a pole does not make a latent easier to explain. The latents that disagree with their pole pass at least as often as those that agree. The groups are too small to call this a difference.

The later layers pass less often. These groups also ran at different times, so the layer is not the only thing that changed.

### Why 9 latents need revision

Each of the 9 fails one gate.

| Failed gate | Latents |
|---|---|
| Lookahead | L5 F1850, L5 F14425, L16 F766, L18 F8926, L18 F10957 |
| Specificity | L3 F4826, L17 F10688 |
| Sensitivity | L18 F6430 |
| Confound baseline | L16 F9865 |

For the 5 lookahead failures, the claim about what the latent fires on passed the probes. Only the claim about its role failed. 4 of the 5 claim retrospective and measure lookahead, and L18 F10957 is the reverse. In all, 29 claims say retrospective, and 25 of them measure as retrospective. 4 claims say lookahead, and 3 of them measure as lookahead. For L5 F14425 the effect is just over the threshold, so that failure is weak evidence.

## Is the explanation the pole's?

This is a reading of the two explanations side by side, not a measurement. The group pages give the reasons for each latent.

| Explanation | Latents | VERIFIED (0.13) | Agrees with the pole's probes |
|---|---|---|---|
| Wider than the pole's | 12 | 10 | 4 |
| Narrower than the pole's | 7 | 2 | 4 |
| About the same | 9 | 7 | 5 |
| A different concept | 5 | 5 | 0 |

- **Agreement is a safe sign.** All 13 latents that agree with the probes of their pole have its concept.
- **Disagreement is not a sign of a different concept.** 15 of the 20 latents that disagree still have the concept of their pole, with other limits.
- **Narrower explanations fail most often.** 5 of the 7 need revision. 3 of those 5 fail only on lookahead, so narrowness is not the cause in those cases.
- **Two poles have two latents each.** L5 F14425 and L5 F14447 both read N3833+. L18 F6430 and L18 F10957 both read N2794-. In each pair, two latents share the work of one pole.

The 5 latents with a different concept are L1 F2798, L1 F13628, L4 F7796, L6 F12940 and L20 F294. All 5 are VERIFIED. So a latent can point mostly along one neuron and still have a clear meaning of its own.

## Which other neurons do the disagreeing latents read?

The table has the 20 latents that disagree with the probes of their pole, by how much two more poles add to the fit. A fit of 1 means that the poles hold the whole latent.

| Latent | Listed pole | Explanation | Second pole | Third pole | Fit with 1 / 2 / 3 poles |
|---|---|---|---|---|---|
| L6 F12940 | N66+ | different | N3456- | N4132- | 0.600 / 0.708 / 0.747 |
| L20 F294 | N4066- | different | N2058- | N3877+ | 0.641 / 0.735 / 0.780 |
| L20 F2510 | N4378- | wider | N2454+ | N3266+ | 0.625 / 0.676 / 0.690 |
| L20 F1785 | N4662+ | wider | N3855+ | N3016+ | 0.682 / 0.712 / 0.742 |
| L4 F7796 | N52- | different | N736+ | N526- | 0.616 / 0.653 / 0.672 |
| L5 F12540 | N4458- | wider | N3441- | N3178- | 0.677 / 0.700 / 0.716 |
| L16 F766 | N2557+ | narrower | N466- | N476- | 0.705 / 0.728 / 0.741 |
| L16 F4531 | N2802+ | wider | N506+ | N149+ | 0.661 / 0.679 / 0.692 |
| L16 F9865 | N3775- | wider | N959+ | N3495- | 0.799 / 0.814 / 0.824 |
| L5 F8930 | N4579- | wider | N2960- | N1116- | 0.672 / 0.685 / 0.693 |
| L7 F12688 | N1141+ | narrower | N1031- | N733- | 0.644 / 0.655 / 0.664 |
| L22 F4766 | N1629- | same | N2809- | N3485+ | 0.839 / 0.847 / 0.857 |
| L1 F13628 | N3324+ | different | N14- | N319+ | 0.662 / 0.671 / 0.679 |
| L6 F12528 | N2573- | wider | N1172+ | N1789+ | 0.658 / 0.667 / 0.673 |
| L1 F2798 | N3350+ | different | N4709- | N2871- | 0.731 / 0.739 / 0.746 |
| L17 F10688 | N4749- | same | N4544+ | N2138- | 0.698 / 0.706 / 0.712 |
| L5 F14447 | N3833+ | same | N3586+ | N2589+ | 0.757 / 0.764 / 0.770 |
| L21 F396 | N1368- | wider | N435+ | N2831+ | 0.753 / 0.759 / 0.764 |
| L5 F1850 | N2368+ | narrower | N436- | N1345+ | 0.634 / 0.639 / 0.644 |
| L4 F927 | N3019+ | same | N4042+ | N4754+ | 0.803 / 0.811 / 0.814 |

- **Two latents look like mixes of neurons.** L6 F12940 (a place as a location or a market) and L20 F294 (the slot before a named subject returns) gain the most. Both have a different concept from their pole.
- **The other three with a different concept do not.** L4 F7796 gains 0.06, and L1 F2798 and L1 F13628 gain 0.02 each. So a few more neurons don't explain why their concept differs.
- **What the second and third poles mean is not known.** None of them has a record in the registry.

## A VERIFIED explanation can predict little

A judge reads the explanation and picks the held-out windows where the latent fires. A detection score of 0.5 is chance. 29 of the 33 latents have 40 or more active windows, which is enough for the score to mean something.

| Verdict (0.13) | Latents | Median detection | Range |
|---|---|---|---|
| VERIFIED | 22 | 0.70 | 0.50 to 0.94 |
| NEEDS_REVISION | 7 | 0.68 | 0.50 to 0.88 |

The verdict and the score measure different things. The probes ask whether the claim is right where it applies. The score also asks how much of the latent the claim covers. For these 29 latents, the judge called at most 12% of the quiet windows active, but the median share of active windows found was 40%. So the usual fault is an explanation that leaves cases out.

Three VERIFIED latents are close to chance:

- **L6 F12351** (0.50) fires on ordinary surnames, which its explanation calls inactive.
- **L1 F12874** (0.54) is explained as a function word in a title. The judge found 12% of its active windows.
- **L12 F2921** (0.58) also fires on short brackets and commas, which its explanation leaves out.

## Limits

- The 33 latents are not a random sample. Each one has a high score with a VERIFIED pole, or disagrees with that pole's probes. The shares don't hold for the transcoder as a whole.
- Each latent had one real review. The groups of layers 1 to 4 had no mock review first.
- The comparison with the pole is one reader's judgement. Another reader could move a latent between "same" and "wider" or "narrower".
- The proposers changed their claims after they saw measurements. The reviewer's probes don't have this problem.
- The judge saw at most 25 active and 25 quiet windows for each latent, so one detection score is rough.
- The fit is a cone fit over at most 3 poles, so it is a lower bound on what the neurons hold.
