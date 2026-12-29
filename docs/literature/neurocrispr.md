# NeuroCRISPR

**Citation.** Ziyang Huang, Xuan Yang, Yubin Guo, Kaiming Xu, Jiachen Zeng, Yifei Tong, Dinglong Fang, Wei Yin, Xun Cao and Xiao-Xiao Long (Nanjing University and LogicOrigin).
[NeuroCRISPR: A Weight-Space Programming System via Generalized Schur-Complement Absorption](https://arxiv.org/abs/2612.29914v2), 22 December 2026.
Technical report, no venue given. Appendix G credits Yin for resources. I found no grant or writing tool disclosure, or public code or data links on the [project page](https://neurocrispr.github.io/).

**Status.** Not applicable. The counter addresses early stopping. The report does not test repeated fact edits or track individual neuron explanations.

**Read.** On 28 December 2026 a web agent retrieved the full PDF text, including appendices. I checked the reasoning experiment, limitations and Appendix F.19 against that text.
No section came only as a summary. I did not inspect the plots or run the models.

## Summary

**Claim.** A neuron can fire often yet contribute little that other neurons cannot supply. The authors use that redundancy to shrink a network or give it a new rule.

**Method.** The authors estimate how channels vary together on calibration inputs. They select channels whose removal costs little after other channels take over their contribution.
A ridge regression adjusts the remaining output weights. The authors can then remove the spare channels or write a detector and a response into them.
They test 21 tasks across robotics, vision, language, speech and scientific computing.

In DeepSeek-R1-Distill-Qwen-7B, block 26 detects cues such as “Wait” and signals a reset when reasoning ends.
Attention in block 27 accumulates the cues. Two output columns then raise the chance of closing the reasoning trace.
The authors compare greedy generation under a 2,048-token budget. A correct answer must follow the last closing tag without truncation or runaway tags.

**Findings.** Table 29 reports correct answers and mean tokens. For the external caps the host inserts a closing tag and recomputes the output.

| Setting | GSM8K correct | Mean tokens | MATH-500 correct | Mean tokens |
| --- | ---: | ---: | ---: | ---: |
| Original | 49/60 | 1,135.3 | 15/40 | 1,755.2 |
| External cap at 512 | 52/60 | 648.4 | 27/40 | 1,150.6 |
| External cap at 1,024 | 54/60 | 947.9 | 25/40 | 1,501.2 |
| Internal counter | 53/60 | 863.6 | 23/40 | 1,556.5 |

Table F37 compares predictions with the original model at 29,810 positions across five domains.

| Change | KL divergence | Agreement on first choice |
| --- | ---: | ---: |
| Free the channels with compensation | 0.002410 | 98.440% |
| Add the counter after compensation | 0.002560 | 98.386% |
| Write to the same slots without compensation | 0.004762 | 97.363% |

## Where the claims go beyond the evidence

**The gain depends on the comparison.** The authors report Holm-adjusted p = 0.016 for MATH-500 against the original and p = 0.219 for GSM8K.
As they note, both external caps beat the counter on length and correct answers on the 40 MATH questions.
The counter's advantage there is that it needs no help from the host.

**Stopping and solving are separate outcomes.** Removing the two closing columns brings mean lengths back to 1,146.5 and 1,777 tokens.
Table 29 gives no accuracy for that control. It locates the change in length but cannot tell us how many answers those columns rescue.

**Compensation has a narrower guarantee than programming.** The same slots give a useful control for compensation. They do not test the choice of slots against random ones.
Section 5.2 also distinguishes the closed-form compensation step from complex rules that can take hundreds of gradient steps to fit.

## Use in this repo

**Count the failures that change.** The authors say the counter retains all 15 original MATH successes. So it corrects 8 of 25 failures (32%), even though 23 of 40 answers pass.
The planner in `openinterpretability/fix/frontier.py` uses the share of unseen failures a setting corrects. It seeks the least interference among settings that reach 80%.
The arithmetic illustrates the denominator. These questions do not form a campaign for `fix`.

**Check what survives each edit.** In [our sequence study](../../papers/rome-sequence/README.md), Table 4 tracks 88 neuron explanations above layer 2 in Pythia-70m.
After 100 ROME edits, holding each cap at its initial value raises the mean count that still passes from about 6 to 55.
Table F37 measures output drift after one intervention. Other channels can preserve an answer even when the original channel now detects a different cue.
We keep the neuron checks and make no change to the planner.
