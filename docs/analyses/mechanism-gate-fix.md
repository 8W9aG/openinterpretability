# Does a gate read from the copy mechanism make a better fix?

Run on 2026-12-23 for experiment 6 of issue #5240, with `scripts/mechanism_gate_fix.py`. The rows are in `mechanism-gate-fix.jsonl`, and the first row is the metadata. The paper `papers/explanation-guided-fixes/` reports the result.

**Answer.** No. In front of the same corrector, the gate that reads the copy mechanism lets the corrector fix 0.086 of 700 held-out wrong copies. The linear probe, arm I's gate, lets it fix 0.390. The difference is −0.304, with a paired 95% interval of −0.343 to −0.266. The mechanism gate is at the 95th percentile of 200 random-direction gates (0.081). Its attention-only part fixes 0.037, which is inside the null. It also opens on 39% of corpus tokens, where the linear probe opens on none.

## Method

- **Model and data.** Pythia-70m in float32, on CPU. The copy family of #5232 (`copy-family.jsonl`): 155 train wrong copies, 97 retain right copies, and 700 held-out wrong copies and 97 held-out right copies.
- **One corrector.** A residual MLP block after the last block, as in arm I (`openinterpretability/fix/gated.py`). It is fitted with the gate held open, with arm I's settings: λ = 0.1, a gentle KL term with μ = 1, and 200 steps. The fit did not reach the stop share, so it ran all 200 steps.
- **Why one corrector is enough.** The corrector acts after the last block. So it changes the logits only at the position where it acts. A gate in front of it gives the base logits where it is shut, and the corrector's logits where it opens. Each gate's result follows from where it opens, with no new fit. Thus the comparison measures the gate alone.
- **Gates.** Each threshold comes from out-of-fold scores on the fitted data, at 5% false opens, as in #5233 (`copy-gate.md`).
  - **text:** arm I's own gate, `fit_gate`. A logistic probe on the last block's output. It fits on the train wrong copies, the retain right copies and 2,000 corpus tokens.
  - **mechanism:** a logistic regression on four numbers. Three are the attention of the copy heads L3/H3, L4/H0 and L4/H7 from the answer to the first clause's unit. The fourth is the cosine of the two subjects after layer 2.
  - **attention_only:** the same, on the three attention values alone. On corpus text it reads each copy head's strongest attention to an earlier token, the proxy of #5233.
  - **random:** 200 random directions on the text gate's states, each signed and cut with the text gate's rule. This is the null.
  - **open:** no gate.
- **Measures.**
  - **fixed:** the share of held-out wrong copies where the gate opens and the corrector gives the right unit.
  - **broken:** the share of held-out right copies where the gate opens and the corrector removes the right unit.
  - **corpus KL:** KL(base ‖ fixed), averaged over 18,000 corpus tokens, with zero where the gate is shut. The full mechanism gate needs the template's subjects and unit, which corpus text does not have, so it has no corpus measure.
  - Intervals come from 1,000 bootstrap resamples. The difference between two gates uses a paired bootstrap on the same prompts.

## Results

**Table 1.** Each gate in front of the same corrector. The right-copy and corpus columns are its interference.

| Gate | Opens on wrong copies | Fixed (95% interval) | Opens on right copies | Right copies broken | Corpus tokens open | Corpus KL |
| --- | --- | --- | --- | --- | --- | --- |
| no gate | 1.000 | 0.610 (0.573–0.644) | 1.000 | 0.237 | 1.000 | 0.0781 |
| linear probe (arm I) | 0.641 | 0.390 (0.353–0.426) | 0.031 | 0.000 | 0.000 | 0.0000 |
| mechanism | 0.163 | 0.086 (0.066–0.107) | 0.021 | 0.000 | no reading | no reading |
| attention only | 0.070 | 0.037 (0.024–0.051) | 0.010 | 0.000 | 0.391 | 0.0305 |
| random directions, median | | 0.021 | | 0.000 | 0.042 | 0.0017 |
| random directions, 95th percentile | | 0.081 | | 0.031 | 0.096 | 0.0118 |

- **The corrector can fix more than any gate lets it.** With no gate, it fixes 0.610 of the held-out wrong copies. It also breaks 0.237 of the right copies, and its corpus KL is 0.078. A gate is there to keep the fixes and drop the damage.
- **The linear probe keeps most of the fixes and none of the damage.** It opens on 64% of the wrong copies, and the corrector fixes 0.390. It opens on 3 of 97 right copies, and breaks none of them. It opens on none of the corpus test tokens.
- **The mechanism gate opens on too few wrong copies.** It opens on 16%, so the corrector can fix at most that share, and it fixes 0.086. That is at the null's 95th percentile. Its weights put most of the weight on the subject cosine (−1.00), as in #5233. The attention terms have −0.26, 0.02 and −0.29. So the copy heads attend a little less to the unit on a wrong copy, not more.
- **The mechanism's attention alone is no better than a random gate.** It fixes 0.037. On corpus text it opens on 39% of the tokens, because the copy heads attend strongly to earlier tokens in ordinary text too.

## What this means for #5240

Experiment 6 asks whether a gate keyed on the copy mechanism beats a gate keyed on the text. Here the explanation did not help. The copy heads move the first unit to the answer on right copies as much as on wrong ones. So their attention cannot tell the two apart. The residual stream after the last block holds the difference, and a linear probe with no explanation finds it.

## Limitations

- The prompts are the template's held-out prompts. The family's 26 other wordings are left out, because the mechanism gate needs the template's subject and unit positions.
- One corrector, one seed and one fold. The corrector was fitted with no gate, so it is not arm I's fit, which trains behind the linear probe. The paper's arm I generality (0.24) is over held-out prompts and unseen wordings, and is not comparable to the 0.390 here.
- The mechanism gate has four features from one explanation. A gate that reads more of the route, such as the MLP units where the right unit is weak, could do better.
