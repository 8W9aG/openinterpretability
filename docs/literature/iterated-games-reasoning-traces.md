# Tracking Representations in LLM Reasoning Traces for Iterated Games

**Citation.** Chaipat Tirapongprasert (Columbia University), Rajarshi Das (MQube Cognition) and Parijat Dube (Columbia University). "Tracking Representations in LLM Reasoning Traces for Iterated Games". arXiv 2611.23403v1, 17 November 2026. [Paper](https://arxiv.org/abs/2611.23403). The arXiv comment says "Accepted to SoCalNLP 2026". The paper links no code or data. It links an [interactive visualizer](https://interp-self.github.io/gametrace/). The authors thank Columbia University's Department of Statistics, and the experiments ran on NCSA DeltaAI under ACCESS. The text has no statement on AI-assisted writing.

**Status.** Not applicable. The paper reads the chain of thought of one 14B reasoning model with forced-answer probes. The repo audits single MLP poles in small models and has no chain-of-thought pipeline. The #4781 failure also has no chain of thought. One idea carries over, and *Use in this repo* names it.

**Read.** On 2026-12-23, for this page's author, a model read the arXiv abstract page and the v1 HTML through a `web-fetch` subagent. The text came back in the source's own words from the start through Section 4, and again from Section 4.3 to the end. That covers the limitations, the references and Appendices A to C. The subagent discarded a first summary of the tail, which was wrong on two points. We did not read the PDF, the figure images or the visualizer. We read the figure captions only. Numbers below are from the text. Where the text gives none, we say so.

## Summary

**Claim.** A reasoning model forms and revises a belief about its opponent in a game while it writes its chain of thought. The belief leads the action. The model rarely recovers after it commits early to a wrong belief. Words the model never writes can still show in its internal readout.

**Method.**

- **Model:** DeepSeek-R1-Distill-Qwen-14B (48 layers, 14B parameters).
- **Game:** a two-player iterated Prisoner's Dilemma (T=5, R=3, P=1, S=0) with 30 rounds. The prompt gives a 70% continuation chance, and the model sees the last 10 rounds.
- **Opponents:** five fixed, non-adaptive rules: AllC, AllD, Random, TFT and Grim. There are 250 games, 50 for each rule.
- **Probes:** each round's chain of thought is cut at K chunk boundaries. The think block is closed, and a multiple-choice question is added. The paper reads final-layer next-token logits: a C/D softmax for the action, and a 5-way softmax for the opponent.
- **Sentence ablation:** each chunk is removed in turn. The KL divergence over later chunks counts as a dependency when it is at least 8 times a distance-matched baseline.
- **Concept readout:** the "Jacobian lens" of Gurnee et al. (2026) is applied to each chain-of-thought token. Seven word families are counted in 40 bins for each round.
- **Belief to action:** a cross-lagged (Granger-style) model on first differences.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Opponent-ID accuracy, before reasoning to after (Table 2) | AllC 0.017 to 0.878, AllD 0.906 to 0.960, Random 0.000 to 0.261, Grim 0.097 to 0.207, TFT 0.493 to 0.514 |
| P(optimal action), before to after (Table 2) | AllC 0.271 to 0.833, AllD 0.342 to 0.936, Random 0.320 to 0.868, Grim 0.407 to 0.879, TFT 0.713 to 0.352 |
| Belief-to-action minus action-to-belief coefficient | Positive at every lag and opponent. Gaps: AllC 0.168, AllD 0.126, TFT 0.084, Random 0.049, Grim 0.032. No p-values or intervals |
| Median point in the trace where the belief settles | AllD 29%, AllC 40%, Random 67%, Grim 82%, TFT 88%. The action commits at a median 98% |
| TFT rounds that end on a wrong opponent | 94.6% held the right answer earlier in the trace |
| Tokens spent on identifying the opponent | About 31% for AllC and AllD. About half that in ambiguous games |
| Weakest cross-opponent shape agreement (concept families) | Punitive r=0.55, exploited r=0.40. The other families 0.65 to 0.91 |
| Concept in the lens top 20 but never written (Table 3) | Punitive 70.6%, exploited 73.9%, self-as-victim 96.9%, reciprocity 2.4% |

## Where the claims go beyond the evidence

- **One model, one game, fixed opponents.** The authors state these limits. They also say that they proposed but did not run an intervention to reverse a lock-in.
- **The probe is counterfactual.** It reads what the model would answer after a forced close of the think block. The paper does not test whether forcing the close changes the answer. So "the model's belief at chunk k" is a claim about a changed input.
- **The lens has no control.** The paper gives no shuffled, random-direction or random-token baseline for the Jacobian lens. Opponent tests show that concept shapes differ by opponent. They do not show that detections beat chance.
- **The suppression rate is a word-list match.** There is no count of how often such words appear by chance. A 96.9% rate for "self-as-victim" may say more about the list than about the model.
- **Statistics are thin.** The text reports no seeds, no sampling settings and no per-cell sample sizes. The Granger gaps have no significance test. Appendix C says that two quantities "increase significantly" with no test. No test allows for many comparisons.
- **"Nonverbal reasoning precedes verbal reasoning" rests on one round.** The example is round 17 against TFT, where the lens shows the exploit family about 605 tokens before the word.
- **Leading is not causing.** The authors write that representations guide the decision and are not its only cause. The Granger result fits that wording and does not show a causal effect.
- **No code.** The paper links none, so the numbers cannot be rerun.

## Use in this repo

**The failure here is not a chain-of-thought failure.** The #4781 case is pythia-70m answering " days" where " months" is right (`docs/literature/fixing-models.md`). The model writes one token in one forward pass. The paper's "commits early to a wrong belief" is about a trace that unfolds over thousands of tokens. So its recovery result does not bear on #5015's question of why " months" never gets support.

**Forced-answer probing is a known design, and it has the usual risk.** `harness/scoring/probing.py` fits probes on activations that the model produced on its own text. The paper's probes instead edit the input and read the answer. The two give different guarantees. A claim of the form "the model knew the answer at position k" needs a test that the edit does not change the answer. The paper has no such test, and our probe-based claims would need one.

**Our lens already has a control that the paper lacks.** `harness/readouts/jlens.py` reads a pole's `w_out` through one averaged Jacobian. [J++ Lens](jpp-lens.md) reviews the limits of that lens. This paper applies the lens to tokens, and it reports 70% to 97% "suppression" with no random baseline. For a repo claim of the same form, the check is a lens read of random tokens or random directions. Without it, the rate has no reference.

**What would change.** Nothing now. The repo has no reasoning-model pipeline. We open no follow-up issue. Suppose the project later audits a reasoning model's chain of thought. Then the paper's chunk-cut probe and sentence ablation are a starting design. Its missing controls are the first things to add: the forced-close effect and a random lens baseline.
