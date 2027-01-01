# Every Ablation Is a Dose

**Citation.** Areeb Ahmad, Pratinav Seth and Vinay Kumar Sankarapu (Lexsi Labs). "Every Ablation Is a Dose: Counterweights and the Semblance of Self-Repair". [arXiv:2610.02173](https://arxiv.org/abs/2610.02173), version 1 of 1 October 2026. Preprint, no venue given. No code is out yet: the authors "will release code and per-run outputs with the camera-ready version". The data is the ROME Known-Facts set, with false counterparts that the authors made. The sections that this page read give no funding or tool disclosure.

**Mismatches.** The abstract on the arXiv page and the abstract in the HTML differ in their wording. Section 9 calls the usual ablations "unpicked" points, and the abstract calls them "uncalibrated". The caption of Table 6 says "top-44" and "bottom-44", but the table lists 4 of each. The caption of Table 12 says that the null row L36.n1119 "never supports the verdict", but its clean values are positive. Section 4's "from → to" values for the counterweights are at a dose of λ = −7. That is outside the window |λ| ≤ 1 where the paper certifies its law, and the text does not give the dose.

**Status.** Tested in [`docs/analyses/dose-ladder.md`](../analyses/dose-ladder.md) (#15672), and noted in `.agents/skills/activation-patching-practice/SKILL.md`. No protocol gate depends on the paper.

**Read.** On 2026-12-26 a model (Claude Opus 5.5) read the source for this page's author, through a web-fetch subagent. It read the abstract page and the HTML of version 1. Sections 1 to 10, the reproducibility statement and Appendices A to F came back in the source's own text, up to part of Table 13. The rest of Table 13 and Appendices G to P did not come back, and nor did the references. The subagent saw the figure captions but not the figures. So no number here comes from a plot.

## Summary

**Claim.** A conventional ablation sets a component to a point on a dose axis, between its clean value and its full inversion. The experimenter does not choose that point. Along this axis, a later "counterweight" changes its effect linearly with the dose, as part of its usual operation. So the apparent compensation is the release of a coupling that was there before. It is not a reaction to the ablation.

**Method.**

- **Models and task.** Llama-3-8B-Instruct, Gemma-2-9B-it, Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3 give a zero-shot True or False verdict on statements from ROME Known-Facts. The verdict is read from the logits at the answer position. A pair stays only when the model gives the right verdict on both of its statements. GPT-2 Small on IOI is a second task.
- **Units.** Directions in weight space: MLP neurons, OV neurons, and SVD directions of the OV or MLP write matrices. A "core" is one neuron, or a pair of neurons, that carries the verdict. Labels come from each direction's top and bottom unembedding tokens.
- **The dose.** A "dosed swap" moves the core along a scalar λ. λ = +1 is the clean value, 0 is the midpoint between the true and false statements, and −1 is full inversion. The ladder is λ ∈ {+1, +½, 0, −½, −1, −3, −5, −7}.
- **The law.** The authors fit each later direction's total effect on the verdict margin as own + γλ on three rungs (+1, 0, −1). They test the line on the held-out half rungs. A direction with γ of the opposing sign is a counterweight, and one of the same sign is a relay.
- **Tests.** A paired t ≥ 2 certifies a cell. Slopes are tested at a false discovery rate of q = 0.05. A "wiring statistic" from the weights is compared with |γ| by Spearman correlation, against 2,000 random readers per layer.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Core's share of the clean total effect (Table 1) | 52.7% (Llama), 53.9% (Gemma), 54.9% (Qwen), 56.6% (Mistral) |
| Line fitted on three rungs, held-out R² (Sections 1 and 5) | 0.65 to 0.91 by model family |
| Median in-sample R², slopes split by class (Section 5) | rose from [0.50, 0.76] to [0.82, 0.91] |
| Held-out half rungs (Section 5) | predicted "to within a median 9%" of each direction's response |
| 81 bench directions (Section 5) | 68 have a slope different from zero at q = 0.05: 52 counterweights and 16 relays |
| GPT-2 Small, IOI (abstract) | 7 of the 10 heads that can be reached follow the law, and all 7 are counterweights |
| Wiring statistic against \|γ\| (Section 6) | Spearman ρ = +0.73 pooled (n = 81), [0.55, 0.82] per model, permutation p ≤ 0.01 in each |
| Renormalisation by the final norm (Section 4) | "explains at most 4.5% of the audited recruitment" |
| Zero, mean and resample ablation (Section 7) | Each lands at a dose that the data sets, not the experimenter. Mean ablation is neutral on average but not for each pair, and pairs with a small contrast receive large doses |

## Where the claims go beyond the evidence

- **One task, one position.** Every main result is a True or False verdict read at one token. The authors state this limit in Section 9. The claim that "every ablation is a dose" is general, but the law is shown on one behaviour.
- **Legible directions only.** The cores and counterweights come from directions with clear unembedding labels. The authors say that "nothing requires them to be legible", but they did not test illegible ones.
- **The law holds only near the clean value.** Past full inversion the response saturates, so the law is certified on |λ| ≤ 1 only. Section 4's examples quote values at λ = −7 and do not say so.
- **The wiring statistic is not specific to the slope.** It tracks |E⁰| about as strongly as |γ| (ρ from 0.68 to 0.86). The authors say this themselves.
- **One checkpoint, no seeds.** Each model is one checkpoint. The sampling is "deterministic given the build seed", and the seed is not given. The headline shares have standard errors, but there is no variation across runs.
- **A null row moves.** The caption of Table 12 cites the null rows as specificity. One Gemma null row turns negative from a dose of ×2.
- **No code yet.** Code and outputs are promised for the camera-ready version.

## Use in this repo

- **Our minimal-pair patch is a picked dose.** `causal_metrics` in `harness/patching/causal.py` patches a unit from one prompt's value to the other's, at the position where it differs most. In the paper's terms that is a full swap, one point on the axis that the experimenter chose. The paper's objection is to ablations whose dose the data sets, so it does not apply to this patch.
- **The matched null already controls for the size of the change.** Each score ranks the unit's effect against 32 units of the same kind and layer whose change between the two prompts is most similar. So a unit is not credited for a large dose alone. Our reading: that is the dose-matched comparison that the paper asks for, but only at one dose.
- **Mean ablation in coverage and pole effects has a dose that varies by token.** `openinterpretability/coverage.py` and `pole_effects.py` replace a pole's part with its mean over the fit windows. Section 7's point holds here. The dose on each token is the distance from that token's value to the mean, and the experimenter does not choose it. The averages in `docs/analyses/pole-effects.md` are over the corpus, not over pairs. So the paper's result on small-contrast pairs does not carry over directly. Our reading: a pole effect is a corpus average over doses. The first-order limit that the analysis already states is a limit of that kind.
- **The frozen/unfrozen gap could be a counterweight.** The `activation-patching-practice` skill asks for frozen and unfrozen effects, and reads a large gap as evidence that something downstream reads the neuron. The paper would read the same gap as a coupling that already exists, and that responds linearly to the dose. These two readings make different predictions on a dose ladder. #15672 holds that test.
- **The final norm.** The paper puts at most 4.5% of the recruitment on the final norm. [`self-repair-explorations.md`](self-repair-explorations.md) puts about 30% of a head's direct effect on the norm's scale. The settings differ (total effects on a verdict, against direct effects of heads on the Pile), so the two figures do not conflict. `direct_effect=True` in the harness holds the norm's scale, as the closed #5654 described.
- **Joint ablation and the missing-mass budget.** The joint ablations that #3535 studies and the loss recovered that #3567 measures are both mean ablations. The paper suggests that their redundancy and recovery depend on the dose. That is a reason to note the ablation kind next to each number, not a reason to change either issue.
- **Related pages.** [`hydra-effect.md`](hydra-effect.md) and [`self-repair-explorations.md`](self-repair-explorations.md) review the compensation results that this paper reads again. [`adversarial-ablation.md`](adversarial-ablation.md) reviews another objection to mean and zero ablation.
