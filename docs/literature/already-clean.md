# Neural networks are already clean

**Citation.** Nick Cammarata (Goodfire). "Neural Networks Are Already Clean". The subtitle is "A working hypothesis about neurons, generalization, and the ecology of circuits". The byline adds Curt Tigges, for the language-neuron research, and Tarun Gogineni, for editing. It was published on 15 October 2026, and a footnote was revised on 30 October 2026. It is a Goodfire web essay at [already-clean.goodfire.com](https://already-clean.goodfire.com/), with a PDF and a plain-text version on the same site. The essay calls itself "An informal research essay and working hypothesis", with no peer review. It has companions: a technical paper, *Neurons as an Interpretable Basis*, a gallery of 1,000 neuron papers, and vision microscopes and atlases. The author co-wrote earlier circuit work on vision models, and this essay revises some of his own claims. It states no funding beyond his Goodfire affiliation.

**Status.** Used. The `native-neuron-audit` skill follows its method, and `papers/verdict-prediction/` and `papers/what-predicts-verification/` take the word *pole* from it.

**Read.** On 2026-12-01, a model (Claude) read the essay's plain-text version in full, about 27,000 words. The site serves that version for reading tools. The model also read the text inside the figures, extracted from the HTML page. It didn't see the images, animations or interactive figures. It also didn't read the gallery's papers, which load by script, the microscope pages, or the companion paper.

## Summary

**Claim.** "The canonical evidence of polysemanticity and superposition that convinced much of the field, including me, that networks pack concepts arbitrarily was misread." What looked like packing was mostly "recursive generalization", a neuron that generalises along one axis and then sprouts outward. "Neural networks are already clean."

**Definitions.** The essay doesn't define a *pole* formally. It reads one as a sign of a neuron's own response: "The sign is the neuron's own response, not its effect downstream." It treats negative poles "as gates in a circuit, not a neuron's opposite". *Polysemantic* means a neuron that "appears to have multiple unrelated jobs or that looks impossible to understand". *Clean* means that a network's parts "are built to be read, and built upon, by its downstream readers".

**Method.**

- **Models.** Vision: InceptionV1, original and retrained, three ConvNeXts and DINOv2. Language: Qwen3-32B, Qwen3.6-35B-A3B, GPT-2 XL, Pythia-1B, and an attribution graph of Kimi K3, which it hasn't audited.
- **Reading a neuron.** Use the neuron's raw activations and its natural sparsity, not percentiles. Inspect both poles. Separate the four sign regimes of a SwiGLU unit. Read the sentences around a firing token. Use long contexts. The essay notes that two-paragraph contexts "made all the long-context neurons look polysemantic."
- **Tests.**
  - *A blind maximum:* a second agent sees only the explanation and writes the example that should fire the neuron most.
  - *Controls:* near misses and distant concepts.
  - *Ablations:* with random baselines for some of them.
  - *No simulation score:* the essay rejects it as the main measure.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Preliminary audits of Qwen3-32B | "roughly 90% of neuron poles have one main job", about 7% have two related jobs, and "only ~2-4% are not yet understood" |
| The same, on strong activations only | "closer to 97% non-arbitrary mixtures, but these are relatively small samples" |
| GPT-2 XL, 500 neuron papers | about 70% "look like roughly one thing", about 5% are pristine |
| InceptionV1's last layer | 5% with the tools of that era, about 50% now, about 70% retrained, and about 99% in a ConvNeXt of the same size |
| 200 random Qwen3-32B neurons, 183 explanations of the positive side | Written examples fired their neurons strongly 76% of the time, near misses 11%. The explanation won for 164, tied for 15 and lost for 4. |
| The same, distant-concept texts | They fired "about 1% of the time", and 179 of 183 neurons never fired on them |
| A medium ConvNeXt, by activation strength | Removing the weakest 75% of activations takes accuracy from 72% to 71%. Removing the strongest 7% takes it to 4%. |

## Where the claims go beyond the evidence

- **The headline share has no reliability measure.** The 90% comes from preliminary audits, with no agreement between raters and no random-explanation baseline. The essay defers the method to its companion paper.
- **The share depends on thresholds.** It changes with what counts as "one thing", with how deep into the weak activations an audit reads, and with raw activations against percentiles. The essay says so itself: one score is "a broad pointer… rather than something precise".
- **Weak activations are untested.** The author writes: "We don't yet have a semantic test for weak activations that we trust." Whether most of a neuron's firing is clean stays open.
- **The title outruns the audits.** The author says the title "overstates the evidence, because we haven't audited everything". Recursive generalization isn't shown across a whole model, and attention is mostly outside its scope.
- **No peer review.** It is a company essay, and its strongest numbers come from the company's own tools.

The essay states most of these limits itself, which a reader should credit.

## Use in this repo

- **What the repo follows.** The `native-neuron-audit` skill takes the essay's reading habits: raw activations, both poles, long context, and a messy neuron as a possible tool failure. The repo's unit is the pole, read by its own sign, as the essay reads it.
- **The repo's shares are far lower, and measure something else.** Of 1,711 random audited poles, 25.1% were VERIFIED on their first reading, and 27.9% stand VERIFIED (`docs/analyses/registry-stats.md`). The two numbers aren't comparable. The essay counts poles that an auditor judges to have one main job. The repo counts poles whose explanation survives an adversarial review with hard negatives and fixed thresholds. A pole can have one job and still fail that review.
- **The essay's test resembles the repo's review.** Its blind maximum, near misses and distant concepts are close to the repo's held-out positives and hard negatives. Its own win rate, 164 of 183, is high. The difference from the repo's 25% may lie in strictness, in the models, or in the proposer. `docs/analyses/registry-stats.md` finds that the proposer moves the share more than the model does.
- **The replies are already reviewed.** Gao's reply argues that a fit to top examples doesn't explain a neuron, and that weak activations may mean something else (`not-already-clean.md`). The companion paper finds one mode in 47% of poles on Qwen3.6-35B-A3B (`neurons-as-an-interpretable-basis.md`). `neuron-papers-gallery.md` reviews the essay's gallery of 1,000 neuron papers.
- **A question for the maintainer.** Should the repo report a share like the essay's next to its VERIFIED share? That would mean the poles an auditor judges to have one main job, whether or not they pass review. It would show how much of the gap comes from the review's strictness. It needs a judgement rubric and a measured agreement, which the codebook of #3573 would give. This review opens no issue for it.
