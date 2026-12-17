# Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?

**Citation.** Anton Korznikov and Andrey Galichin (equal contribution), Alexey Dontsov, Oleg Rogov, Ivan Oseledets and Elena Tutubalina. "Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?". [arXiv:2602.14111](https://arxiv.org/abs/2602.14111), version 1 of 15 February 2026 and version 2 of 2 November 2026. Preprint, no venue given. Version 2 gives these affiliations: HSE University (Korznikov, Dontsov, Tutubalina), Applied AI Institute (Galichin, Rogov) and MTUCI Safe AI Lab (Rogov). Version 1 gives none. Code is at [github.com/AntonKorznikov/sanity-checks-saes](https://github.com/AntonKorznikov/sanity-checks-saes), created on the day of version 2. The authors state no specific funding and no competing interests. GPT-4o-mini writes and scores the feature descriptions for the autointerp metric.

**Mismatch.** The arXiv abstract page still shows the abstract of version 1 ("only 9%"). The text of version 2 says "7–9%". Version 1 uses the ICML template and version 2 has a NeurIPS checklist, but neither states an acceptance. Section 4.1 says the code "will be available", and the checklist says that it "is available". Trained SAEs come "upon acceptance".

**Status.** Planned. The registry's learned-basis comparison has a trained dictionary and a random rotation, but no dictionary trained around random directions. #13573 adds a frozen-decoder transcoder arm, as this paper proposes.

**Read.** On 2026-12-16 a `web-fetch` subagent read the paper for this page's author, a model (Claude Opus 5.5). It downloaded the arXiv HTML of both versions and converted it to text. It had version 2 in the source's own words: the abstract, Sections 1 to 6 and the checklist. It also had Appendices A to J with every text table. It also had most of version 1. Nobody saw the figures, so numbers that exist only in figures are not here. That includes the ReLU SAE results and the TopK results on real activations. Nobody read the PDF, the code or the full reference list.

## Summary

**Claim.** Standard SAE metrics can't tell a trained SAE from one whose directions stay random. On synthetic data with known features, three of four architectures reach about 71% explained variance but recover only 7–9% of the true features. On real activations, SAEs with a frozen random decoder or encoder score close to fully trained SAEs on interpretability, sparse probing and causal editing.

**Method.**

- **Synthetic data.** 3,200 ground-truth directions on the unit sphere in 100 dimensions, with an expected 20 active per sample. The SAEs have 3,200 latents and a target L0 of 20. A feature counts as recovered when some decoder column has a cosine above 0.8 with it.
- **Models and sites.** The residual stream of Gemma-2-2B at layers 12 and 19, and of Llama-3-8B at layer 16.
- **SAEs.** BatchTopK, JumpReLU and ReLU SAEs, and TopK in an appendix. Expansion factor 32, with L0 from 80 to 320. Each trains on 500 million OpenWebText tokens in 512-token contexts. All variants share their start, data order and settings.
- **The random baselines.** Each is still an SAE trained on the real activations. Only one part stays near its random start:
  - **Frozen decoder.** The decoder vectors stay at their random start. The best start samples from the activations' covariance and normalises.
  - **Soft-frozen decoder.** Each decoder vector may move only to a cosine of 0.8 with its start.
  - **Frozen encoder.** The encoder vectors stay random, so the start fixes what triggers each latent. The thresholds and the decoder train.
- **Metrics.** Explained variance. Autointerp: GPT-4o-mini explains 200 random live latents at L0 = 160 and then classifies 50 active and 50 inactive texts. SAEBench sparse probing on the top 1 and top 5 latents. RAVEL causal editing.

**Findings, as the source reports them.** Every number is from the HTML text of version 2.

| Setting | Result |
| --- | --- |
| Synthetic, variable feature rates | Explained variance 0.71 for all four. TopK recovers 43% of the features, and JumpReLU, BatchTopK and Matryoshka "only 7-9%" |
| Synthetic, constant feature rates | BatchTopK: "only 3 out of 3200 true features" above 0.8 cosine. TopK: 99.9% |
| Abstract, trained against the best baseline per metric | Interpretability 0.87 against 0.90, sparse probing 0.69 against 0.72, causal editing 0.73 against 0.72 |
| Autointerp, BatchTopK, Gemma layer 12 | 0.88 soft-frozen against 0.90 trained |
| Explained variance, JumpReLU, L0 = 160 | Trained 0.85, soft-frozen 0.79, frozen decoder 0.58, frozen encoder 0.60 |
| Gemma layer 12, BatchTopK, L0 = 160, 3 seeds | Trained: variance 0.852, top-1 probe 0.721, RAVEL 0.720. Soft-frozen: 0.785, 0.659, 0.728. Frozen decoder: 0.570, 0.692, 0.554 |
| Best frozen against trained, six model and SAE settings (Tables 3–5) | Explained variance 7.3–13.1% lower, top-1 probe 0.2–9.5% lower, RAVEL from 2.7% lower to 2.3% higher |
| Welch tests, trained better than frozen, 3 seeds | Significant in 30 of 30 variance comparisons, 21 of 30 top-1 probe and 20 of 30 RAVEL |
| RAVEL at Gemma layer 19 and Llama layer 16 | Every variant, trained or frozen, about 0.48–0.53 |

## Where the claims go beyond the evidence

- **"Match" is wider than the authors' own tests.** The abstract says the baselines match trained SAEs "across all standard evaluation metrics". Appendix D finds the trained SAE better with significance in 30 of 30 variance tests and in about two thirds of the others. The headline numbers pair each metric with the baseline that does best on it.
- **One headline number is not in the body.** The abstract gives 0.87 for interpretability, and Section 4.2 gives 0.88 for the soft-frozen SAE.
- **Autointerp has one run and no interval.** It scores 200 latents per variant once, with one LLM, at one L0.
- **RAVEL separates nothing at two of three sites.** At Gemma layer 19 and Llama layer 16, every variant scores near 0.5. So "matching" there says little.
- **The frozen baselines are still trained SAEs.** A trained encoder can select from a large random dictionary. The paper shows that the metrics reward that selection, not that the features are random. The authors say so, and call this selection a hypothesis, not a result.
- **Two degenerate runs go undiscussed.** Llama layer 16, JumpReLU with a frozen decoder, gives explained variance "0.000 ± 0.000" and chance probes. Gemma layer 12, JumpReLU with a frozen encoder from the covariance start, gives −0.017.
- **The synthetic test assumes independent features.** The authors state this limit, and they say that a realistic setting "would only increase the difficulty".
- **Three seeds, no correction.** The main sweeps have one seed. The tables have three, and the 90 Welch tests have no correction for multiple comparisons.
- **The authors state their scope.** They don't test transcoders or crosscoders, and "do not claim numerical gaps transfer". They call the work "a critique of current evaluation methodology, not a verdict against SAEs".

## Use in this repo

- **The registry already has the paper's cheapest null, and its verdict separates the arms.** The rotated-basis null ([`null-calibration.md`](../analyses/null-calibration.md)) audits Haar-random directions in Qwen2.5-0.5B's MLP hidden space with no training. 1 of 30 random directions reached VERIFIED, against 18 of 30 native poles. Random units failed on specificity, because the reviewer's hard negatives fired.
- **The untrained-model null also separates.** [`untrained-null.md`](../analyses/untrained-null.md) audited GPT-2 poles on trained and on random weights. 9 of 20 trained units reached VERIFIED, against 2 of 20 random ones. The paper's metrics score each latent on its own top texts. The registry's reviewer writes hard negatives after seeing the explanation. Our reading: that adversarial step is why our verdicts separate where the paper's autointerp does not. [`random-transformers-autointerp.md`](random-transformers-autointerp.md) makes the same point for random models.
- **The repo's own scores are more like the paper's metrics.** [`untrained-scores.md`](../analyses/untrained-scores.md) found that detection and embedding scores barely separate trained from random GPT-2. So a claim that rests on `open-interpretability score` alone needs the paper's caution.
- **The learned-basis comparison has no frozen arm.** On GPT-2 small, 37 of 40 live transcoder latents reach VERIFIED, against 20 of 40 positive poles ([`transcoder-baseline.md`](../analyses/transcoder-baseline.md)). The paper's frozen-decoder SAE sits between that trained dictionary and the rotated basis. Its write directions are random, but a trained encoder picks when each one fires. #13573 trains a frozen-decoder transcoder for Qwen2.5-0.5B with `scripts/train_transcoders.py` and audits its latents next to #12943's arms. If the frozen arm verifies about as often, the latents' high rate says little about what training found.
- **The paper's argument applies less to the native arm.** A native neuron is part of the model, not fitted to its activations. So no encoder can choose it from a random set. The question the paper raises is about the dictionary arm.
- **The synthetic result bears on dictionary fit as a quality measure.** [`dictionaries.md`](../dictionaries.md) reports each preset's fit as variance explained. The paper shows that 71% explained variance can come with 7–9% of the true features recovered. So the presets' fits don't show that their latents are the model's features.
- **No question for the maintainer.**
- **Related pages.** [`massive-activations-saes.md`](massive-activations-saes.md) reviews another way an SAE's metrics hide a poor fit. [`transcoders.md`](transcoders.md) reviews the transcoders behind the GPT-2 arm.
