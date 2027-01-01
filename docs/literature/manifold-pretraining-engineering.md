# Manifold pretraining engineering: right geometry, right time, right place

**Citation.** Yihuai Hong (New York University and NYU Shanghai), Hanxi Ma (NYU Shanghai and Peking University) and Chen Zhao (NYU Shanghai). "Manifold Pretraining Engineering: Right Geometry, Right Time, Right Place". [arXiv:2611.38504](https://arxiv.org/abs/2611.38504), version 1 of 28 November 2026, 32 pages, under CC BY 4.0. Preprint, no venue given. The code is at [github.com/yihuaihong/manifolds](https://github.com/yihuaihong/manifolds), under MIT. 70 trained models are at [huggingface.co/YihuaiHong/manifold-pretraining-engineering](https://huggingface.co/YihuaiHong/manifold-pretraining-engineering), under MIT, with the OLMo-2 tokenizer under Apache 2.0. The paper states no funding and has no acknowledgements or statement of AI use. The README offers a Claude Code command that reproduces the work.

**Status.** Planned. #8274 would audit the number neurons of the paper's released 53M models, trained with and without the helix prior. One of them passed every check of `open-interpretability model-check` here. No code, skill or protocol here depends on the paper yet.

**Read.** On 2026-12-01, a model (Claude) read the whole PDF from its extracted text: every section, Appendices A to K and Tables 1 to 16. It also read the HTML version, the project page's text, the README and the licence. It read the model card, the list of model files and one model's configuration. It didn't see the figures as images, the project page's charts, the code or the pre-registration files. The project page and the model card disagree with the PDF on some numbers. This page takes the PDF's.

## Summary

**Claim.** Interpretability has found the shapes on which models represent some concepts, such as a helix for numbers. A training loss can pull a concept's residual-stream states towards that shape, early in training. Then the model learns tasks on the concept faster and generalises further. Its cost to language modelling is small.

**Method.**

- **The loss.** $L_{geo} = 1 - \mathrm{CKA}(H_L, F_G)$, averaged over chosen layers. $H_L$ holds the residual-stream states of a concept's items after layer $L$. $F_G$ holds each item's point on the target shape, and CKA is linear centred kernel alignment. Each prior is added to the task loss with its own weight $\lambda$, for example 5 for the pretraining helix.
- **The shapes.** The number helix has periods 2, 5, 10 and 100, plus a linear term. Other targets are circles for months and weekdays, a line for orders, a sphere for places, a lattice, a torus and a grid. A shuffled helix, which maps each number to another number's point, is the control.
- **The timing.** The prior runs all the time, in a window, by default 5% to 40% of training, or until the task's accuracy passes 0.5.
- **The models.** OLMo-2-style models are pretrained from scratch, at 53M to 1.07B parameters, on up to 1.2B tokens of FineWeb-Edu mixed with addition problems. LoRA fine-tunes of intermediate OLMo-2-7B checkpoints are the second setting. Pythia checkpoints from 160M to 12B give a third, for the effect of timing.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| 53M, 2% arithmetic, held-out addition, 8 seeds (§4.1, Table 9) | 18.4% without the prior, 69.9% with it. The prior's lift is positive in 8 of 8 seeds. |
| 53M, 7% arithmetic, a shuffled helix against none (Tables 8, 15) | 23.6 points worse, in 0 of 8 seeds better |
| 53M, numbers 700–999 never seen in arithmetic, prior on the embedding rows (App. I) | 98.9% against 1.7–5.0% in four settings, and at most 11.3% in later ones. The authors say this case "does not meet the criteria" of their main tests. |
| OLMo-2-7B checkpoint, 7,000 pairs, LoRA (§5.1) | 50% accuracy after 900 steps against 4,150. 99.9% against 61.9% after 10 epochs. |
| Cost to language modelling (App. F) | 0.0065–0.0079 more bits per byte at 53M and 300M tokens, and none detectable after 1.2B |
| Lift against model size, 8 sizes (§4.1, Table 13) | +1.66 points per e-fold of size, p = 0.096 |
| Mean-ablate the torus prior's answer subspace at layer 5, six-prior model (App. J) | Another concept's accuracy falls by 45.6 and 43.9 points, from two pairs of runs, post hoc |
| Snap representations onto the shape at inference (App. D) | At most +2 points, at OLMo-2 1B, 7B and 13B |

## Where the claims go beyond the evidence

- **One skill and small models.** Arithmetic on numbers up to 999 is the only skill with the full technique. Pretraining stops at 1.07B parameters and about 23 tokens per parameter. The authors say both, and they name the main open question: whether the result holds at trillions of tokens.
- **The control places a wrong shape, not none.** The shuffled helix shows that the right mapping matters. It doesn't show how much a neutral regulariser would give, which the authors also note.
- **Weaker evidence in places.** Six-prior runs above 53M have three seeds per size. The size trend's test has a power of 0.47–0.63. Several analyses are post hoc, including the ablation in the table above.
- **The page and the card overstate some results.** Several numbers on the project page and the model card differ from the PDF. For example, the page says "within 0.4%" where the paper gives a range, and the page reports a run that isn't in the paper.

The authors pre-registered the main tests, held back seeds, used Holm correction where they planned it, and state most of these limits themselves.

## Use in this repo

- **It works on the residual stream, not on neurons.** The loss, the probes and the ablations all read residual-stream states after a block. The paper never looks at MLP neurons or SAE features. So it says nothing about whether a helix prior makes number neurons cleaner, or only moves the residual geometry. That is the question #8274 asks.
- **The released models fit our harness.** `open-interpretability model-check` on `fig1-53m-2pct/helix-prior` passed every check that the harness needs. It found 6 layers of 1,536 gated SiLU neurons, and ablation moved the logits. The release also has a no-prior and a shuffled-helix model trained the same way, and pairs at other sizes. So #8274 can audit number poles in both models, with the same agents and review, and compare how many pass review. The models are not configured. No new model joins until the configured ones reach `coverage_target`, so the audits stay out of the registry, as in `papers/lora-units`.
- **A bag of heuristics against a helix.** `arithmetic-bag-of-heuristics.md` finds that models do arithmetic with many neuron-level heuristics. A residual-stream helix and neuron heuristics can both be present, since the neurons can read the helix. The paper cites Nikankin et al. once and doesn't test it. If the prior gives cleaner number neurons, #8274 would show it. If it gives the same mix of heuristics, then the gain comes from the residual stream.
- **The multi-dimensional feature check.** `harness/scoring/manifold.py` tests whether a pole and its top 5 partner poles put a word family on a circle or a line. The families are weekdays, months and the numbers one to twelve. The paper's targets are richer: a helix with several periods, scored by CKA. A CKA score against a target shape could be added to that check, for example the twelve numbers against a helix. That changes the audit, so it needs a calibration with a null first. This page records it only as an idea, with no issue.
- **A geometry written by a loss.** The repo's routes to change a model work on weights: LoRA, merging and patches (`interference-weight-programming-and-lora.md`, `task-arithmetic.md`). This prior is another route: a loss on activations that writes a chosen geometry. For #6891, a CKA term could hold a VERIFIED family's geometry in place during a fine-tune. #6891 protects single poles by their gradients, so this would be a different design. The question of whether to try it is the maintainer's.
