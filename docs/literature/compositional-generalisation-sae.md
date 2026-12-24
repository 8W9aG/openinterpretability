# Stop Probing, Start Coding: Why Linear Probes and Sparse Autoencoders Fail at Compositional Generalisation

**Citation.** Vitória Barin-Pacela and Shruti Joshi, with equal contribution, of Mila and DIRO, Université de Montréal. Isabela Camacho of Santa Clara University. Simon Lacoste-Julien of Mila and DIRO, Université de Montréal, a Canada CIFAR AI Chair. David Klindt of Cold Spring Harbor Laboratory. "Stop Probing, Start Coding: Why Linear Probes and Sparse Autoencoders Fail at Compositional Generalisation". [arXiv:2603.28744](https://arxiv.org/abs/2603.28744). Version 1 is from 30 March 2026 and version 2 from 7 October 2026. We read version 2. The arXiv comment says it is accepted at UAI 2026 and that version 2 adds a corrigendum. The paper gives the venue as Proceedings of the 42nd Conference on Uncertainty in Artificial Intelligence, PMLR 337:364–412. [Code](https://github.com/shrutij01/compositional-sparse-ood). The authors acknowledge the Canada CIFAR AI Chair program, an NSERC Discovery Grant and Mila's compute. We found no tool disclosure. The issue that asked for this page calls the work "Pacela et al.". The first author's surname is Barin-Pacela.

**Status.** Not applicable. Its results are on synthetic data with a planted dictionary, and on sparse-probing accuracy in Gemma-2-2B and Pythia-70M. The repo audits units one at a time and does not probe dictionary codes. It informs follow-up #15542, which the companion page plans ([`sae-amortisation-gap.md`](sae-amortisation-gap.md)).

**Read.** On 2026-12-24, by this page's author, a model (Claude Opus 5.5), through a web-fetch subagent. It read the abstract page and the HTML of version 2 in four parts by offset. We have Sections 1 to 5, the table captions and values, Appendices A to E, the corrigendum and the references in the source's own text. We did not see the figures, only their captions. We did not read version 1 or the PDF.

## Summary

**Claim.** Under a compositional shift, test data combine latent variables in ways that training data did not. There, a linear probe and an SAE both fail to generalise. Per-sample sparse coding with the true dictionary does generalise. With a learned dictionary, the bottleneck is the dictionary, not the encoder: better inference on an SAE's dictionary does not close the gap.

**Method.**

- **Data.** A linear mixing model y = Az, with k active latents in [0, 1] and a Gaussian A with unit-norm rows. Training data hold the first latent together only with latents 2 to n/2. Test data pair it with latents n/2 + 1 to n. The task label is whether z1 > 0.5.
- **Methods.** FISTA with the true dictionary as an upper bound. DL-FISTA, which learns its own dictionary by alternating minimisation. ReLU, JumpReLU, Top-K and matching-pursuit SAEs. FISTA on an SAE's frozen decoder, and FISTA warm-started from SAE codes. A ridge-regression linear probe trained on the true latents.
- **Metrics.** MCC of matched code columns, accuracy of a logistic probe on the codes, dictionary cosine, and support precision and recall.
- **Language models.** SAEBench sparse probing on 8 classification datasets, with 4,000 training and 1,000 test examples each. Pythia-70M-deduped, layer-4 residual stream, and Gemma-2-2B, layer-12 residual stream. This test is in-distribution only.

**Findings, as the source reports them.**

| Setting | Result |
|---|---|
| True dictionary, all scales tested | MCC "≥0.95", out-of-distribution accuracy "≈0.97" (Section 4.1) |
| DL-FISTA at d_z = 10,000 | MCC "∼0.3" |
| DL-FISTA against the probe, d_z ≤ 500 | Out-of-distribution accuracy 0.92 against 0.83 |
| Data sweep, d_z = 100, k = 10 | DL-FISTA MCC from "∼0.5" at 100 samples to "∼0.98" by 1,000. Top-K and ReLU SAEs plateau "around 0.35–0.45" |
| Same sweep, accuracy at ≥ 1,000 samples | DL-FISTA 0.88 against the probe's 0.68 |
| Frozen-decoder and refined FISTA, k = 10 (Figure 10 caption) | About 0.15–0.40 MCC, against about 0.75–0.95 for DL-FISTA |
| Support precision, d_z = 5,000, k = 10 | ReLU 0.009, JumpReLU 0.005, Top-K 0.03 |
| Gemma-2-2B, mean test accuracy over 8 datasets, 3 seeds, s.e. | DL-FISTA 95.79 ± 0.06, linear probe 95.62 ± 0.04, Top-K SAE 94.63 ± 0.05 |

## Where the claims go beyond the evidence

**The compositional failure is shown only on synthetic data.** The language-model test is in-distribution. The authors say it "establishes feasibility and ordering, not the OOD failure mode", and that compositional splits for natural text are future work.

**The probe baseline is supervised.** The linear probe regresses onto the true latents. The SAEs and DL-FISTA see no labels. The authors note that this can overstate the probe's generalisation.

**The text contradicts itself on two numbers.** Section 4.1 gives the true-dictionary MCC as "≥0.95", and the conclusion gives "≥0.83". Section 4.1 has DL-FISTA lead up to d_z = 500, and the conclusion says 1,000. Table 3 has no model column, and its caption does not match its single "SAE" row.

**The synthetic results have no seeds or intervals.** The captions give sample sizes but no error bars. The language-model gaps have three seeds and standard errors, with no test. The DL-FISTA lead over the probe on Gemma is 0.17 points.

**Credit.** The authors state that MCC mixes dictionary quality and encoder quality, and they separate the two with the frozen-decoder test. They released the code. They publish a corrigendum for errors in version 1.

## Use in this repo

**The repo does not probe dictionary codes.** The learned-basis baseline audits single latents by scan, explanation and adversarial review (`docs/dictionaries.md`). Out-of-distribution probing accuracy on codes is not a quantity that any analysis here reports.

**The bottleneck finding sets the prior for #15542.** That issue measures our stored latent probes with sparse codes on each frozen decoder. This paper's frozen-decoder FISTA stays far below a good dictionary. If that holds for our transcoders, the latent verdicts will change little, and the encoder is not what drives research question 3.

**Our scan text is not a compositional split.** The positive holdouts and hard negatives are new text, but nothing in the review makes them combine features that the scan never combined. The unseen-text test in `papers/native-vs-learned/` is the nearest check. It reads other parts of the same corpus, which is not the shift that this paper defines.

**No neuron arm.** The paper studies residual-stream SAE features and planted latents. It says nothing about MLP neurons, so it does not bear on the native arms.
