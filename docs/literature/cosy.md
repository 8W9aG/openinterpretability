# CoSy: Evaluating Textual Explanations of Neurons

**Citation.** Laura Kopf (TU Berlin, BIFOLD), Philine Lou Bommer (TU Berlin, UMI Lab ATB Potsdam) and Anna Hedström (TU Berlin, UMI Lab, Fraunhofer HHI). Sebastian Lapuschkin (Fraunhofer HHI), Marina M.-C. Höhne (UMI Lab, University of Potsdam) and Kirill Bykov (TU Berlin, BIFOLD, UMI Lab). "CoSy: Evaluating Textual Explanations of Neurons". arXiv [2405.20331](https://arxiv.org/abs/2405.20331), v1 of 30 May 2024 and v2 of 5 December 2024. NeurIPS 2024.

- **Code.** [github.com/lkopf/cosy](https://github.com/lkopf/cosy). The paper names no separate release of its generated images.
- **Disclosures.** Funding from the German BMBF (Explaining 4.0), EU Horizon Europe (TEMA), EU Horizon 2020 (iToBoS) and the state of Berlin (BerDiBa). The tools are SDXL 1.0-base, Stable Cascade, CLIP-ViT-B/32 and LPIPS. The paper discloses no writing tool.
- **Mismatches.** The arXiv page gives no venue. The venue comes from the v2 source, which uses the NeurIPS 2024 camera-ready style. The issue's source link, an aitopics.org listing, was not used.

**Status.** Planned. Our reviewer already does CoSy's main step for text: it writes inputs from the explanation, and the harness measures the unit on them. #13804 adds CoSy's threshold-free score of those inputs against random corpus text, as a report.

**Read.** On 2026-12-17 a subagent read the paper for this page's author, a model (Claude Opus 5.5). The fetch tool gave only a summary, so the subagent read the arXiv TeX source of v2. That gave the source's own text for the whole main text and every appendix section, with all tables. It did not see the figure images, so the per-layer numbers in Figure 4 are missing here. It did not read the rendered PDF, v1, the code or the OpenReview page.

## Summary

**Claim.** A textual explanation of a neuron can be scored without people, and without reference to how it was made. Generate inputs from the explanation, and test whether the neuron fires more on them than on natural control inputs.

**Method.**

- **Explanation.** A text s that describes "an input that strongly activates the neuron". It can be one concept, a logical combination of concepts or free text.
- **Inputs.** A text-to-image model makes 50 images per explanation. The default is SDXL with the prompt "realistic photo of a close up of [concept]". For Places365 the prompt is "photo of [concept]".
- **Control.** The validation images of the dataset that the model was trained on.
- **Activation.** The neuron's channel, average-pooled over space.
- **Scores.** AUC is the Mann–Whitney statistic of the generated images' activations against the control's: 0.5 is chance and 1 is perfect. MAD is the mean difference of the two sets, divided by the control's standard deviation.
- **Benchmark.** MILAN, CLIP-Dissect and INVERT explain 50 random neurons in the second-to-last layer of each of six vision models. The models are ResNet18, ResNet50, ViT-B/16 and DINO ViT-S/8 on ImageNet, and DenseNet161 and ResNet50 on Places365. A layer study on ResNet18 adds FALCON, with settings that the authors changed so that 50 neurons have explanations.
- **Checks of the method.** The authors compare prompts and generators by CLIP similarity to real images. They score the true class label of 50 output neurons against random class labels. They also repeat the score with 10 generator seeds.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Output neurons, true label against random label, AUC (four models) | 0.98–0.99 against 0.44–0.49 |
| Output neurons, true label against random label, MAD | 6.46–13.12 against −0.19 to 0.09 |
| The same with the class removed from the control set, random-label AUC | 0.49–0.52 |
| ResNet18 output neurons, 6 classes, 10 seeds, AUC | 0.9984 ± 0.0007 |
| ImageNet ResNet18 avgpool, AUC: MILAN, CLIP-Dissect, INVERT | 0.61, 0.93, 0.93 |
| ImageNet ResNet50 avgpool, AUC | 0.44, 0.95, 0.96 |
| ImageNet ViT-B/16, AUC | 0.53, 0.78, 0.89 |
| ImageNet DINO ViT-S/8 layer 11, AUC | 0.59, 0.95, 0.73 |
| Places365 DenseNet161, AUC | 0.56, 0.82, 0.85 |
| Places365 ResNet50, AUC | 0.65, 0.92, 0.94 |
| Best prompt for ImageNet, CLIP similarity to real images (SDXL) | 0.72 ± 0.08 |

Each benchmark AUC is a mean over 50 neurons, with standard deviations from 0.06 to 0.28. The authors say that MILAN is "close to random guessing", and that explanations score higher in later layers.

## Where the claims go beyond the evidence

- **Vision only.** Every model is an image classifier. The title says "neurons", but the paper tests no language model, and it leaves NLP to future work.
- **The generator is part of the score.** A bad score can come from the explanation or from a text-to-image model that can't draw the concept. The authors state this limit, with abstract concepts such as "white objects" as the example. They test the generator only on class names, which a generator draws well.
- **Last layers only.** The benchmark uses the second-to-last layer. Explanations of early layers score near chance for every method, and the paper can't say whether the explanations or the score fail there.
- **A favourable null.** The random baseline uses output neurons and class labels, where the true label is known and strong. It does not test a random explanation of a hidden neuron.
- **Statistics.** Results are a mean and standard deviation over 50 neurons. There are no intervals, no tests and no corrections. Only the stability test varies seeds, and it uses 6 classes.
- **One method may suit the score.** INVERT chooses its explanation by AUC, so it may score well on CoSy's AUC. The authors say this themselves.
- **Upper tail only.** Like the methods it scores, CoSy asks only whether the inputs drive the neuron high. An explanation broader than the neuron, which also fires on other inputs, scores well if its generated images fire it.

## Use in this repo

- **The reviewer already generates inputs from the explanation.** The positive holdouts are new texts that the claim says should fire the unit. The harness measures the unit on each of them (`docs/PROTOCOL.md` §3 step 5). This is CoSy's step 1 with a language model in place of SDXL. The repo has no generator problem of CoSy's kind: the inputs are text, and the model reads them directly.
- **Our verdict also tests the side that CoSy leaves out.** Two thirds of the 30 probes are hard negatives, near-misses that the claim says must not fire the unit. CoSy has no such test, so a broad explanation passes it. The specificity gate is the repo's answer to that gap.
- **Our verdict thresholds where CoSy ranks.** A probe passes when its peak reaches 0.25 × the unit's scale. CoSy compares whole activation distributions with AUC and MAD, against natural inputs. So a holdout set that fires the unit, but below the line, fails sensitivity here, and CoSy would still score it above chance. #13804 reports CoSy's AUC and MAD for the positive holdouts against random corpus windows, with another unit's holdouts as the null. It is a report and changes no verdict.
- **Detection and fuzzing are a different test.** `open-interpretability score` gives a judge corpus windows and the explanation, and asks which windows fire. It tests whether the explanation predicts natural activity, which CoSy does not. The null-explanation control ([`null-explanation-control.md`](../analyses/null-explanation-control.md)) found that an empty or borrowed explanation scores exactly 0.50 with the Haiku judge. CoSy's random-label AUC of 0.44–0.52 is the same kind of null.
- **No decision for the maintainer.** #13804 is a report, so the decision rule and `PROTOCOL_VERSION` do not change.
