# A Neuron Is Not a Feature, and a Feature Has No Edge

**Citation.** Daniel Koehler, "A Neuron Is Not a Feature, and a Feature Has No Edge: Building Elements in One Block of FLUX.2". arXiv 2612.31026, v1 18 December 2026. [Paper](https://arxiv.org/abs/2612.31026). DOI 10.48550/arXiv.2612.31026. Preprint, no venue given. The comments field says "31 pages, 15 figures, 5 tables".

- **Affiliation:** School of Architecture, The University of Texas at Austin.
- **Code and data:** [code](https://github.com/punktiert/latent-earth-one-block) and [census tables](https://huggingface.co/datasets/Punktiert/Latent-Earth-Microscope). The marks and the tables behind each number "will be released with the published paper".
- **Funding and tools:** we saw no funding statement. AI assistants wrote and ran the analysis code, proposed some controls, marked the elements as blind readers, and drafted and edited text. The author takes responsibility for the content.

**Status.** Planned. The registry audits language models, so it can't use the result directly. But the paper's random-direction baselines fill a gap in our probe comparison (#16252) and sharpen the null of #4019.

**Read.** On 2026-12-30. A model read the paper through a web-fetch subagent. It also downloaded the HTML of v1 and checked the numbers below against that text. So it has the main text in the source's own words. It also has the parts of Appendices A, B, D, E, G and H that this page cites. It read Appendices C and F only through the subagent's report. We did not see the figures' images, the PDF, the code or the data.

## Summary

**Claim.** In one early block of an image generator, a building element is neither a neuron nor a set of neurons. The author calls it "a graded profile that every method reads and none exhausts". The paper calls this superposition "in the sense of features that are not neurons". Whether the block holds more features than neurons "is not shown".

**Method.**

- **Model:** FLUX.2 [dev] with 4-bit NF4 weights. The block is s2, the third of 48 single-stream blocks. Its gated MLP has 18,432 hidden neurons with a signed output.
- **Reading:** the MLP's gated output at step 8 of 14, for each of the 2,304 image tokens ("cells") of an image.
- **Labels from outside:** vision-language models marked five elements in 307 images, with no activation in view. They marked 503 chimneys in 165 images. The author marked 25 of the images by hand as a check.
- **Threshold:** a neuron's 160th strongest image of 5,337. Later sections use bars set on unmarked cells, at one false alarm in 10, 100 or 1,000.
- **Shift:** the mean activation at chimney cells minus the mean at unmarked cells.
- **Direction baselines:** random directions, isotropic or scaled by each neuron's spread, and a random rotation of the basis.
- **Other baselines:** windows of the same shape on unmarked cells, and other neurons with similar spread.
- **Dictionaries:** six TopK sparse autoencoders of three sizes, fitted on 938 other images.
- **Intervention:** hold neurons or a direction at the image's mean in s2's MLP output, at all 14 steps. Twenty blind model readers then mark the 40 test images again.

**Findings, as the source reports them.** All are for chimneys in s2 at step 8, unless the row says otherwise.

| Setting | Result |
| --- | --- |
| Neurons above threshold at a tenth, a quarter, half of 503 chimneys | 82, 4, 0 |
| The 38 neurons found first: share of their above-threshold cells on a chimney | 87% (median) |
| The same 38 neurons: share of chimneys where each is above threshold | 16% (median) |
| Neurons at half of the chimneys, at one false alarm in 1,000, 100, 10 | 75, 801, 7,637 |
| Neurons that hold half of the shift's squared length | 65 (95% interval 50 to 78) |
| The same, for a random direction with the neurons' spreads | 223 |
| The same, for an isotropic random direction | 2,289 |
| The same for the chimney, with each neuron in units of its spread | 1,533 |
| Share of the shift on neurons that fall at a chimney | 51% (49 to 53%) |
| Chimney cells found at one false alarm in 1,000: best neuron | 21% |
| The same: chimney direction, 100 fitted neurons, best dictionary latent | 42%, 41%, 34 to 50% |
| Best rising neuron against best random direction, s0, s1, s2 (one split) | 26% and 40%, 38% and 35%, 41% and 29% |
| Best falling neuron against best random direction, s0, s1, s2 (one split) | 49% and 42%, 52% and 41%, 37% and 36% |
| Chimneys marked again, of 132: unchanged images | 127 |
| The same: 38 neurons held, 100 neurons held, chimney direction held | 128, 130, 121 |
| The same: controls of 38 other neurons, and of random directions | 123 to 127, and 118 to 124 |

A dictionary latent that both seeds find spreads over 150 to 230 neurons (median participation ratio). After a random rotation of the axes the figure is 6,145. For random directions with the neurons' variances it is 435. So the author calls the neurons a basis that is "privileged and not aligned".

## Where the claims go beyond the evidence

**The first headline depends on the threshold.** The abstract says that no neuron exceeds its threshold at half of the chimneys. That threshold is a rank, so a neuron can exceed it in at most 160 of the 5,337 corpus images. At one false alarm in 1,000 cells, 75 neurons respond at half of the chimneys, and none does at half of the unmarked windows. The best of them responds at 80% of chimneys and 2% of windows. The author reports both results, and Section 5 exists to remove the threshold.

**"No edge" has no positive control that we saw.** A count of values above a sliding bar has no step for most smooth distributions. A difference of means over noisy marks also gives every neuron some share. The paper does not show what these measures give for an element that a few known neurons hold. So they can't tell a profile with no edge from a small set plus noise.

**The marks are noisy, and that blurs the shift.** On the 25 checked images, the reader and the author agree on 59% of the cells that either of them marked. Wrong cells lower each reading and spread the shift. Only the chimney marks have this check.

**"Twice as well as the best neuron" is one split and one unit of count.** In 20 splits of all 307 images, the best neuron finds 44% of cells and 100 fitted neurons find 61%. By whole chimneys, the best neuron, the direction and the dictionary latents each find about three quarters. The author states both facts.

**The falling side is less special than the main text says.** Section 6 says that the best falling neuron reads chimneys about as well as the best rising one. In s2 that is 37% against 41%. But Appendix E gives 36% for the best random direction on the falling side. The main text does not repeat that control. The share of the shift on falling neurons does not rest on this comparison.

**"Not needed" covers one MLP output.** The edit touches one block of 56 and sets values to the image's mean. The input stream already separates chimney tokens, and 45 blocks follow. The direction's edit removes about 30% of the deviation norm at chimney cells. The author says that the counts "are readings, not causes".

**One block, chosen where the count is high.** The author states this limit, and also the 4-bit weights, the single full element and the single runs. We saw no untrained-model baseline. We also saw no correction for the number of comparisons.

## Use in this repo

**The precise-but-partial result matches ours.** [`probe-comparison.md`](../analyses/probe-comparison.md) also marks a concept by a rule that never sees the model. At the protocol's line, four VERIFIED Qwen2.5-0.5B poles have a false-positive rate of at most 0.008. They catch only 0.12–0.56 of the rule's positives. At a 1% false-positive rate a pole finds 0.33–0.70, and the dense logistic probes on the same layer find 0.95–1.00. So two very different models show the same pattern: a clean top, and a concept spread wider than the neuron.

**A VERIFIED verdict does not contradict the paper.** The verdict says that an explanation predicts when one pole fires. It does not say that the pole is the model's whole representation of the concept. The paper's title denies the second claim, not the first. A search from top examples misses most chimneys. Our review carries less of that risk, because the reviewer writes positive holdouts from the hypothesis, not from the scan. But the proposer still starts from the scan's top examples, so the explanation itself can inherit the bias.

**We already read both signs.** The paper warns that tables of maxima hide the falling half of a neuron. The registry audits each sign as a pole of its own, as the essay reviewed in [`already-clean.md`](already-clean.md) recommends. The dense probes in `probe-comparison.md` read signed activations too.

**Our native basis also beats a random one.** In [`native-vs-learned`](../../papers/native-vs-learned/README.md), 18 of 30 native poles of Qwen2.5-0.5B pass the review, against 1 of 30 units in a random rotation. The paper finds a smaller advantage by a different measure, and in block s0 a random direction beats the best rising neuron. The two tests differ in the model, the layer and the question. Ours asks whether a unit has an explanation that holds. The paper's asks whether a unit finds a given element.

**What would change: a random-direction floor for reading.** `probe-compare` has random-init floors, and its random directions control only the steering tests. It never asks how well the best of many random directions reads the concept. In this paper that floor is high: 29% against 41% for the best rising neuron in s2. Issue #16252 adds it.

**What would change: a fairer null for #4019.** That issue asks whether a layer's strongest directions sit on a few neurons, and compares them with a random rotation. Here the null's choice changes the answer by a factor of ten. Half of a random direction lies on 2,289 neurons, or on 223 once it has the neurons' unequal spreads. The chimney's 65 beats both, but by very different margins. We added this to #4019 as a comment.

**The causal results differ, and so do the tests.** In `probe-comparison.md`, removing one pole's write barely moves the concept's readout. That agrees with the paper. But removing the class-mean direction from the residual stream leaves only 0.08–0.72 of the readout's gap on Qwen. In the paper, holding the chimney direction in one MLP's output leaves the chimney in the image. We edit the whole stream after a block and read a later layer. The paper edits one MLP's output and reads the finished image. So neither result refutes the other.
