# Are Feature Discovery Algorithms Geometrically Biased?

## Citation

Se Eun Choi and Paul Breiding (University of Osnabrück, equal contributions).
[Are Feature Discovery Algorithms Geometrically Biased?](https://arxiv.org/abs/2612.35140v1)
Preprint, version 1, 21 December 2026. No venue given.
The German Research Foundation funded project 445466444. The authors give no tool disclosure.
Their [code and results](https://github.com/sChoiKr/FeatureDiscoveryConditioning) use synthetic data.

## Status

**Not applicable.** Our audits test explanations of individual units. The recovery test needs the true contributions of each feature, which we lack for language models.

## Read

On 27 December 2026 a model subagent read the [PDF](https://arxiv.org/pdf/2612.35140v1) as text, including the appendices, captions and tables.
I checked the methods, limitations and numerical comparisons against that text. No section came only as a summary. I did not inspect the plots.

## Summary

**Claim.** A dictionary can make features look easier to separate than they really are. Even a unique decomposition can change sharply with small changes in the input.

**Method.** The condition number κ measures this sensitivity. The authors add Gaussian contributions from five blocks and noise to make synthetic observations.
In the plane and line experiment they train on 200,000 points in 64 dimensions.
They compare block-sparse featurizers, a subspace-aware autoencoder and a signed TopK sparse autoencoder with and without clustering.
They match candidates to known contributions by reconstruction score and check whether candidates split or merge features. A run can do both.

**Findings.** A lower reconstruction error can accompany a false merger.

| Setting | Result |
| --- | --- |
| Plane and line, vanilla block-sparse featurizer, Table 6 | At κ = 1 all six runs recover both features. At κ = 20 five runs merge them with median reported κ = 1.0. The sixth splits the plane. |
| Same geometry, κ = 20, clean initialization, standard training data, Table 5 | Training cuts validation error from 7.09 to 4.14. Mergers rise from zero to three in three runs. |
| TopK, three lines or two planes, 128, 256, 512 or 1,024 directions, Table 10 | At each width and geometry all three runs succeed at κ = 1. None succeed at κ = 3, 5, 10 or 20. |
| True decoder, known active blocks, κ = 20, plane and line never active together, Table 1 | Relaxing the encoder consistency constraint cuts loss from 10.866 ± 3.071 to 1.917 ± 0.005 (mean ± standard deviation over three seeds). |

The authors also show how two circles can have distinct tangent directions even where their spanning planes share a line.
Replacing the circles with planes can therefore destroy local identifiability.

## Where the claims go beyond the evidence

**The theorem gives a possible mechanism.** The noise bound assumes that noise does not affect which blocks fire.
The authors report that fresh noise changes that selection on 24% of TopK validation examples and 25% with a threshold.
In Table 1, fitting error falls by 8.87 and the noise term by only 0.076. The encoder can improve the fit without moving the decoder.

**The control isolates geometry within a simulation.** The authors tune learning rates at κ = 1 and keep them fixed as κ rises.
Table 10 gives three runs per setting without confidence intervals or multiple comparison corrections.
As the authors note, these counts cannot estimate how often trained networks exhibit such errors.

## Use in this repo

**A passing explanation describes the unit we tested.** In [Native neurons against learned dictionaries](../../papers/native-vs-learned/README.md), 37 of 40 active transcoder latents pass on each model.
The positive neuron poles score 20 of 40 on GPT-2 small and 30 of 40 on Qwen2.5-0.5B.
A latent could respond predictably to one part of a feature that the dictionary split. Its explanation could pass even then.

**The rotation control asks a different question.** On Qwen, 18 of 30 native poles pass against one of 30 after random rotation.
That comparison tests how the choice of basis affects explanation success. Neither basis supplies known source features.
We cannot infer geometric recovery from that gap or transfer the synthetic merger rates to transcoders. No verdict rule changes.
