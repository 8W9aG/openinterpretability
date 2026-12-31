# Circuit overlap on the Penguins task

**Citation.** Daniel Palamarchuk, Zhongzheng Xu and Sarah Wiegreffe, University of Maryland, College Park. *Revisiting and Expanding Circuit Overlap Metrics via a Compositional Penguins Task*. [arXiv:2612.35319v1](https://arxiv.org/abs/2612.35319v1), 21 December 2026. Preprint, no venue given. Footnote 1 redacts the code and data link. We found no funding or writing tool disclosure.

**Status.** Not applicable. The paper compares tasks within one model. Our registry tracks membership over time and our sister search tests one task across models.

**Read.** On 23 December 2026 a research agent read the abstract and the [full HTML](https://arxiv.org/html/2612.35319v1). It read sections 1–5, limitations, references, appendices A–H, tables and captions in the authors' words. No section relied on a summary alone. We checked the main tables separately. We did not inspect the figure images or PDF.

## Summary

**Claim.** How well one circuit covers another can predict how well it performs the other's task. The direction of transfer matters. A comparison across all layers can hide the contribution of a few layers.

**Method.** The authors vary the number of penguins from two to five, the attribute (age, height or weight), six queries and three prompt corruptions. This gives 144 variants. The main 48 use a corruption that changes the target. A query can ask for a name or a number. The authors also test transfer to tasks with boxes and colours.

They use EAP-IG with TransformerLens to extract circuits from Qwen3-1.7B with one example in the prompt. They set a faithfulness threshold of 0.85. Jaccard divides the number of shared edges by the size of the union. Weighted recall from A to B sums the smaller absolute attribution on each shared edge and divides by B's total absolute attribution. The denominator changes when A and B trade places.

**Findings, as the source reports them.** Table 2 compares overlap with cross-task faithfulness. Each cell gives the Pearson correlation followed by the Spearman rank correlation.

| Change and number of directed pairs | Jaccard | Recall | Weighted recall |
| --- | --- | --- | --- |
| Penguin count, 138 | 0.40 / 0.37 | 0.34 / 0.31 | 0.47 / 0.46 |
| Attribute, 92 | 0.51 / 0.47 | 0.55 / 0.47 | 0.52 / 0.59 |
| Name and number queries, both directions together, 24 | −0.07 / 0.12 | −0.33 / −0.32 | −0.92 / −0.72 |

In Table 3 the authors replace the first two layers of the name circuit with those from the number circuit. The edge count rises from 4,477 to 4,618. Faithfulness rises from 0.14 to 0.77 on Box-OT but only from 0.21 to 0.31 on Box-BT.

## Where the claims go beyond the evidence

**Direction alone does not guarantee transfer.** Plain recall trails Jaccard on count changes. Even weighted recall reverses sign across query types. The authors flag the narrow task range and the lack of repeated samples within each variant.

**Pairs share circuits.** Appendix F drops six count pairs and four attribute pairs after infinite scores. We found no seed list, confidence intervals or correction for multiple comparisons. The table cannot establish that a difference of 0.01 will persist.

**A layer swap changes several things.** The authors acknowledge the coarse intervention. The swap also adds edges. We found no random circuit control that isolates their identity from their number. Section 4.2 gives a maximum of 0.73 where Table 3 reports 0.77 for Box-OT.

## Use in this repo

**Keep identity separate from transfer.** In #4283 and #4284, `openinterpretability/circuit_ids.py` uses a Jaccard threshold of 0.5 for members across builds. A small cluster inside a much larger one could have perfect recall in one direction. That would hide growth that matters for the registry.

**Check what the two sets share.** In #4440, `openinterpretability/crossmodel/circuit_sisters.py` counts shared units and tests necessity against random sets. The [first sister search](../analyses/sister-circuits.md) took 100 GPT-2 units and tested the task on three other models. It used 64 random sets per comparison that matched layer and unit type. A mapping between heads or neurons supplies no common edge weights for the paper's recall.

**Test reuse within a model first.** A useful comparison would hold the model fixed and vary one prompt attribute. Measure faithfulness in both directions and report each direction separately before pooling. The current sister study has one source task, so it cannot make that comparison.
