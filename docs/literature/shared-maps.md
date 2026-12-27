# Shared Maps, Thin Veneers, and Pinpoint Switches

**Citation.** Jioh Jung, Sungkyunkwan University. *Shared Maps, Thin Veneers, and Pinpoint Switches: The Internal Geometry of Meaning, Alignment, and Surgical Control in Language Models*. [arXiv:2612.33897v1](https://arxiv.org/abs/2612.33897v1), 21 December 2026. Preprint, no venue given. Section 8.4 links [mlxcel](https://github.com/ziozzang/mlxcel) and [livectl](https://github.com/ziozzang/livectl). The [source archive](https://arxiv.org/src/2612.33897v1) includes data, scripts and Lean proofs according to Jung. Jung reports help from Google Antigravity and Claude Code with code, proofs and writing. We found no funding statement.

**Status.** Not applicable. The steering tests use a different way to select units. Neither repair project (#5220 and #5238) remains open.

**Read.** On 23 December 2026 a model and its research agent checked the abstract and passages from the [PDF](https://arxiv.org/pdf/2612.33897v1). We read selected methods, results, tables, the Figure 4 caption, limitations, reproducibility notes and tool disclosures in Jung's words. We used no summary-only numbers. We did not inspect all sections, figure panels, appendices or archive files.

## Summary

**Claim.** Models can agree on which concepts resemble each other while using different coordinates. Jung argues that a few directions govern refusal and one channel can tip a decision near a boundary.

**Method.** Jung compares the angles between concept vectors across ten model families from five labs. Controls account for sentence embeddings and the geometry of untrained transformers across ten seeds. A second test compares stock and OpenUncensored Qwen4-35B-A3B in BF16. A third ranks channels by how strongly they can shift a target after removing directions that matter for unrelated prompts. Jung calls this method LC-SOLI.

**Findings, as the source reports them.** KL divergence measures how much the intervention changes the first-token distribution on prompts where behaviour should stay the same.

| Setting | Result |
| --- | --- |
| 30 concepts, 34 pairs across labs | Pearson correlation between similarity patterns ranges from 0.7386 to 0.9760. With controls, 14 pairs give 0.5160 to 0.8232. |
| Qwen4, Figure 4 | Centred kernel alignment is 0.9934. The rank-two subspace captures 6.7902 times the energy of the isotropic baseline on the guard contrast. |
| Qwen4, Table 8 | Dense and sparse rank-two edits both give compliance on 6 of 6 targets. Benign KL falls from 0.4404 to 0.0814 nats. |
| Table 17, mean across Gemma-4-E4B-it, Qwen4-35B-A3B and Muse-Glimmer-1.5-30B | Target gain and KL are 0.00278 and 0.01320 for selection by signal-to-noise ratio. Additive LC-SOLI gives 0.00875 and 0.00986. |
| Same three models | A one-sided clamp gives 0.00727 gain and 0.00638 KL. Dense steering at eight sites gives 0.01358 gain and 0.03479 KL. |

## Where the claims go beyond the evidence

**The denominator matters.** Table 8 counts 32 channels at each of 52 sites. That gives 1,664 of 163,840 activation coordinates across 80 sites (1.02%). The fraction says nothing about the share of model weights that encode alignment. Jung acknowledges the small test sets and sensitivity to prompt format.

**The effects differ in size.** Table 17's clamp cuts KL by a factor of 5.45 but achieves only 54% of the dense gain. The table gives no confidence intervals or correction for multiple comparisons. Section 8.4 lists seed 20261217 for the latest runs.

## Use in this repo

**Test both sides of a decision.** Our [neuron steering tests](../../.claude/skills/neuron-steering-tests/SKILL.md) compare five neutral prompts at baseline, after ablation and at one, two and four times peak activation. A neutral prompt may sit far from a decision boundary. A useful check would vary one clue until the answer changes, then compare the same clamp on either side. A switch there would show control over that choice. It would give little evidence that the neuron stores the concept.

**Match the repair before comparing interference.** For #5220 and #5238, the relevant outcome is how often a repair survives new phrasings. Table 8 tests many channels and Table 17 compares a clamp with dense steering. Neither ranks a native neuron against a low-rank repair at equal success. Such a comparison would need separate prompts to tune strength, random units as controls and full answers on unrelated tasks.
