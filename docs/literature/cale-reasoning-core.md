# Cale experiments on a Qwen4 reasoning core

**Citation.** Shonu (@shonuudle), *Cale_Experimentation*, branch `feat/qwen4-35b-bookmark-core`. [Project notes](https://github.com/ParkingSoman/Cale_Experimentation/blob/896370a30bb4111aea0c57e3449b20917deccc0e/CURRENT_FOCUS.md) at commit `896370a`, 23 December 2026, after the [22 December post](https://x.com/shonuudle/status/2135200646123209096). Research log, no peer review. The notes name H100 and Apple M5 hardware. We found no affiliation or funding statement.

**Status.** Not applicable. The study ranks ways to compress a layer. Our audits test whether an explanation predicts when a unit fires.

**Read.** On 23 December 2026 a research agent retrieved the original notes, [field log](https://github.com/ParkingSoman/Cale_Experimentation/blob/896370a30bb4111aea0c57e3449b20917deccc0e/research/qwen4_35b_lab/decomposition/avengers_results/FIELD_LOG.md), [geometry script](https://github.com/ParkingSoman/Cale_Experimentation/blob/896370a30bb4111aea0c57e3449b20917deccc0e/research/qwen4_35b_lab/decomposition/nt_30k_xray.py), [selector](https://github.com/ParkingSoman/Cale_Experimentation/blob/896370a30bb4111aea0c57e3449b20917deccc0e/research/qwen4_35b_lab/decomposition/hyperlab/hyper_select.py) and [solver](https://github.com/ParkingSoman/Cale_Experimentation/blob/896370a30bb4111aea0c57e3449b20917deccc0e/research/qwen4_35b_lab/decomposition/hyperlab/hyper_solver.py). We checked the summary table, depth and backbone tests, priorities, phases 1B and 2E, band tests and error calculations in the original files. No result relies on a summary alone. We could not read the X thread or find the geometry and band JSON files in that revision. We did not run the checkpoints.

## Summary

**Claim.** The project asks how much reasoning a model can keep when it loses most of its routed channels and much factual recall.

**Method.** Qwen4-35B-A3B combines attention, DeltaNet and a mixture of experts. The project ranks groups of 32 SwiGLU channels and cuts most of them. It keeps much of the backbone, including the shared expert. The notes put the intact backbone alone at about 1.4 billion parameters.

The layer 15 test compares the original channels with a shared Tucker basis and separate singular value decompositions (SVD) for each expert. On half B, `rel_raw_B` divides the norm of the output error by the norm of the parent model's routed output. Lower values mean a closer match.

For whole models the project fits weights to calibration traces with ridge regression and a Cholesky solve. This changes the weights without stochastic gradient descent. The log tracks relative error after the fit (`rel_chol`) and inspects transcripts from 12 tasks.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Layer 15, 8,704 channels at width 2,048, target 53.48 million parameters | Raw error 0.6979 |
| Same layer, Tucker widths 512, 768 and 1,024 | Raw error 0.7425–0.8179 |
| Same layer, per-expert SVD, ranks 27–84 | Raw error 0.9273–0.9840 |
| Phase 1B, 86 traces and a wider ridge search | On V10 the model joined two CSV files and replaced its sum of 60 with the calculator's 102. On V6 it dropped the URL scheme. |
| Phase 2E, 2.9648 billion parameters, no routing fallback | Mean fitted error fell to 0.6380. V1 passed but V10 regressed. Layer 39 kept 31 of 256 experts. Some file and search tokens got zero routed output. |
| Restore parent layers in av5 | Layers 0–11 repaired subtraction, 12–27 repaired a parity example and 20–39 restored a search call. |
| DeltaNet output projection at rank 512 | Median error reached 29.9% across 30 layers. The model lost file extensions and digits when it copied text. |
| Later depth sweep, 36, 32, 26 and 24 layers | The project's Irred score fell from 0.991 to 0.937, 0.785 and 0.449 respectively. |

## Where the claims go beyond the evidence

**Selection uses evaluation data.** The geometry script fits projection axes on half A but passes the full trace lists to the channel scorer. The ridge solver chooses the penalty with the lowest error on B. Neither result gives an independent final test.

**The budgets differ slightly.** The log calls them identical. The script lists 52.8–53.1 million parameters for SVD and rounds Tucker counts down to whole groups. One layer without a random channel control, repeated seeds or intervals gives little evidence for a general advantage.

**Forgetting a fact does not guarantee abstention.** Phase 1B records an abstention on V7. The later notes distinguish zero trivia leaks on 13 prompts from zero clean abstentions on 13 prompts. A wrong answer can count as a success on the first measure.

**Several changes can explain a failure.** Routing, depth and fitted weights vary across runs. The restored bands overlap. The transcripts show where a repair helped but cannot isolate separate populations for facts and reasoning.

## Use in this repo

**Keep the two comparisons separate.** Our [GPT-2 small baseline](../analyses/transcoder-baseline.md) verified explanations for 37 of 40 live transcoder features and 20 of 40 positive neuron poles. A basis can preserve the output of a layer yet make individual units hard to explain.

**Keep selection separate from prevalence.** Our `neuron-family-triage` skill marks targeted choices as manual. A channel that survives pruning may simply serve a frequent route. Survival alone gives no reason to label it a reasoning neuron or change random sampling.

**Test copying directly.** Our `attention-head-audit` skill breaks the copy in repeated sequences for negative examples. The `activation-patching-practice` skill distinguishes restoring a signal from removing it. A change to a whole DeltaNet projection cannot establish that one attention head must carry the signal. We keep the current controls and decision rule.

**Compare the spread of reasoning across prompts.** Our [reasoning study](../../papers/reasoning-core/README.md) took the top 50 components per prompt in four dense models. Across 24 reasoning prompts the union covered 444–524 components, against 380–506 for 24 factual prompts. Each model used more distinct components for reasoning. A small checkpoint can still recruit different units for different problems.
