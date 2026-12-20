# Weight-Space Programming Needs a Standard Library

**Citation.** Chandrahas Aroori and Kirah Sapong (both "Independent Research"). "Weight-Space Programming Needs a Standard Library". Preprint, no venue given. The text has no date. We read the [authors' repository](https://github.com/Exorust/wsp-toolkit) at commit `ca2afba7`, of 16 December 2026, which holds the LaTeX, the code and the results under the MIT licence. The repository also holds an anonymised version for ICLR, marked as under review. We found no arXiv version, no funding statement and no tool disclosure.

**Status.** Planned. #15111 would test an edit of this kind as a new arm of the fix ladder, as part of #5240. #15110 added shape and finite-value checks, like those of its `check-patch`, to our patches. No skill or protocol here depends on the paper.

**Read.** On 2026-12-20 this page's author, a model (Claude Opus 5.5), read a clone of the repository. From the LaTeX source, it read all of `main.tex` verbatim, with its appendices. It also read the code of `rank1-steer` and `check-patch`, part of the README, and the released results file `paper2_master_summary.json`. We ran none of the code, and we did not install its agent skill or its MCP server. We did not see the PDF, the drawn figures, the other modules or the website.

## Summary

**Claim.** Coding agents fail at weight edits because they must write the numerical code themselves. A small library of tested edit commands makes them more reliable and cheaper, and lets small models match larger ones.

**Method.**

- **The toolkit.** `wsp_toolkit` has nine tools that use no gradients and no forward pass. They rank layers, read weights, steer, compress for hardware, and check a patch. Agents reach them through a Python SDK, a command line (CLI) or an MCP server.
- **The steering edit.** `rank1-steer` changes a SwiGLU MLP's input matrix, `up_proj`, by $\Delta W = u v^\top$.
  - $v$ is a ridge discriminant. It separates the residual states of failing prompts from those of clean and background prompts.
  - $u$ is a ridge solve through `down_proj`, scaled by the mean gate. It moves the layer's output towards a target direction and protects the background states.
  - The target is the clean mean minus the failing mean, or one token's unembedding (`--target-text`).
  - The caller supplies the residual states, so the edit does need activations that someone recorded.
- **The patch check.** `check-patch` reads a file of weight deltas. It fails on values that are not finite, on wrong shapes, on unknown keys and on an all-zero delta. It reports the rank, the sparsity and the relative Frobenius norm, and it warns when that norm is above 1. It runs no model.
- **The test.** WeightBench (Marasini et al., 2026) gives an agent a checkpoint and a limited number of activation reads. The score runs from 0 to 1 and combines task accuracy, kept MMLU accuracy, sparsity and compute. A timeout or a forbidden forward pass scores 0.
- **Arms.** The task alone (raw), a written guide with no code (hints), and the toolkit through the SDK, the CLI or MCP.
- **Models.** The agents are Claude Sonnet 5.5, Claude Haiku 5.5 and gpt-6-astra, on 20 tasks. The paper counts 222 verified runs and 12 timeouts. The loop tasks edit Qwen3.5-0.8B.

**Findings, as the source reports them.** Values are WeightBench scores, with the SD over runs.

| Result | Setting | Value |
| --- | --- | --- |
| Reasoning-loop fix, variant 3 | Sonnet | Raw 0.1096 ± 0.1752 (n = 3), CLI 0.5422 ± 0.0122 (n = 2), SDK 0.3621 (n = 1), MCP 0.0307 ± 0.0391 (n = 3), hints timed out |
| Same, earlier CLI runs | Before the authors changed the tool's inputs | 0.0000 and 0.0339 |
| Loop fix, variant 1 | Sonnet, CLI n = 1 | Raw 0.0337, CLI 0.2732, other arms 0 |
| Loop fix, variant 2 | Sonnet | Raw 0, hints 0.2398, SDK 0.2536, CLI 0.0080 |
| Loop fix, variant 4 | Sonnet | MCP 0.1096, other arms 0 |
| Loop fix, all variants | Haiku, 7 runs that all called the tools | 0.0000 in every run |
| Dead-neuron pruning | Haiku, n = 3 | Raw 0, hints 0.2525, each toolkit arm 0.7576 |
| 6-bit outlier migration | Haiku | Raw 0, hints 0.1593, CLI 0.1969 |
| What was enough | 28 pairs of task and model | The written guide in 10, the toolkit needed in 4, neither in 14 |
| Runs that called the toolkit | By interface | CLI 50 of 54, MCP 35 of 49, SDK 23 of 39 |

The paper reports no MMLU values apart from the score. The released results file has them for each loop run. We took the next table from that file.

| Sonnet run, variant 3 | Accuracy before → after | Loop rate before → after | MMLU before → after |
| --- | --- | --- | --- |
| CLI, the two later runs | 0 → 0.533 and 0.517 | 0.933 → 0.417 and 0.333 | 0.56 → 0.56 in both |
| SDK, which called no tool | 0 → 0.383 | 0.933 → 0.483 | 0.56 → 0.52 |
| Best raw run | 0 → 0.300 | 0.933 → 0.917 | 0.56 → 0.55 |
| Best MCP run | 0 → 0.083 | 0.933 → 0.883 | 0.56 → 0.495 |

**Where the claims go beyond the evidence.**

- **The headline is two runs on the development task.** The authors changed the tool's inputs after two CLI runs failed on variant 3, then reported the next two. They state that the changes were developed on this task.
- **The gain does not carry to the sibling tasks.** The same CLI scores 0.0080 on variant 2 and 0 on variant 4. Variant 1 rises to 0.2732, in one run.
- **A run that used no tool did well.** The SDK run on variant 3 scored 0.3621 with no verified call to the toolkit. So part of the gain can come from the prompt or the guide, or from chance.
- **The raw baseline is noisy.** Its three runs scored 0.0171, 0.3117 and 0. With an SD above the mean, "4.9 times raw" is not a stable ratio.
- **The edit has no control of its own.** No run compares `rank1-steer` with a random direction of the same norm, or with the same edit at another layer. The scores measure an agent with a tool, not the edit.
- **Zero variance is a property of the tool.** A deterministic command gives the same answer each time. Three equal runs are not three independent samples.
- **The README renames a measure.** It calls 92.6%, 71.4% and 59.0% a "pass rate". In the paper they are the share of runs that called the toolkit.
- **The released results file is partial.** It lists 194 runs, against 222 in the paper. Other files hold more gpt-6-astra runs, and we did not reconcile the counts.

The authors state other limits themselves. Several GPU rows are one run, and an expired login spoiled 13 runs. They also say that the toolkit solves how to compute an edit, but not where to apply it.

## Use in this repo

- **`rank1-steer` would be a new arm, not a copy of one.** Every weight arm of our ladder writes output weights (`openinterpretability/fix/arms.py`). Those are `W_O` of heads (A and D) or `W_out` of MLPs (B, C and F). None writes the MLP's input weights. The nearest arm is F, our MEMIT and AlphaEdit, which is also closed-form. But F fits a target for each prompt with 40 Adam steps, and `rank1-steer` needs recorded states only. The patch format can already hold the edit, as a `lowrank_add` on `W_in`.
- **It does not fit pythia-70m as written.** The solve for $u$ uses a SwiGLU gate, and pythia-70m's MLP has none. #15111 plans a version that uses the activation's mean slope, with random directions of the same norm as controls.
- **Its interference can't be compared with our arms yet.** The only side effect measured is MMLU, which the two good runs left at 0.56. Our ladder measures token KL on ordinary text and counts the explanations that a fix breaks. On that scale, full-rank MEMIT fixes 0.374 of unseen failures at a token KL of 0.0014. The chosen stack fixes 0.841 at 0.011 (`papers/explanation-guided-fixes/`). An unchanged MMLU score does not show that the units kept their meaning.
- **Our patches lacked the checks of `check-patch`.** We tested four bad deltas on a tiny random GPT-2, before #15110.
  - A delta with a NaN or an infinite row sealed, exported, and passed `zero_start_check`. The check asked whether the gap was above a limit, and that is false for NaN.
  - A delta with one row in place of eight also passed, because it broadcast to every row.
  - A delta with a wrong input width failed, but only with a raw PyTorch error.

  Since #15110, hooks and the export refuse all four with an error that names the op. All 16 stored patches pass the new checks.
- **VERIFIED units are an untested answer to "where".** The authors name localisation as the gap, and the registry says what each unit does. But our own result is a caution. On pythia-70m, the best fix at the MLPs that the explanation named resolved 0.878 of unseen failures, at a token KL of 0.043. The early MLPs, which it did not name, resolved 0.923 at 0.033. No setting at the explanation's sites is on the frontier. So an explanation shows how an error arises, and that need not be the best place to edit. #5240 asks this question in its first experiment.
- **The guide is a cheap control for agent work.** The written guide alone was enough in 10 of 28 pairs. A test of a tool for our proposer or reviewer agents should include an arm with instructions only.
- **Related pages.** `rikiyat-weight-space-programming.md` covers the work that named the method and first edited the Qwen3.5-0.8B loop. `deterministic-weight-space-programming.md` removes the agent and keeps a fixed set of closed-form operators. This paper keeps the agent and gives it the operators. `interpretable-weight-space-programming.md` and `weight-space-programming-without-transformers.md` write whole small models instead of edits.
