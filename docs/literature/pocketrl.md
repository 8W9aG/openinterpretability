# PocketRL: training a 7B language model with reinforcement learning on one RTX 5090

**Citation.** Stephen Chung and Wenyu Du (DualverseAI). "PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090". [arXiv:2611.37942](https://arxiv.org/abs/2611.37942), version 1 of 27 November 2026, 20 pages, under CC BY 4.0. Preprint, no venue given. The code is at [github.com/dualverse-ai/pocketrl](https://github.com/dualverse-ai/pocketrl), under Apache 2.0, and the trained models are on Hugging Face. The paper states no funding and has no acknowledgements.

**Who did the work.** The arXiv comment says the paper is "Part of the Autonomous Research Program". Section 6 explains this. An autonomous agent ran on the authors' platform, rStation. It "found the methods introduced in this paper, including ActGRA and the quantized rounding remainder, and built the original code base". The authors then "reproduced and extended the experiments outside rStation, using more models and more seeds". They also rewrote the paper and restructured the code. So an AI agent made the method, and people chose it, checked it and wrote it up.

**Status.** Planned. #8264 would use its trainer for one RL run on Qwen2.5-0.5B, then check which VERIFIED explanations keep, as `papers/sequential-tuning` does for supervised fine-tunes. Its code supports Qwen2 and Qwen2.5 on Linux with CUDA, so it can run on our CUDA machine. It supports none of the repo's other models, GPT-2 and Pythia-70m.

**Read.** On 2026-12-01, a model (Claude) read the whole paper from the PDF's extracted text: Sections 1 to 6, the references and Appendices A to F. It also read the abstract page, the project page, the Autonomous Research Program page, and the repository's README and licence. It saw values that appear only in figures through the text. It didn't see the agent's original rStation write-up, the source code or the model cards.

## Summary

**Claim.** Reinforcement learning with verifiable rewards (RLVR) can fine-tune a 7B language model on one 32 GB consumer GPU, with no offloading. It costs a small part of the usual price. Two memory savings make this possible. A low-rank gradient projection, fitted to each layer's input activations, shrinks the optimizer state, as LoRA's low-rank updates do. And 16-bit weights carry their rounding error in a few extra bits, so no float32 master copy is needed.

**Method.**

- **ActGRA.** For each linear layer, a random sketch of the layer's input activations from the current batch gives a rank-128 basis $Q$ by QR. The gradient is computed directly in that basis, and the optimizer keeps its first moment there, with one second-moment scalar per row. Each step updates the weight by $U Q^\top$, so its input side lies in the span of $Q$. The basis is fitted again every 8 updates. It applies to the attention and MLP matrices.
- **The rounding remainder.** Each weight is stored in bfloat16, plus a signed 4-bit count of sixteenths of the gap between adjacent bfloat16 values. An update is added in float32 with the stored remainder, rounded back to bfloat16, and the new remainder is kept by stochastic rounding. That is 2.5 bytes per weight, and inference reads the same bfloat16 weights.
- **Setup.** Qwen2.5-Math-1.5B, Qwen2.5-Math-7B and Qwen3.8-27B are trained on mathematics with verifiable rewards. Each is scored by avg@8 at temperature 1 on six test sets: MATH-500, AIME 2024 and 2025, AMC 2023, Minerva Math and OlympiadBench. The baselines are dense training, LoGRA's random projections and released models of the same size. Costs use GPU rental prices collected on 25 November 2026.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Memory held across a training step, Qwen2.5-Math-7B (Table 1) | 113 GiB to 18 GiB (−84%). Optimizer state falls from 56.74 to 0.61 GiB. |
| Full run, 7B, 500 updates, 3 seeds (Table 3) | Six-set mean 43.0 (SE 0.2) for ActGRA, 41.8 for LoGRA, 40.1 for dense training. $4.71, 7.3 h, peak 22.5 GiB on one RTX 5090. |
| Full run, 1.5B, 700 updates, 3 seeds (Table 3) | 32.9 for ActGRA, 32.5 for LoGRA, 30.3 for dense training. Peak 15.8 GiB. |
| 100 steps of 16 prompts × 8 answers (Table 2) | 1.5B: 14.3 GiB on one RTX 5090. 27B: $23.59 on four, against $102.82 for LoGRA on eight H100s. |
| Gradient kept by the projection, 1.5B, rank 128 (Figure 5a) | 45.5% with ActGRA, 7.3% with a random basis, against the 7.35% that Proposition 1 predicts |
| Basis swapped for a random one, 1.5B (Figure 5b, one run) | MATH-500 at update 500 falls from 68.2% to 55.4% |
| Remainder removed, 1.5B (Figure 5c, one run) | MATH-500 at step 500 falls from 69.05% to 60.9%. The 4-bit and 8-bit remainders and float32 master weights perform alike. |
| Activation share in the top 128 directions (Figure 7) | 67.7% of the squared norm. Across 42 matrices, it correlates with the gradient kept at Pearson 0.94. |

## Where the claims go beyond the evidence

- **One domain and one model family.** Every result is mathematics on Qwen models. The authors say so: "Our empirical evidence is limited to six mathematics test sets evaluated on one model family".
- **Why compression beats dense training is a guess.** ActGRA scores above dense training at both sizes. The paper suggests that the low-rank step "reduces fitting to noise in the sampled rewards", but tests nothing that would separate that from other causes.
- **The ablations are single runs.** The basis swap, the remainder test and the rank and learning-rate sweeps have no seeds or intervals. The main comparisons have three seeds and a standard error, but no test.
- **What RL changes is not measured.** The paper measures how much of each batch's gradient the basis keeps. It doesn't measure how low-dimensional the total weight change is over a run, or what the run forgets outside mathematics.
- **Costs depend on rental prices.** The dollar figures are averages of quotes on one day, which the authors note.

## Use in this repo

- **A run that fits our hardware, on one model.** The trainer supports Qwen2 and Qwen2.5 and needs Linux, CUDA and PyTorch 2.6 or later. Our CUDA machine has an RTX 4070 Ti with 12 GB. The smallest peak that the paper reports is 14.3 GiB, for 1.5B, so Qwen2.5-1.5B likely doesn't fit. Qwen2.5-0.5B has about a third of the weights, and it may fit. That is untested, so #8264 starts with a memory check. GPT-2 and Pythia-70m are not supported, and neither is Apple's GPU.
- **What it would add to the keep tests.** `papers/sequential-tuning` found that 74% of Qwen2.5-0.5B's 362 reproducing VERIFIED explanations keep after three supervised fine-tunes. No test here covers RL. One RLVR run on Qwen2.5-0.5B would give the RL point, on the same 362 poles. That relates to #6890 (LoRA) and #6891 (a fine-tune that guards the poles), and to the claim that RL forgets less (`rls-razor.md`).
- **A prediction about which units can change.** This step is ours, not the paper's. For a down projection, the input is the vector of neuron activations, so $Q$ spans the top directions of that vector. One step changes neuron $i$'s output weights by $U q_i$, where $q_i$ is row $i$ of $Q$. So a neuron with little weight in the batch's main activation directions gets a small update. A neuron that rarely fires on the training data should keep its output weights. #8264 can test this with no extra run: it can compare each pole's change with its share of the fitted basis.
- **Low-rank, but not LoRA.** LoRA fixes one low-rank subspace for the whole run, through two trained factors. ActGRA takes a new subspace from the activations every 8 steps, so the total change can have a higher rank. The paper reports that LoRA scored the same as ActGRA (68.8%) at 1.5B, but ran out of memory at 7B. `papers/lora-units` found that rank-1 adapter directions pass review far less often than native neurons, 1 of 20 against 12 of 20. ActGRA adds no new units, so that result doesn't carry over.
- **It is not evidence that RL is steering.** `rl-post-training-is-steering.md` covers diffusion transformers, and PocketRL never measures whether an RL update is one direction. A 128-rank step that keeps 45.5% of the gradient is low-rank per step, not a constant shift.
- **The rounding remainder doesn't bear on our weight edits.** The repo loads models in float32 by default, and its weight edits check each weight after the edit. The remainder fixes small updates that bfloat16 rounds away. That matters only for a record or a training run in bfloat16.
