# Recursive Self-Improving Loopers

**Citation.** Eric E., Tensorbend.ai Research. The PDF prints the author's name only in this form. "Recursive Self-Improving Loopers: Local Loop-Dynamics Editing and Self-Improvement (Inkblot-2-mini)", 26 November 2026. It is a 4-page paper, `paper/main.pdf`, in the repository [eelbaz/Recursive-Self-Improving-Loopers](https://github.com/eelbaz/Recursive-Self-Improving-Loopers). The repository has one commit, dated 27 November 2026, by the login `eelbaz`. The edited model is [Ex0bit/Inkblot-2-mini](https://huggingface.co/Ex0bit/Inkblot-2-mini). **The repository shows no licence file, although the model card's metadata says Apache-2.0.** So this page quotes the repository but reuses none of its code. It is self-published, with no venue and no peer review. It states no funding and no use of tools. Its four references include `deterministic-weight-space-programming.md`'s source (Yao, arXiv:2611.34612).

**Status.** Planned. The fix plan (#5220) compares fixes built from a named mechanism, and this one edits weights after a diagnosis of one direction. No code, skill or protocol here depends on it. The maintainer designs the fix campaign, so this page reports evidence only.

**Read.** On 2026-11-29 a `web-fetch` subagent read the README, the commit history and the model card in their own text. It read them for this page's author, a model (Claude Opus 5.5). A second subagent fetched the PDF but couldn't read its compressed text. So the author extracted it with `pdftotext` and read all four pages, with Table 1, the references and the figures' text labels. We didn't see the figures as images. We didn't read the code, the tests, the result logs or the integrity audit. Quotes from the README and the card were capped at 125 characters.

## Summary

**Claim.** Inkling-2-Mini runs its layers 6–17 three times per token. Forcing a fourth pass breaks it. The paper traces the break to one direction at layer 17 that reverses sign on pass 3. A closed-form edit of the loop's control weights, with no labels and no gradients, makes passes 4 to 6 stable. Four generations of self-graded RL on the same small set of weights then improve the model, with every expert weight unchanged.

**Method.**

- **The model.** Inkling-2-Mini, a 24-layer mixture-of-experts model with 26.4B parameters, 3.4B of them active. Layers 0–5 run once, 6–17 three times, and 18–23 once.
- **The diagnosis.** On the untouched model, the paper records the hidden state after each pass of layers 6–17. It measures the cosine similarity between consecutive passes. At layer 17 the similarity between passes 2 and 3 falls to 0.172. One direction $v_1$ "carries 75.5% of the Pass 3 shift". Along it, layer 17 goes from −121.2 on pass 2 to +114.6 on pass 3. When a forced pass 4 feeds that state back, "the average MLP memory gate drops from +0.638 to +0.067". The paper doesn't say how $v_1$ was found.
- **FP-Solve, the closed-form edit.** On 48 unlabelled prompts, with gradients off, it records pass 3's outputs $Y^{(3)}$, pass 4's inputs $X^{(4)}$ and the inputs of passes 1–3. For each matrix of layers 6 to 17 it solves one ridge system, with a Cholesky factorisation. The system maps pass-4 inputs onto pass-3 outputs, with a $\lambda_{\text{keep}}$ term that keeps the change near zero on passes 1–3:

  $$
  \Delta W^\top = \left(\tfrac{1}{N_4} X^{(4)\top} X^{(4)} + \tfrac{\lambda_{\text{keep}}}{N_{1..3}} X^{(1..3)\top} X^{(1..3)} + \lambda_2 I\right)^{-1} \tfrac{1}{N_4} X^{(4)\top}\left(Y^{(3)} - Y^{(4)}\right).
  $$

  It edits 168 matrices: 48 memory-gate projections, the attention output projections and the MoE routers. That takes 353 seconds on one GPU. The README calls it a "null-space" solve, but the formula is a penalty, not a projection.
- **The self-improvement.** Four generations of GSPO, a sequence-level form of policy-gradient RL, update 326 tensors of loop control and routing.
  - *Sampling.* Each generation samples 6 answers to each of 96 math problems, across three loop modes. The author's own grader scores them.
  - *Reward.* Deeper modes earn a +0.35 bonus when they solve what 3 passes missed.
  - *Gate.* An update is kept only on a strict gain on 64 hidden problems, scored in 3 modes (192 checks). The top accepted generations are merged.
- **Evaluation.** Fixed public slices of n = 32 to 300, with greedy decoding and one run. LiveCodeBench and Terminal-Bench use their official verifiers.

**Findings, as the source reports them.**

| Result | Setting | Value |
| --- | --- | --- |
| Forced 4 passes on the base model | DeepScaleR-Test (n = 64) and GSM8K (n = 128) | 50.0% → 3.1%, and 93.8% → 3.1%. 95.3% of replies repeat to the token limit |
| FP-Solve, pass-to-pass similarity | Layer 17, passes 4–6 | 0.949, 0.972, 0.989 |
| FP-Solve, 4 passes | DeepScaleR-Test and GSM8K | 3.1% → 42.2% (27 of 64), and 3.1% → 95.3% (122 of 128), with 0.0% repeats |
| FP-Solve, 3 passes | GSM8K, ARC-Challenge (n = 300) and HellaSwag (n = 300) | GSM8K 93.8% → 96.9% (124 of 128). ARC 94.3% and HellaSwag 61.7%, unchanged |
| Final model, 3 passes | DeepScaleR-Test | 50.0% → 68.8% (44 of 64) |
| Final model, against base at 3 passes | GSM8K, MMLU (n = 285), ARC and WinoGrande (n = 300) | GSM8K 94.5% (+0.7). MMLU 83.5% (+1.0). ARC 94.0% (−0.3). WinoGrande 67.0% (−1.7) |
| The hidden gate | 192 checks | 57.8% → 62.5% over four generations |
| Weights changed | Whole model | 327 tensors, a mean change of 0.84%. No expert weight changed |
| Terminal-Bench Core | 10 tasks, 4 passes | 0 → 6 of 10 solved |

**Where the claims go beyond the evidence.**

- **The diagnosis is correlational.** The paper shows that the direction flips and that the memory gate drops. No experiment patches $v_1$ alone, to cause the loops on 3 passes or to cure them on 4. FP-Solve edits 168 matrices, so its success doesn't show that the one direction is the cause. There is no random-direction or random-edit control.
- **Small samples, one run, no intervals.** Most slices have 32 to 128 items, and Terminal-Bench has 10. Many gains are one to four items: LiveCodeBench +2 of 32, GSM8K +1 of 128 at 3 passes. The paper calls its slices "modest", and says that no one has reproduced the work.
- **The gate may overlap the tests.** The 64 hidden problems and the 96 training problems have no stated source. Nothing says that they are disjoint from DeepScaleR-Test or the other slices.
- **The table's gain column mixes models and passes.** "vs. Base 3P" takes the best of FP-Solve or the final model, at 3 or 4 passes.
  - WinoGrande's +1.3 is FP-Solve's 3-pass score. The final model is at −1.7.
  - The Olympiad's +14.1 uses the final model's 4-pass score. At 3 passes it is +12.5.
  - GSM8K's +3.1 is FP-Solve's, and the final model is at +0.7.
- **Counts that disagree.** The text says that GSPO updates 326 tensors and that 327 change. It rounds 353 seconds to 5.8 minutes, where 5.9 is nearer.
- **A failure that the default doesn't hit.** The 4-pass collapse happens only under the paper's own override. The model runs 3 passes by default, as the paper says.

## Use in this repo

- **A fix from a named mechanism, but not tested as one.** The paper diagnoses one direction and then fixes the loop with a closed-form edit, as ROME and AlphaEdit do. Here, `papers/rome-keep/` tested a ROME edit on pythia-70m against random rank-one edits of the same norm. Above the edit layer, ROME flips 25 of 870 pole readings, against 40 for the random edits. This paper has no such control. So it can't say whether its edit is better than any edit of the same size to the same tensors. `fixing-models.md` asks for a fix whose target the explanation names. Here the target is a direction, and the edit is fitted to the whole loop.
- **Its own pass as the target.** FP-Solve fits pass 4 to pass 3's outputs on unlabelled prompts, and keeps passes 1–3 near unchanged. That is a form of pseudorehearsal (`rehearsal-and-pseudorehearsal.md`) and of Learning without Forgetting's distillation (`learning-without-forgetting.md`), in closed form. Like them, it constrains outputs. ARC and HellaSwag stay the same at n = 300, but that can't show drifts of under about 3 points, and it says nothing about units.
- **An edit in a separate place.** Only control tensors change, and every expert weight is the same. The #4782 synthesis (`interference-weight-programming-and-lora.md`) argues that an edit confined to a separate part interferes less. This paper is weak evidence for that: WinoGrande falls 1.7 points after the RL step, and ARC 0.3.
- **Units that the registry could explain.** The memory gates and routers are units with one value per token. A gate's drop from +0.638 to +0.067 is the kind of reading that a pole's explanation describes. But the registry has no looped or mixture-of-experts model. `docs/moe.md` covers what adding one would need.
- **Related pages.** `deterministic-weight-space-programming.md` reviews the closed-form, forward-only editing that the paper cites. `alphaedit.md` projects an edit into a null space. FP-Solve's edit has a penalty instead.
