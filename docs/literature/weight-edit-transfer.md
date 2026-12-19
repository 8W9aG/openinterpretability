# You Can Move Weight Edits from a Tiny LLM to Models up to 64× Bigger

**Citation.** Kohsuke Ide, Rikiya Takehi, So Minesawa, Shumpei Takezaki, Yoshihiro Fukuhara, Hirokatsu Kataoka and Yutaka Satoh. "You Can Move Weight Edits from a Tiny LLM to Models up to 64× Bigger". Blog post, kohsukeide.github.io, December 2026, CC BY 4.0. [Post](https://kohsukeide.github.io/blog/posts/weight-edit-files/), with a second page, [more results](https://kohsukeide.github.io/blog/posts/weight-edit-files/more-results.html). A PDF, `assets/weight-edits.pdf`, has a creation date of 8 December 2026. Code: [KohsukeIde/next-token-diffs](https://github.com/KohsukeIde/next-token-diffs) (MIT). A blog post, no venue. The fetched text gives no affiliations and no funding. **Data not released:** the README says the edit files on Hugging Face are "coming soon". **Mismatch:** the README's model list leaves out OLMo-2, SmolLM2 and Phi-4-mini-reasoning, which the post uses. The loop fix that the post moves came from an AI agent, "GPT-6 Astra", in [Sparks of Weight-Space Programming](rikiyat-weight-space-programming.md). Rikiya Takehi is an author of both posts.

**Status.** Planned. The fix campaign (#5220) makes a fix on one model and measures its interference. This post moves a fix to larger models and measures side effects only on benchmarks. No code, skill or protocol here depends on it. The maintainer designs the fix campaign, so this page reports evidence only.

**Read.** On 2026-12-09 a `web-fetch` subagent read both pages of the post in their own text. It fetched again at offsets until no part came back as a summary. It also read the code repository's README and file list. It read them for this page's author, a model (Claude Opus 5.5). The PDF came back only as metadata. It looks like a browser print of the post, but we did not read its text. We saw the figures only as captions and the numbers in their tab labels. We did not read the code, the configs or the tests.

## Summary

**Claim.** An edit to the weights of a small model can move to models of the same family up to 64× larger. No one edits the large model's weights by hand. Two methods do it. A rotation writes the edit with no gradient steps. A file of next-token log-ratios trains the large model in about 300 steps.

**Method.**

- **Edits.** Four edits, mostly to Qwen3.5-0.8B:
  - the agent's loop fix, which subtracts one direction from 131,072 weights in two MLP layers.
  - a MEMIT edit that plants a false rule about 80 people.
  - a Shakespeare-style fine-tune.
  - two Deletion Tuning RL updates, on Qwen2.5-0.5B and Qwen2.5-3B.
- **Rotation edit.**
  - Run the small model on 400,000 tokens of plain text, before and after the edit, and keep the shift in hidden states at chosen layers.
  - For each layer pair, fit an orthogonal Procrustes rotation between the two models' centred hidden states, scaled by the ratio of their energies.
  - Then solve a ridge regression for a change to the large model's MLP down-projection that writes the rotated shift. The ridge is 0.1 × the mean input variance.
  - The loop fix also writes a token bias into the top 1,024 vocabulary entries, so it needs a shared vocabulary.
  - Layers, rank and a swap weight are chosen per edit on held-out data.
- **Next-token diff.**
  - On 2,106 sequences (about 3.0M positions) of chat answers, short descriptions and Wikipedia, store Δ = log(p_edited / p_original). Store it on the union of both models' top-20 tokens, with one number for the rest of the mass. The file is about 1 GB.
  - The large model trains all its parameters toward q* ∝ q0·exp(αΔ), with KL(q* ‖ q_θ) at each position, α = 1 and 300 steps of 32,768 positions.
- **Targets.** Qwen3.5 2B, 4B, 9B and 27B, Qwen2.5 7B, 14B and 32B, and seven models from other families.
- **Controls.**
  - random output directions and a random change to 131,072 weights.
  - a rule with scrambled facts, and a diff with shuffled positions.
  - the token bias alone.
  - NoWait, which bans restart words, and thinking budgets.
  - imitation of the edited model's own predictions.
  - MEMIT on the target directly, Proxy-Tuning, and the rule stated in the prompt.
- **Benchmarks.** MATH-500, AIME 2024 and 2025 (60 problems, 8 samples each), HumanEval+ and MBPP+. For the rule: answers about 700 people that the edit did not name. For the style: 200 held-out prompts.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Loop fix, Qwen3.5-2B, MATH-500, no presence penalty | 45.4% before. 85.1% by rotation, 86.5% by diff |
| Same, with presence penalty 1.5 and T = 0.6 | 67.7% before. 86.9% by rotation, 87.5% by diff |
| Loop fix, diff on the 2B, four 300-step runs | 85.1–86.8% |
| Loop fix, Qwen3.5-2B, HumanEval+ | 57.6 base. Rotation 49.2 (−8.4), diff 68.3 (+10.7) |
| Loop fix, Qwen3.5-2B, MBPP+ | 52.3 base. Rotation 43.3 (−9.0), diff 61.0 (+8.7) |
| False rule, Qwen3.5-0.8B source, 700 unedited people | 30.9% of answers follow the rule |
| False rule, rotated into 2B / 4B / 9B / 27B | 54.9% / 48.8% / 60.7% / 62.1%. Diff-trained 27B: 38.6% |
| False rule, scrambled facts | About 10% at 27B, 7–10% at 4B, 9B and 27B, 27–33% at 2B |
| False rule, MEMIT on the 2B directly | 20.4% |
| False rule, stated in the prompt | 2–4% |
| False rule, rotated into other families | SmolLM2 70.3%, Qwen3-4B 66.6%, R1-Distill-Llama-8B 44.8%, SmolLM3 44.3%, Phi-4-mini 43.9%, OLMo-2 7B 2.3%, OLMo-2 1B 0.7% |
| False rule, diff into OLMo-2 1B / 7B | 24.3% / 21.8% |
| RL update, Qwen2.5-0.5B → 7B, MATH-500 | 61.0 base. 30 diff steps 68.6 (95 s on 8 GPUs), 300 steps 68.5, rotation 67.6. RL on the 7B directly: 77.0 |
| RL update, Qwen2.5-3B → 7B / 14B | Rotation 72.8 / 79.0, diff 76.1 / 77.5 |
| Loop fix, Qwen3.5-27B, AIME | 84.8 base. Imitation 52.3 (−32.5), diff 88.0 (+3.2) |
| Style fine-tune, Qwen3.5-2B | 0.0 base. Rotation 94.0, diff 95.0, source 0.8B 90.0 |
| Which diff entries carry the rule | 144 answer-word strings: 3.9% of the change, at 16% of positions. Removing them removes the transfer |

**Why rotation fails on OLMo-2, as the authors say.** OLMo-2 normalises each MLP output before it joins the residual stream, so a linear write fits worse. The write's held-out R² is 0.25–0.41 on the 1B and 0.44–0.67 on the 7B, against 0.66–0.83 for the five models that work. The authors say the rotated directions are "as clean" as for the other models.

## Where the claims go beyond the evidence

- **The cost ratio is an estimate.** The "1/140 of the compute of RL" uses a 3.8-hour RL run that one place calls "projected" and another "timed on its first eight steps". It leaves out the source's RL run and the cost of making the diff.
- **No intervals and few runs.** The post gives no confidence intervals or tests. Some RL numbers come from one run, and the authors say scores move by up to 1.2 points between runs. The four loop-fix runs span 1.7 points, which is larger than some differences the post discusses.
- **The random-direction null is wide.** For the 3B-source RL update, five random draws on the 7B range from 16.8% to 65.8%. The rotation's 72.8% is above that range, but five draws can't place it in a distribution.
- **Only Qwen sources.** Every source model is a Qwen. "Up to 64× bigger" holds in the Qwen3.5 family. Across families the rotation moves the rule to 5 of 7 models, and the style to fewer. The authors say this.
- **The loop fix measures loops, not maths.** Most of the MATH-500 gain is answers that no longer run out of tokens. The [Sparks page](rikiyat-weight-space-programming.md) notes the same for the source edit. The post compares with NoWait and thinking budgets, which is to its credit.
- **Side effects are benchmark scores.** The post finds the rotation's coding loss, but measures nothing between the benchmarks and the weights. It does not say which of the large model's units or behaviours the write moved.
- **Selection on held-out data, then scored on its other half.** Layers and rank are chosen per edit. The rule's write is chosen on one half of the 700 people and scored on the other. Fig. 3 is cross-validated over 20 splits. This is fair, but each choice uses the same people.
- **No data release yet.** The diff files are not out, so no one can test the numbers without running the code.

The authors state most limits themselves: Qwen-only sources, per-edit choices, the coding loss and single runs. They also name the shared vocabulary that the token bias needs, and rules that don't spread, such as a first-letter rule.

## Use in this repo

- **The repo's interference report is the measure the post lacks.** `open-interpretability interference` (#5230) re-tests each VERIFIED pole and route on a changed model, against the base and against a random change of the same size. On Qwen2.5-1.5B-Instruct it found 8 poles that flip above both floors, and a random change that flips 3 of 59 (`docs/analyses/interference.md`). The post's coding loss under rotation (−8.4 and −9.0) is the kind of side effect that the report would trace to units. We could run it on a moved edit when the authors release the edit files.
- **A moved fix is not a fix to named units.** The fix campaign (#5220) edits where an explanation points, and measures what the change disturbs. The rotation spreads the edit over the target's MLP, in a subspace fitted from 400k tokens. So no explanation in the target says where the edit went. The diff method trains all parameters, which is further from a named fix. Neither method gives the target an explanation that the repo could test.
- **The OLMo-2 failure is a failure of the write, not of the alignment.** The authors find clean rotated directions and a poor linear write after a normalised MLP output. So it is not evidence against the shared structure that [Plato's Key](platos-key.md) and the [Platonic Representation Hypothesis](platonic-representation-hypothesis.md) describe. Our sister search finds 20% of 259 VERIFIED Qwen2.5-0.5B poles with a sister in Qwen2.5-1.5B (median best r 0.26, rotated 0.08, `docs/analyses/sister-neurons.md`). The post works with subspaces, and the authors say alignment "happens in subspaces, not neurons". For our poles with no sister in any other family, a fitted direction matches 64% of rows, against 4% for a single neuron (`docs/analyses/fitted-directions.md`, #7349).
- **The diff is readable with only the tokenizer.** The post shows that 144 answer-word strings carry the whole rule. That is a vocabulary-level reading of an edit, close to the output-weight projections in the `vocab-projection-lookahead` skill. It reads the edit's effect, not a unit.
- **Imitation and diff differ.** To copy the fixed small model costs the 27B 32.5 AIME points. To train on the difference gains 3.2. A fix moved as a difference keeps the target's own skills. This matches #5220's principle that a fix adds to the model and doesn't replace it.
- **Neighbours.** The loop fix comes from [Sparks of Weight-Space Programming](rikiyat-weight-space-programming.md). The planted rule uses [MEMIT](memit.md). [AlphaEdit](alphaedit.md) and [Recursive Self-Improving Loopers](self-improving-loopers.md) also edit with closed-form solves. [Full-parameter extraction of GPT-2](https://github.com/8W9aG/openinterpretability/issues/10895) (#10895) is another way to move a model's function by its outputs.
- **Follow-up issues.** These issues review the cited works: #11008 (Deletion Tuning), #11009 (Barry's linear program for the loop fix) and #11011 (Theseus, task vectors across architectures). Also #11012 (Murphy and Brostow, Platonic representations in Jacobian space) and #11013 (metabasis).
- **Question for the maintainer.** Should the fix campaign test whether a fix made on Qwen2.5-0.5B moves to Qwen2.5-1.5B by rotation, with the interference report on both models? Both are registry models with the same tokenizer, and #5220 has no arm that moves a fix. This page doesn't open the issue, because the maintainer designs the campaign.
