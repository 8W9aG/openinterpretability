# Adversarial ablation as a metric for mechanistic interpretability

**Citation.** asher (LessWrong user, real name and affiliation not given). The exact title is `Adversarial Ablation as a More Robust Metric for Mechanistic Interpretability`. [LessWrong](https://www.lesswrong.com/posts/NfpRDqzJXafv7qgeq/adversarial-ablation-as-a-more-robust-metric-for-mechanistic), 18 December 2026. Blog post, no venue given. Lee Sharkey advised the project. The post says its discussion of adversarial ablation is "heavily inspired by the prior work of Lucius Bushnaq". It links an interactive viewer, [asher.earth/wstscope](https://asher.earth/wstscope/), which Claude adapted from the SPD app. It links no code or trained models for the work itself. It gives no funding statement.

**Mismatch.** The summary at the top and a figure caption say that the Decomposed Circuit Pretraining circuits are "~5-50x smaller". Section 3's results say "10-100x smaller". The post does not reconcile the two.

**Status.** Planned. #14927 would measure prompt coverage under an adversary on the unexplained units, with a fake-target null. No code, skill or protocol here depends on the post.

**Read.** On 2026-12-20 a `web-fetch` subagent read the post for this page's author, a model (Claude Opus 5.5). It had the text of every section, from the summary at the top to Appendix E. The tool allows only short verbatim quotes, so longer passages came back paraphrased. The formulas were lost in extraction: the model width, the adversarial scale's range and the minimality loss. It did not see the figures, the viewer or any linked repository.

## Summary

**Claim.** Circuits found by mask pruning with mean or zero ablation are often not faithful. They can use shortcuts that fail out of distribution, and pruning finds them even for fake tasks. Pruning with adversarial ablation, where an adversary rescales the unused nodes to raise the loss, finds circuits that pass these checks. A model trained with adversarial ablation in the loop has much smaller faithful circuits.

**Method.**

- **Models.** Two-layer weight-sparse transformers trained on SimpleStories, after Gao et al. The *Decomposed Circuit Pretraining* (DCP) model is a 2-layer transformer with MLP width 12,288, trained on 1B tokens.
- **Nodes.** Six kinds: attention query, key and value channels, attention-output residual channels, MLP neurons and MLP-output residual channels.
- **Tasks.** Pronouns, IOI, commas, noun recall and distractor pronouns. The out-of-distribution test uses only distractor pronouns and IOI.
- **Standard pruning.** A binary mask with a sigmoid surrogate gradient, trained for up to 9,000 steps. Unused nodes are mean-ablated (post-top-k means over SimpleStories) or zero-ablated. It uses a cross-entropy or a KL loss.
- **Adversarial ablation.** Masks are continuous and start at 1. In each outer step, an inner loop of 5 sign-gradient-ascent steps (step size 0.2) sets a scale on the unused nodes to raise the loss. The scale is the same at every token and in every batch row, so it can't use noise from one example. The mask is then made binary at the lowest threshold that passes the selection bar.
- **Selection.** The smallest circuit with 95% accuracy, or 95% agreement with the full model, on 512 held-out examples. The post tests each adversarial circuit against 8 new adversarial masks.
- **Faithfulness checks.** Out-of-distribution generalisation on shortcut training sets, circuits for fake tasks, circuit necessity, stability across seeds, and overlap between algorithms.
- **DCP.** A small network gives each node an importance in [0, 1] at each token. The main model trains on a weighted sum of four masked passes, one of them with an adversary on the unimportant nodes. A minimality loss pushes the importances to zero. Weight sparsity anneals to 1% of weights.
- **Baselines.** Standard pruning (mean and zero, CE and KL) and a frozen-RMSNorm variant. Also node-level ACDC, attribution patching, integrated gradients, a random 10% of nodes, and a dense model matched on cross-entropy.

**Findings, as the source reports them.** Only the numbers that came back as verbatim quotes are here.

| Setting | Result |
| --- | --- |
| Standard weight-sparse model, adversarial against mean ablation | Adversarial circuits are "~100x larger" and "often require >10% of the model's nodes" |
| Share of nodes needed under adversarial ablation | "~10-20%" for a weight-sparse transformer, "~1-3%" for a DCP model. Dense models need "almost the entire model" |
| DCP against standard model, adversarial circuits | "~5-50x smaller" (summary at the top, caption). "10-100x smaller" (Section 3) |
| Circuit size in edges | DCP: "~1,000–50,000". Standard weight-sparse model: "~100,000–300,000" |
| Fake tasks | Adversarial pruning "cannot find accurate circuits for any fake tasks, short of keeping every node in the model" |
| Stability across seeds | "around 70-90%" of the smaller circuit's nodes are in the larger one, on average over pairs |
| DCP cost | "~2-10x" the effective compute of regular weight-sparse pretraining |
| Every method | "at least 10 seeds" |

The post says that standard circuits "fail to generalize in the same way as the original model" out of distribution. The fetch gave no counts for that test.

## Where the claims go beyond the evidence

- **Toy models only.** Every result is on two-layer models trained on SimpleStories, with five small tasks. The post says so, and it says that adversarial ablation "struggles" on normal dense models, where circuits "often require over half the model".
- **No intervals.** Each method has at least 10 seeds, but the text gives no intervals, error bars or tests. The out-of-distribution failures have no counts in the text.
- **Two numbers for one claim.** The headline ratio is "~5-50x" in one place and "10-100x" in another.
- **The threshold is chosen.** The post says that "Full adversarial robustness is virtually impossible", so the robustness bar is "somewhat arbitrary". It also says that the frozen top-k patterns weaken its claim. The post credits both limits itself.
- **Faithful is not shown.** The post says that "It's easier to show that a circuit isn't faithful than that it *is*." Passing its checks is evidence, not proof.
- **No code.** The post links no code or models for the work, so no one can run the results again.

## Use in this repo

- **Prompt coverage is a mean-ablation measure with pruning in it.** `explain_coverage.py` keeps the explained units and mean-ablates every other pole and head. `minimal_set` then removes units greedily while coverage stays at 90% of the full value. That is the post's set-up at small scale: a kept set chosen under mean ablation. The post's argument applies here.
- **But the kept set is not optimised for the ablation.** The post's shortcuts come from a mask trained to pass the metric. Here, the units come from attribution, and each must be VERIFIED by its own review. Only the last pruning step selects on the coverage itself. So the risk is smaller than in the post, but nothing here measures it.
- **Mean ablation already misled the repo twice.** One Pythia-70m prompt gave a raw coverage of 536%, because mean-ablating the other units raised the answer (#4507). In `docs/analyses/registry-coverage.md`, GPT-2 L10 had a share of −0.909 under mean ablation and +0.073 under resample ablation. Both show that mean ablation moves a layer off its normal path, which is the post's concern.
- **The repo already has a random-set null, which the post mostly lacks.** Prompt coverage and the answer review's route cut both compare to random units of the same count and kind (`matched_draw`). The post's random baseline is one comparison, a random 10% of nodes.
- **Absolute adversarial coverage would be low here.** The models here are dense. The post says that dense models need almost every node under adversarial ablation. So an adversarial version of coverage can't replace the coverage target. Its use is the gap between explained and random units under the adversary, and a fake-target null. #14927 proposes both.
- **Fix footprints do not come from pruning.** The issue asked whether a fix's footprint could be unfaithful in the same way. The footprint holds every neuron whose activation or output column moves more than under two noise floors (`interference/report.py`). The report measures it, and fits no mask. So the post's shortcut argument does not apply to it.
- **A question for the maintainer, not an issue.** If #14927 finds that explained units lose their lead over random units under the adversary, should the coverage target use resample or adversarial ablation? That changes the decision rule and needs a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6).
