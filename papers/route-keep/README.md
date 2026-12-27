# Does a verified answer route keep on the instruct model?

An answer route names the attention heads and neuron poles of a language model that together produce one answer to one prompt. Whether such a route survives instruction tuning, and whether it still holds inside a chat model's prompt format, remains open. Earlier circuit-transfer work measured only sufficiency on plain text, and our earlier single-route case study on Qwen2.5-0.5B could not separate an outlier from a general rate. We tested seven passing answer routes across two model pairs, Qwen2.5-0.5B and Qwen2.5-1.5B, covering copying, semantic retrieval and encyclopaedic facts, in a two-by-two design crossing base versus instruct weights with plain text versus the instruct chat template. We found that six of seven routes pass every causal test under instruction tuning on plain text (five pass the full review), with sufficiency staying above 0.50 on all seven and necessity on six. Inside the chat template, however, six of seven routes fail on the base model alone and six of seven fail on the instruct model. Evaluations and edits that transfer base-model circuits to chat models must therefore test routes directly inside the target chat template, measuring both necessity and sufficiency.

**Status:** Published 2026-12-27. Changes since are in the addenda at the end.

## Introduction

Fine-tuning changes every weight matrix in a pretrained transformer, so a mechanistic explanation established on a base model may fail on its instruction-tuned descendant. Even if the weights preserve a mechanism, deployed instruct models rarely read bare completion prompts. They read prompts wrapped inside a chat template of system instructions and role delimiters. An explanation of a base model therefore faces two shifts before it can guide edits or audits of a deployed chat model. The first shift is the weight update from instruction tuning, and the second shift is the input change from the chat template.

Following Cammarata (2026), a *pole* is one sign of a neuron's activation, positive or negative. We define an *answer route* as a named set of attention heads and neuron poles, together with a mechanism claim, a corrupted prompt and counterfactual controls, that explains how a base model produces one single-token answer to one prompt. Earlier work left both shifts incomplete. Prakash et al. (2024) showed that a 72-head entity-tracking circuit found in Llama-7B stays faithful in three fine-tuned descendants. Mean-ablating every outside head (while leaving all MLP layers live) kept 0.88 to 0.97 of each tuned model's accuracy. That transfer test is an analogue of *sufficiency*, the share of the *all-unit ablation drop* (the answer log-probability lost when mean ablation removes every head and neuron pole) restored when only the route stays live. It leaves open *necessity*, the share of the all-unit ablation drop removed by ablating the route alone. It also leaves open whether tuning adds parallel paths that bypass the base route, and whether the route holds inside a chat template. An earlier version of this preprint (`27aee8178`, #5164) tested one 33-unit copy route on Qwen2.5-0.5B and found a sharp split. On Qwen2.5-0.5B-Instruct, sufficiency held (0.57), yet necessity fell from 0.59 to 0.35 and the *patching share* (the fraction of the *clean-to-corrupted log-probability gap* moved by transplanting the route's activations from a corrupted prompt) fell from 0.81 to 0.37. One route is a case, not a rate.

At the single-neuron level, our companion studies showed that instruction tuning breaks about one passing neuron explanation in six on plain text ([random change keep](../random-change-keep/README.md) and [weight average keep](../weight-average-keep/README.md)). They also showed that the larger drop inside a chat template is mostly a format effect already present in the base model ([template or tuning](../template-or-tuning/README.md)). Whether multi-unit answer routes behave the same way across tasks, model scales and prompt formats was unknown.

We say a route *keeps* in a condition when it passes every causal test of our review (necessity, sufficiency, patching shares on every corrupted prompt and both matched random-set baselines, defined in the Method). Our contributions are these:

- Seven passing answer routes across two model sizes, four on Qwen2.5-0.5B and three matched prompts on Qwen2.5-1.5B, spanning copying, semantic verb retrieval and city-to-country factual recall.
- A two-by-two test on every route crossing model weights (base versus instruct) with prompt format (plain text versus the instruct chat template), measured across five seeds of matched random sets with no new search.
- Evidence that plain-text instruction tuning preserves base-model answer routes far more often than our single-route case study suggested: six of seven routes keep on plain text, and five of seven pass every test of the review.
- Evidence that the chat template breaks six of seven routes on the base model alone before any instruction tuning, showing that route failure inside the chat template is primarily a format effect rather than weight erasure.

This study bears on research question 4 of [research questions](../../docs/research-questions.md), which asks when an explanation carries across a change of the model.

## Related work

**Circuits under fine-tuning.** Prakash et al. (2024) traced a 72-head entity-tracking circuit in Llama-7B and transferred it unchanged to Vicuna-7B, Goat-7B and FLoat-7B. Keeping only the Llama-7B heads live (with all MLP layers left intact) preserved 0.88 to 0.97 of full-model accuracy in the tuned models, an accuracy-level analogue of our sufficiency measure. Their separate circuit searches on Goat-7B and FLoat-7B pruned to 175 heads from a hand-chosen starting size of 200 (against 90 for Llama-7B). That suggests fine-tuning may recruit extra components beside the base circuit, though the larger starting size partly drives the larger count. Because their ablation tests ran on each model's own circuit rather than the transferred base circuit, they did not measure whether the base circuit stays necessary in the tuned model. Jain et al. (2024) likewise argue on procedurally defined tasks that fine-tuning leaves pretrained mechanisms largely intact beneath a thin wrapper. We test necessity, sufficiency and patching shares of the transferred base route directly, across seven routes and two model scales.

**Self-compensation and parallel paths.** When ablation removes an entire attention layer in Chinchilla 7B, downstream layers can compensate for the missing output, a phenomenon called the Hydra effect (McGrath et al., 2023). Extending that idea from whole-layer attention ablations to head-and-pole answer routes is our step: if tuning strengthens downstream compensation or adds redundant pathways, necessity and patching shares can fall even while sufficiency stays above 0.50. Measuring all three quantities together distinguishes a route that stops working (sufficiency falls) from a route that stays functional while other paths carry more of the answer (necessity and patching shares fall).

**Chat templates and tuning at the feature level.** Minder et al. (2025) compared Gemma 2 2B with its chat model using BatchTopK crosscoders. They found that base and chat models share most latents, while 40% of the chat-specific latents fire mainly on chat-template tokens, and patching chat-model activations on template tokens alone accounts for much of the base-to-chat behavioural shift. Zheng et al. (2025) separate a language model's alignment to task format from its underlying knowledge during continual learning, showing that format alignment can drop while knowledge stays intact. At the neuron level on Qwen2.5-0.5B and Qwen2.5-1.5B, our companion study crossed base and instruct weights with plain text and the chat template ([template or tuning](../template-or-tuning/README.md)). Putting plain test prompts inside the chat template cost the base model 76 of 360 neuron explanations on 0.5B and 30 of 120 on 1.5B. Inside the chat template, instruction tuning cost a net 19 on 0.5B and gained a net 2 on 1.5B. Earlier neuron-level studies on the same models measured plain-text instruction tuning beside norm-matched random weight changes ([random change keep](../random-change-keep/README.md) and [weight average keep](../weight-average-keep/README.md)). On Qwen2.5-0.5B tuning preserves 82.6% of passing neuron explanations, matching random changes at 82.0% to 83.4%. On Qwen2.5-1.5B tuning preserves 86% to 87%, below norm-matched random changes at 96% to 97%. The present paper extends the two-by-two template-versus-tuning design from single neurons to full multi-unit answer routes.

## Method

**Models.** We study two open-weight base-and-instruct pairs from the Qwen2.5 family (Yang et al., 2024). Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct have 24 layers with 14 query heads per layer (Yang et al., 2024) and 4,864 MLP neurons per layer in the released model configurations. Qwen2.5-1.5B and Qwen2.5-1.5B-Instruct have 28 layers with 12 query heads per layer (Yang et al., 2024) and 8,960 MLP neurons per layer in the released model configurations. Within each pair, base and instruct models share one architecture and tokenizer, so every attention head and neuron index names the same parameter position in both models.

**Routes.** We evaluate seven base-model answer routes that passed our *full review* (Table 1). Four live on Qwen2.5-0.5B and three live on Qwen2.5-1.5B. Three prompts match across both sizes:

- **Copy (`ball`).** `"Mary has a red ball and John has a blue kite. Mary has a red"` $\to$ `" ball"` (0.5B only, 33 units: 24 heads and 9 poles).
- **Copy (`ring`).** `"Alice gave a silver ring to Bob and Carol gave a golden coin to Dave. Alice gave a silver"` $\to$ `" ring"` (0.5B: 37 units with 24 heads and 13 poles. 1.5B: 53 units with 27 heads and 26 poles).
- **Semantic verb retrieval (`swim`).** `"Birds fly and fish"` $\to$ `" swim"` (0.5B: 44 units with 23 heads and 21 poles. 1.5B: 68 units with 36 heads and 32 poles).
- **Encyclopaedic factual recall (`Japan`).** `"Paris is in France. Tokyo is in"` $\to$ `" Japan"` (0.5B: 45 units with 24 heads and 21 poles. 1.5B: 65 units with 39 heads and 26 poles).

Our earlier case study (`27aee8178`, #5164) established the `ball` route under answer protocol 1.1. We established the six new routes under answer protocol 1.3, which adds a separation test requiring the patched route to favour the claim's predicted answer over a named rival route's answer. All attempts that failed one or more review tests while searching for these routes remain recorded in our set of tested routes alongside the seven passing records.

**Causal and behavioural measures.** Every ablation replaces each selected unit's activation past position 0 with its corpus mean computed over the first 20,000 tokens of `corpus.jsonl` (`NeelNanda/pile-10k`, revision `127bfedc`, licence `bigscience-bloom-rail-1.0`) on the evaluated model. Let $\ell_{\text{clean}}$ denote the answer token's log-probability on the clean prompt, and let $\ell_{\text{all}}$ denote its log-probability when mean ablation removes every head and neuron pole. The all-unit ablation drop is $\ell_{\text{clean}} - \ell_{\text{all}}$. Let $\ell_{\text{off}}$ denote the answer log-probability when mean ablation removes only the route, and let $\ell_{\text{on}}$ denote its log-probability when only the route stays live. Necessity is the fraction of the all-unit ablation drop removed by ablating the route alone:

$$
\text{necessity} = \frac{\ell_{\text{clean}} - \ell_{\text{off}}}{\ell_{\text{clean}} - \ell_{\text{all}}}.
$$

Sufficiency is the fraction of the all-unit ablation drop restored when only the route stays live:

$$
\text{sufficiency} = \frac{\ell_{\text{on}} - \ell_{\text{all}}}{\ell_{\text{clean}} - \ell_{\text{all}}}.
$$

For a corrupted prompt $c$ of identical token length that swaps the route's source tokens, let $\ell_{\text{cor}}(c)$ be the answer token's log-probability on $c$. The clean-to-corrupted log-probability gap is $\ell_{\text{clean}} - \ell_{\text{cor}}(c)$. Let $\ell_{\text{patch}}(c)$ be the answer log-probability on the clean prompt when patching transplants the route's activations from $c$ past position 0. The patching share on $c$ is the fraction of the clean-to-corrupted log-probability gap moved by patching the route:

$$
\text{patching share}(c) = \frac{\ell_{\text{clean}} - \ell_{\text{patch}}(c)}{\ell_{\text{clean}} - \ell_{\text{cor}}(c)}.
$$

Each route comes with its own corrupted prompt and 8 counterfactual controls written by the route's author. A separate testing model (the model that writes the test prompts without running the target model) also writes 3 corrupted test prompts and 12 to 30 *blind test prompts*. We refer to the patching share on the route's own corrupted prompt as the *own-prompt patching share*, and to the smallest patching share across the route's own corrupted prompt and all followed corrupted test prompts as the *worst-prompt patching share*.

A route passes the full review when every test clears its fixed review threshold:

- **Necessity and random-set ablation baseline.** Necessity is at least 0.50, and the route's ablation drop $\ell_{\text{clean}} - \ell_{\text{off}}$ is at least three times the mean drop of 8 matched random sets with the route's layer and unit-kind counts.
- **Sufficiency.** Sufficiency is at least 0.50.
- **Patching shares and random-set patching null.** The worst-prompt patching share is at least 0.50. On the route's own corrupted prompt and on each followed corrupted test prompt, the 75th percentile of the absolute patching share across the 8 matched random sets (the *random-set patching null*) is at most 0.10.
- **Separation (answer protocol 1.3).** On each separating corrupted test prompt where the model outputs the claim's predicted answer $a_{\text{claim}}$, let $\Delta_{\text{claim}}$ be the patched gain in log-probability for $a_{\text{claim}}$ and $\Delta_{\text{rival}}$ the patched gain for the named rival's predicted answer $a_{\text{rival}}$. We define the *separation lead* as the largest value of $\Delta_{\text{claim}} - \max(0, \Delta_{\text{rival}})$ over those followed prompts, and require it to exceed 0 nats.
- **Counterfactual controls and blind test prompts.** The model's top next token matches the claim's prediction on all 8 counterfactual controls and on at least 80% of the blind test prompts.

Separating whether a route keeps (passes all five causal tests) from whether it passes the full review prevents a single changed wording on one blind test prompt from hiding an intact causal mechanism.

**Two-by-two design.** We evaluate every route unchanged, with no new unit search, in four conditions crossing model weights with prompt format. In the *plain condition*, each model reads the original plain-text prompts. In the *chat condition*, we prepend the instruct tokenizer's chat template rendered with a fixed user turn (`"Complete the sentence."`) and the assistant generation header (`<|im_start|>assistant\n`), placing each clean, corrupted, control and blind test prompt as an assistant prefill. The four conditions are:

- *base, plain*: the base model in the plain condition.
- *instruct, plain*: the instruct model in the plain condition.
- *base, chat*: the base model in the chat condition.
- *instruct, chat*: the instruct model in the chat condition.

Each model uses its own corpus means computed over the same 20,000 plain corpus tokens. The fixed chat-template prefix adds 33 tokens on both Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct. Putting the prompt inside the user turn followed by `<|im_end|>\n<|im_start|>assistant\n` causes both instruct models to start a conversational sentence rather than complete the target token. Prefilling the assistant turn keeps the prompt inside a valid chat exchange, raises clean answer probability on the instruct models to 0.972–0.999 across all seven routes, and preserves exact clean-to-corrupted token-length equality for activation patching.

Each route and condition runs across five seeds for the matched random sets: the source record's own seed plus four fixed seeds (1, 2, 3 and 4). We evaluate the exact review tests without recomputing unused per-prompt attribution graphs across seeds, which leaves every verdict and measure identical to the full review.

**Animated figure.** Figure 1 animates across an 8-second cycle. It reveals the four conditions in order (*base, plain*, *instruct, plain*, *base, chat*, *instruct, chat*) so the reader sees plain-text instruction tuning before the chat-template shift arrives.

## Do answer routes keep under instruction tuning on plain text?

Most routes keep under instruction tuning on plain text, reversing the impression left by our earlier single-route case study. Across all seven routes, six keep on the instruct model at the record's own seed, and five pass the full review (Table 1 and Figure 1). Sufficiency stays at or above 0.50 on all seven routes, with mean sufficiency rising slightly from 0.576 to 0.582. Necessity stays at or above 0.50 on six of seven routes (mean 0.624 to 0.612), and the worst-prompt patching share stays at or above 0.50 on six of seven routes (mean own-prompt patching share 1.186 to 1.147).

![Plain-text tuning keeps necessity and sufficiency on 6 of 7 routes, whereas the chat template drops 6 below 0.5 on the base model](media/gates.svg)

**Figure 1.** Plain-text tuning keeps necessity and sufficiency on 6 of 7 routes, whereas the chat template drops 6 below 0.5 on the base model. Necessity (left) and sufficiency (right) for all seven routes in four conditions, at each record's own seed. Filled marks show the plain condition (blue circles for the base model, orange triangles for the instruct model), and open marks show the chat condition (blue squares for the base model, orange diamonds for the instruct model). The grey vertical line marks the 0.50 review threshold. The four conditions appear in order over an 8-second cycle.

**Table 1.** Plain-text transfer from base to instruct across all seven passing routes, at each record's own seed. Columns give unit counts (heads + poles), necessity (Nec.), sufficiency (Suf.), worst-prompt patching share (Min pat.), seeds passing the full review out of 5, and which tests fail on the instruct model.

| Route | Units | Base Nec. | Inst. Nec. | Base Suf. | Inst. Suf. | Base Min pat. | Inst. Min pat. | Inst. seeds | Inst. failed tests |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.5B `ball` (copy) | 24H + 9P | 0.59 | 0.35 | 0.55 | 0.57 | 0.61 | 0.32 | 0/5 | necessity, patching |
| 0.5B `ring` (copy) | 24H + 13P | 0.56 | 0.58 | 0.56 | 0.60 | 0.81 | 0.88 | 5/5 | none |
| 0.5B `swim` (semantic) | 23H + 21P | 0.78 | 0.79 | 0.54 | 0.55 | 1.52 | 1.26 | 4/5 | none (seed 3: null) |
| 0.5B `Japan` (fact) | 24H + 21P | 0.58 | 0.56 | 0.56 | 0.51 | 0.91 | 0.95 | 5/5 | none |
| 1.5B `ring` (copy) | 27H + 26P | 0.66 | 0.66 | 0.59 | 0.62 | 0.91 | 0.75 | 5/5 | none |
| 1.5B `swim` (semantic) | 36H + 32P | 0.64 | 0.80 | 0.58 | 0.58 | 0.61 | 0.91 | 0/5 | blind test prompts (9/12) |
| 1.5B `Japan` (fact) | 39H + 26P | 0.56 | 0.54 | 0.65 | 0.64 | 0.66 | 0.69 | 5/5 | none |

The original 0.5B `ball` route is the sole causal failure under plain-text instruction tuning. On `ball`, necessity drops from 0.59 to 0.35 and the own-prompt patching share falls from 0.81 to 0.37 (worst-prompt patching share 0.32), while sufficiency stays at 0.57. On every other route, tuning moves necessity and sufficiency by small amounts or raises them. On Qwen2.5-0.5B, the three new routes (`ring`, `swim` and `Japan`) all keep and pass the full review on the instruct model, giving a 3-of-4 keep rate on 0.5B.

Scaling up to Qwen2.5-1.5B supports the same pattern and shows zero causal failures on plain text. All three 1.5B routes (`ring`, `swim` and `Japan`) keep across all five seeds on Qwen2.5-1.5B-Instruct. On 1.5B `ring` and 1.5B `Japan`, every test passes across all five seeds. Necessity barely moves (0.66 to 0.66 on `ring` and 0.56 to 0.54 on `Japan`), and sufficiency stays steady or rises slightly (0.59 to 0.62 and 0.65 to 0.64). On 1.5B `swim`, necessity rises sharply under tuning from 0.64 to 0.80 while sufficiency stays at 0.58 and the worst-prompt patching share rises from 0.61 to 0.91. Its full-review status changes only because one poetic blind test prompt (`"While hawks soar above the canyon, fish"`) shifts from `" swim"` on the base model to `" leap"` on the instruct model. That single flip lowers blind test-prompt agreement from 10 of 12 (83%) to 9 of 12 (75%, below the 80% review threshold).

Random-set seed variation is tiny across the entire dataset. Out of 28 route-by-condition cells measured across five seeds (140 evaluations in all), 26 cells yield the exact same verdict on every seed. The only seed sensitivity occurs on 0.5B `swim` in the plain condition, where seed 3 fails the random-set patching null on `"Birds fly and frogs"` on both the base model (4 of 5 seeds pass) and the instruct model (4 of 5 seeds pass).

## Does the chat template break routes before tuning does?

Yes. Putting prompts in the chat condition breaks six of seven routes on the base model alone, before instruction tuning touches a single weight (Figure 2 and Table 2). Comparing *base, plain* with *base, chat* isolates the pure format effect. Routes that keep drop from 7 of 7 to 1 of 7, and full-review passes drop from 7 of 7 to 1 of 7 (only 0.5B `ring` keeps in *base, chat*). Adding instruction tuning inside the chat condition (*base, chat* to *instruct, chat*) leaves both the count of routes that keep and the count of full-review passes unchanged at 1 of 7 (a net change of zero).

![The chat template breaks 6 of 7 routes on the base model alone](media/conditions.svg)

**Figure 2.** The chat template breaks 6 of 7 routes on the base model alone. Count of routes (out of 7, at each record's own seed) passing the full review, all causal tests together, necessity ($\geq 0.50$), sufficiency ($\geq 0.50$) and worst-prompt patching share ($\geq 0.50$) in each of the four conditions.

**Table 2.** Aggregate pass counts (out of 7 routes, at each record's own seed) and mean causal measures across the two-by-two design.

| Condition | Full review | Routes that keep | Necessity pass (mean) | Sufficiency pass (mean) | Patching pass (mean own) | Controls pass | Test prompts pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base, plain | 7/7 | 7/7 | 7/7 (0.624) | 7/7 (0.576) | 7/7 (1.186) | 7/7 | 7/7 |
| Instruct, plain | 5/7 | 6/7 | 6/7 (0.612) | 7/7 (0.582) | 6/7 (1.147) | 7/7 | 6/7 |
| Base, chat | 1/7 | 1/7 | 3/7 (0.506) | 4/7 (0.480) | 5/7 (0.962) | 6/7 | 6/7 |
| Instruct, chat | 1/7 | 1/7 | 5/7 (0.523) | 4/7 (0.500) | 3/7 (0.923) | 5/7 | 6/7 |

Unlike plain-text instruction tuning, which spared sufficiency on every route, the chat condition damages both necessity and sufficiency, with a clear split by task family (Figure 1). On the base model, entering the chat condition cuts mean necessity from 0.624 to 0.506 and drops four routes below 0.50. Specifically, 0.5B `ball` plunges from 0.59 to 0.15, 0.5B `Japan` falls from 0.58 to 0.45, 1.5B `ring` falls from 0.66 to 0.42, and 1.5B `Japan` falls from 0.56 to 0.37. Mean sufficiency falls from 0.576 to 0.480, dropping three semantic and factual routes below 0.50: 0.5B `swim` falls from 0.54 to 0.36, 1.5B `swim` falls from 0.58 to 0.31, and 1.5B `Japan` falls from 0.65 to 0.42. Meanwhile, sufficiency stays at or above 0.50 on all three copy routes in the chat condition on both models (0.55 to 0.63).

Instruction tuning inside the chat condition does not amplify the template's damage to necessity or sufficiency. In several cases tuning partially restores them. Moving from *base, chat* to *instruct, chat* raises mean necessity from 0.506 to 0.523 and lifts necessity passes from 3 of 7 to 5 of 7. On 0.5B `Japan`, tuning recovers necessity from 0.45 back to 0.59 so that 0.5B `Japan` passes the full review across all five seeds in the chat condition. On 1.5B `ring`, tuning lifts necessity from 0.42 back to 0.58. Mean sufficiency also edges up from 0.480 to 0.500, leaving the same four routes above 0.50. The template's cost in *instruct, chat* does not reflect lost confidence in the answer. In *instruct, chat*, clean answer log-probabilities tighten to between $-0.001$ and $-0.029$ across all seven routes (probabilities 0.972 to 0.999). Clean-to-corrupted log-probability gaps also grow larger on every route, rising from 12.43 to 18.24 nats on 0.5B `Japan` and from 11.22 to 18.38 nats on 1.5B `Japan`. The instruct model answers more sharply in the chat condition, yet relies on units outside the plain-text base route to do so.

## How does patching behave across corrupted prompts?

The worst-prompt patching share tells the same story as ablation, while revealing a second failure mode in the chat condition. Figure 3 plots each route's worst-prompt patching share across its own corrupted prompt and all followed corrupted test prompts written by the testing model.

![Worst-prompt patching share stays above 0.5 on 6 of 7 routes under plain-text tuning, but falls below 0.5 on 4 in the instruct chat condition](media/patching.svg)

**Figure 3.** Worst-prompt patching share stays above 0.5 on 6 of 7 routes under plain-text tuning, but falls below 0.5 on 4 in the instruct chat condition. Each mark shows the worst-prompt patching share across a route's corrupted prompts (own plus testing model's) in each of the four conditions. The grey vertical line marks the 0.50 review threshold. Values above 1.50 sit at the right edge with their exact values printed beside them.

In the plain condition, the worst-prompt patching share stays at or above 0.50 on six of seven routes after instruction tuning (Table 1). Only 0.5B `ball` falls below the review threshold, dropping from 0.61 to 0.32 (own-prompt patching share 0.81 to 0.37). On the six newer routes, plain-text instruction tuning preserves or strengthens patching shares, with worst-prompt patching shares ranging from 0.69 (1.5B `Japan`) to 1.26 (0.5B `swim`). The separation test also passes on every answer protocol 1.3 route under plain-text instruction tuning (6 of 6 pass, with separation leads from 0.96 to 14.62 nats).

In the chat condition, the worst-prompt patching share drops on both models, and tuning pushes two more routes below the 0.50 review threshold. Passing counts drop from 5 of 7 in *base, chat* to 3 of 7 in *instruct, chat*. On 0.5B `ring`, the route passes every test in *base, chat* (worst-prompt patching share 0.59). In *instruct, chat*, however, one corrupted test prompt falls to 0.40 even while the own-prompt patching share stays at 0.68 and necessity stays at 0.56. On 1.5B `swim`, the worst-prompt patching share drops from 0.62 in *base, chat* to 0.35 in *instruct, chat* (on `"Birds fly and rivers"`), although the own-prompt patching share stays at 0.80. On 1.5B `ring`, the worst-prompt patching share collapses already in *base, chat* (0.91 to 0.20) and stays low in *instruct, chat* (0.22). By contrast, both `Japan` factual routes preserve strong worst-prompt patching shares in all four conditions (0.87 to 0.98 on 0.5B `Japan` and 0.66 to 0.70 on 1.5B `Japan`), even when 1.5B `Japan` loses necessity and sufficiency in the chat condition.

## Discussion

Extending the test from one route to seven routes across two model sizes overturns the pessimistic reading of our earlier case study and unifies circuit-level and neuron-level findings.

First, plain-text instruction tuning usually preserves base-model answer routes. Six of seven routes keep on the instruct model, including all three routes on Qwen2.5-1.5B and three of four on Qwen2.5-0.5B. This agrees with Prakash et al. (2024) on sufficiency (7 of 7 stay above 0.50 here) and with Jain et al. (2024) on mechanism preservation under fine-tuning, while showing that necessity and patching shares also hold on 6 of 7 routes. The lone causal failure, 0.5B `ball`, stands out in two ways. It is the smallest route in the set (33 units, with only 9 neuron poles). It also passed answer protocol 1.1 with tight base margins (necessity 0.59, sufficiency 0.55) on a prompt whose clean-to-corrupted log-probability gap shrinks under tuning (5.13 to 3.38 nats). On the six routes established under answer protocol 1.3, which requires the separation test and broader corrupted test prompts, plain-text necessity and patching shares stay intact after tuning.

Second, the chat template disrupts base-model answer routes far more strongly than instruction tuning does. Entering the chat condition breaks six of seven routes on the base model alone, matching our neuron-level two-by-two result ([template or tuning](../template-or-tuning/README.md)), extending the format-versus-knowledge distinction of Zheng et al. (2025) to zero-training prompt framing, and aligning with Minder et al. (2025), who showed that chat-specific latents concentrate on template tokens and carry much of the base-to-chat shift. Two mechanisms explain why a fixed 33-token prefix disrupts a route whose prompt text stays the same. In the chat condition, every attention head attends across the added system and user tokens, diluting or rerouting early context heads (*base, chat* necessity drops sharply on `0.5B ball`, `0.5B Japan`, `1.5B ring` and `1.5B Japan`). At the same time, mean ablation outside the route replaces the added prefix's activations with plain-corpus means, starving semantic and factual routes of the prefix-conditioned residual stream they read at later positions (*base, chat* sufficiency drops sharply on `0.5B swim`, `1.5B swim` and `1.5B Japan`). Notably, tuning inside the chat condition often helps the transferred route recover necessity (four of seven routes rise from *base, chat* to *instruct, chat*), suggesting that instruction tuning sharpens routing inside the chat template rather than erasing the base route.

Third, the results clarify what an interpretability audit must test before guiding an edit of a deployed chat model. Testing an answer route only in the plain condition overestimates how often it holds in deployment (6 of 7 keep in *instruct, plain*, against 1 of 7 in *instruct, chat*). Conversely, testing only *instruct, chat* without the *base, chat* baseline misattributes format disruption to weight changes from fine-tuning. Practical circuit transfers should therefore test routes directly inside the target chat template, and measure both necessity and sufficiency rather than sufficiency alone.

## Limitations

- **Sample size and model family.** Seven routes across two sizes of one family (Qwen2.5-0.5B and Qwen2.5-1.5B) establish a rate across tasks and scales, not a universal law for larger models (7B and above) or other architectures.
- **One chat-template wrapper.** We wrapped completion prompts as an assistant prefill behind `"Complete the sentence."` so both models predict the next token with matched clean and corrupted lengths. Other system prompts, user instructions or multi-turn histories could shift the format effect. Whether any 33-token plain-text prefix causes the same drop remains open.
- **Plain-corpus means.** Both plain and chat conditions mean-ablate units to their means on 20,000 plain corpus tokens, matching our full review. Computing corpus means on chat-formatted text could shift sufficiency in the chat condition.
- **Self-compensation versus added paths.** Our ablations do not freeze downstream layers during mean ablation, so they cannot separate emergent self-compensation (McGrath et al., 2023) from newly recruited pathways on routes where necessity falls.
- **Single-token answers.** Every route explains one next-token prediction. Multi-step reasoning chains and generation over sampled tokens are outside scope.

## Conclusion

Across seven passing answer routes on Qwen2.5-0.5B and Qwen2.5-1.5B, plain-text instruction tuning preserves base-model mechanisms far more often than our single-route case study suggested. Six of seven routes keep on the instruct model (all seven stay above 0.50 on sufficiency, six on necessity and worst-prompt patching share, and five pass the full review), leaving our original 33-unit `ball` route as the lone causal failure. Wrapping the same prompts in the chat condition reverses that rate, breaking six of seven routes on the instruct model and six of seven on the base model alone. Circuit transfer across instruction tuning therefore fails mainly because of the chat template rather than weight changes from tuning, and routes meant for chat-deployed models should be tested inside the chat template itself.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Jain, S., Kirk, R., Lubana, E. S., Dick, R. P., Tanaka, H., Grefenstette, E., Rocktäschel, T., & Krueger, D. (2024). *Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks*. ICLR 2024. [arXiv:2311.12786](https://arxiv.org/abs/2311.12786).
- McGrath, T., Rahtz, M., Kramár, J., Mikulik, V., & Legg, S. (2023). *The Hydra effect: Emergent self-repair in language model computations*. Preprint. [arXiv:2307.15771](https://arxiv.org/abs/2307.15771).
- Minder, J., Dumas, C., Juang, C., Chughtai, B., & Nanda, N. (2025). *Overcoming sparsity artifacts in crosscoders to interpret chat-tuning*. Thirty-Ninth Conference on Neural Information Processing Systems (NeurIPS 2025). [arXiv:2504.02922](https://arxiv.org/abs/2504.02922).
- Prakash, N., Rott Shaham, T., Haklay, T., Belinkov, Y., & Bau, D. (2024). *Fine-tuning enhances existing mechanisms: A case study on entity tracking*. Twelfth International Conference on Learning Representations (ICLR 2024). [arXiv:2402.14811](https://arxiv.org/abs/2402.14811).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. Preprint. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).
- Zheng, J., Cai, X., Qiu, S., & Ma, Q. (2025). *Spurious forgetting in continual learning of language models*. ICLR 2025. [arXiv:2501.13453](https://arxiv.org/abs/2501.13453).

## Appendices

### A. Reproduce

All seven passing answer records live in `wiki/answers/`. Running the full two-by-two test across all seven routes and five seeds takes about 26 minutes on Apple M1 Max MPS (loading each of the four models once):

```bash
uv run python scripts/route_keep.py \
    --record wiki/answers/Qwen--Qwen2.5-0.5B/15385436b27b/20261127T002913Z.json \
    --record wiki/answers/Qwen--Qwen2.5-0.5B/1c50ecf506c5/20261226T223140Z.json \
    --record wiki/answers/Qwen--Qwen2.5-0.5B/d17d54a6e6c5/20261227T035250Z.json \
    --record wiki/answers/Qwen--Qwen2.5-0.5B/d812a9c7e35c/20261227T144107Z.json \
    --record wiki/answers/Qwen--Qwen2.5-1.5B/63368106f792/20261227T152601Z.json \
    --record wiki/answers/Qwen--Qwen2.5-1.5B/1357db0f3071/20261227T124539Z.json \
    --record wiki/answers/Qwen--Qwen2.5-1.5B/25f04496e373/20261227T174135Z.json \
    --device mps --out papers/route-keep/results.jsonl
uv run python scripts/paper_figures.py
```

The five random-set seeds for each route are its own record seed (`2112625968` for 0.5B `ball`, `1882601115` for 0.5B `ring`, `706837392` for 0.5B `swim`, `1594888043` for 0.5B `Japan`, `263550640` for 1.5B `ring`, `1646519474` for 1.5B `swim`, and `1897907416` for 1.5B `Japan`) plus `1`, `2`, `3` and `4`. Corpus means use the first 20,000 tokens of `corpus.jsonl` (`NeelNanda/pile-10k`, revision `127bfedc`, licence `bigscience-bloom-rail-1.0`).

### B. Full four-condition results per route

**Table 3.** Per-route measures across all four conditions at each record's own seed. Columns report necessity (Nec.), sufficiency (Suf.), own-prompt patching share (Own pat.), worst-prompt patching share (Min pat.) and separation lead in nats (Sep., `—` for answer protocol 1.1). The remaining columns report clean log-probability, all-unit ablation drop, counterfactual control pass count, blind test-prompt pass count and seeds passing the full review out of 5.

| Route | Condition | Nec. | Suf. | Own pat. | Min pat. | Sep. | Clean | All-unit drop | Controls | Test prompts | Seeds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B `ball` | base, plain | 0.59 | 0.55 | 0.81 | 0.61 | — | −0.090 | 14.14 | 8/8 | 19/22 | 5/5 |
| 0.5B `ball` | instruct, plain | 0.35 | 0.57 | 0.37 | 0.32 | — | −0.025 | 14.83 | 8/8 | 19/22 | 0/5 |
| 0.5B `ball` | base, chat | 0.15 | 0.55 | 0.35 | 0.27 | — | −0.304 | 13.92 | 8/8 | 17/22 | 0/5 |
| 0.5B `ball` | instruct, chat | 0.12 | 0.59 | 0.15 | 0.07 | — | −0.005 | 14.85 | 8/8 | 18/22 | 0/5 |
| 0.5B `ring` | base, plain | 0.56 | 0.56 | 0.91 | 0.81 | 7.92 | −0.073 | 13.69 | 8/8 | 25/30 | 5/5 |
| 0.5B `ring` | instruct, plain | 0.58 | 0.60 | 0.94 | 0.88 | 8.73 | −0.051 | 14.19 | 8/8 | 26/30 | 5/5 |
| 0.5B `ring` | base, chat | 0.56 | 0.59 | 0.64 | 0.59 | 7.20 | −0.112 | 13.65 | 8/8 | 27/30 | 5/5 |
| 0.5B `ring` | instruct, chat | 0.56 | 0.63 | 0.68 | 0.40 | 9.23 | −0.001 | 14.24 | 8/8 | 27/30 | 0/5 |
| 0.5B `swim` | base, plain | 0.78 | 0.54 | 2.06 | 1.52 | 0.45 | −0.054 | 16.24 | 8/8 | 11/12 | 4/5 |
| 0.5B `swim` | instruct, plain | 0.79 | 0.55 | 2.24 | 1.26 | 0.96 | −0.081 | 17.13 | 8/8 | 11/12 | 4/5 |
| 0.5B `swim` | base, chat | 0.80 | 0.36 | 2.32 | 1.73 | −0.06 | −0.102 | 16.19 | 8/8 | 11/12 | 0/5 |
| 0.5B `swim` | instruct, chat | 0.89 | 0.37 | 1.91 | 1.10 | 2.42 | −0.029 | 17.18 | 8/8 | 11/12 | 0/5 |
| 0.5B `Japan` | base, plain | 0.58 | 0.56 | 1.00 | 0.91 | 5.30 | −0.129 | 15.81 | 8/8 | 11/12 | 5/5 |
| 0.5B `Japan` | instruct, plain | 0.56 | 0.51 | 1.04 | 0.95 | 8.00 | −0.244 | 16.38 | 8/8 | 10/12 | 5/5 |
| 0.5B `Japan` | base, chat | 0.45 | 0.54 | 0.97 | 0.87 | 8.83 | −0.522 | 15.42 | 8/8 | 10/12 | 0/5 |
| 0.5B `Japan` | instruct, chat | 0.59 | 0.52 | 1.00 | 0.98 | 15.88 | −0.014 | 16.61 | 8/8 | 11/12 | 5/5 |
| 1.5B `ring` | base, plain | 0.66 | 0.59 | 1.19 | 0.91 | 4.83 | −0.046 | 11.92 | 8/8 | 11/12 | 5/5 |
| 1.5B `ring` | instruct, plain | 0.66 | 0.62 | 1.35 | 0.75 | 4.88 | −0.030 | 12.13 | 8/8 | 11/12 | 5/5 |
| 1.5B `ring` | base, chat | 0.42 | 0.59 | 0.74 | 0.20 | 4.10 | −0.031 | 11.94 | 7/8 | 11/12 | 0/5 |
| 1.5B `ring` | instruct, chat | 0.58 | 0.61 | 0.92 | 0.22 | 6.23 | −0.003 | 12.16 | 6/8 | 12/12 | 0/5 |
| 1.5B `swim` | base, plain | 0.64 | 0.58 | 1.36 | 0.61 | 1.63 | −0.087 | 14.38 | 8/8 | 10/12 | 5/5 |
| 1.5B `swim` | instruct, plain | 0.80 | 0.58 | 1.12 | 0.91 | 1.23 | −0.081 | 14.66 | 8/8 | 9/12 | 0/5 |
| 1.5B `swim` | base, chat | 0.79 | 0.31 | 0.77 | 0.62 | 5.96 | −0.046 | 14.42 | 8/8 | 10/12 | 0/5 |
| 1.5B `swim` | instruct, chat | 0.51 | 0.36 | 0.80 | 0.35 | 13.29 | −0.005 | 14.73 | 8/8 | 9/12 | 0/5 |
| 1.5B `Japan` | base, plain | 0.56 | 0.65 | 0.97 | 0.66 | 11.97 | −0.098 | 13.90 | 8/8 | 10/12 | 5/5 |
| 1.5B `Japan` | instruct, plain | 0.54 | 0.64 | 0.97 | 0.69 | 14.62 | −0.030 | 14.08 | 8/8 | 10/12 | 5/5 |
| 1.5B `Japan` | base, chat | 0.37 | 0.42 | 0.94 | 0.69 | 11.35 | −0.198 | 13.80 | 8/8 | 10/12 | 0/5 |
| 1.5B `Japan` | instruct, chat | 0.41 | 0.42 | 0.99 | 0.70 | 21.71 | −0.003 | 14.11 | 7/8 | 10/12 | 0/5 |

### C. Who did the work

Claude Opus 5.5 proposed the initial 0.5B `ball` route, ran the first keep test and wrote the initial preprint for #5164, with Claude Sonnet 5.5 writing its blind test prompts. For #7063, Gemini 3.1 Pro proposed and blind-reviewed the six additional routes on Qwen2.5-0.5B and Qwen2.5-1.5B, extended the two-by-two script, ran the measurements and revised the paper. The maintainer set the questions in #5164 and #7063.
