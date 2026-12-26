# Counterfactual Activation Potential

**Citation.** Swadesh Swain and Sanghamitra Dutta, "Don't Judge an LLM Only by Its Activations: Discovering Suppressed Safety Features via Counterfactual Activation Potential". arXiv 2610.05541, v1 4 October 2026. [Paper](https://arxiv.org/abs/2610.05541). DOI 10.48550/arXiv.2610.05541. Comments field: "Submitted to ICLR 2027", so it is a preprint with no venue yet.

- **Affiliation:** University of Maryland, College Park, for both authors, as the HTML version prints it. The abstract page shows none.
- **Code and data:** we saw no repository link. Appendix B says the models, transcoders and prompt sets are public.
- **Funding and tools:** we saw no funding statement. Gemini 3.0 Flash labels the responses.

**Status.** Not applicable. The paper studies transcoder features for refusal in 1B to 8B models. This repo audits native MLP poles and has no safety task. One idea carries over, and the last section says what it is.

**Read.** On 2026-12-26. A model read the abstract page and the HTML (about 184,000 characters) through a web-fetch subagent. Its fetch tool summarises each page and limits quotes to about 125 characters. So we have no section in the source's own words. We saw only short exact quotes. We did not see the PDF, the figures or the code. Every number below is as the summary reported it, and we did not check it against the paper.

## Summary

**Claim.** A safety feature can be causally important and still be inactive on the prompts where the model fails. Something else can hold it down. The authors say that jailbreaks "could operate in part by suppressing safety-critical features". They score each feature by its input drive, the suppression it receives and its causal effect, and call the product the *counterfactual activation potential* (CAP).

**Method.**

- **Models:** Gemma-2-2B and Llama-3.2-1B (base), and Qwen3-8B, Qwen3-1.7B and Gemma-3-4B-IT.
- **Units:** per-layer transcoder features. Gemma-2-2B uses Gemma Scope, with 16,384 features per layer. Qwen3-8B uses community transcoders, with 163,840 per layer.
- **Data:** WildJailbreak, with 86,157 prompts per model, and HarmBench as a replication set. Greedy decoding gives at most 512 new tokens. Gemini 3.0 Flash labels each response as benign, harmful refused or jailbreak success.
- **Score:** CAP(f) is the product of three standardised terms. The first is how strongly the input drives feature f. The second is the weight of negative edges into f from active features. The third, SC, is the share of trials where ablating f flips a refusal.
- **Discovery (CSFD):** keep features that carry more activation mass on refused prompts than on benign ones. Re-rank them by Cohen's d, keep the top 50, and ablate each one on refused prompts where it is active. The authors call a feature causal when SC is above 0.
- **Baselines:** a difference-in-means direction, decoder alignment with a refusal direction, and linear probes. Random features and raw-activation probes are the nulls.

**Findings, as the summary reports them.** We did not check any number against the source's own text.

| Setting | Result |
| --- | --- |
| Causal candidates of 50, by model | Gemma-2-2B 47, Qwen3-8B 42, Gemma-3-4B-IT 39, Qwen3-1.7B 50, Llama-3.2-1B 50 |
| Best single-feature ablation flip rate | 81.0% on Gemma-2-2B, 82.5% on Gemma-3-4B-IT, 79.1% on Qwen3-1.7B |
| Suppressors of candidates amplified ×8 | mean activation −42%, flip rate 0.29 |
| Suppressors of random features amplified ×8 | mean activation −6%, flip rate 0.05 |
| Matched PAIR attacks, Gemma-2-2B | 182 pairs from 503 attempts (36.2%) |
| AUROC, benign against refused, Gemma-2-2B | CAP probe 0.788, raw activations 0.668, difference-in-means 0.546 |
| AUROC, benign against refused, Qwen3-8B | CAP probe 0.719, raw activations 0.421, difference-in-means 0.453 |
| Restoring one feature after a jailbreak | refusal returns in 27 of 182 prompts (14.8%) |

The abstract says the suppression on the highest-CAP features rises 2–4× under attack, and their activation falls by up to 80%.

## Where the claims go beyond the evidence

**Restoring one feature rarely works.** The causal test ablates a feature where it is active and refusal flips. The reverse test restores the feature after a jailbreak, and refusal returns in 14.8% of 182 prompts. So the data show that the features matter, not that suppression of them is what a jailbreak does. The authors say "could" and "in part".

**The key control is thin.** The random-feature null covers suppressor amplification. We saw no random-feature null for the ablation flip rate. Four of five models have causal effects in 78% or more of their 50 candidates. The paper does not show how many random active features also flip a refusal.

**Small samples in the term ablation.** The ablation of CAP's three terms uses 10 features on Qwen3-8B. Full CAP has ρ = +0.661 (p = 0.037). The three terms alone have p between 0.108 and 0.215. We saw no seeds, intervals or corrections for multiple comparisons.

**A judge sets every label.** One commercial model labels all responses. Its agreement is lower on the benign and refused boundary: 85.6–91.1% on Gemma-2-2B. The authors state this limit.

**Limits the authors state.** Per-layer transcoder error may hide features. Attribution edges come from static weights. The models stop at 8B, and the matched pairs use one attack, PAIR. Code is not linked in what we saw.

## Use in this repo

**What it bears on.** The issue ties this paper to `papers/default-on-poles` and to the audit's reading of active poles only. The audit scans where a pole is active and tests its explanation there. The paper's point is that a unit can matter causally while its activation is low, because another unit suppresses it. For a pole that is inactive on most tokens, a scan of top activations would not see that role.

**Where it does not apply.** The paper's units are transcoder features, which have a sparse code. Our poles are native MLP neurons, where one side is on and the other is off by the activation function. A default-on negative pole is on for almost every token, so suppression cannot explain its quiet. That case is the reverse of the paper's. The paper's tool, a static-weight edge from active features into a feature, needs a feature dictionary that we do not use for the registry.

**What we do already.** The registry's patching and ablation tests are sufficiency and necessity scores against matched random neurons. A matched null of this kind is the control that the paper lacks for its flip rate. Issue #8877 asks the nearest question: whether token poles suppress their own trigger, against a random-pole null. The paper adds no new method for it. It supports the question as one worth testing.

**What would change.** Nothing now. Suppose #8877 finds that a measurable input often holds VERIFIED poles down. Then the CAP form (drive times suppression times causal effect) would be a candidate score for that finding. We open no issue for that until #8877 reports.
