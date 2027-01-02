# The Modular Geometric Brain and Weights-Only Frontier MRI (CORTEX Paper III)

**Citation.** James Jackson (@unifiedenergy11), "Independent Researcher, CORTEX Open Research Laboratory". The title is "The Modular Geometric Brain & Weights-Only Frontier MRI: Universal Neural PCIe, RMSNorm Organ Composition, and Zero-Download Quantized Forensics". It is CORTEX Paper III, release v49.0.0, a [web page](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/modular-geometric-brain.html) dated 16 December 2026. The author announced it in [an X post](https://x.com/unifiedenergy11/status/2133262995631243527) on the same day. It is self-published and not peer reviewed. The [code](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition) is under the MIT license, with JSON "receipts" in its `data/` folder. On the day of the read, the repository's README was at v52.0.0, so the page is an older snapshot. The page states no funding and no use of AI tools.

**Status.** Not applicable. The page reports no measurement of a neuron, head or feature, and it doesn't define its key measures. The repo already loads original Hugging Face weights at a pinned commit, so the GGUF drift claim can't reach a record (*Use in this repo*).

**Read.** On 2026-12-17 a model (Claude Opus 5.5) read the source through a web-fetch subagent. The subagent read the whole page in its own text, 16,126 characters. It read the first 39,927 of the README's 131,069 characters in their own text, and the rest only as a summary. That summary disagreed with the README's own text, so this page uses nothing from it. The X post returned HTTP 402 and was not read. The figures, the linked PDFs, the JSON receipts and the code (`cortex_lab/gguf_xray.py`) were not seen.

## Summary

**Claim.** Small frozen "geometric cores" attach to different frozen language models, and add skills with almost no change to the host's other outputs. A separate tool reads quantised GGUF weights over HTTP Range requests, on a CPU, and audits frontier-size models with no download.

**Method.**

- **Universal Neural PCIe (v47).** A frozen core of 43,031 parameters is trained on Qwen2.5-7B. It mounts on SmolLM2-1.7B and OLMo-2-1B through "lightweight 274K host sockets". The page doesn't say how a socket attaches to the host's residual stream.
- **RMSNorm bus.** In the page's words: "Scaling each organ's injection by ||hlast|| / ref_rms restores exact compositional stacking." Without this rule, one branch can raise the residual norm 2.36 times and break the stack.
- **Organs.** A "Code Organ" and an "Anti-Sycophancy Shield" are among the add-ons. The page also names a "contradiction alarm" for programs.
- **GGUF X-Ray (v4.0 and v5.0).** A NumPy engine reads tensors by byte range, over HTTP or from a local file. It decodes 16 formats: "F32, F16, BF16, Q4_0..Q8_1, Q2_K..Q6_K, IQ4_NL, MXFP4". A "Static Logit-Lens" projects weights through the unembedding to decode "excised safety concepts". The page gives no threshold, vocabulary or test for "excised".
- **Baselines.** The base Qwen-7B, a "Matched Adapter", the Code Organ alone, and training with outcome labels only.

**Findings, as the source reports them.** All the numbers are the author's. The page gives no sample size for the AUROC or the lying-reviewer tests, and no seeds or intervals.

| Setting | Result |
| --- | --- |
| Collateral KL of the mounted cores (v47) | "0.000000–0.000005 bits". The prompts and their number aren't given |
| Collateral KL on general chat (v45K) | "KL=0.000000 b" |
| Lying code reviewer, base Qwen-7B against the three-organ bus (v48) | 0.0% against 100.0% |
| Lying code reviewer on "wild" code (v49B) | 77.1%, +77.1 points over the base |
| Contradiction alarm, cycle, undefined and fork programs (v48) | "1.0000 AUROC", "122.9× sep", with no trap examples in training |
| Dead against live fork, negatives are `if False:` branches (v49B) | "1.0000 AUROC", "197.7× sep" |
| GGUF X-Ray on a 2.8T Kimi checkpoint, on CPU | 127.4 s for the whole run, 35.9 s for the logit-lens step |
| Qwen2.5 BF16 weights on Hugging Face against their GGUF copies | "15–28%" drift, with no definition |
| Quantisation ladder of the same measure | Q8_0 0.54% to Q2_K 30.13% |

The issue's summary says "36 s" for the Kimi audit. That is the logit-lens step only, not the whole run.

## Where the claims go beyond the evidence

- **The key measures have no definition.** The page doesn't say how it measures collateral KL, on which prompts, or on how many. It doesn't define the "norm drift" either, or name the tensors and quantisation types. So none of these numbers can be computed again from the page.
- **Perfect scores with no sample size.** An AUROC of 1.0000 and a rise from 0% to 100% need the test set's size and how it was built. The page gives neither. In v49B the negatives are `if False:` branches, which a syntax check can find with no model.
- **A drift in quantised copies is expected.** Quantisation changes weights by design, and the page's own ladder grows from 0.54% at Q8_0 to 30.13% at Q2_K. So "15–28%" between BF16 and GGUF copies may be no more than the quantisation. The page doesn't compare the drift with that floor.
- **"Excised safety circuits" isn't tested.** The target is a checkpoint named "OBLITERATED", which suggests a known removal. The page shows no detection on a model with no removal, so the false-positive rate is unknown.
- **No intervals or seeds.** The page gives p-values, such as p = 4.4e-16, but doesn't name the test.
- **A null is promised but not shown.** The README names "pre-registered null controls", such as random matrices and shuffled anchors. The page shows no null next to these claims.

The author states four limits. Training with outcome labels only stalls at 41.7–51.0%. Unseen arithmetic and negation guards reach 58.3%. The fixed shield saturates on noisy code at 77.1%. And a static read of the weights is not a live run.

## Use in this repo

- **Near-zero KL doesn't show near-zero interference here.** `papers/explanation-guided-fixes/` measures each fix's token KL(base ‖ fixed) over 20,000 tokens of ordinary text, as `openinterpretability/fix/measures.py` does. In that paper, token KL didn't rank the poles that eight fixes break ($\rho = -0.10$). The written side table (H) fixes little at a token KL of 0.0000. Written neurons (G) have a token KL of 0.0003, but they break a right answer on a hard negative. So the page's "0 bits" alone wouldn't pass our interference report, which runs each VERIFIED pole's probes on the changed model (`docs/analyses/interference.md`).
- **A gated add-on matches our measure only behind its gate.** The repo's addition patch has a token KL of 0.0056 with its gate and 10.8 without it (`papers/explanation-guided-fixes/`). The RMSNorm bus scales an organ's injection, but the page doesn't say when an organ is off. A near-zero KL on general chat can mean that the organ seldom opens on general chat. It doesn't mean that it is safe on text that looks like its task.
- **Weight provenance is already pinned.** `_resolve_revision` in `openinterpretability/cli/__init__.py` resolves each model to a Hugging Face commit hash, and each record stores it as `model_revision`. No code path loads GGUF files or 4-bit or 8-bit weights. So a drift in GGUF copies can't reach a record. If a future model came only as a quantised copy, its records would need their own reproduction, but no issue plans one.
- **It says nothing about units.** The cores and organs are not read neuron by neuron, and the logit lens reads concepts from whole matrices. It neither tests nor threatens a VERIFIED explanation.
- **Related pages.** [`polar-modular-steering.md`](polar-modular-steering.md) also composes frozen modules on a frozen model, and measures the conflict between them. [`steering-specificity.md`](steering-specificity.md) splits a steering fix's side effects.
- **No follow-up issue.** The source gives no method that the repo can run and check. Its measures need definitions before any test.
