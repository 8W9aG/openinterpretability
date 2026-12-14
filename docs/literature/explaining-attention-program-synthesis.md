# Explaining Attention with Program Synthesis

**Citation.** Amiri Hayes (NJIT, work performed at MIT), Belinda Z. Li (MIT EECS) and Jacob Andreas (MIT EECS). "Explaining Attention with Program Synthesis". arXiv:2606.19317 [cs.LG, cs.AI], v3, 6 October 2026 (v1, 17 June 2026). Preprint, no venue given. [Paper](https://arxiv.org/abs/2606.19317). No code or data URL is in the paper, though Appendix A.4 promises a public code release. Synthesis used Claude Sonnet 4 (§2.2) and GPT-4o (Appendix A.4), at about \$150 in API cost. No funding statement appears. **Mismatch:** the arXiv abstract page still quotes v1 numbers ("average IoU above 75%", "only a 16% average perplexity increase"). The v3 HTML hedges them ("median IoU as high as 70%", "as low as a 16% average perplexity increase").

**Status.** Used. `open-interpretability head-program` (#3249) implements its attention-IoU metric and forward-pass attention-matrix replacement, paired with zero-ablation and uniform controls.

**Read.** On 2026-12-14 a reading subagent fetched `https://arxiv.org/abs/2606.19317` (v1–v3 abstracts) and the full v3 HTML at `https://arxiv.org/html/2606.19317` (0 LaTeXML errors). It read every section, table, caption, reference and appendix verbatim. It also downloaded and inspected Figures 2, 3 and 4, and parsed exact coordinates from the SVGs of Figures 5(a), 5(b) and 6. It did not render Figures 1, 7, 8 or 9, though it read their captions verbatim. The reader was this page's author, a model, through that subagent's report.

## Summary

**Claim.** A language model can write executable Python programs that mimic individual transformer attention heads from observed patterns. Swapping top-scoring programs into causal models keeps perplexity and downstream QA accuracy close to the unedited model across up to 25–40% of heads.

**Method.**

- **Models and units.** Four transformers totaling 1,664 attention heads: BERT-base (144 heads), GPT-2 small (144), TinyLlama-1.1B (704) and Llama-3.2-3B (672). Each unit is one head's post-softmax attention matrix.
- **Data.** TinyStories for extraction, synthesis, validation, alignment and perplexity. Six multiple-choice QA benchmarks for out-of-distribution causal checks: HellaSwag, PIQA, SciQ, ARC-Easy, Social IQA and COPA.
- **Synthesis.** The pipeline keeps the top 2.5% of attention weights per head and formats stratified query-to-key edges into a ~4,000-token prompt. The synthesis model writes a Python function `predict_attention_map(sentence: str) -> tuple[list[str], np.ndarray]` using NumPy, spaCy, NLTK and token-alignment helpers. One error-feedback round revises the function, and the better version becomes the head's *intended program*. Then each head picks its *best program* from the whole model's library by held-out IoU.
- **Metrics and baselines.** Pattern fit uses matrix Intersection-over-Union (IoU). Alignment baselines are Random Token, Random Column, Uniform (or Lower Diagonal) and Intended Program. Causal tests replace heads in descending IoU order during the forward pass, and compare against zero-ablation pruning, wrong-category programs (three seeds) and random guessing.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Synthesis volume and cost (§2.2) | Under 4,000 candidates across four models, 1,664 final programs, ~\$150 API cost |
| Mean best-program IoU (§3.1 prose) | GPT-2 69%, TinyLlama-1.1B 74%, Llama-3.2-3B 79% |
| Intended vs best mean IoU (App. A.6) | GPT-2 0.46 → 0.61 (95.8% changed), TinyLlama-1.1B 0.28 → 0.67 (99.9% changed) |
| Perplexity increase at 25% replaced (Fig. 5a SVG) | GPT-2 +32.5% (pruning +47.1%), TinyLlama +17.2% (+17.3%), Llama-3.2-3B +15.1% (+40.6%) |
| Perplexity increase at 50% replaced (Fig. 5a SVG) | GPT-2 +78.6% (pruning +303.8%), TinyLlama +66.8% (+119.1%), Llama-3.2-3B +72.3% (>400%) |
| IoU vs log perplexity increase (Fig. 5b) | GPT-2 r = −0.915, TinyLlama r = −0.999, Llama-3.2-3B r = −0.999 |
| Downstream QA accuracy (Fig. 6, §3.3) | Flat or near flat through 30–40% replaced, overlapping zero-ablation up to ~33–50% |

## Where the claims go beyond the evidence

- **The "16% average perplexity increase" claim does not match Figure 5(a).** The arXiv abstract page says replacing 25% of heads across the three models raises perplexity by 16% on average. Figure 5(a)'s SVG data gives +32.5% for GPT-2, +17.2% for TinyLlama-1.1B and +15.1% for Llama-3.2-3B. The three-model mean is +21.6%, not +16%.
- **Pruning explains much of the low-replacement result.** At 25% replacement in TinyLlama-1.1B, program replacement (+17.2%) matches zero-ablation (+17.3%). On downstream QA, Figure 6's caption notes that replacement overlaps zero-ablation up to about 50% in GPT-2 and 33% in TinyLlama. The authors acknowledge a likely pruning effect and sink-head dominance.
- **Internal numbers disagree across sections.** Section 3.1 reports mean best-program IoU of 69% for GPT-2 and 74% for TinyLlama-1.1B, while Appendix A.6 reports 0.61 and 0.67. Section 2.2 credits Claude Sonnet 4 alone, while Appendix A.4 adds GPT-4o. Section 3.3 claims four models in causal tests, but BERT-base is absent. Figure 6 subtitles print full dataset sizes, while Appendix A.5 says every QA benchmark used 200 examples.
- **No statistical tests, intervals or corpus counts.** No p-values, confidence intervals or corrections appear, even where prose calls differences "significant". Only the wrong-category baseline reports seeds (three). TinyStories train, validation and test counts are missing.
- **Category separation fails.** Appendix A.5 checks whether cross-category average IoU stays below 0.4, and reports that no model passes.
- **Global library re-ranking leaks across heads.** Over 95% of heads in GPT-2 and 99.9% in TinyLlama drop their own intended program for another head's program. That blurs whether a program explains one head's mechanism or just matches common structural sinks.
- **No public code or program library.** Appendix A.4 promises a public release, but no link exists in v3.

The authors state several limits. Many heads score below 60% IoU, and BERT-base fits poorly. Top programs are often simple attention sinks, and some hallucinate patterns. Synthesis also uses only one refinement round on TinyStories text.

## Use in this repo

- **Direct input to #3249.** Issue #3249 asked to check the secondary summary's "16% average" figure before building executable head programs. That figure overstates the result: the true three-model mean at 25% replacement is +21.6%, and zero-ablation matches program replacement on TinyLlama-1.1B there. Any head-program test here must therefore compare against zero-ablation or mean-ablation on the same head, not only against wrong-category programs.
- **Attention-matrix patching fits beside `harness/hooks.py` and `harness/heads.py`.** The harness already reads eager attention patterns (`runner.attention_patterns`, `openinterpretability/harness/heads.py`) and patches head outputs at `o_proj` / `c_proj` (`head_interventions` in `openinterpretability/harness/hooks.py`). Swapping a head's post-softmax attention matrix `A` with a program's matrix requires hooking inside attention or recomputing `A @ V` for that head, rather than only scaling `z` at `o_proj`.
- **Single-head held-out IoU and KL are stronger than TinyStories-only scoring.** The paper synthesises on TinyStories and re-ranks across a global library. In this repo, test each head program on held-out corpus windows and adversarial probes (`attention-head-audit` skill) without cross-head library search. Score it by pattern IoU and by single-head causal replacement (KL against the unedited model, compared to mean ablation).
- **Connects to #4471's rebuild test.** [`interpretable-weight-space-programming.md`](interpretable-weight-space-programming.md) scores readability by asking a fresh agent to rebuild code from a short description. For a head, a program synthesized from an explanation can be scored directly against the head's real attention matrix on held-out text.
