# Neuron Lens

**Citation.** a9lim and treetown, "with Claude". *Neuron Lens*, a catalog and explorer of the native MLP neurons and attention heads of open-weight language models, 2026. The site is [neuron-lens.com](https://neuron-lens.com/), with [/about](https://neuron-lens.com/about) and [/llms.txt](https://neuron-lens.com/llms.txt). The pipeline and the findings are at [github.com/stdlogits/neuron-lens](https://github.com/stdlogits/neuron-lens) (MIT). The site source is at [github.com/stdlogits/neuron-lens.com](https://github.com/stdlogits/neuron-lens.com) (AGPL-3.0). The data is in the Hugging Face datasets `stdlogits/neuron-lens-{qwen3.5,qwen3,olmo-3,gemma-4,pythia}`, and the lens weights in `stdlogits/rs-lenses-*` (CC BY 4.0). The site also serves an MCP server. The authors state no affiliations and no funding. The site and pipeline give no version and no release. The repository had 410 commits on `main` when it was read. It is a website and a code repository, with no paper and no venue. Claude Haiku 5.5 writes every label, and the credits list Claude among the makers.

**Status.** Planned. Its input-side lens is a read that the repo lacks, and #10993 adds one and measures it on Pythia-70m. The label comparison that #10899 asked for can't run yet: the catalog has no labels for any Pythia model.

**Read.** On 2026-12-09, two `web-fetch` subagents (Claude) read the sources. They read the site's About page, its front page, all of `llms.txt` in two parts, and the Pythia-70m model and layer pages. From the pipeline repository, they read the README, `docs/design.md`, the findings index and three findings pages in full: `labels.md`, `reading-neurons.md` and `attention-neurons.md`. The other findings pages (`lenses.md`, `gemma-4.md`, `qwen3-sizes.md`, `tokens.md`, `metric.md` and `units-in-context.md`) were not read. Their numbers come from the README's summary of them, and this page leaves them out. The Hugging Face dataset card returned no content. No one opened a single unit page, the MCP server or the data files.

## Summary

**Claim.** A model's own neurons and heads are readable units, with no learned dictionary. Two weight lenses read what each unit writes and what drives it, and those reads predict the unit's causal effect. The premise comes from Cammarata's "Neural Networks Are Already Clean".

**Method.**

- **Models.** Qwen3.5 0.8B–9B and Qwen3 0.6B–14B, each base and post-trained. OLMo 3 7B at seven training stages. Gemma 4 12B, base and instruction-tuned. Pythia 14M–6.9B. In total, 10.6M neurons and 26k heads. Qwen3-0.6B and Qwen3-4B are width-pruned from larger Qwen3 models.
- **Units.** Each neuron of a gated MLP has a + pole and a − pole, by the sign of its activation. Pythia's GELU neurons have one pole each. Heads are read through their QK and OV circuits. In the gated attention of Qwen3.5, each channel of a head's output is an "attention neuron" with two poles.
- **Top activations.** About 15M positions from web, Chinese, code and chat text, in documents of up to 256 tokens. Each pole keeps its 64 top documents.
- **Exact drivers.** Each common token is put in turn at one position of 8 documents. The tokens that raise the activation most are the pole's drivers.
- **Lenses.** Both are fitted on 1,000 web documents of 128 tokens. The *R-lens* is the J-lens of Gurnee et al. (2026) under the propagation rules of RelP (Rezaei Jafari et al., 2025). It maps a direction to the residual that enters the last block, then reads it through the unembedding. The *S-lens* is the K-lens (Vogel, 2026, unpublished) under the same rules. It maps back to the input embeddings. Each pole gets eight reads.
- **Steering test.** A pole's write is added at 1× and 4× its typical activation, at 48 positions of 16 held-out documents. The score is Pearson's r between the change in log-probabilities and the lens's read. The control is a random other pole's read, and the threshold is the 99th percentile of mismatched pairs.
- **Census.** Each read gets a z-score against other poles of the same layer and sign, then Benjamini–Hochberg at 5% FDR per layer.
- **Labels.** Claude Haiku 5.5 labels each pole from an evidence card. The card holds one input read and one write read (24 tokens each), the tokens they share, and the pole's top 5 contexts.
- **Label check.** For 150 random firing poles per model, a scorer sees the label and 8 contexts. Four are held-out top firings (ranks 6–24) and four are firings of another pole of the same layer. The score is AUROC per pole. The control scores another pole's label on the same contexts.

**Findings, as the source reports them.** These are from the pages read in full. The default model is Qwen3-8B.

| Setting | Result |
| --- | --- |
| Steering, R-lens write read, 1,194 neurons | Median r 0.42–0.48 at L4–L8, 0.62–0.73 at L12–L16, 0.92 at L24, 0.97 at L32. Controls within ±0.04 |
| The same, from L5 | 95–100% of poles pass the mismatched pairs' 99th percentile |
| Label check, catalog labels, per model | Firing AUROC 0.76–0.89. Another pole's label 0.47–0.53 |
| Label check, attention neurons and heads | Firing AUROC 0.71–0.76 and 0.61–0.77 |
| Pilot, 160 poles, Sonnet explainers | Firing AUROC: lens only 0.75, contexts 0.87, both 0.88. Control 0.52–0.58 |
| Simulation, 150 poles, 960 tokens each | Token-level correlation 0.16 for the label, 0.01 for another pole's label |
| S-lens at L0 | Names the peak token of 36% of a pole's top firings. Another pole's read: under 0.1% |
| Gated channels, Qwen3.5, kurtosis of channels over a rotation | 2.4–25 in gated attention. 1.02–1.27 in the ungated Qwen3-1.7B |
| Gated channels, Qwen3.5-2B | The value read passes the census for 73% of poles at gated layers |

## Where the claims go beyond the evidence

- **The label check uses easy negatives.** A label must tell a pole's own top firings from another pole's top firings. That measures recall against unrelated text. It doesn't test same-token-other-sense negatives, paraphrase holdouts or near misses. Those are the probes that our reviewer writes (`interpretability-illusions-review`, items 1, 2 and 4). A label that names only the trigger token can pass it.
- **The label scores are weak where they are strict.** The token-level simulation correlation is 0.16. The firing AUROC of 0.76–0.89 comes from a much easier task. The site's headline gives only the second.
- **Two sources disagree on the headline.** `llms.txt` gives the label check as AUROC 0.82–0.88 on six models, against 0.44–0.54. `labels.md` gives 0.76–0.89, against 0.47–0.53. The site doesn't say which set of models each range covers.
- **Steering correlates the read with its own direction.** The R-lens and the steering test both start from the pole's write vector. A high r shows that the lens tracks the write's direct effect, not that the label is right. The authors say that the lens gives directions, not effect sizes.
- **No per-unit test.** The census is per layer. In the authors' words, "neither the catalog nor the explorer keeps a per-unit test". A unit page can show a read that is noise.
- **Short contexts.** Activations come from documents of up to 256 tokens. The authors say that some poles may be long-context poles that this misses.
- **No intervals or seeds on most numbers.** The pilot states about ±13 points at 40 poles a band. Most other numbers have no interval.
- **The labels for Pythia don't exist yet.** The site lists Pythia as unlabelled, so its catalog-scale claims rest on the Qwen, OLMo and Gemma models.

The authors state most of these limits on their own pages, which a reader should credit.

## Use in this repo

- **The unit and the premise match.** The repo also splits neurons into poles by sign (`native-neuron-audit`, `already-clean.md`). It audits Pythia-70m too: 642 random units, 16.2% VERIFIED on first reading (`docs/analyses/registry-stats.md`).
- **The label comparison has to wait.** #10899 asked to compare Neuron Lens's labels with our VERIFIED explanations on Pythia-70m. The catalog has no Pythia labels, and the Qwen models it labels (Qwen3, Qwen3.5) are not the ones we audit (Qwen2.5). When Pythia labels appear, a comparison on our 154 standing VERIFIED Pythia-70m poles becomes possible. This review opens no issue for it, because the data doesn't exist.
- **Its check is weaker than our verdict.** Our verdict needs causal tests, and hard negatives and held-out positives from a reviewer who tries to break the claim (`docs/PROTOCOL.md`). Its label check would miss the first illusions on our checklist: the same token in other senses, the same topic without the feature, and paraphrases. So a Neuron Lens label is a prior for the proposer, not evidence for a verdict.
- **The R-lens is close to what we have.** `harness/readouts/jlens.py` reads a pole's output through the logit lens and the J-lens, which `verbalizable-global-workspace.md` reviews. The R-lens adds RelP's rules. #3582 tries RelP, but for attribution, not for a lens. Its steering result supports our use of the J-lens over the logit lens before the last layers.
- **The S-lens is new here.** The repo has no weight read of what drives a pole. On Pythia-70m L0, the site reports that the S-lens names the firing token for 98% of poles. #10993 adds an input-side lens, measures it on Pythia-70m against a mismatched-pole null, and checks it against the released data.
- **The released data is usable.** The data is CC BY 4.0, and the pipeline is MIT. The repo could read the Pythia reads as proposer priors with attribution. The site source is AGPL-3.0, so its code must not enter this repo.
- **Gated attention channels.** The findings page `attention-neurons.md` measures the channels of Qwen3.5's gated attention as units, with a kurtosis test against a rotation. That is the source behind #10898's post, and the comment on #10898 records it. No model in the registry has gated attention, so the audit scope (#3249) doesn't change yet.
