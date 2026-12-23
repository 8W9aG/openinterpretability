# Cyborg Language Models

**Citation.** Michael Ivanitskiy (MATS and Colorado School of Mines), Nathan Hu (Stanford University) and Lee Sharkey (Goodfire). "Cyborg Language Models". Blog post, December 2026, no version or venue given. [Post](https://miv.name/clm-website/). [PDF](https://miv.name/clm-website/blogpost.pdf). [Code](https://github.com/mivanit/cyborg-language-models) (GPL-3.0). [Data](https://huggingface.co/datasets/mivanitskiy/clm-data-v1). MATS supported the work. Claude Opus 5 wrote one set of programs. Agents on Claude Opus 5.5, Sonnet 5.5 and Fable 5.1, and on GPT-6.1 Sol and GPT-6 Astra, wrote another. The authors state that "Claude did most of the legwork implementing things". This "CLM" is not the one in [*Context Language Models*](context-language-models.md).

**Status.** Partial. #15129 ran explanation-derived programs as the coverage simulator with shuffled and random-token-set nulls ([`registry-coverage.md`](../analyses/registry-coverage.md)). #14538 and #8836 hold the token-list baselines.

**Read.** On 2026-12-20. A model read the website, the code's README and the dataset card for us. Part of the website came back only as a summary. So we read the text of the PDF ourselves. That covers sections 1 to 6, appendices 7.1 to 7.3 and 7.6 to 7.12, and the contributions. We read only the start of 7.4, and we skipped the example programs in 7.5. We saw the captions and the tables, but not the figures. So we have no values for Figures 39 and 40, except those that the tables repeat. We did not run the code or open the data files.

## Summary

**Claim.** A short program can explain an SAE latent: it reads the tokens so far and returns whether the latent fires on the last one. Such programs can be scored with no simulator model. They can also replace the first four blocks of a small model, together with a learned map.

**Method.**

- **Model and units.** Gemma 3 270M, with 18 layers. The units are the 16,384 latents of one Gemma Scope 2 JumpReLU SAE on the residual stream at layer 3, in its small-L0 setting. 8,434 "main" latents fire at least once in 10,000 tokens. The other 7,950 are "rare".
- **Data.** The uncopyrighted Pile, in windows of 64 tokens. The fit, tune, selection and test sets share no document.
- **Programs.** There are four kinds. Lists hold tokens, or tokens and token pairs. Trees are small decision trees. Claude Opus 5 wrote one program per main latent in four turns. A swarm of coding agents wrote 23,064 more for the latents that were poorly explained.
- **Score.** Weighted F1. Its recall counts a strong firing up to 10 times as much as a weak one, and its precision has no weights. The program with the best score on a selection set wins, if its source is at most 128 KB compressed. This gives 16,192 programs, the "best set".
- **Extras.** The swarm also wrote 7,365 short programs for one part of a latent each.
- **Replacement.** The authors remove blocks 0 to 3. Each program writes a trained vector where it fires. A learned map of the recent tokens' embeddings adds to that. The *token map* is linear in the current token (410,000 parameters). The *pair MLP* reads the current and the previous token (32.3M parameters). The vectors and the map train on KL to Gemma, and the later blocks stay frozen.
- **Controls.** The learned map alone. The latents' true firings (the oracle). True firings shuffled within a window. Random firings at each latent's rate. Random token sets that match each latent's rate, which test whether more trained vectors help by themselves.

**Findings, as the source reports them.**

Share of latents with weighted F1 above 0.8, on 131,072 test windows (Table 8):

| Programs allowed | Main latents | Rare latents | All 16,384 |
| --- | --- | --- | --- |
| Token lists | 37.6% | 57.1% | 46.4% |
| Token lists and pair lists | 49.0% | 66.8% | 56.9% |
| Lists and trees | 49.7% | 66.8% | 57.2% |
| LLM and swarm programs only | 47.4% | 9.3% | 28.8% |
| All (the best set) | 56.2% | 69.7% | 61.9% |

KL to Gemma in nats, with blocks 0 to 3 replaced, on 2,048 test windows after training on 1M windows (Table 11):

| Programs | No learned map | Token map | Pair MLP |
| --- | --- | --- | --- |
| None | — | 0.409 | 0.253 |
| Token lists | 0.548 | 0.357 | 0.259 |
| Pair lists | 0.493 | 0.296 | 0.244 |
| Best set | 0.372 | 0.268 | 0.227 |
| Best set and extras | 0.312 | 0.249 | 0.219 |
| Random firings | — | 0.438 | 0.270 |
| Oracle (true on/off firings) | 0.219 | 0.182 | 0.158 |

Other results:

| Setting | Result |
| --- | --- |
| Random token sets, 256k training windows, one seed (Table 13) | KL 0.468 with the token map (0.428 alone) and 0.368 with the pair MLP (0.307 alone) |
| Best set and extras, the same setting | 0.292 and 0.268 |
| Programs in place of the main latents, nothing trained (Figure 58) | Cross-entropy rises by 0.96 nats, against 9.20 for zeroing, 5.90 for resampling and 0.37 for the true firings |
| Benchmarks, gain from programs (Figure 11) | HellaSwag +0.6 and +0.9 points. No clear gain on PIQA or ARC-Easy |
| Programs added to an intact Gemma, after block 3 (Table 7) | Cross-entropy rises by 0.006 to 0.007 |
| Cost | About $1,930 for the Opus 5 programs. The swarm used "roughly tens of billions of tokens" |

## Where the claims go beyond the evidence

- **The pair MLP is larger than what it replaces.** Blocks 0 to 3 hold 22.3M parameters. The pair MLP has 32.3M, and the programs' vectors add 15.1M. The programs' source is 41.4 MB compressed, and the authors count it apart. So the best KL, 0.219, is not a smaller model. The token map with programs is smaller, at about 15.5M trained numbers.
- **The size of the gain depends on the baseline.** The abstract gives 0.249 against 0.409. Against the pair MLP, the gain falls from 0.160 to 0.034. The pair MLP alone also beats all the programs with no map (0.253 against 0.312). The introduction gives both comparisons, but the abstract gives only the first.
- **No untrained model.** The post cites the finding that SAE latents of random transformers score about as well as trained ones. It answers with behavioural controls. But it fits no programs to an untrained model, so 61.9% has no null.
- **One layer, chosen for its score.** The authors chose layer 3 of layers 1 to 4 because simple programs explain it best. They say so, and they report the share on new windows. On the large-L0 SAE of the same layer, only 4% of latents reach 0.9 with a list or a tree, against 27%.
- **"Readable" was not measured.** The abstract speaks of "explicit, readable programs". The authors state that they did not measure this. Fitted tables are 4.8% of the programs and 70.4% of the source.
- **The capacity control is not settled.** Random token sets make the replacement worse than no programs. A fully trained model could learn to ignore them, so the authors read this as a sign of too little training. They also ran no random sets in place of the extras.
- **Few seeds.** The main arms have three seeds on the same training windows. Many controls have one.
- **Parts of the release are incomplete.** The dataset card says that the per-latent scores behind the 61.9% are not included. It also says that the code does not reproduce HellaSwag and ARC-Easy.

The authors deserve credit. They name most of these limits, list what they chose on each set of windows, and report a negative result (Table 7).

## Use in this repo

**Token lists are the floor to beat, and ours is missing.** Lists reach 56.9% of latents, and LLMs and agents add 5 points. Our only floor with no language model is N2G, which scores detection 0.56 against the agent's 0.61 over 4,531 held-out experiments ([`n2g-baseline.md`](../analyses/n2g-baseline.md)). N2G reads only top examples, so nothing teaches it where a pole is silent. The post's lists keep a token only when its precision on the corpus clears a cutoff. #8836 adds a token lookup from the top examples, and #14538 fits a detector on the scan corpus. The post's pair lists fit between the two, and they are cheap to add to #14538.

**The post does not show that lists would do as well here.** Its units are sparse latents of an early layer, and its label is "fires at all". Our poles are dense, and our line is 0.25 of the maximum. The authors list neurons as future work. On our side, [`executable-annotations.md`](executable-annotations.md) has the same gap, and #14538 is the test for both.

**We already run explanations inside the model, with a judge in the way.** `open-interpretability coverage --simulation` sets each VERIFIED pole to the activations that a judge predicts from its explanation. On GPT-2 under resample ablation, the explanations keep 5.43% of the loss effect, against 6.23% for the real activations ([`registry-coverage.md`](../analyses/registry-coverage.md)). After layer 0 the two are 0.41% and 2.12%. That gap mixes two errors: a wrong explanation, and a judge that applies it badly. A program has no second error, and it runs on any number of windows. The judge's runs had only 16. #15129 adds a program arm.

**Two of the post's controls fit that test.** Our null is random poles with their real activations. It asks whether the units matter. It does not ask whether the predicted positions matter. Shuffled firings ask that, and random token sets at the pole's rate ask whether any consistent feature does as well. #15129 includes both. They would also serve the budget in #3567. Nothing is trained in our test, so a capacity control is not needed for trained vectors.

**A program on a claim is an optional field at most.** It would give a per-token prediction that anyone can run again. It would not replace the probes. A program fitted to the corpus can hold a table and explain nothing, which is 70.4% of the post's source. The reviewer's probes test the text of a claim on new inputs, and a claim about meaning may have no short program. So #15129 writes programs from explanations outside the record. The record's schema stays as it is until that shows a gain.

**Fit is a loose guide to causal use.** The extras score poorly alone, but they cut KL from 0.268 to 0.249 with the token map. Token lists predict firings fairly well (mean F1 0.591 on main latents). With the pair MLP, they make the replacement slightly worse than no programs (0.259 against 0.253). Our own scores point the same way: detection separates VERIFIED records from the rest with an AUROC of only 0.57 ([`verified-vs-detection.md`](../analyses/verified-vs-detection.md)). This supports the choice to report detection and not gate on it. It is also why causal scrubbing is reported apart (`docs/PROTOCOL.md` §4).

**Its description of earlier work needs care.** The post says that programs for a quarter of the attention heads cost "as little as 16% in average perplexity". Our page on that paper finds a mean of 21.6% over the three plotted models ([`explaining-attention-program-synthesis.md`](explaining-attention-program-synthesis.md)).

**No question for the maintainer.** Nothing here changes the decision rule.
