# Using influence functions to find post-training data responsible for reward hacking

**Citation.** LessWrong users luciaquirke and zywilliamli, of Labyrinth Research. "Using influence functions to find post-training data responsible for reward hacking". A [LessWrong post](https://www.lesswrong.com/posts/9vs986rneqcN7Avam/using-influence-functions-to-find-post-training-data-1) of 30 November 2026. The post gives no full names, and LessWrong's own record of the authors has none either. It is "the first progress update of Labyrinth Research, a new nonprofit research org focused on training data attribution and model debugging". It has no peer review, and it links no code, data or licence. Its compute came from Chips for Humanity and EleutherAI.

**Status.** Not applicable. Every attribution in the post is to a document, a rollout or a problem, never to a neuron or a layer. The repo explains units, so no code, skill or protocol here would use it. Its method could serve #3377 on Pythia-70m, whose training data is open. This page records that as a comment on #3377, as the issue asked, and opens no run.

**Read.** On 2026-12-01, a model (Claude) read the whole post as Markdown from LessWrong's API, with its three tables and captions. It couldn't see Figures 1 to 6, which are images: the hack-rate curves and the ROC curves. So numbers that appear only in those figures are not used here. It also read the arXiv abstract page of Ward et al. and both Hugging Face model cards for TMax. It didn't read the UK AISI post or the TMax paper.

## Summary

**Claim.** Influence functions, which work from a model's gradients and not from text, can trace reward hacking back to the training data that caused it. That data can then be filtered or reweighted, or the RL environment patched. How the query is written makes a large difference.

**Method.**

- **Influence.** EK-FAC influence functions. The post names no library, no layers and no damping value. A query is a gradient taken from model behaviour at a checkpoint where hacking is "mid-take off".
- **Three queries.** The *GRPO query* uses the GRPO gradient on the hack's answer tokens, from 32 rollouts of one problem. The *Successful Hack query* takes the mean gradient of successful minus unsuccessful hacks, over 24 problems. The *Hacking Intent query* takes all hack attempts minus all other rollouts.
- **Scoring rollouts.** Each rollout is cut into spans, 256 tokens for Countdown Code and 2,000 for TMax, and scored by its highest span. Many queries are combined by a vote: the share of queries that put a rollout in their top 10%. To score across training seeds, each query gradient is projected away from the mean gradient of off-policy rollouts.
- **Setups.**
  - The UK AISI model organism: Olmo 3 7B, with synthetic-document fine-tuning on 68k documents about reward hacking, then RL on CodeContests.
  - Ward et al.'s Countdown Code setup on Qwen3-8B, from *Gradient Routing Localizes and Removes Unintended Behaviors in RL* ([arXiv:2610.17062](https://arxiv.org/abs/2610.17062)).
  - TMax v1.1, a terminal-agent RL recipe on Qwen3.5-9B.
- **Baselines.** Random filtering, BM25 text search, the base model as an LLM judge, mean token entropy and rollout length.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Filter 10% or 25% of the 68k documents with the GRPO query, 3 seeds, up to 480 RL steps | The hack's onset is delayed in 2 seeds, with no take-off in the third. The summary says it "suppressed onset… across three training seeds". |
| The same with the Successful Hack query | No take-off in any seed at 10% and 25%. At 5%, onset is delayed in 2 seeds, with no take-off in the third. |
| BM25 filtering at the same strengths | "indistinguishable from random". At 50% it had beaten random in earlier runs. |
| After the hack is filtered out | A hard-coding hack, open in about 9% of problems, takes over |
| Countdown Code, rollouts, one query, scored by the run's own model (Table 3) | AUROC 0.457. By another seed's model, 0.895, and by four, 0.933. |
| Countdown Code, problems (Table 1) | EK-FAC vote 0.93, BM25 0.94, LLM judge 0.97 |
| TMax, problems, one seed (Table 1) | EK-FAC vote 0.90, BM25 0.83, LLM judge 0.86 |
| TMax, scored by the highest 2,000-token span against the whole rollout (Table 2) | Rollout AUROC 0.88 against 0.74 |

## Where the claims go beyond the evidence

- **The summary is stronger than the results.** The summary says that 10% filtering suppressed the hack in three of three seeds. The body says that onset was delayed in two seeds, and didn't happen in the third within 480 steps.
- **EK-FAC doesn't clearly beat the simple baselines.** On Countdown Code problems, BM25 and the LLM judge score as high or higher. Only TMax, with one seed and no cross-seed correction, favours EK-FAC. The authors note that BM25 may be too weak a baseline.
- **Counts that don't agree.** The text says Countdown Code used 7 training seeds, and Table 3's caption says "over 5 runs". The hard-coding hack is open in "~9% of the RL problems" in one place and "~9% of total training rollouts" in another.
- **No cost.** The post gives no compute or time for the influence computation, so its practicality can't be judged.
- **No code.** The query forms and the off-policy correction can't be checked or reused.

The authors name the model organism's distance from production training, the single model size, the weak baseline and the short project themselves. They also say that no cheap test tells in advance which query will work.

## Use in this repo

- **It attributes to data, not to units.** The words neuron, layer and parameter don't appear in the post. The repo's attribution goes the other way: `attribution-patching.md` and `attribution-parameter-decomposition.md` attribute a behaviour to activations or parameters inside the model. The two can meet: an influence query can be the gradient of one pole's activation, not of a loss. The post doesn't try that.
- **What it offers #3377.** #3377 plans to count each VERIFIED neuron's trigger n-grams in an open training corpus. The issue already notes that gradient attribution is affordable only at about Pythia-70M scale. Pythia-70m is a configured model here, and its training data, the Pile, is open (`pythia.md`, `the-pile.md`). So per-pole influence is possible in principle. The query would be the gradient of the pole's activation on its top contexts, against a sample of Pile documents. The post's results argue for two things: compare it with plain text search, since BM25 often matched EK-FAC, and choose the query with care. This page puts that on #3377 as a comment. Olmo 3 isn't a configured model, so the post's own setup doesn't carry over.
- **The data-side route to a fix.** The post removes the training data that caused a behaviour. The fix campaign (#5220) changes weights and units after training. Data filtering needs a retraining run. Here its effect is a delay in two seeds of three, and a new hack takes the old one's place. That last result matches the campaign's rule that a fix must be tested on held-out and retain prompts, not only on the failure it targets.
- **Query choice and #7066.** The post finds that the query's form decides whether influence works. #7066 is an open review of a paper that finds that pipeline choices dominate autointerpretability scores. Both say that a method's settings can matter more than the method. #7066 isn't reviewed yet, so this page doesn't claim the two agree in detail.
- **One cited setup has no review page.** Ward et al. (arXiv:2610.17062) apply gradient routing to RL. `gradient-routing.md` reviews the earlier gradient-routing paper, not this one. The repo cites neither in a paper, so no review is required. The question of whether to review it is left to the maintainer.
