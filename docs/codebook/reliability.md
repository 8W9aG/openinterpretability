# The codebook's reliability

Each round codes a sample with the frozen prompt (`scripts/codebook.py prompt`). Two or more coders work alone, blind to each other and to the verdicts. Then the round measures Krippendorff's α for nominal data at both levels, with a 95% bootstrap interval over the explanations (2,000 resamples). The issue's bar is α ≥ 0.8 at the coarse level, and α ≥ 0.67 for provisional use (#3573).

## Round 1: codebook 0.1, 2026-12-01

**The setup.**

- **The sample:** 100 explanations (`samples/reliability.jsonl`), apart from the 200 that made the codes.
- **The coders:** two Claude models as Claude Code subagents, `claude-opus-5-5` (coder A) and `claude-sonnet-5-5` (coder B). Each read only its prompt.
- **The files:** `round-1/coder-a.jsonl`, `round-1/coder-b.jsonl` and `round-1/alpha.json`.

**The result.**

| Level | α | 95% interval | Share coded the same |
| --- | ---: | ---: | ---: |
| Coarse | 0.838 | 0.753–0.909 | 86% |
| Fine | 0.829 | 0.745–0.903 | 84% |

Both levels pass the bar for provisional use. The coarse point estimate also passes the bar of 0.8, but the interval's lower end doesn't. So the codebook stays provisional.

**Where the coders differ.** These are the 14 coarse disagreements, from `alpha.json`'s confusion matrix (coder A's code, then coder B's):

- **Around `chunk`:** chunk then concept (3), chunk then token (1), and syntax then chunk (1).
- **Between `concept`, `syntax`, `token` and `topic`:** concept then syntax, concept then topic, syntax then concept, syntax then token, token then syntax, and token then topic (1 each).
- **Around `prediction`:** prediction then chunk, and prediction then syntax (1 each). These are claims that a token is coming, which a coder can read as retrospective.
- **`register` against `other`:** 1.

Both coders also named the same hard boundaries in their reports. They are:

- within `chunk`, between collocations, compounds and slots.
- between `token.set`, `concept` and `syntax.wordclass`, for a word family that the explanation says is read from the word's form.
- between `topic.domain` and `register.genre`, for expository and procedural text.

The next version should sharpen those exclusion rules.

**Limits.**

- **One family (tested below).** Both round-1 Claude coders share one model family, so their 0.838 α is an upper bound. The cross-family check below adds a DeepSeek coder on the same 100 explanations.
- **No person.** No person has coded a sample, so the codebook is unverified against people. The issue's step 4, an LLM coder measured against human consensus, is still to come.
- **Codes the sample didn't test.** `position` and `unclear` never occur in the 100. `prediction` and `nonselective` occur only one to two times. Their α is untested, and a later sample should take more of them.

## Cross-family check: DeepSeek on round 1, 2026-12-02

**The setup.** With `DEEPSEEK_API_KEY` set, a third coder (`deepseek/deepseek-chat`, coder C) coded the same 100 explanations (`samples/reliability.jsonl`) using the frozen prompt. It worked blind to verdicts and to coders A and B. The files are `round-1/coder-c.jsonl`, `round-1/alpha-a-c.json`, `round-1/alpha-b-c.json` and `round-1/alpha-3way.json`.

**The result.**

| Comparison | Level | α | 95% interval | Share coded the same |
| --- | --- | ---: | ---: | ---: |
| Opus (A) against DeepSeek (C) | Coarse | 0.766 | 0.675–0.850 | 80% |
| Opus (A) against DeepSeek (C) | Fine | 0.764 | 0.676–0.847 | 78% |
| Sonnet (B) against DeepSeek (C) | Coarse | 0.732 | 0.626–0.823 | 77% |
| Sonnet (B) against DeepSeek (C) | Fine | 0.721 | 0.627–0.807 | 74% |
| Three-way (Opus, Sonnet, DeepSeek) | Super | 0.762 | 0.673–0.839 | 76% |
| Three-way (Opus, Sonnet, DeepSeek) | Coarse | 0.779 | 0.700–0.846 | 73% |
| Three-way (Opus, Sonnet, DeepSeek) | Fine | 0.771 | 0.698–0.838 | 70% |

**What this shows.** Cross-family agreement is about 0.07 lower than within-family agreement (0.766 against 0.838). That matches the warning that same-family α was an upper bound. Even so, both Opus against DeepSeek and the three-way check stay above the 0.67 provisional bar at every ontology level, including their 95% lower bounds.

## The registry's coding: codebook 0.1, 2026-12-01

**The setup.** One Sonnet coder (`claude-sonnet-5-5`) coded the registry's 4,134 distinct explanation texts. It worked with the frozen prompt, in 21 batches of up to 200, blind to the verdicts. The result is `codes-v0.1.jsonl`, with one row for each of the 5,081 records.

**The check.** The 100 reliability explanations are also in the registry, so the coding can be compared with round 1 on them:

| Comparison | Level | α | 95% interval | Share coded the same |
| --- | --- | ---: | ---: | ---: |
| Registry against coder A (Opus) | Coarse | 0.783 | 0.693–0.864 | 81% |
| Registry against coder A (Opus) | Fine | 0.766 | 0.678–0.849 | 78% |
| Registry against coder B (Sonnet, round 1) | Coarse | 0.806 | 0.715–0.884 | 83% |
| Registry against coder B (Sonnet, round 1) | Fine | 0.755 | 0.658–0.838 | 77% |

**What this shows.**

- **Test–retest.** The second comparison is the same model coding the same texts twice, in batches of different sizes. So the coding varies with its context.
- **Against Opus.** The registry's coding agrees with Opus a little less well than round 1's two coders agreed with each other (0.838).
- **The bar.** Both comparisons pass the bar for provisional use. Neither one's lower end passes 0.8.
