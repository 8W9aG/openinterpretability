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

- **One family.** Both coders are Claude models, and models of one family can share their readings. So this α is an upper bound on the agreement of independent coders. A coder from another family, such as DeepSeek, codes the same 100 once a key is set.
- **No person.** No person has coded a sample, so the codebook is unverified against people. The issue's step 4, an LLM coder measured against human consensus, is still to come.
- **Codes the sample didn't test.** `position` and `unclear` never occur in the 100. `prediction` and `nonselective` occur only one to two times. Their α is untested, and a later sample should take more of them.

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
