# SciWrite

**Citation.** Lorena A. Barba (The George Washington University). "SciWrite: an Agent Skill for reviewing the writing quality of scientific manuscripts", version 1.0.0 of 28 October 2026. [Repository](https://github.com/labarba/sciwrite). Zenodo archive: [10.5281/zenodo.23728600](https://doi.org/10.5281/zenodo.23728600) for the latest version, and [10.5281/zenodo.23728601](https://doi.org/10.5281/zenodo.23728601) for version 1.0.0. It is an Agent Skill in plain Markdown with an eval harness, not a paper, and it has no peer review.

- **Licences.** The skill, references, docs and test passages are under CC BY 4.0. The scripts in `tools/` are under BSD 3-Clause. GitHub's sidebar names only the BSD licence, and Zenodo's names only CC BY 4.0.
- **Origin.** The skill comes from the GWU course MAE 6291. Pass 6 was contributed by Kyle Niemeyer. The method follows Kristin Sainani's course *Writing in the Sciences*, and Pass 6 follows Nature's guide to the summary paragraph.
- **Tool disclosure.** `HISTORY.md` says that version 0.1 used three AI tools: Comet to collect the course videos, NotebookLM to summarise their transcripts, and Claude to write the skill. Version 1.0 was "worked out with Claude Code". No funding is stated.

**Status.** Run on two papers (#7521). It found 155 things: 89 in `papers/conformal-line` (published) and 66 in `papers/below-the-line` (preprint). Three kinds were new and right, and each became an issue. They are one name for each defined term (#15506), numbers that disagree inside a paper (#15507) and the abstract's moves (#15508). Clutter phrases, dangling modifiers and results that open with a table were not worth a rule. No code, skill or protocol here depends on it yet.

**Read.** On 2026-11-29 a `web-fetch` subagent read these files for this page's author, a model (Claude Opus 5.5). It read them in full, in the source's own text:

- the README and `skills/sciwrite/SKILL.md`.
- `references/section-guidance.md` and `references/summary-paragraph.md`.
- in `evals/`, the `README.md`, `BASELINE.md`, `evals.json`, `ANSWER_KEY.md` and both trigger-query files.
- both licence files, `CITATION.cff`, `CHANGELOG.md` and `HISTORY.md`.

It read the repository, release and Zenodo pages for their metadata. It didn't read the scripts in `tools/` or the eval inputs. Quotes were capped at 125 characters.

## Summary

**Claim.** An agent can review the writing of a scientific manuscript, not its science, in six passes taken from a course on scientific writing. It never changes a claim. A with-and-without test shows that the skill raises the pass rate of an LLM's reviews.

**Method.**

- **The passes.** The first five read the whole text, and the sixth reads only the abstract.
  1. *Clutter.* A table of dead-weight phrases, such as "due to the fact that" → "because" and "in order to" → "to". It also covers empty openers, redundancies, and negatives that a positive word can replace.
  2. *Voice and verbs.* Passive voice that hides who acted. It also covers smothered verbs, such as "provides a description of" → "describes" and "makes an adjustment to" → "adjusts".
  3. *Sentences, paragraphs and sections.*
     - *Sentences:* buried predicates, with more than about 12 words between subject and verb. Also overloaded sentences, dangling modifiers and a vague "This".
     - *Paragraphs:* one idea each, with a topic sentence, and transitions that fit.
     - *Sections:* an Introduction that states the gap, and Results that open with the finding, not "Figure 3 shows". The Discussion opens with the answer and states its limits.
  4. *Terminology.* The "Banana Rule": one name for each defined term throughout, with acronyms defined at first use.
  5. *Numbers and citations.* Values that disagree between the abstract, the text and the tables. It also covers the "Telephone Game": a statistic cited only to a review, not to its primary source.
  6. *The summary paragraph.* Seven moves in Nature's order, each with a sentence budget. The moves start with the field and its background. Then come the problem and the main result ("Here we show"), its relation to prior belief, and its context. The default word target is 200, and the ceiling of 300 applies only when the optional seventh move is present.
- **Severity.** CRITICAL "actively misleads the reader", MAJOR "significantly impairs clarity", and MINOR is "worth fixing". Each CRITICAL and MAJOR finding comes with its place, the original text and a revision. The skill must not change the science or a claim's strength, and must not invent numbers.
- **The evals.**
  - *Output tests:* each runs once with the skill and once without, and a blind LLM judge grades each assertion. The judge model isn't named.
  - *Trigger tests:* queries that should or shouldn't load the skill, each run three times.

**Findings, as the source reports them.**

| Result | Setting | Value |
| --- | --- | --- |
| Mean pass rate, with and without the skill | Baseline, tests 1–7, one run each (`BASELINE.md`) | 0.74 against 0.56 |
| Pass rate where the skill loaded | Tests 3, 4, 5 and 7 (our sum of the table) | 24 of 28 against 16 of 28 |
| Tests where the skill didn't load | Same | 3 of 7 (tests 1, 2 and 6), "effectively baseline runs" |
| Abstract with no result | Test 5 | 7 of 7 against 2 of 7 |
| Cost per test | Baseline | 74,000 tokens against 42,000, $0.20 against $0.14 |
| Trigger queries | Version 1.0.0 (`CHANGELOG.md`) | Loads 16 of 16 train and 10 of 10 validation queries, up from 14 of 16 and 8 of 10 |
| Assertions | Version 1.0.0 (`HISTORY.md`) | 63 of 73 with the skill, 42 without |

**Where the claims go beyond the evidence.**

- **One run per test.** Each output test ran once in each configuration, and a single LLM judge graded it. A difference of a few assertions in one test is within what a second run could change.
- **The later results aren't published.** Version 1.0.0's 63 of 73 and its trigger rates appear only in `CHANGELOG.md` and `HISTORY.md`. The only results file is the baseline, from a development version. `BASELINE.md` itself lists 10 flaws in its tests, and says to "fix them before relying on comparisons".
- **The baseline doesn't match the current tests.** Tests 3, 6 and 7 changed after the baseline run. `evals.json` now holds 9 output tests and 73 assertions, and the baseline reports 7.
- **The test passages are invented.** Most tests plant errors in invented passages, and two are drawn from the course itself. The README says that those two "measure fidelity to the method, not performance on new text".
- **Inconsistencies.**
  - The trigger sets are described as 12 and 8 queries, but the files hold 16 and 10.
  - Version 0.1.0 is dated 27 October, 3 August and April 2026 in three places.
  - A missing section element is MAJOR in one file and CRITICAL in another.
  - The README says that Nature "caps" a summary at about 200 words, but the reference treats 200 as a target and 300 as a ceiling.

The author states some of these limits herself. The skill "is not a substitute for technical peer review", and a flagged term "may be standard in your field".

## Use in this repo

- **Where the repo's checks already agree.** The STE linter (`asd-ste100`, run on papers by `scripts/ste_prose.py`) flags passive voice. It flags nominalisations after "perform", "conduct" and "carry out", which is part of Pass 2. Its synonym-rotation rule is the Banana Rule, for verbs only. `papers/terms.toml` replaces the project's own terms in papers (#6851). `write-paper` checks the prose's numbers against `results.jsonl`, and caps a preprint's abstract at 220 words (`scripts/paper_abstract.py`, #6929). Nature's target is 200.
- **What the repo lacks.**
  - Pass 1's clutter phrases, and smothered verbs such as "provides a description of".
  - Pass 3's buried predicates and dangling modifiers.
  - Results that open with the finding, and a Discussion that opens with the answer.
  - Pass 4's one name for each defined noun.
  - Pass 5's check for a statistic cited only to a review.
  - Pass 6's order of moves.

  The coverage review in `write-paper` checks each citation against its source, which covers part of Pass 5. #7521 ran the skill on two papers to see which of these gaps produce real findings. The three that did are #15506, #15507 and #15508.
- **Where the two conflict.** SciWrite uses a semicolon for linked clauses, and the STE rules ban it. SciWrite keeps the passive in standard Methods phrasing, and the repo's linter flags every passive as advisory. A rule taken from SciWrite would follow the repo's STE rules on both points.
- **Beside Best-Paper-Writing-Skill.** `best-paper-writing-skill.md` drafts an abstract and introduction from the patterns of award papers. SciWrite edits a finished draft. Both set an abstract budget: Best-Paper-Writing-Skill's 130–220 words gave #6929, and SciWrite targets 200. The repo already took two rules from the first (#6929, #6930).
- **Testing a skill.** SciWrite tests its skill with and without it loaded, with trigger queries that should and shouldn't load it. No skill in this repo has such tests. Its own baseline shows the risk of that design: with one run and an LLM judge, three of seven tests never loaded the skill.
