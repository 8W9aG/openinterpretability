# CIS 7000: Mathematical Foundations of AI Alignment

**Citation.** Aaron Roth. *Mathematical Foundations of AI Alignment*, CIS 7000, a graduate topics course. Course page: [aaroth.github.io/cis-7000-ai-alignment](https://aaroth.github.io/cis-7000-ai-alignment/). Dates on the page: August 25 to December 7. The page does not give the year, but the final projects are due on "Thursday, December 17, 2026". The page does not name the university. The instructor's link is on cis.upenn.edu, and each slide deck says "University of Pennsylvania, Fall 2026". Sophia Pi gave lecture 18, and her name is on its slides. The page has 22 lectures, with slides (PDF, and PowerPoint for lecture 1) and recordings, and a reading list of 46 works. The page states no licence, so this page links to the slides and does not copy them. This is a course, not a paper, so it has no venue and no funding statement.

**Status.** Planned. No code, skill or gate depends on it today. Lectures 14, 17, 18, 21 and 22 give exact statements of what a reviewer panel and a test can and cannot establish. Two open issues would use them. #8977 adds a note to `docs/PROTOCOL.md` on what VERIFIED establishes. #8978 measures shared reviewer errors.

**Read.** On 2026-12-04, two models read the course for this page. A web-fetch subagent (Claude) read the course page in one fetch. It came back complete, with the topics, lectures, reading list and research directions. The subagent summarised the descriptions of the research directions. Only their titles are verbatim. The reviewing model (Claude Opus 5.5) then extracted the text of six slide decks with `pdftotext`. It read each in full: lectures 13, 14, 17, 18, 21 and 22. It kept only the last build of each slide. We did not read the other 16 decks, any recording, the two project decks, or any work on the reading list. The figures in the slides came through as text fragments only.

## Summary

**Claim.** Alignment questions can be asked as exact questions in social choice, game theory, calibration and learning theory. The course states theorems for each, with the assumptions under which they hold.

**Method.** Five parts, each with readings:

1. *From feedback to social objectives*: RLHF as social aggregation, cycles in preferences, Arrow's theorem and Harsanyi aggregation.
2. *Preference optimization*: DPO, maximal lotteries and self-play, Nash learning, and distortion.
3. *Decision-aligned prediction*: calibration and decision regret, omniprediction, Blackwell approachability and agreement between a human and a model.
4. *Oversight and assistance*: debate, Bayesian persuasion, the off-switch game and cooperative inverse reinforcement learning.
5. *Institutions and competition*: selection of the best AI, alignment through competition, welfare guarantees at equilibrium, and audits of evaluation error.

The page lists twelve project directions as questions. Two of them bear on this repo: "Can we tell a better answer from a more persuasive one?" (03) and "What happens when AI systems teach and judge future AI systems?" (04).

**The six lectures that we read.**

- **L14, AI debate.** One debater defends an answer, and one tries to expose a mistake. A judge with polynomial time checks one step. The protocol halves a claim about a long computation until one transition remains. The slides cite Irving, Christiano and Amodei (2018), and Chandra, Kozen and Stockmeyer (1981). They also cite Barnes and Christiano (2020), Brown-Cohen, Irving and Piliouras (2024), and Buhl et al. (2025).
- **L17, delegating oversight.** A principal delegates approval of an AI's proposals to a panel of reviewers. Each reviewer has its own linear utility. It votes approve or reject. A rule says which sets of approvals let a proposal run. The source is Collina, Goel, Roth and Sengupta, *Delegating Authorization to Misaligned Agents* (manuscript, 2026).
- **L18, model diversity and shared blind spots.** Several binary classifiers answer the same questions. Suppose that no threshold vote or weighted vote beats the best single service at the same budget. The lecture asks what follows about their errors. The source is Goel, Jagadeesan, Kearns, Pi and Roth, *Ensemble Arbitrage and the Efficient Market Hypothesis for AI* (manuscript, 2026).
- **L21, forecasting audits.** A provider gives a forecasting rule. An auditor tests it on the outcomes. The test must rarely reject a forecaster that reports the true probabilities, for every law of the outcomes. The sources are Sandroni (2003), Olszewski and Sandroni (2009), and Fortnow and Vohra (2008).
- **L22, computational limits of forecast testing.** The same question, when the forecaster must run in polynomial time. The sources are Fortnow and Vohra (2009) and Chung, Lui and Pass (2013).
- **L13, hallucination and missing mass.** A model learns arbitrary facts from error-free data. The lecture asks how often it must make false claims. The sources are Kalai and Vempala (2024), Kalai et al. (2025), Good (1953), and McAllester and Ortiz (2003).

**Findings, as the slides state them.**

| Lecture | Setting | Result |
| --- | --- | --- |
| L14 | A problem in PSPACE, a judge with polynomial time | "There is a single public debate protocol" with perfect completeness and soundness. Messages and judge time are polynomial in the input length. |
| L14 | The judge picks a half at random, against an honest-looking false claim | The judge catches the lie with probability 1/T, the same as one random step. "The power comes from the challenger's knowledge, not just from opposed incentives." |
| L17 | Linear gains, sincere votes, a monotone rule | The rule is sound (it never approves a loss for the principal) if and only if every winning coalition covers the principal. Covering means that the principal's utility is a nonnegative sum of the members' utilities. |
| L17 | A q-approval rule | Sound if and only if every set of q reviewers covers the principal. "Full-panel coverage is not enough." |
| L17 | Majority vote, three reviewers with exactly the principal's objective | All approving a harmful proposal is a Nash equilibrium. Majority can be unsafe "even with aligned reviewers". |
| L17 | Unanimity, and the full panel covers the principal | Every Nash equilibrium gives the principal a nonnegative expected gain. The panel rejects a harmful proposal with probability one. |
| L17 | Binary votes only | A rule can accept exactly the proposals the principal accepts only if some reviewer is individually aligned. Otherwise a sound rule must also reject some good proposals. |
| L18 | Five classifiers, each wrong on 10%, errors independent | Majority vote errs on 0.856% of questions. |
| L18 | No threshold vote beats the best service at budget B, with error α | The share of questions on which any model errs is at most 2α plus the sum of the models' excess errors. The bound is tight. |
| L18 | No weighted vote beats it either | The models share a "hard core" of size 2α. On it each label has probability one half, and every model is right exactly half the time. |
| L18 | Summary | "Buying more models does not automatically buy complementary judgments." |
| L21 | A test with a fixed deadline that passes truthful forecasts with probability at least 1 − α under every law | A provider who knows only the test can draw a rule at random. That rule passes with probability at least 1 − α on every fixed outcome sequence. |
| L21 | No deadline, the late-incident test | The test rarely rejects truthful forecasts. Each reporting strategy fails with high probability on some sequence. That "need not be the sequence we observe". |
| L22 | Factoring is hard, and the auditor generates records from products of two primes | No efficient forecaster passes with nonnegligible probability. But the honest forecaster also faces the factoring problem. |
| L22 | K known laws, each with an efficient forecaster, and an efficient test | Hedge and Bayes give one efficient forecaster that passes with probability at least 1 − α − ε under each law, without knowing which law is true. |
| L13 | Arbitrary facts with K + 1 possible answers, missing mass Mₙ | A system that must answer errs with probability at least (1 − 1/(K + 1)) Mₙ. With abstention allowed, the hallucination rate plus a calibration error is at least Mₙ − 2/K. |
| L13 | Good–Turing estimate M̂ₙ, the share of positions held by singletons | It overstates the missing mass by at most 1/n on average. |

## Where the claims go beyond the evidence

- **These are lecture slides, not papers.** The slides give proofs or proof sketches, and they are careful. But two results come from manuscripts that are not yet public: L17's and L18's. We could not check them against the source papers.
- **The models are ideal, and the slides say so.** L17 assumes linear utilities and allows "every such d". L18 assumes fixed binary labels on a finite set, and counts votes as free. L14 assumes debaters "may do exponential computation". The slides name the gap for debate as "the obfuscated-arguments problem". Credit the course for stating these limits.
- **L18's market premise is a motivation, not a theorem.** The slide says this directly: "a motivation for our hypothesis, not a theorem about market dynamics". The error-concentration theorem holds under the no-improvement assumption, whatever its cause.
- **L21–L22 are about forecasts of a sequence.** A neuron audit is not a probability forecast of a sequence. The mapping to this repo, in the next section, is ours, not the course's.
- **No empirical results.** The course states theorems. It reports no experiment with real models, apart from a cost and score chart from Arena in L18.

## Use in this repo

**The proposer–reviewer split is a debate without the halving.** In L14, the power comes from a challenger who can find the false half, and from a judge's local check. In our protocol (`docs/PROTOCOL.md` §2 and §4), the reviewer writes probes, and the measured activations are the local check. That check is exact: the pipeline runs the model, and no judge reads it. But our reviewer cannot run the model (`docs/PROTOCOL.md` §2). So it cannot search for the probe that breaks the hypothesis. It can only guess one from the text and the top examples. L14's random-judge example is the warning: a challenger who guesses catches a well-hidden error with low probability. This matches `docs/analyses/null-calibration.md`. A labelling that knows nothing receives VERIFIED about 2% of the time, and about 4% on probe sets that got VERIFIED.

**One reviewer is a q = 1 panel.** L17's soundness theorem needs every winning coalition to cover the principal. Today one reviewer decides each experiment, and the protocol allows a same-model review. It records `independent_review` and does not gate it. In L17's terms, a VERIFIED verdict is sound only if that one reviewer's objective matches ours. The protocol's answer is replication: CONTESTED status, independent re-reviews and the `self_reviewed` badge (`docs/PROTOCOL.md` §2 and §3). Those rules act after the fact, on disagreement. L17 suggests a rule that acts before: a VERIFIED that needs approval from two reviewers of different families. L17 also shows that unanimity rejects some good claims. Its cost here would be fewer VERIFIED units.

**Diversity between reviewers is not free, and L18 says how to measure it.** `docs/analyses/reviewer-crossover.md` re-reviewed 30 submissions with Sonnet, Opus and Haiku. The submission explained 59% of the variance in VERIFIED, and the reviewer 6–8%. Two reviewers agreed on about three submissions in four (κ 0.38–0.52). None of the three VERIFIED 16 of the 30, and all three VERIFIED 3. L18 says that this agreement alone does not show complementary errors. If reviewers' errors concentrate on one hard core, a panel buys little. The test needs ground truth: the planted neurons of `docs/analyses/ground-truth-calibration.md`, or the swapped-unit null. `docs/analyses/reviewer-hard-core.md` ran that test (#8978). On 90 units with known truth, no unit was an error of every reviewer. A majority of three reviewers made fewer errors than each reviewer alone.

**What VERIFIED can establish.** L21 shows that a test which passes every truthful forecaster can be passed by one who knows only the test. Our decision rule is public, and the proposer knows it. A proposer cannot see the probes, and that is the protection. Reviewer isolation (`docs/PROTOCOL.md` §2) keeps it. L21's no-deadline result also applies: a wrong explanation can stay VERIFIED until the right probe comes. `open-interpretability next` proposes a replication of each VERIFIED unit that no other model reviewed. So the audit has no fixed deadline. L22 adds a limit: a test that is hard to pass is also hard for the honest proposer. A follow-up issue asks for a note in `docs/PROTOCOL.md` that says what VERIFIED does and does not establish, in these terms.

**Calibration and missing mass.** L13 restates the result of `docs/literature/why-language-models-hallucinate.md`, with a proof. Its Good–Turing estimate is the 1 − f₁/n coverage of `docs/literature/coverage-based-rarefaction.md`, which `papers/unseen-neuron-types/` uses. L13 adds a bound: the estimate overstates the missing mass by at most 1/n on average. It does not change our use.

**A question for the maintainer.** Should a VERIFIED verdict need approval from two reviewers of different model families, as L17's unanimity rule would have it? That changes the decision rule, so it needs a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6). In the reviewer crossover, one reviewer VERIFIED 5 to 13 of the 30 submissions, but all three VERIFIED only 3. This review records the question and opens no issue for it.

**Follow-up issues.**

- Issue #8973, literature, Collina, Goel, Roth and Sengupta, *Delegating Authorization to Misaligned Agents* (L17).
- Issue #8974, literature, Brown-Cohen, Irving and Piliouras, *Scalable AI Safety via Doubly-Efficient Debate* (L14).
- Issue #8975, literature, Olszewski and Sandroni, *A Nonmanipulable Test* (L21).
- Issue #8976, literature, Fortnow and Vohra, *The Complexity of Forecast Testing* (L22).
- Issue #8977, protocol, a note on what VERIFIED does and does not establish.
- Issue #8978, analysis, do reviewer models' false VERIFIED verdicts share a hard core (L18)?

L18's source, Goel et al., *Ensemble Arbitrage and the Efficient Market Hypothesis for AI*, is an unpublished manuscript. It has no issue until a public version exists.
