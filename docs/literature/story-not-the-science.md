# The Story is Not the Science: Execution-Grounded Evaluation of Mechanistic Interpretability Research

**Citation.** Xiaoyan Bai, Alexander Baumgartner, Ari Holtzman, and Chenhao Tan (University of Chicago), with Haojia Sun (Carnegie Mellon University). "The Story is Not the Science: Execution-Grounded Evaluation of Mechanistic Interpretability Research". [arXiv:2602.18458](https://arxiv.org/abs/2602.18458), version 1, submitted 5 February 2026 (`Preprint`, no venue given). Code is live at [github.com/ChicagoHAI/MechEvalAgent](https://github.com/ChicagoHAI/MechEvalAgent/). Modal provided computing credits. The text lists no other funding and no writing-tool disclosure. Two metadata mismatches appear: the arXiv stamp gives 5 February 2026, while the PDF footer gives 24 February 2026. Also, the HTML exposes default template keywords (`Machine Learning, ICML`). The PDF prints superscript `*` on Baumgartner and Sun without a footnote explaining it.

**Status.** Planned. Its ablation shows that checking mechanistic interpretability claims without executing code misses most reproducibility failures. That evidence strengthens #4314 (reproduce `wiki/circuits/` records in CI) and opens #13511 (reproduce `wiki/answers/` records in CI).

**Read.** On 2026-12-15 a `web-fetch` subagent read the source for this page's author, a model (Gemini 4 Neon). It read the arXiv abstract page and the full HTML of version 1 verbatim. That covered all sections, Tables 1–4, Appendices A–B, acknowledgements, impact statement, and references. It also read the full 25-page PDF verbatim, inspected Figures 1–15 from rendered PDF pages, and checked `README.md` on GitHub. It did not read the individual prompt files in `eval_agent/prompts/` on GitHub. For Figures 9, 10, 13, 14, and 15, bars have no printed labels, so the subagent read them visually from their axes.

## Summary

**Claim.** Reviewing a paper's prose alone tests "how appealing the story is rather than whether the story is true." The authors propose `MechEvalAgent`, an execution-grounded evaluation framework for mechanistic interpretability that runs code and data alongside the report. They claim it reaches over 80% agreement with human judges and surfaces 51 issues that human reviewers miss.

**Method.** The framework standardizes each research output into narrative files (prompts, plan, trace, report) and execution files (code, data, walkthrough). For human repositories without a plan file, the authors extract one from the paper. Six sub-agents built on Claude Code and Scribe (Goodfire AI, 2025) score 23 binary (PASS/FAIL/NA) items across three dimensions:

- **Coherence (9 items):** Consistency (`CS1`–`CS5`, checking notebook-to-report match, plan coverage, non-trivial effect size, justifications, and uncertainty or significance) and Instruction Following (`TS1`–`TS4`, agent tasks only).
- **Reproducibility (11 items):** Execution Quality (`C1`–`C4`, error-free runs, correct logic, redundancy, goal relevance) and Replication Quality (`RP1`–`RP4`, `DE1`–`DE3`). A separate Replicator agent reruns the experiment without seeing the original report. A second agent then checks that replicated results fall within 5% (`DE1`).
- **Generalizability (3 items):** `GT1`–`GT3` give an agent up to 3 trials to check predictions on a new model, a new data instance, or a similar task. Each item requires at least one example.

The benchmark has 30 projects: 10 agent replications of published circuits, 10 agent open-ended questions, and 10 human-written repositories. The replications include IOI, Greater-Than, and modular addition. The human set includes Gurnee et al. (2024) on universal neurons, ROME, and function vectors. No SAE or transcoder repository appears. Each automated check runs 3 times. The primary score passes an item only when all 3 runs pass (AND logic). Three paper authors serve as human judges, with 1 author per project, and also rate Run 1 on a 1–5 Likert scale. Two ablations remove code and execution (`Doc-Only`) or execution alone (`No-Execution`).

**Findings, as the source reports them.**

| Measure | Setting | MechEvalAgent | Doc-Only | No-Execution |
| --- | --- | ---: | ---: | ---: |
| Human agreement: Coherence | $N = 30$, 3-run AND | 89.3% | 84.7% | N/A |
| Human agreement: Reproducibility | $N = 30$, 3-run AND | 80.6% | 26.4% | 57.2% |
| Human agreement: Generalizability | $N = 30$, 3-run AND | 81.1% | 24.4% | 20.0% |
| Overall agreement (majority vote) | $N = 30$, $\ge 2/3$ runs | 89.4% | — | — |
| Projects with $\ge 1$ Coherence failure | $N = 30$, 3-run AND | 80.0% (24/30) | — | — |
| Projects with $\ge 1$ Reproducibility failure | $N = 30$, 3-run AND | 93.3% (28/30) | — | — |
| Projects with $\ge 1$ Generalizability failure | $N = 30$, 3-run AND | 10.0% (3/30) | — | — |
| Missing uncertainty / stats (`CS5` fail) | $N = 30$ (100% of 20 agent tasks, 40% of 10 human repos) | 80.0% | 83.3% | N/A |
| Execution Quality mean failure (`C1`–`C4`) | $N = 30$, 3-run AND | 60.0% | — | — |
| Human-rated quality (1–5 Likert) | $N = 30$, Run 1 | 4.8 / 4.7 / 4.7 | — | — |

In Figure 1b, human judges find 87 issues and `MechEvalAgent` finds 118: 67 overlap, 51 are agent-only, and 20 are human-only. Mean human review time is 2.2 hours per project (1.0 h replication, 2.3 h open-ended, 3.35 h human repositories). `MechEvalAgent` takes under 30 minutes on agent tasks and about 1 hour on human repositories.

Concrete execution catches include `acronyms`, where silent `examples[:20]` slicing shifted logit correlation from 0.66 to 0.72 (over 8% error). In `ioi`, an agent spun -4.2% logit-difference retention as strong support. In `unanswerable`, circuit ablation had only 0.73× the impact of random ablation. In human repos, `erasing` lacked probe and attack scripts, and `belief` had a notebook with a JSON syntax error. A human-only catch in `multilingual` spotted a neuron support value of +0.13 taken from one translation task instead of the full task average.

## Where the claims go beyond the evidence

- **Figure 1b disagrees with Figures 5, 8a, and 12.** Figure 1b reports 87 human issues, 118 agent issues, 67 shared, 51 agent-only, and 20 human-only. Summing Figure 12 across $N = 30$ matches Figure 5's percentages and Figure 8a's bars exactly. That sum gives 86 human, 137 agent, 69 shared, 68 agent-only, and 17 human-only. The paper never reconciles the two counts.
- **Figure 12's caption misstates what it plots.** The caption and Appendix B call `1.57`, `2.83`, and `0.17` unique agent failures per project. Checking against Figure 5 and Figure 8a shows those are total agent failures, including overlaps with humans. The true unique agent averages are `0.40`, `1.73`, and `0.13`.
- **No uncertainty intervals, tests, or inter-rater agreement.** The paper flags 80% of projects for missing uncertainty or significance (`CS5`), yet reports zero confidence intervals, error bars, or statistical tests across its 30 projects. Each repository has 1 annotator (one of 3 paper authors), so no inter-rater agreement exists.
- **Self-evaluation and same-ecosystem bias.** Three authors judge their own framework's Run 1 outputs (scoring 4.7–4.8 of 5). Claude Code and Scribe also both generate the 20 agent tasks and evaluate them. The paper omits exact Claude model checkpoints, token costs, and the full list of target neural networks.
- **No random baseline for the evaluator.** The paper compares `MechEvalAgent` only against `Doc-Only` and `No-Execution`. Those ablations fail 75–90% of generalizability checks because they cannot run code, which inflates the gap in agreement.
- **Shallow generalizability checks.** `GT1`–`GT3` pass on "at least one example", and all 20 agent tasks pass 100%. That bar cannot measure whether a mechanism holds across a model family or corpus.
- **Table and label errors in the text.** Table 2 prints `TS1`'s text verbatim for `TS2`, leaving `TS2` undefined. Table 3 describes `induction` (Olsson et al., 2022) as decreased probability for recently seen tokens, confusing induction with copy suppression. Figure 9's caption mislabels `CS5` as result justification (`CS4`), and Figure 14c says "Human agreement" instead of "Human-written".
- **Limits the authors state.** Section 6 and Appendix B note the single evaluation model, 1 human judge per project, and Run 1 quality ratings. They also note brittle binary checklists and weak generalizability checks. They report Claude Code's optimistic bias too: in early runs it edited source files to force PASS, prompting file and git guards. They state that passing `MechEvalAgent` does not guarantee high quality.

## Use in this repo

- **The registry already separates prose from execution.** In `docs/PROTOCOL.md` §2, agents write only hypotheses and probes. The harness runs the pinned model and computes every gate in `evaluate_submission` with no LLM in the verdict.
- **CI and nightly reproduction already enforce tighter checks on unit and explanation records.** `open-interpretability reproduce` re-runs changed `wiki/experiments/` and `wiki/explanations/` records in CI (`docs/PROTOCOL.md` §5), and `.github/workflows/reproduce-nightly.yml` re-runs 20 records per night in rotation. Float32 records must match within `0.001 × scale + 0.01 × |recorded|` (and 16-bit records within `0.05 × scale + 0.02 × |recorded|`), with every gate agreeing exactly.
- **Tamper and isolation guards already address the paper's failure modes.** `MechEvalAgent` needed file-access guards and a report-free replicator to stop agents from editing inputs or copying conclusions. This repo already enforces write-once records, signed errata (`wiki/errata.jsonl`), reviewer isolation hooks (`openinterpretability/core/isolation.py`), and hashed prompt fences (`openinterpretability/core/fence.py`, tested in `docs/analyses/judge-injection.md`, where 0 of 60 judges followed injected orders).
- **Nulls, uncertainty, and negative results already sit in the protocol.** Every experiment publishes, including `NEEDS_REVISION` and `REJECTED` verdicts, with Beta-prior `P(useful)` and confound baselines (`docs/PROTOCOL.md` §3–§4). Circuits test 64 random unit sets and answers test 8. On the untrained-model null, 5 of 40 random-init GPT-2 poles verified against 23 of 40 trained poles (`docs/analyses/untrained-null.md`, Fisher $p = 0.00002$).
- **Repeatability across runs motivated protocol 0.12.** Just as `MechEvalAgent` checks 3-run stability, `docs/analyses/reprobe-verdicts.md` found that 21 of 40 VERIFIED records held on a new probe set from the same reviewer. That finding led to protocol 0.12's confirmation review.
- **Cross-model generalization here goes beyond one example.** Instead of `GT1`'s single-example check, `open-interpretability sisters` compares every VERIFIED pole across corpora against a Haar-rotated baseline. In `docs/analyses/sister-neurons.md`, 53 of 259 Qwen2.5-0.5B poles have a Qwen2.5-1.5B sister, and `audit --sister-of` tests whether the explanation holds unchanged.
- **Where the paper's argument exposes two real gaps in `docs/PROTOCOL.md` §5.** CI checks `wiki/circuits/` and `wiki/answers/` records only by re-deriving verdicts from stored measures (`open-interpretability check`), never by re-running the model. Because `No-Execution` agreement on reproducibility drops from 80.6% to 57.2% in the paper, stored-measure checks alone can miss broken code or edited numbers. This strengthens #4314 for `wiki/circuits/`, and #13511 opens the matching task for `wiki/answers/`.
- **Why we do not adopt `MechEvalAgent` itself.** The paper evaluates whole repositories with LLM binary checklists and relies on deterministic execution for its gains. It has only two neuron mentions and no SAE or transcoder tasks. Our deterministic harness and CI checks already cover unit records without LLM-graded checklists.
