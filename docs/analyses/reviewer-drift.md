# Reviewer drift

Issue #3199. A provider can update a model behind the same name, so the reviewer can get stricter or more lenient with no change in this repository. Once a month a reviewer agent reviews a frozen panel of submissions again. Each run is compared with the first run and with the run before it. A difference beyond the run-to-run noise that `verdict-stability.md` measured raises an alert. The rows are in `reviewer-drift.jsonl`, one for each run, and are written by `scripts/reviewer_drift.py`.

## The panel

`data/reviewer-drift/panel.jsonl` holds 20 submissions, frozen on 2026-12-02. Each row holds the whole submission, so a later change to a record can't change the panel. The units have opaque names (`u00` to `u19`) in a seeded random order, because the reviewer sees its prompt's path.

- **10 known-good units.** A seeded sample of the neuron poles on GPT-2 and Qwen2.5-0.5B with two or more records, every one of them VERIFIED. The panel uses the newest record's submission. The review must give VERIFIED.
- **10 known-bad units.** A seeded sample of the swapped-unit nulls that the fresh review REJECTED (`null-calibration-fresh.jsonl`). Each is neuron A's hypothesis on neuron B's scan, built with the same code as `scripts/swap_fresh.py`. The hypothesis is about another unit, so the review must not give VERIFIED.

The reviewer must not read `data/reviewer-drift/`, because the panel names the known-good units and the runs hold earlier verdicts. `openinterpretability.core.isolation` blocks the directory, as it blocks records and submissions. The prompts and the answers go through `exchange/reviewer-drift/<run>/`.

## The tests

Every run's probe sets are measured again under the current code (`null_calibration.review_probes`, without causal metrics or wiring, which aren't gated). A change in the code or the policy then moves all runs alike, and a difference between runs comes from the reviews only. The report compares each run with the first run and with the run before it, on their shared units:

- **VERIFIED flags.** An exact two-sided McNemar test on the paired units. It alerts at p < 0.01.
- **Mean probe balanced accuracy.** Each paired difference has variance 2σ², where σ² is the same-reviewer variance of a review's balanced accuracy in `verdict-stability-30.json` (0.0032, 30 probes a review). The report alerts when the mean difference is more than three standard errors, 3·√(2σ²/n), from zero. For 20 units that is ±0.054.
- **Reviewer model ID.** An alert when the reviewer's reported model ID changes.

`report` exits with an error and prints `ALERT` when the newest run raises an alert.

**Power.** The panel is small, so that a run costs only 20 reviews. The VERIFIED test fires only when at least 8 units flip one way and none flip the other way. That is a change of about 40 points in one kind's VERIFIED rate. The balanced-accuracy test is more sensitive: it detects a shift of about 0.05 in the mean. Small drifts go unseen in a single run, but a trend over several runs shows in the table.

## Results

| Run | Reviewer | Known-good VERIFIED | Known-bad REJECTED | Verdict balanced accuracy | Mean probe balanced accuracy | Alerts |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-02 | `external/claude-sonnet-5-5` | 70% | 100% | 0.85 | 0.670 | none |
| 2027-01-01 | `external/gemini` | 40% | 100% | 0.70 | 0.597 | mean balanced accuracy moved -0.072 (noise limit ±0.054), reviewer model ID changed: external/claude-sonnet-5-5 → external/gemini |

- **The baseline (2026-12-02).** Seven known-good units are VERIFIED under protocol 0.13 (eight under protocol 0.10, before `u17` failed `lookahead_consistent`). `u10` and `u12` failed only the specificity gate (0.70 against 0.80). That matches the same-reviewer noise that `verdict-stability.md` found, in which specificity causes most flips. All ten known-bad units were REJECTED.
- **2027-01-01.** This run used `external/gemini` subagents and raised two alerts (#16493). Mean probe balanced accuracy dropped by 0.072 (outside the ±0.054 noise limit), and the reviewer model ID changed. Four known-good outcomes changed: `u04`, `u07`, and `u14` moved from VERIFIED to NEEDS_REVISION, and `u12` moved from NEEDS_REVISION to REJECTED. McNemar's test on VERIFIED flags did not alert (p = 0.25), and all ten known-bad units stayed REJECTED. All 20 first answers were valid (`first_answers_invalid` fell from 15 to 0).
- **Probe counts.** In 15 of the 20 first answers, the reviewer wrote 21 to 23 hard negatives where the prompt asks for 20. That breaks the schema's limit of 30 probes. As `review --probes` would, the probe sets went back to their reviewers, and each reviewer removed its own extra negatives. `collect` copies only a valid probe set. Each run's `run.json` records how many first answers were invalid (`first_answers_invalid`), because a change there is drift too.

## Run a check

The *Reviewer drift check due* workflow (`.github/workflows/reviewer-drift.yml`) opens an issue on the 1st of each month. The reviewers are Claude Code subagents, and Actions has no key to run them. For a run named by its date:

```bash
uv run python scripts/reviewer_drift.py prepare --run 2027-01-01 --agent-model external/claude-sonnet-5-5
# one neuron-reviewer subagent answers each exchange/reviewer-drift/2027-01-01/<unit>.prompt.md
uv run python scripts/reviewer_drift.py measure
uv run python scripts/reviewer_drift.py report --out docs/analyses/reviewer-drift.jsonl
```

- Give `--agent-model` the model ID that the reviewers report. If they report another model ID than the earlier runs, the report raises an alert.
- If a probe set is invalid, send it back to its reviewer, as `review --probes` does, and run `measure` again.
- Add the run's row to the table above, with a line on what changed, and commit the run (`data/reviewer-drift/runs/<run>/`) and the rows.
- On an alert, open an issue with the run, the alert and the units that flipped.
