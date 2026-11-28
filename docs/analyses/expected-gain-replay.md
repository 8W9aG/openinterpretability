# Expected-gain draws: a replay of the #7005 pilot

Run on 2026-11-28 for issue #7393, with `scripts/replay_draws.py`. The numbers are in `expected-gain-replay.jsonl` (one row per set of odds), and the pilot's draws are in `expected-gain-replay-outcomes.jsonl`. Reported, not gated.

The question: `explain --run` takes the first target, in the plan's gain order, that still needs work. In the #7005 pilot, 34% of experiments ended VERIFIED, and some hard units took many attempts. Would a run reach the same coverage with fewer experiments if it ranked the targets by expected gain? The expected gain is a target's gain times the chance that its next experiment verifies it.

## Method

- **The chance** (`openinterpretability/verify_odds.py`). The odds module counts how often a next attempt verified, by the unit's family (neuron pole, head, other) and by what came before the attempt. It counts each unit's attempts up to and including its first VERIFIED. There are three strata:
  - no attempt yet.
  - a near miss: a last balanced accuracy of 0.8 or above.
  - a far miss: one below 0.8, or with none.

  Each rate is smoothed toward its family's rate with a Beta prior of weight 5. The chance is never below 0.1.
- **The world.** The replay plans the pilot's prompt, "A square has four sides and a foot has five", on pythia-70m on CPU, with today's `explain` analysis. It reads the registry as it stood when the pilot started: `wiki/` at commit 9133631dc, 2026-11-27 14:23 UTC. That gives the targets in the plan's order, their gains, and the units that were already explained.
- **Coverage.** The replay measures the causal coverage of the explained units. That is the share of the answer's log-probability that comes back when only they are kept. Every other unit is mean-ablated. The pilot's loop also required the coverage to beat random sets of the same size. The replay leaves that out.
- **Outcomes.** The pilot's targeted draws come from their PRs, from 2026-11-27 14:27 UTC onward. A targeted draw's PR says `next seed: 0`, or has no seed line. Each draw's verdict and balanced accuracy come from the record that it added. That gives 77 draws, 53 of them on targets before the pilot's report at 2026-11-28 14:52.
  - A target's k-th attempt in the replay gets the verdict of its k-th attempt in the pilot.
  - An attempt on a target's other pole counts as a failed attempt on the target, as `TargetedDraws` counts attempts.
  - A draft with no record spends an attempt but adds no history.
  - An attempt that the pilot never made draws its verdict from the odds. Those draws are repeated over 200 seeds.
- **The rules.** *First* is today's rule. *Expected* ranks by expected gain, with the odds counted again before each draw, as a run would count them. Both allow 5 attempts per target, as the pilot did. Each replay runs until the coverage reaches the coverage that the pilot's 53 experiments reached.
- **Two sets of odds.**
  - *Registry*: the counts from the whole registry before the pilot, which is what a run would use.
  - *Pilot*: the counts from the pilot's own draws, held fixed. This asks what better-fitted odds would give. It uses the outcomes that it replays, so it favours the expected rule.

## Result

**The replay reproduces the pilot.** The plan starts at a coverage of 13.3%. The 17 targets that the pilot's 53 experiments verified bring it to 56.2%. The pilot's loop measured 13.3% and 56.1%. The *first* rule takes 54 experiments to get there. The pilot took 53, because it skipped targets that an open PR held.

**Expected gain needs more experiments, with either set of odds.**

| Rule | Odds | Experiments to reach 56.2%, over 200 seeds |
| --- | --- | --- |
| First target that needs work | (none) | 54 |
| Expected gain | Registry, counted again before each draw | median 68, range 56–72 |
| Expected gain | The pilot's own draws, held fixed | median 64, range 60–68 |

**Why.** The registry's rate after a far miss is 20% for neurons (139 of 706). On the pilot's own targets, a retry after a far miss verified 9 of 29 times (31%). A first attempt verified 8 of 26 times (also 31%), and a retry after a near miss 6 of 10 times. So on these targets a retry was as likely to verify as a fresh unit. The fresh units had smaller gains, which made them the worse choice. The plan's gains are close together, at 0.015 to 0.04 for the first 30 targets. So small changes in the odds reorder the targets a lot. With the registry's odds, the expected rule leaves a hard target after one far miss, and the next targets verify no more often.

| Attempt on the pilot's targets | Verified |
| --- | --- |
| First | 8 of 26 |
| After a near miss | 6 of 10 |
| After a far miss | 9 of 29 |

## What this means

`explain --run` keeps the plan's order as its default. Expected-gain ranking is available as `TargetedDraws(rank="expected")`, so the replay can test it on other prompts, but no CLI option sets it yet. One pilot on one prompt and one model is a small sample. The far-miss retries verified at 31% here, perhaps because a revise draw's proposer sees the failed gates and probes. A prompt whose hard units stay hard would favour expected gain.

## Limits

- **One prompt, one model, one pilot.** The 53 experiments are one sequence of verdicts.
- **Attempts the pilot never made are drawn from odds.** Under the *expected* rule, the replay tries targets that the pilot never reached. Their verdicts come from the odds, not from experiments. Under the *first* rule every attempt has a recorded verdict, so its count has no spread.
- **No random-set test and no waiting.** The pilot's loop counted coverage only when it beat random sets, and skipped targets that an open PR held. The replay does neither. Its start and end coverages still match the pilot's to 0.1 points.
- **Static gains.** Both rules use the plan's gains, measured once at the start. A target's real gain changes as other units are explained.

## Reproduce

```bash
S=$(mktemp -d)
uv run python scripts/replay_draws.py outcomes --since 2026-11-27T14:27:00Z --out $S/outcomes.json
mkdir $S/start && git archive 9133631dc wiki | tar -x -C $S/start
uv run python scripts/replay_draws.py world --wiki $S/start/wiki --out $S/world.json
uv run python scripts/replay_draws.py replay --world $S/world.json --outcomes $S/outcomes.json \
    --wiki $S/start/wiki --until 2026-11-28T14:52:00Z --seeds 200 --out $S/registry.json
uv run python scripts/replay_draws.py replay --world $S/world.json --outcomes $S/outcomes.json \
    --wiki $S/start/wiki --until 2026-11-28T14:52:00Z --seeds 200 --odds pilot --out $S/pilot.json
```

`outcomes` reads the PRs with `gh`, and the records from today's `wiki/`. Later PRs on the same prompt add draws after the pilot's end. The replay uses them too, as recorded verdicts for attempts past the pilot's. The `world` step takes about 5 minutes on CPU, and each `replay` about 40 minutes.
