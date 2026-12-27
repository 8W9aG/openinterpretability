# Does greedy selection pick winners?

At 32 units, selecting for the answer added **55.3 percentage points** of coverage on eight Pythia-70m prompts compared with the blind order.
The paired 95% interval was 52.4 to 58.1 points.
On the two GPT-2 prompts the gain was **31.2 points** (30.8 to 31.5).
Yet the search with borrowed activations matched or beat the original greedy result on seven of ten prompts at that size.

**Units beyond the null.** Neither the original greedy order nor the borrowed control reached 90% within 32 units on any prompt, so their unit gap remains unknown.
The blind and random curves also missed 90% throughout.
Two Pythia runner-ups reached it. In sample row 5 the period took two units, and in row 8 “different” took 19.
The original answer therefore needed at least 31 and 14 more units respectively, if reachable.
The period had only 0.42 nats of clean lift. Its high coverage reflects a low threshold.
All other runner-ups missed the target.

The borrowed control injects clean values downstream even when earlier units are missing.
The original run must compute those values with the remaining network.
This advantage and the shared Pythia prompt template could help explain the donor scores.
Coverage alone cannot tell us whether the selected units store the answer.

## Coverage by number of units

Cells show mean percentages [95% interval], except for the last column.
Negative values mean that the kept set lowered the target probability below the ablated baseline.
All spans were positive. The two GPT-2 prompts give only a descriptive range.
The pool contained all 48 heads on every Pythia prompt and 126 heads on each GPT-2 prompt.
The head score combines many dimensions, so these results tell us little about a search restricted to neurons.

### EleutherAI/pythia-70m

| Units | Greedy | Blind | Borrowed | Wrong | Random | Wrong lift (nats) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.7 [3.6, 5.8] | -0.3 [-0.6, 0.1] | 10.2 [9.4, 11.1] | 13.0 [4.4, 27.5] | 1.1 [0.1, 1.8] | 0.4 [0.3, 0.6] |
| 4 | 12.1 [10.5, 13.7] | 0.4 [-0.0, 0.8] | 25.8 [23.8, 28.2] | 27.5 [13.0, 49.1] | 1.9 [0.7, 3.1] | 1.3 [1.1, 1.6] |
| 8 | 20.2 [18.2, 22.4] | 2.5 [1.2, 3.7] | 38.6 [36.0, 41.4] | 36.6 [21.7, 56.3] | 2.8 [0.8, 4.7] | 2.1 [1.9, 2.4] |
| 16 | 36.4 [32.9, 40.0] | 3.8 [0.7, 6.4] | 53.8 [50.9, 56.9] | 49.2 [33.3, 67.3] | 3.1 [-0.3, 6.6] | 3.2 [2.9, 3.6] |
| 24 | 48.1 [43.3, 53.3] | -1.6 [-7.2, 3.6] | 62.5 [59.4, 66.2] | 58.1 [42.1, 75.5] | 5.1 [1.1, 9.4] | 3.9 [3.6, 4.2] |
| 32 | 56.6 [49.4, 63.7] | 1.2 [-6.2, 8.5] | 67.5 [64.2, 71.6] | 62.3 [47.2, 78.6] | 9.0 [4.2, 14.3] | 4.3 [3.9, 4.6] |

### openai-community/gpt2

| Units | Greedy | Blind | Borrowed | Wrong | Random | Wrong lift (nats) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.0 [1.4, 2.7] | 0.6 [0.5, 0.7] | 4.0 [3.4, 4.6] | 2.1 [1.6, 2.6] | 0.3 [0.3, 0.4] | 0.2 [0.1, 0.2] |
| 4 | 5.6 [4.2, 7.0] | -7.1 [-10.0, -4.2] | 10.2 [8.8, 11.5] | 4.9 [4.0, 5.7] | 1.0 [1.0, 1.1] | 0.4 [0.4, 0.5] |
| 8 | 7.9 [6.3, 9.5] | -6.2 [-9.0, -3.3] | 15.7 [13.8, 17.6] | 7.2 [6.2, 8.1] | 1.2 [1.1, 1.4] | 0.6 [0.6, 0.7] |
| 16 | 11.8 [10.0, 13.6] | -5.5 [-9.0, -2.1] | 22.4 [20.1, 24.6] | 11.1 [9.2, 12.9] | 2.3 [0.6, 4.0] | 0.9 [0.8, 1.1] |
| 24 | 16.4 [13.7, 19.2] | 0.6 [-0.6, 1.8] | 27.4 [25.1, 29.7] | 17.5 [13.0, 22.0] | 1.7 [-0.5, 3.9] | 1.5 [1.2, 1.8] |
| 32 | 30.1 [29.2, 30.9] | -1.1 [-1.6, -0.6] | 31.2 [29.0, 33.4] | 24.5 [18.9, 30.2] | 4.8 [1.5, 8.2] | 2.1 [1.7, 2.5] |

## What the comparison measures

I fixed the [plan](https://github.com/8W9aG/openinterpretability/issues/15133#issuecomment-7988884975) before scoring any sets.
At revision `146c4615`, I sorted the distinct prompts with position −1 in each model's `wiki/explanations` records.
I used a fresh Python `Random(1952)` per model to sample eight of 306 Pythia-70m prompts and both GPT-2 prompts.
The [prompt rows](greedy-prompts.jsonl) give the sample in draw order.
The clean model's first and second choices at the last position define the answer and the wrong target.
A runner-up can be a valid completion.

I used float32 on CPU and `unit_means` with a 20,000-token budget from `corpus.jsonl` (SHA-256 `ded48cfc4898c00bd663c4e26dd02baddc48f54f53469988097030686dd2a2ad`).
I left token zero intact. For each neuron pole, I took the L2 norm of its clean change from the mean across positions where that pole was active.
I multiplied by the length of its output vector.
For heads I used the Frobenius norms of the change matrix and output weights.
I kept the 128 highest products. The blind order follows this ranking.

I started with no units and used `KeptSets` to measure each possible next addition from the pool.
I kept the unit that gave the highest log probability, breaking ties in blind order.
I continued through 32 picks, even after a decrease or a target hit.
This tests the greedy step in isolation. The production plan starts with explained units and can group units into experiments.
These counts cannot predict the cost of the full plan.

- **Greedy** lets kept units respond to the intervened input.
- **Borrowed** repeats the search with clean values from the next prompt in cyclic order with a different winner.
  I aligned the ends, dropped excess donor positions and filled missing positions with means. Donor signs determine active poles.
- **Wrong** repeats the search for the runner-up on the original prompt.
- **Random** averages four `matched_draw` sets from the pool per size. Each matches the greedy set's counts by layer and kind (head or pole).
  I continued the sampling generator in prompt order, then size order.

Each prompt row lists the pool as layer, index and kind. The index arrays refer to zero-based pool positions.
The five curves give log probability minus the fully ablated value in nats, starting at size one.
I divided by the clean lift (`*_span`) for the same target and capped each prompt at one, after averaging random draws.
Only positive spans enter coverage. At size zero all lifts are zero.

The [curves](greedy-curves.jsonl) give means and pointwise 95% percentile intervals at every size.
For each model and measure I drew 2,000 samples of eligible prompts with replacement using NumPy `default_rng(1952)`.
I took the greedy minus blind difference within prompts before resampling.
These intervals describe variation among the sampled prompts. Shared templates and reused donors limit inference beyond them.
