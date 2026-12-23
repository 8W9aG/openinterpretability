# Does Fisher information choose better heads for a copy fix?

No Fisher rule fixed more unseen failures at equal or lower mean token KL than random selection.
High Fisher fixed 81.1% against 81.9% for random heads at almost the same KL.
The ratio of failure to ordinary Fisher gave the lowest mean KL, 0.0236 against 0.0312 for random heads, while fixing 80.3%.

## How we chose the heads

We used the [copy ladder](../../papers/explanation-guided-fixes/README.md) on Pythia-70m in float32 on CPU.
Each of the six layers has eight heads.
Head number $8l+h$ means head $h$ in layer $l$, both from zero.
We scored all 48 heads, including the three copy heads.

For each example we took the gradient of the log probability of one target token.
For each head we summed the squares of the entries in its 64 input columns of the attention output matrix.
We averaged these sums over examples.
This is the trace of the empirical diagonal Fisher for that head.
The targets came from the data.
Sampling targets from the model would estimate the true Fisher instead.

- For failures we used the right unit on every training prompt from `fit_family` in each fold.
  Folds 0 and 1 gave 1,166 and 958 prompts.
- For ordinary text we used the last token after the first 127 tokens in each of 702 windows from `train_windows`.
  Both folds used the same second half of the [corpus](../../corpus.source.json).
  The score ratio can reflect differences in context length as well as task.

We took the three highest failure scores, the three lowest and the three highest ratios of failure score to ordinary score.
For each random set we used Python's `random.Random(seed).sample(range(48), 3)` with seeds 0, 1 and 2.
We held each draw fixed across folds.
We sorted the three head numbers before training.

## How we tested each fix

We used `plan_context` and `fit_one` with the copy family and its wordings.
Each trained rung used rank one at three output sites, as in arm A, with replicate zero.
Adam took 200 steps at 0.01 with 16 failures, 24 right copies and 16 text windows per step.
The right-copy KL weight was 0.1.
The text KL weight started at 1.
We used the ladder's refit at 3 if token KL exceeded 0.1 or the fix kept fewer than 95% of held-out right copies.
This gate uses evaluation data, so the chosen fits have no independent test of the gate criteria.

Generality pools the 700 original held-out failures with the other fold's unseen failures.
Token KL measures the change from the base model to the fixed model on 39 windows of 512 tokens.

## Results

Each cell gives a mean and the observed range across the two folds.
The last row covers all six random fits.
The two retention columns give shares of right copies kept on the original wording and on unseen wordings.
The unseen failures include 4,078 other wordings for fold 0 and 5,136 for fold 1.

| Sites | Generality | Token KL | Original kept | Unseen kept |
| --- | --- | --- | --- | --- |
| high | 0.8108 (0.7786–0.8430) | 0.0314 (0.0286–0.0341) | 0.9948 (0.9897–1.0000) | 0.9353 (0.8919–0.9788) |
| low | 0.2025 (0.1707–0.2344) | 0.1087 (0.1002–0.1172) | 0.7268 (0.4536–1.0000) | 0.8099 (0.6332–0.9867) |
| ratio | 0.8032 (0.7501–0.8562) | 0.0236 (0.0205–0.0268) | 0.9948 (0.9897–1.0000) | 0.9292 (0.8637–0.9947) |
| random0 | 0.8166 (0.7892–0.8439) | 0.0266 (0.0220–0.0312) | 1.0000 (1.0000–1.0000) | 0.9583 (0.9289–0.9877) |
| random1 | 0.8354 (0.7959–0.8749) | 0.0297 (0.0268–0.0327) | 0.9845 (0.9794–0.9897) | 0.9715 (0.9570–0.9859) |
| random2 | 0.8045 (0.7675–0.8415) | 0.0374 (0.0372–0.0376) | 0.9948 (0.9897–1.0000) | 0.9193 (0.9126–0.9259) |
| Random mean | 0.8188 (0.7675–0.8749) | 0.0312 (0.0220–0.0376) | 0.9931 (0.9794–1.0000) | 0.9497 (0.9126–0.9877) |

Only the low group needed a refit.
At weight 1 it fixed 0.268 and 0.345 at KL 0.180 and 0.184.
The stronger penalty reduced both KL and generality.
Both refits still exceeded the KL limit.

At the means for each site set, the frontier contains the ratio rule and random draws 0 and 1.
Each step from ratio to draw 0 to draw 1 buys more fixes at higher KL.
Draws 0 and 1 each beat high Fisher on both axes.
The ratio rule kept fewer right copies on unseen wordings than either of these draws.
The ranges describe variation in these runs.
The folds share facts and we used one training seed and three random sets, so these ranges cannot establish a population difference.

## Which explanations broke?

For fold 0 we sorted the 1,035 verified neuron poles by slug and sampled 48 with Python seed 1950.
All 48 passed their tests on the base model.
We used the interference report's scale adjustment for each fix and both controls. The controls repeat the base model and apply random changes with matching tensor shapes and norms.
The base repeat lost no poles.
We counted a lost pole only if both controls kept it.
The last column gives a 95% Wilson interval for that share of poles.
These intervals describe sampling within the registry and omit variation across fits.

| Sites | Lost with fix | Lost with noise | Counted out of 48 | Interval |
| --- | --- | --- | --- | --- |
| high | 2 | 3 | 2 | 0.012–0.140 |
| low | 2 | 0 | 2 | 0.012–0.140 |
| ratio | 3 | 3 | 3 | 0.021–0.168 |
| random0 | 2 | 4 | 1 | 0.004–0.109 |
| random1 | 3 | 5 | 2 | 0.012–0.140 |
| random2 | 4 | 6 | 2 | 0.012–0.140 |

The sample gives little evidence to distinguish the rules on explanation loss.
The [scores](fisher-sites-scores.jsonl) list heads in numeric order.
The [fits](fisher-sites-fits.jsonl) include both initial fits and refits.
The [pole tests](fisher-sites-poles.jsonl) give the paired outcomes for each slug.
