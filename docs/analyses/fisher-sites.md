# Does Fisher information choose better heads for a copy fix?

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
