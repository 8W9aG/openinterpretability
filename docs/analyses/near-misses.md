# Do failed hard negatives read like the mined near misses?

Run on 2026-12-09 for issue #9208, with `scripts/near_miss_report.py`. The numbers, with a row for each probe, are in `near-misses.json`. Reported, not gated. The script calls no LLM.

`audit` now mines the scan corpus for windows that read like a unit's top examples (`openinterpretability/near_misses.py`). It shows the proposer two lists:

- **near but inactive:** the window peaks below the activation line (0.25 × max).
- **near and weakly active:** the window peaks from the line to 0.4 × max.

Most rejected hypotheses fail specificity: the unit fires on a hard negative that the claim calls inactive. The question: would the weak list have shown the proposer texts like the hard negatives that failed?

## Method

- **Records.** The newest detector record of each pythia-70m neuron pole that scanned the 2026-W49 weekly corpus: 223 poles. The lists were mined as `audit` mines them, from the record's own sample of the corpus.
- **Lists.** 216 poles have a weak list, and 214 have an inactive list. A list has at most 5 windows of 32 tokens. The comparison uses the 216 poles with a weak list.
- **Probes.** Their 4,299 measured hard negatives: 1,432 failed (the unit fired) and 2,867 passed.
- **Closeness.** The cosine of a probe with the nearest window of a list, with the embedder that mines the lists (`all-MiniLM-L6-v2`).
- **Controls.** The passed hard negatives against the same list, and the failed hard negatives against another pole's weak list (seed 0).
- **Intervals.** 95% percentile bootstrap over the poles (2,000 draws, seed 0).

## Result

| Hard negatives | List | Mean cosine | ≥ 0.4 | ≥ 0.5 | ≥ 0.6 |
| --- | --- | --- | --- | --- | --- |
| **failed** | **own weak** | **0.145** | **2.7%** | **1.2%** | **0.4%** |
| passed | own weak | 0.120 | 0.8% | 0.1% | 0.0% |
| failed | another pole's weak | 0.125 | 0.8% | 0.2% | 0.0% |
| failed | own inactive | 0.143 | 2.4% | 0.7% | 0.4% |
| passed | own inactive | 0.127 | 1.1% | 0.3% | 0.1% |

| Failed hard negatives and the own weak list, minus | Mean cosine | Share ≥ 0.4, in points |
| --- | --- | --- |
| passed hard negatives | +0.025 (0.015 to 0.034) | +1.9 (0.9 to 3.0) |
| another pole's list | +0.020 (0.009 to 0.031) | +1.8 (0.8 to 2.9) |

- **The weak list points the right way.** Failed hard negatives are closer to it than both controls are, and no interval includes 0.
- **It covers few failures.** Only 2.7% of the failed hard negatives have a cosine of 0.4 or more with a listed window. The other 97% don't read like any of them.
- **The two lists are about as close to the failures.** The mean cosine is 0.145 for the weak list and 0.143 for the inactive list. So closeness comes mostly from the unit's topic, not from the strength of the windows.

## Limits

- **One model, one corpus.** pythia-70m's neurons are broad, and its weekly corpus has 500 documents. Nothing here shows what happens in another model.
- **Closeness is not use.** A cosine of whole texts misses a shared token or syntax, which often drives these units. A proposer can also learn a boundary from a window that no probe resembles. So this report can't say whether the lists raise specificity.
- **The test of that is a paired A/B.** #9875 plans it.
