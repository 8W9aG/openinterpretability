- **Registry coverage, refreshed for 0.6.3** (`docs/analyses/registry-coverage.jsonl`, 2026-11-29 and 2026-11-30). It gives each model's VERIFIED poles and the mean share of the loss that they recover, against the 2026-11-28 run:

  | Model | VERIFIED poles | Share of poles | Mean recovered |
  | --- | --- | --- | --- |
  | pythia-70m | 202 → 284 | 1.16% | 0.037 → 0.045 |
  | GPT-2 | 226 → 230 | 0.31% | −0.059 → −0.059 |
  | Qwen2.5-0.5B | 382 → 395 | 0.17% | 0.012 → 0.012 |
  | Qwen2.5-1.5B | 80 → 92 | 0.02% | 0.001 → 0.000 |

  Pythia-70m gained the most, from the #7005 pilot's runs. GPT-2's mean stays negative, as in 0.6.2.
