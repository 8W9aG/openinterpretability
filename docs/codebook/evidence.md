# Evidence codes, GRADE certainty and Bradford Hill criteria

The codebook defines one shared schema for how strong each claim is (#3573). All rules live in one versioned file, [`evidence.toml`](evidence.toml) (version 0.1). Analyses and the site read that file rather than inventing separate certainty labels.

## Ontology (`is_a` graph)

[`explanations.toml`](explanations.toml) forms a 45-node directed acyclic graph rooted at `explanation`. Four super-categories group the 12 coarse codes:

| Super-category | Coarse codes |
| --- | --- |
| `surface` | `subword`, `token`, `format` |
| `structure` | `chunk`, `syntax`, `position`, `reference` |
| `meaning` | `concept`, `topic`, `register` |
| `dynamics` | `prediction`, `nonselective` |

Fine codes inherit their coarse code and can carry secondary `is_a` parents. For example, `format.markup` is both `format` and `register`, `chunk.collocation` is both `chunk` and `token`, and `reference.attend` is both `reference` and `syntax`. Analyses such as #3541 and #3542 can traverse `is_a` ancestors from fine codes up to super-categories.

## Evidence codes

Following the Gene Ontology Consortium model, every claim carries an evidence code that separates verified findings from transfers and predictions:

| Code | Gene Ontology analogue | Starting GRADE | Meaning |
| --- | --- | --- | --- |
| `direct` | IDA (direct assay) | `high` | Directly tested and VERIFIED by the audit protocol on this unit |
| `curated` | TAS / IC (curator) | `moderate` | Assigned directly by a person after inspecting the unit |
| `similarity` | ISS (structural similarity) | `low` | Transferred from a sister unit and not yet verified here (#3578) |
| `predicted` | IEA (electronic annotation) | `low` | Predicted from cheap features (#3536), sweeps or enrichment only |

## GRADE certainty rules

Certainty follows GRADE (Guyatt et al., 2008, *BMJ*, 336(7650), 924–926). Ratings take four levels: `high`, `moderate`, `low` and `very_low`. Each claim starts at its evidence code's baseline and steps down once per downgrade domain. It steps up once per upgrade domain when no risk-of-bias downgrade applies.

- **Risk of bias:** self-review by the same model, scan on the built-in sample corpus, or effective probe counts at the protocol minimum (#3571).
- **Inconsistency:** another audit on the same unit and explanation disagrees with the verdict (#3570).
- **Indirectness:** non-direct evidence, or MC/DC probe coverage below 100% (#3561).
- **Imprecision:** fewer than 10 measured hard negatives, fewer than 5 measured holdouts, or a 95% Wilson interval wider than 0.35.
- **Publication bias:** applies to syntheses and papers when non-random unit selection lacks random-draw calibration.
- **Upgrades:** large effect (specificity ≥ 0.95, sensitivity ≥ 0.90, and causal patching ≥ 90th null percentile), dose–response fit (#3567), or VERIFIED cross-family sister transfer (#3578).

## Registry snapshot (2026-12-02)

Running `uv run python scripts/codebook_evidence.py rate` over all 5,104 non-erratum records evaluates 1,482 VERIFIED claims under `evidence.toml` v0.1:

| GRADE certainty | VERIFIED claims | Share |
| --- | ---: | ---: |
| `high` | 282 | 19.0% |
| `moderate` | 385 | 26.0% |
| `low` | 751 | 50.7% |
| `very_low` | 64 | 4.3% |

Imprecision drives the most downgrades (1,180 claims, 79.6%), followed by risk of bias (862 claims, 58.2%) and inconsistency (133 claims, 9.0%). Large-effect upgrades apply to 232 claims (15.7%), and cross-family sister upgrades apply to 45 claims (3.0%).

## Bradford Hill checklist

`scripts/codebook_evidence.py` checks each VERIFIED claim against all nine viewpoints of Hill (1965, *Proceedings of the Royal Society of Medicine*, 58(5), 295–300). The table shows how many of the 1,482 VERIFIED claims have each type of evidence today, and what is missing:

| Criterion | Present | Share | Missing |
| --- | ---: | ---: | ---: |
| `temporality` | 1,482 | 100.0% | 0 |
| `plausibility` | 1,482 | 100.0% | 0 |
| `experiment` | 1,482 | 100.0% | 0 |
| `specificity` | 1,463 | 98.7% | 19 |
| `strength` | 1,256 | 84.8% | 226 |
| `coherence` | 1,201 | 81.0% | 281 |
| `consistency` | 251 | 16.9% | 1,231 |
| `analogy` | 64 | 4.3% | 1,418 |
| `biological_gradient` | 0 | 0.0% | 1,482 |

Three gaps stand out. No VERIFIED claim yet has a dose–response curve (`biological_gradient`, tracked in #3567). Only 4.3% have a VERIFIED sister neuron (`analogy`, #3578), and only 16.9% have a second VERIFIED review or sister transfer (`consistency`).

## Commands

```bash
# Check the is_a ontology DAG and evidence.toml rules
uv run python scripts/codebook_evidence.py check
# Rate every registry record and print the VERIFIED summary
uv run python scripts/codebook_evidence.py rate --out ratings.jsonl
# Measure Krippendorff's alpha at super, coarse and fine ontology levels
uv run python scripts/codebook_evidence.py levels \
    docs/codebook/round-1/coder-a.jsonl docs/codebook/round-1/coder-b.jsonl \
    docs/codebook/round-1/coder-c.jsonl
```
