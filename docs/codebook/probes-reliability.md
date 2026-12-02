# Probe condition reliability (#3561)

Probe codes label which atomic conditions of an explanation hold on each probe (#3573, #3561). Unlike explanation categories, conditions come from each explanation rather than a fixed list. Two independent cross-family coders label blind probes against each record's frozen condition list. `scripts/codebook_probes.py` then computes nominal Krippendorff's α per condition, by kind (`trigger` or `scope`) and pooled.

## Round 1: probe codebook 0.1, 2026-12-02

- **The sample:** 12 stratified records (144 blind probes, 35 parsed conditions, 420 probe-condition pairs) in `probes-round-1/`. The sampler strips verdicts, probe kinds and pass/fail outcomes.
- **The coders:** `deepseek/deepseek-chat` and `claude-sonnet` (blind CLI run with tools disabled).

| Subset | Items | α | 95% interval | Raw agreement |
| --- | ---: | ---: | ---: | ---: |
| Pooled (all conditions) | 420 | 0.645 | 0.570–0.712 | 82.1% |
| `trigger` conditions | 240 | 0.699 | 0.602–0.785 | 86.3% |
| `scope` conditions | 180 | 0.566 | 0.456–0.674 | 76.7% |

Across the 35 individual conditions, median α is 0.574. Forty percent reach α ≥ 0.67, and 34.3% reach α ≥ 0.80.

**What drove disagreements.** Three parser habits hurt `scope` agreement. First, unobservable mechanism claims (for example, "depends only on the current token") scored α = −0.917. Second, negative exclusion clauses ("is not a function word") caused `true`/`false` flips. Third, coders split between `unclear` and `false` on absent triggers.

## Round 2: probe codebook 0.2, 2026-12-02

`probes.toml` 0.2 tightens the parser to 1–4 positively framed, text-observable conditions and restricts `unclear` to unreadable or genuinely ambiguous fragments.

- **The sample:** 12 records (144 blind probes, 42 parsed conditions, 504 probe-condition pairs) in `probes-round-2/`.
- **The coders:** `deepseek/deepseek-chat` and `claude-sonnet` (blind CLI run with tools disabled).

| Subset | Items | α | 95% interval | Raw agreement |
| --- | ---: | ---: | ---: | ---: |
| Pooled (all conditions) | 504 | 0.602 | 0.528–0.671 | 81.2% |
| `trigger` conditions | 324 | 0.671 | 0.584–0.753 | 85.8% |
| `scope` conditions | 180 | 0.457 | 0.327–0.589 | 72.8% |

Across the 42 individual conditions, median α rose from 0.574 to 0.635. The share reaching α ≥ 0.67 rose from 40.0% to 47.6%, and the share reaching α ≥ 0.80 rose from 34.3% to 45.2%.

## Implications for #3561

- **`trigger` conditions pass the provisional bar** in both cross-family rounds (α = 0.699 and 0.671, ~86% agreement).
- **`scope` conditions remain below 0.67** in both rounds (α = 0.566 and 0.457). Vague scope prose in explanations causes genuine disagreement between independent readers.
- **Filter by per-condition α.** Downstream MC/DC coverage analyses (#3561) should report per-condition α and stratify results by reliable conditions (α ≥ 0.67) rather than assuming uniform label quality.

## Commands

```bash
# Draw a blind stratified sample of records and probes
uv run python scripts/codebook_probes.py sample --out docs/codebook/probes-round-2
# Check parsed conditions and one coder's labels
uv run python scripts/codebook_probes.py check SAMPLE PARSED CODING
# Compute per-condition, by-kind and pooled Krippendorff's alpha
uv run python scripts/codebook_probes.py alpha PARSED CODER_A CODER_B --out alpha.json
```
