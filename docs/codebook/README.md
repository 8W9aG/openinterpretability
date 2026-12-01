# The explanation codebook

The codebook gives each explanation in the registry a category, by one fixed set of rules (#3573). Analyses that group explanations import it and state the version that they use, so that their categories are the same and their reliability is measured. #3536, #3542, #3561 and #3570 are examples.

- **The codebook:** [`explanations.toml`](explanations.toml). It is the one source. It holds the rules, then 12 coarse codes, each with fine codes under it, plus `other` and `unclear`. Each fine code has a definition, rules for inclusion and exclusion, and examples and counterexamples from the registry.
- **The version:** 0.1, *provisional*. Two LLM coders measured its reliability. No person has coded a sample yet, so the codebook is unverified against people (see [`reliability.md`](reliability.md)).
- **The samples:** [`samples/`](samples). The codes came from 200 explanations (`induction.jsonl`), and the reliability test used 100 others (`reliability.jsonl`). Both are stratified by model, a third of the layers and the verdict. The coders' files hold each explanation's ID and text only. The strata are in the `.key.jsonl` files, for the analysis.

## How the codes were made

The codes come from the data, by thematic analysis, not from a list made in advance. One agent read the 200 induction explanations, blind to their verdicts. Then it grouped them by what each one says the unit responds to. These are the coarse codes:

| Code | What the unit responds to |
| --- | --- |
| `subword` | A piece of a word that the tokenizer split, by its place in the word |
| `chunk` | The token that completes a predictable unit: a collocation, a compound or a selected slot |
| `token` | Particular tokens or word forms, whatever their context |
| `concept` | Words whose meaning falls in one class: things, people, events |
| `topic` | The subject matter of a passage |
| `register` | A kind of text: a language, a genre or boilerplate, code against prose |
| `syntax` | A grammatical class, construction or clause relation |
| `format` | Punctuation, layout, markup or number notation |
| `position` | The place in the text, such as its first tokens |
| `prediction` | What the model is about to write |
| `reference` | A particular earlier token: a repeat, or a head's attention |
| `nonselective` | Nothing selective: a floor, a dip, or most text |

The codebook names the one rule that settles an explanation that fits several codes: `nonselective`, then `position`, then `prediction`, then `reference`. After those, the trigger that the claim names decides.

## How to use it

```bash
# The prompt that one coder answers, for a sample
uv run python scripts/codebook.py prompt docs/codebook/samples/reliability.jsonl \
    --answer coder.jsonl --out prompt.md
# Check that a coding covers the sample, with fine codes under their coarse codes
uv run python scripts/codebook.py check docs/codebook/samples/reliability.jsonl coder.jsonl
# Krippendorff's alpha at both levels, with a bootstrap interval and the confusion matrix
uv run python scripts/codebook.py alpha coder-a.jsonl coder-b.jsonl --out alpha.json
# The samples again, from the registry, with the same seed
uv run python scripts/codebook_sample.py --out docs/codebook/samples
```

A change to a code, a rule or an example gives a new version. The analyses that use the codebook state the version.
