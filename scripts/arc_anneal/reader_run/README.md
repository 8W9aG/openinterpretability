# A second reader for multiple-choice science questions

[Issue #16314](https://github.com/8W9aG/openinterpretability/issues/16314) follows the [failed transfer test](../transfer_run/README.md). The new path uses a second frozen model for questions with explicit choices. It changes no Pythia weights. A caller must opt in. The cost includes loading a 1.5 billion parameter reader and evaluating one prompt per rotation.

## Results

The assisted system passed all three planned comparisons. It got 229 of 296 held-out questions right (77.4%). Pythia alone got 55 (18.6%). The rotated reader alone got 232 (78.4%). We found no advantage from adding Pythia to the reader on validation. These measurements show the benefit of access to the larger instruction model. They do not show learning in Pythia.

| Method | [ARC-Challenge validation](validation.json) /296 | [Generated](generated.json) /90 |
| --- | ---: | ---: |
| Pythia | 55 | 23 |
| Reader in original order | 222 | 68 |
| Reader across rotations | 232 | 81 |
| Assisted | 229 | 84 |
| Assisted without question | 105 | 21 |
| Assisted with mismatched question | 98 | 0 |

On validation the assisted system gained 184 answers and lost 10 relative to Pythia. Against the blank control it gained 137 and lost 13. Against the swapped control it gained 153 and lost 22. Each paired p was below 0.000001. Against the rotated reader it gained four and lost seven (p = 0.55). On the generated questions the assisted system gained 62 and lost one relative to Pythia. The mismatched prompt often asks for a different operation on the very same numbers. A zero in that column measures this deliberate conflict.

## Ask a question

Run this command from the repository root on a Mac with MPS. Use `--device cpu` to select the CPU. The first run needs access to the two model checkpoints.

```sh
uv run python -m scripts.arc_anneal.reader \
  "Which material conducts electricity best?" "Glass" "Copper" "Rubber" "Wood"
```

Use `--reader-only` to skip Pythia and use just the rotated reader. The command prints the chosen letter and text. The Python function [answer](../reader.py) takes a stem, options and the two loaded models. It returns a zero-based index. It does not need an answer key.

## Decision rule

Pythia-70m sums log probabilities for each option with a leading space and a final newline. Qwen2.5-1.5B-Instruct sees the question and all options and scores one letter per choice. We rotate the choices until each has occupied every position, map the logits back to the original indices and average. Within each question we subtract each model's mean and divide by its population standard deviation with a floor of 0.000001. We add one quarter of Pythia's score to the reader's score and choose the largest sum. A tie selects the first option in the original order.

We [specified the rule and comparisons](https://github.com/8W9aG/openinterpretability/issues/16314#issuecomment-8238994354) and froze the implementation at `380b84498` before measuring accuracy. Neither model received any fitting examples. We excluded three of 299 ARC-Challenge validation questions whose normalised stems appeared in ARC-Easy or the other Challenge splits. This does not rule out pretraining exposure or paraphrases.

We also generated 30 triples with seed 16314. Each triple shares its two numbers, options and option order. The three questions ask for energy, final temperature and water mass. The correct operations are multiplication, addition and subtraction. These 90 items cover only three templates. They cannot establish general reasoning ability.

In the blank control we keep the choices and remove the question for both models. In the swapped control we give both models the previous question cyclically. We require positive gains with a two-sided exact McNemar p below 0.05 against Pythia and both controls on validation. We report the generated set separately because items within each triple depend on one another. The reader alone and its first ordering help identify which component contributes.

## Reproduce

Run from the repository root. The [evaluation script](../reader_run.py) checks the ARC file hashes and writes the predictions in retained source order. The reader uses half precision. Pythia uses single precision. Results can vary slightly across devices.

```sh
d=$(mktemp -d)
url=https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453
for split in test train validation
do
    curl -fsSL "$url/ARC-Challenge/$split-00000-of-00001.parquet" -o "$d/$split.parquet"
done
uv run python -m scripts.arc_anneal.reader_run "$d"
```
