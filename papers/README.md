# Papers

Each folder holds one paper. `README.md` is the paper, `results.jsonl` is its recorded output, and `media/` holds its figures. `scripts/paper_figures.py` draws the figures from the results, and a test fails if they differ. The site's Research section publishes the papers listed here, newest first, by the date before each one: the day it was first published. The `write-paper` skill describes how to write one.

- 2026-11-30: [Predicting which neuron explanations will pass saves few experiments in an explanation run](verdict-prediction/README.md)
- 2026-11-29: [Can cheap statistics tell which neuron explanations will pass?](what-predicts-verification/README.md)
- 2026-11-27: [Planning the experiments that explain an answer](coverage-planner/README.md)
- 2026-11-26: [Does pruning a few instruct-model neurons bring back the explanations that instruction tuning breaks?](wrapper-prune/README.md)
- 2026-11-26: [Do neuron explanations come back on the weight average of a base and an instruct model?](weight-average-keep/README.md)
- 2026-11-26: [A traffic map of neuron explanations: which sites of pythia-70m does a change disturb?](traffic-map/README.md)
- 2026-11-26: [Does a verified answer route keep on the instruct model?](route-keep/README.md)
- 2026-11-26: [How do neuron explanations fail as ROME edits pile up at one layer?](rome-sequence/README.md)
- 2026-11-26: [Which neuron explanations survive a ROME edit?](rome-keep/README.md)
- 2026-11-26: [Do neuron explanations survive 4-bit NF4 rounding?](nf4-keep/README.md)
- 2026-11-26: [Are rank-1 LoRA directions as explainable as native neurons?](lora-units/README.md)
- 2026-11-25: [How many neuron explanations could a weight-only check test?](token-set-ceiling/README.md)
- 2026-11-25: [Tuning or size? A matched random change for neuron explanations under instruction tuning](random-change-keep/README.md)
- 2026-11-24: [Which MLP neurons carry the base-to-instruct difference?](instruct-difference/README.md)
- 2026-11-24: [What error rate does the review's firing line imply? A conformal line for 784 explained neuron poles](conformal-line/README.md)
- 2026-11-23: [Is it the template or the tuning? Why neuron explanations fail inside a chat model's prompt format](template-or-tuning/README.md)
- 2026-11-23: [Do neuron explanations survive a sequence of narrow fine-tunes?](sequential-tuning/README.md)
- 2026-11-22: [How many of a neuron's weights does its explanation need?](pruning-keep/README.md)
- 2026-11-22: [Does Fisher importance predict which explanations survive instruction tuning?](fisher-keep/README.md)
- 2026-11-20: [One shared map of explanations for four models](shared-concept-space/README.md)
- 2026-11-19: [Why Pythia-70m copies the first clause's unit](copy-first-unit/README.md)
- 2026-11-16: [When Pythia-70m's explained neurons form](neuron-development/README.md)
- 2026-11-15: [Do explanations carry across models?](explanations-across-models/README.md)
- 2026-11-14: [Native neurons against learned dictionaries, at equal effort](native-vs-learned/README.md)
- 2026-11-07: [Where SPD can favour GPT-2's neurons](spd-input-projections/README.md)
- 2026-11-06: [What default-on negative poles do as a population](default-on-poles/README.md)
- 2026-11-06: [Why training rests neurons below GELU's dip](why-neurons-rest/README.md)
- 2026-11-06: [A bracket neuron in GPT-2, and the label that hid it](syntax-positive-controls/README.md)

Older write-ups stay in `docs/analyses/`.
