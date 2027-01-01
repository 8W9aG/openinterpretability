# Sister circuits across models

`open-interpretability circuit-sisters` runs the task of each circuit experiment on another model, and finds the units that carry the task there (#4440). It is the circuit counterpart of [sister neurons](sister-neurons.md) and [sister heads](sister-heads.md). A sister pole or head is found by correlation over a corpus. A circuit has a task, so its sister is found by the task. This note reports the first run. Rows: `sister-circuits.jsonl`. Run 2026-12-03.

## Method

The registry has one circuit experiment: GPT-2 small's C4, `repeated-name-completion` (`wiki/circuits/openai-community--gpt2/C4/20261116T232532Z.json`, NEEDS_REVISION). Its task has 90 prompt pairs. A clean prompt repeats a made-up name, such as "Mr. Borstein … Mr. Bor", and the target is the name's next piece ("stein"). The corrupted prompt has another name. Its 100 members are 76 neurons and 24 heads. Its task ran on the three other configured models.

1. **Fit the task.** The other model's tokenizer keeps a pair when its two prompts have one token count and its two targets start with different tokens. The pairs are grouped by token count. Each measure is the mean over all kept pairs, weighted by group size, before the ratio.
2. **Does the other model do the task?** The mean logit difference, logit(good) − logit(bad), on the clean prompts, and the share of pairs where it is above 0.
3. **Task members.** Attribution patching over every neuron and head (`harness/patching/circuit_measures.py`), summed over the groups. The top 100 by absolute score are the task members.
4. **Measures.** Each unit set gets the necessity and faithfulness of circuit experiments: mean ablation, relative to ablating every unit. Its null is the 95% quantile of the necessity of 64 random sets with the same layers and kinds (`CircuitPolicy`). The unit sets are the task members, the source members' sisters (from `sister-neurons.jsonl` and `sister-heads.jsonl`) and each current circuit of the other model (`data/circuits`).

pythia-70m and Qwen2.5-0.5B ran in float32 and Qwen2.5-1.5B in bfloat16, on an RTX 4070 Ti. The whole run took about one minute.

## Results

| Other model | Pairs kept | Mean logit diff | Pairs > 0 | Task members: necessity | Null (95%) | Sister-mapped heads |
| --- | --- | --- | --- | --- | --- | --- |
| pythia-70m | 88 / 90 | 14.7 | 99% | **1.00** | 0.75 | 2 |
| Qwen2.5-0.5B | 85 / 90 | 20.8 | 100% | **0.92** | 0.42 | 2 |
| Qwen2.5-1.5B | 85 / 90 | 21.6 | 99% | **0.93** | 0.19 | 2 |

For comparison, the source circuit C4 has necessity 0.93 on GPT-2, against a null of 0.37.

**Every other model does the task.** The task is induction on a made-up name, so this is expected. All three models give the right continuation on 99–100% of the kept pairs.

**In each model, 100 units carry it.** The task members are necessary well above random sets of the same layers and kinds. In pythia-70m the margin is smallest. It has only 6 layers and 48 heads, so random sets of 100 units already remove much of the task.

**Faithfulness is about 0 everywhere, as it is for C4.** When every unit except the 100 is ablated, the task is gone: −0.002 for pythia-70m, 0.003 for Qwen2.5-0.5B and −0.004 for Qwen2.5-1.5B. C4's own holdout faithfulness is −0.002. 100 units are necessary, but they are not sufficient alone.

**The task members lead with heads at about the same relative depth.** C4's heads are in layers 5–11 of 12, mostly 7–11. In pythia-70m, the top 9 task members are heads in layers 2–5 of 6. In Qwen2.5-0.5B, 7 of the top 10 are heads, 5 of them in layer 16 of 24. In Qwen2.5-1.5B, 8 of the top 10 are heads in layers 19–27 of 28. Neurons fill the rest of each set: 89, 77 and 81 of the 100.

**Few members have a sister, but the sisters that exist rank high.** Sister rows exist only for VERIFIED units, and most of C4's members aren't studied. So only 2 of its 100 members map in each model, all of them heads:

| Other model | GPT-2 head | Its sister | Rank among the task members |
| --- | --- | --- | --- |
| pythia-70m | L5/H1 | L3/H1 | 3 |
| pythia-70m | L5/H5 | L3/H6 | 5 |
| Qwen2.5-0.5B | L7/H10 | L16/H3 | 5 |
| Qwen2.5-0.5B | L5/H5 | L9/H13 | — |
| Qwen2.5-1.5B | L7/H2 | L19/H5 | 7 |
| Qwen2.5-1.5B | L5/H5 | L14/H3 | — |

4 of the 6 sisters are among the top 7 units by attribution. pythia-70m has 12,336 units, and each Qwen model has over 100,000. The sisters were found from a corpus with no task, so this is independent evidence that a head sister does the same job. The two pairs alone are not necessary: the necessity of the two pythia heads is 0.21, below their null of 0.41. In the Qwen models, it is about 0.

**No registered circuit is a sister.** Only Qwen2.5-0.5B has circuits (C1 and C2, 4 and 5 neurons in layers 20–23). Each has a necessity of about 0 on the task, and neither overlaps the task members. pythia-70m and Qwen2.5-1.5B have no circuits in `data/circuits`. So the task members are the sister: a candidate circuit that the registry hasn't found yet.

## Limits

- **One source circuit.** Every row comes from C4, which is NEEDS_REVISION. Rows for more circuits come when more circuit experiments are recorded. Rerun the command: it skips the rows that it has.
- **Attribution picks the task members on the same pairs that measure them.** The source circuit was measured on the reviewer's holdouts. These rows have no holdouts, so the task members' necessity is an upper estimate.
- **The size is the source circuit's.** 100 units is the size that C4 was grown to. A smaller set could carry the task as well. This run doesn't search for the smallest one.
- **Few sister rows.** A member maps only when it is a VERIFIED unit with a sister. The sister-mapped sets are 2 heads each, so they say little about the circuit as a whole.
- **bfloat16 for Qwen2.5-1.5B.** Its attribution scores and measures are less precise than the others'.

## Reproduce

```bash
open-interpretability circuit-sisters --other EleutherAI/pythia-70m --other Qwen/Qwen2.5-0.5B
open-interpretability circuit-sisters --other Qwen/Qwen2.5-1.5B --dtype bfloat16
```
