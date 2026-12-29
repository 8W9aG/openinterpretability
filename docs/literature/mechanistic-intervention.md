# Compression and Mechanistic Intervention

**Citation.** doubleAI, [Compression and Mechanistic Intervention](https://www.doubleai.com/research/compression-and-mechanistic-intervention), research blog, 22 December 2026.
The post links [ARC code](https://github.com/double-ai/arc-agi-cogcore) and credits Mithil Vakde for Looped mdlARC.
It gives no individual byline, version or funding statement. Language models proposed and tested the edits.

**Status.** Not applicable. The authors can retrain a replacement to recover accuracy. Our circuit pilot measures what the original units contribute.

**Read.** On 28 December 2026 a web agent retrieved the full article.
I checked the original text for the setup, compression steps, Qwen comparisons, captions and notes. No section came only as a summary.
I did not inspect the interactive plots or run the code.

## Summary

**Claim.** A small network can keep much of a larger model's puzzle accuracy if the designer replaces parts of the trained network with compact rules.

**Method.** Agents inspected a looped transformer on 780 ARC puzzles and 400 RE-ARC families. They tested each round of edits on 320 validation puzzles.
The agents could not see the public evaluation puzzles. The original network trained on the example pairs from those puzzles.
For each of 400 evaluation tasks, the model votes over 80 transformations and submits two guesses per grid.

The agents pruned feed-forward units, approximated functions with polynomials and factored attention matrices.
The first projection sees just 14 token embeddings. Projecting onto their span before applying the matrix preserves every possible input there.
Later blocks use a truncated singular value decomposition fit to development activations. The team retrained some layers on pixel errors.
For one discrete switch, the team used Z3 to find three tests on head numbers.

**Findings.** The post reports these results. The Qwen scores give LiveBench first and MMLU-Pro second.

| Setting | Result |
| --- | --- |
| ARC-AGI-1 public pass@2, original vs final | 19 million weights at 83.88% vs 305,203 at 74.38% |
| Direct KL distillation into a 300K transformer | 3.62% public pass@2 despite 94% symbol agreement |
| Figure 3, validation grids | Distillation solves 14 of 320, the hybrid 119 |
| Three tests replace the switch | No prediction changes on 288 development puzzles. Public score stays at 76.62% |
| Qwen4-35B-A3B, original | 75.45% and 83.93%. Throughput of 10,692 tokens/s |
| Qwen for size | 77.75% and 81.28%. Stored parameters fall from 56.8 billion to 4 billion (14.2×), with nearly fourfold memory savings |
| Qwen for speed, one B200 with 80 concurrent requests as for the original | 75.14% and 83.88%. Throughput of 22,206 tokens/s, 1.56× that of NVFP4 |

## Where the claims go beyond the evidence

**The unit of storage matters.** The ARC weight count drops about 62-fold. Note 1 counts a 64-bit integer as one weight and excludes about 420,000 sparse indices.
The authors include indices when counting bytes. For Qwen, Figures 10 and 11 give separate size and speed variants. No single run demonstrates both gains.

**The comparison changes the architecture too.** The student learns token probabilities. The hybrid inherits weights, gains rules and undergoes further training.
The gap measures that whole recipe. The post gives no random replacement control, repeated seeds or uncertainty intervals.
The team reused validation puzzles across rounds, so Figure 3 gives a development comparison. The public score of 3.62% uses another sample. The [scorer](https://github.com/double-ai/arc-agi-cogcore/blob/74dd083d21f63d25b90fe00145c2a2be91274d95/arc/solve.py#L51-L56) averages grid scores within each task.

**One cell locates a repair.** In Figure 9, green leads black by 4.66 at a wrong cell.
Restoring one head from the previous network makes black lead by 16.42.
The team then spent about 8,000 extra parameters on precision across the first two blocks and recovered the hollow rectangle.
That wider repair leaves open whether repairing the head alone would recover the whole grid.

## Use in this repo

**Use the same intervention when testing a circuit.** Our [GPT-2 circuit pilot](../analyses/circuit-pilot.md) compared five neurons with 64 random sets from the same layers on 120 prompt pairs.
Their necessity was 0.0001, below the random sets’ 95th percentile of 0.0006. Even a circuit with 200 members kept only 10% of the word completion metric on its own.
A trained replacement could improve that score by learning another route. It would tell us little about the original five neurons.
Keep the pilot's controls and decision rule.
