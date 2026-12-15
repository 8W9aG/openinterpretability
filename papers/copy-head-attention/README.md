# Why Pythia-70m's copy heads attend to the first clause's unit

Pythia-70m answers "A week has seven days and a year has twelve" with " days". Earlier work traced the copy to three attention heads, L3/H3, L4/H0 and L4/H7, which carry the first clause's unit to the answer position, though other units carry part of it too. It did not say why these heads attend to that unit. Attribution graphs fix the attention patterns, so they cannot say it either. We split each head's attention score into its query side and its key side. The split is exact, because the score is a sum of parts once the layer norm's scale is fixed. On nine prompts, the query needs a count word at the answer position. With an adjective there, the median attention to the unit falls to 0.06, 0.00 and 0.00 for the three heads. Another count word keeps it. The query's largest writers are MLPs, and mean-ablating the top three lowers the mean attention from 0.32 to 0.08 for L3/H3 and from 0.99 to 0.22 for L4/H7. The key comes from earlier heads: a previous-token head, L2/H1, that reads the count word before the unit, and heads that read the unit itself. So the copy is an induction-like match on a category, a count word, rather than on one token.

**Status:** Preprint. Work left: #5061 (the copy heads over training checkpoints), #12919 (the copy family, the layer-3 MLP's poles and indirect paths).

## Introduction

When a language model copies a word from its context, attention decides which word it copies. A circuit that names the heads that move a token leaves open why they look where they do. Lindsey et al. (2025) list the computation of attention patterns among the limits of attribution graphs, because their replacement model keeps the patterns fixed. So a graph can show that a head carried a word, but not why the head looked at that word.

Pythia-70m (Biderman et al., 2023) gives a small case where the question matters. It answers "A week has seven days and a year has twelve" with " days", and five similar prompts the same way (`papers/copy-first-unit/`). An earlier answer experiment traced the copy to three heads, L3/H3, L4/H0 and L4/H7, and that paper found the copy spread over more units than these heads. It showed that the right unit reaches the answer position but loses to the copied one. This paper asks the next question: what at the answer position makes these heads look back, and what at the unit makes it the target? In the terms of Olsson et al. (2022), these are the query side and the key side of the head.

The paper's contributions are these:

1. **The query needs a count word.** Replacing the answer's count word with an adjective drops each head's median attention to the unit to 0.06 or less. Another count word keeps most of it, and so does the quantifier "many" for the layer-4 heads. The exact count word of the first clause is not needed. *Limit:* one replacement word for each class.
2. **The key needs a content word after the count.** A function word in the unit's place lowers the attention on every prompt, to medians of 0.08, 0.00 and 0.00. A non-count word before the unit lowers L3/H3's attention on every prompt, and takes L4/H7's below 0.05 on up to two prompts.
3. **An exact split of the score.** With each layer norm's scale fixed, the attention score's margin over the other positions splits exactly over the parts of the residual stream. On the key side, earlier heads give 82% to 106% of the margin, summed over the prompts. L2/H1, a previous-token head, is among the two largest head writers for L3/H3 and L4/H7. On the query side, MLPs give 53% to 77%.
4. **The query's top writers are causal.** Mean-ablating the query side's three largest writers, at the answer position only, takes the attention below every one of 20 random sets of three writers on all nine prompts for L3/H3, and on seven for L4/H7. On the key side the effect is weaker and less consistent.

The work bears on the question of how much of each model an explanation covers (`docs/research-questions.md`, question 0). The route that earlier work found named the heads but not what drives them.

## Related work

Olsson et al. (2022) describe induction heads, which attend to the token after an earlier copy of the current token and copy it. Their mechanism has two heads. A previous-token head writes each token's predecessor into its residual stream, and the induction head's key reads that write, a step that they call K-composition. Our key-side result has the same form: L2/H1 writes the count word into the unit's position, and the copy heads' keys read it. The difference is on the query side. An induction head matches its query against the same token, whereas these heads match any count word. Olsson et al. propose "fuzzy" or "nearest neighbor" heads that complete a pattern when the earlier tokens are only "similar in some space", though their evidence for these is three heads on hand-made texts. This project's review of their paper predicted this form for the " days" prompt, with " seven" similar to " twelve" as count words (`docs/literature/induction-heads-in-context-learning.md`). Our query-side swaps test that prediction. Earlier measurements in this project found low induction scores for these heads on repeated random tokens: 0.13 for L3/H3, 0.05 for L4/H0 and 0.33 for L4/H7 (`docs/literature/induction-heads-in-context-learning.md`). A match on a category rather than on a token fits those low scores.

Wang et al. (2022) trace the circuit for indirect object identification in GPT-2 small back from the logits to the queries of its Name Mover heads, and from there to the S-Inhibition heads that write those queries. They use path patching and mean ablation. We follow their direction, from the copy heads back to the writers of their queries and keys, but we split the score exactly by direct paths instead of patching paths. Lindsey et al. (2025) name the question that we take up: their graphs show a copy as an edge from the copied word to the output, and do not explain how the attention is computed.

McDougall et al. (2023) study a head that suppresses the tokens that it attends to. In Pythia-70m the candidate head of that kind, L4/H1 (`docs/analyses/copy-suppression-l4h1.md`), puts 0.94 or more of its attention on the copied unit on four of the six wrong prompts (`papers/copy-first-unit/`). This paper does not study L4/H1.

Ferrando et al. (2025) find features at an entity that set how much later heads attend to it. Their result suggests that the copy heads' attention could depend on what the model knows about the second subject. Our subject swap is a first test of that, on one word.

## Method

**Model.** EleutherAI/pythia-70m (Biderman et al., 2023), in float32 on the CPU, with eager attention so that the weights are returned. It has 6 layers of 8 heads, each of width 64. Its attention and MLP read the same residual stream in parallel. Its configuration (`rotary_pct` 0.25) puts rotary position embeddings on a quarter of each head's query and key dimensions.

**Prompts.** The six wrong prompts and three controls of `papers/copy-first-unit/`. Each has the form "A $X$ has $n$ $u$ and a $Y$ has $m$", where $u$ is the first clause's unit, $n$ and $m$ are count words, and the answer position is $m$. Every word is one token, so each slot has a fixed position.

**Heads.** L3/H3, L4/H0 and L4/H7, the copy heads of the earlier route. At the answer position they put a median of 0.33, 0.82 and 1.00 of their attention on the unit (Table 1).

**Swaps.** Each swap replaces one word and keeps the positions (Table 1). Key-side swaps change the first clause: the unit becomes another unit (" pounds"), a plural noun (" apples"), a singular noun (" table") or a function word (" the"), or the count word $n$ becomes a quantifier (" many") or an adjective (" red"). Query-side swaps change the second clause: $m$ becomes $n$, another count word (" three"), " many" or " red", or the subject $Y$ becomes " table". We measure the attention from the answer position to the unit's position.

**The split of the score.** Let $x_s$ be the residual stream at position $s$ that a head reads, and let $\mathrm{LN}$ be the layer's input norm with gain $g$, bias $b$ and scale $\sigma_s$. With $\sigma_s$ fixed at its value on the prompt, the norm is affine. Write $x_s = \sum_c x_s^{(c)}$ over the parts $c$: the token embedding, each earlier head's write, each earlier attention bias and each earlier MLP's write. Then each part's key is

$$
k_s^{(c)} = R_s\, W_K\, g \odot \frac{x_s^{(c)} - \overline{x_s^{(c)}}}{\sigma_s},
$$

where $\overline{v}$ is the mean of $v$'s entries, $R_s$ is the rotary rotation at position $s$ and $W_K$ is the head's key weight. The bias term $R_s(W_K b + b_K)$ is one more part. The queries split the same way. The score from the answer position $t$ to key $s$ is $q_t \cdot k_s / \sqrt{64}$. The *margin* is the score to the unit's position $u$, minus the mean score to the other positions from 1 to $t$:

$$
M = \mathrm{score}(t, u) - \frac{1}{t - 1} \sum_{s \in \{1, \dots, t\} \setminus \{u\}} \mathrm{score}(t, s).
$$

The first position is left out because many heads put spare attention on the first token, an attention sink (Xiao et al., 2023). With the query fixed at its full value, $M$ is a sum of key parts, one per writer. With the key fixed, it is a sum of query parts. Both sums equal $M$ exactly. On the prompts, the split agrees with the margin of the model's own log attention weights to within 0.01.

**Ablation.** For each head and side, we mean-ablate the three writers, heads or MLPs, with the largest positive part. Each writer's output is replaced by its mean at that side's position only: the unit for the key side, and the answer for the query side. The means come from 200 windows of 64 tokens from the scan corpus. The control mean-ablates 20 random sets of three heads or MLPs of the layers before the head, drawn with seed 0. A head's ablation acts on its output before the output projection.

**Animation.** Figure 3 moves from the model's attention to the attention after the ablation. Only the two ends are measured.

## What at the answer position makes the heads look back?

Table 1 and Figure 1 give each head's attention to the unit after each swap.

| Swap | Side | L3/H3 | L4/H0 | L4/H7 |
| --- | --- | --- | --- | --- |
| None (the prompt) | | 0.33 (0.19–0.44) | 0.82 (0.20–0.96) | 1.00 (0.87–1.00) |
| unit → another unit | key | 0.47 (0.31–0.55) | 0.27 (0.01–0.84) | 0.97 (0.76–1.00) |
| unit → a plural noun | key | 0.28 (0.14–0.40) | 0.97 (0.83–0.99) | 0.93 (0.01–1.00) |
| unit → a singular noun | key | 0.18 (0.13–0.37) | 0.85 (0.73–0.94) | 1.00 (0.90–1.00) |
| unit → a function word | key | 0.08 (0.04–0.14) | 0.00 (0.00–0.01) | 0.00 (0.00–0.81) |
| count → a quantifier | key | 0.20 (0.09–0.40) | 0.67 (0.17–0.89) | 1.00 (0.04–1.00) |
| count → an adjective | key | 0.12 (0.09–0.31) | 0.82 (0.42–0.90) | 0.98 (0.01–1.00) |
| answer → the first count | query | 0.36 (0.27–0.44) | 0.82 (0.24–0.97) | 1.00 (0.87–1.00) |
| answer → another count | query | 0.29 (0.16–0.39) | 0.91 (0.49–0.96) | 1.00 (0.14–1.00) |
| answer → a quantifier | query | 0.14 (0.10–0.24) | 0.88 (0.24–0.95) | 1.00 (0.33–1.00) |
| answer → an adjective | query | 0.06 (0.03–0.20) | 0.00 (0.00–0.02) | 0.00 (0.00–0.19) |
| subject → a plain noun | query | 0.32 (0.16–0.41) | 0.86 (0.45–0.96) | 1.00 (0.74–1.00) |

**Table 1.** Attention from the answer position to the unit's position: the median over the nine prompts, with the range.

![The copy heads need a count word at the answer and a content word at the unit](media/swaps.svg)

**Figure 1.** The copy heads need a count word at the answer and a content word at the unit. Attention to the unit after each one-word swap, one dot per prompt (filled for a wrong prompt, a ring for a control), with the median as a tick. Blue rows change the first clause, and orange rows the second.

The query depends on the class of the word at the answer position, not on its identity. An adjective in place of the count word removes the attention for all three heads, with medians of 0.06, 0.00 and 0.00. Another count word keeps it: the medians are 0.29, 0.91 and 1.00, close to the prompt's own. The same count word as the first clause adds little, so the heads do not need the exact token that preceded the unit. The quantifier " many" sits between the two for L3/H3, at 0.14, whereas the layer-4 heads treat it almost as a count word. A plain noun in place of the second subject changes little. These results suggest that each head's query encodes "the current token is a count word", and that L3/H3 draws the line more tightly than the layer-4 heads.

## What at the unit makes it the target?

The key side depends both on the unit and on the word before it (Table 1). A function word in the unit's place lowers the attention for every head on all nine prompts: the medians are 0.08, 0.00 and 0.00. The heads differ on content words. L4/H0 attends more to a plain noun than to a unit: 0.97 for " apples" and 0.27 for " pounds", against 0.82 for the prompt. L3/H3 is the reverse, with 0.47 for " pounds" and 0.28 for " apples". L4/H7 attends to almost any content word.

The word before the unit matters most for L3/H3. With an adjective in place of the count word, its median attention falls from 0.33 to 0.12, and it falls on every prompt. The quantifier lowers it on every prompt too. L4/H7 falls below 0.05 on two prompts with the adjective and on one with the quantifier, while it keeps its attention on the rest. L4/H0 changes little. So the key of L3/H3, and in part that of L4/H7, carries the information that a count word came just before. This is the key of an induction head (Olsson et al., 2022), except that the match is on a class of words.

## Which parts of the residual stream write the query and the key?

The split names the writers. Figure 2 gives the five largest writers of each side. Each share is the writer's mean part over the nine prompts, divided by the mean margin, so prompts with a larger margin weigh more. The group shares below are computed the same way. The margin is 2.28 to 3.44 for L3/H3, 2.45 to 6.32 for L4/H0, and 18.83 to 38.62 for L4/H7.

![Earlier heads write the keys, and MLPs write the queries](media/parts.svg)

**Figure 2.** Earlier heads write the keys, and MLPs write the queries. Each writer's mean part of the attention score margin to the unit over the nine prompts, divided by the mean margin. The parts of all writers sum to 1. As groups, heads give 82% to 106% of each key's margin, and MLPs give 53% to 77% of each query's margin.

The key side is written mostly by earlier heads. Heads give 95% of L3/H3's margin, 106% of L4/H0's and 82% of L4/H7's, and MLPs as a group give 13% or less of each. L2/H1 is the second-largest single writer for L3/H3 (29%) and for L4/H7 (21%). From the unit, L2/H1 puts 0.85 to 0.90 of its attention on the count word just before it on every prompt, so it is a previous-token head. The largest single writer for L3/H3 and L4/H7 is the layer-0 MLP, at 33% and 34%. Studies of small models often treat the token embedding plus the layer-0 MLP as the token's effective embedding (McDougall et al., 2023), so this part is likely to carry the unit's identity. We did not test that here. The other MLPs write against the margin, which is why the group's share is small. L4/H0's key is spread more evenly: the layer-0 MLP leads at 21%, and heads of layers 0 to 2 follow at 11% to 15% each.

The query side is written mostly by MLPs, at 77% of L3/H3's margin, 57% of L4/H0's and 53% of L4/H7's. For L3/H3 the layer-0 MLP alone gives 51%. For the layer-4 heads the layer-3 MLP leads, at 23% and 32%. The token embedding gives almost nothing directly on either side, because the first layer norm and the layer-0 MLP transform it before the copy heads read it. This suggests that the count-word feature of the query is built by the MLPs at the answer position from the token, and refreshed by the layer-3 MLP before layer 4.

## Do the largest writers cause the attention?

The split shows which parts add to the margin, but not what the model does without them. Figure 3 and Table 2 give the attention after mean-ablating each side's three largest writers, against random writers of the same layers.

![Removing the query's top three writers pulls the copy heads away from the unit](media/ablation.svg)

**Figure 3.** Removing the query's top three writers pulls the copy heads away from the unit. The mean attention to the unit over the nine prompts. The ring is the model. The moving dot goes to the attention with the side's three largest writers mean-ablated. The line spans 20 random sets of three writers of the same layers, with its median as a tick.

| Head | Side | The model | Top three ablated | Random sets: median, range | Prompts below every random set |
| --- | --- | --- | --- | --- | --- |
| L3/H3 | key | 0.32 | 0.13 | 0.30, 0.26–0.35 | 5 of 9 |
| L3/H3 | query | 0.32 | 0.08 | 0.36, 0.32–0.39 | 9 of 9 |
| L4/H0 | key | 0.72 | 0.61 | 0.70, 0.63–0.78 | 1 of 9 |
| L4/H0 | query | 0.72 | 0.29 | 0.67, 0.57–0.75 | 4 of 9 |
| L4/H7 | key | 0.99 | 0.78 | 0.92, 0.82–1.00 | 4 of 9 |
| L4/H7 | query | 0.99 | 0.22 | 0.93, 0.80–1.00 | 7 of 9 |

**Table 2.** Attention to the unit, as the mean over the nine prompts. The random range is over the 20 sets' means. The last column counts the prompts on which the top three's ablation goes below all 20 random sets.

The query's writers are causal. Mean-ablating them takes L3/H3 from 0.32 to 0.08, L4/H0 from 0.72 to 0.29 and L4/H7 from 0.99 to 0.22. Each of these is below the range of the random sets. The key's writers matter less. Their ablation lowers L3/H3 to 0.13, below every random set on five prompts, but it lowers L4/H0 only to 0.61 and L4/H7 to 0.78. The ablation removes a writer's output at one position only. A key that several earlier heads write in parallel can survive the loss of three of them, which fits the spread of the key's parts in Figure 2. Other heads can also make up for the lost writers, as in the Hydra effect that McGrath et al. (2023) report, where later layers compensate for an ablated one. L4/H7's large margins, 18.83 to 38.62, also leave room to lose part of the key with little change to the attention.

## Discussion

The measures agree on one picture for L3/H3 and L4/H7. At the answer position, MLPs write a feature that says the current token is a count word, and the head's query reads it. At the unit, the previous-token head L2/H1 writes the count word into the unit's position, and the layer-0 MLP writes the unit's own token. The key reads both. The query and key then match: the current token is a count word, and the unit is a content word that follows a count word. This is the two-head mechanism of Olsson et al. (2022), with a match on a class of words in place of a match on one token. L4/H0 shares the query, but its key depends on the unit being a noun more than on the count word before it.

The picture explains why the copy is wrong on these prompts. The heads attend to whatever content word followed the earlier count word. Nothing in the query asks whether that word is the right unit for the second subject: a plain noun in place of the subject leaves the attention as it is (Table 1). The second clause's subject is the part that would tell " months" from " days", and the query does not read it. This fits the earlier finding that the right unit is present at the answer position but outvoted (`papers/copy-first-unit/`).

The results also bear on the explanation of attention in circuit studies. A route that names a copy head but leaves its attention fixed hides where the decision is made. Here the decision rests on MLPs that write the query, which a route of heads alone does not name. Wang et al. (2022) found a similar dependence, with the Name Movers' attention set by the heads that write their queries. In their circuit those writers are heads, and they do not intervene on MLPs. Here most of the query comes from MLPs.

Another reading is possible for the key side. The ablation of the key's top writers moves L4/H0 and L4/H7 less than the split suggests. The split counts direct paths only, so a writer whose output passes through another head first is counted at that head. The ablation includes those indirect paths, so the two measures can differ.

## Limitations

- **Nine prompts of one template.** The prompts share their form, and three are controls. The copy family of 855 wrong copies would test the result at scale (#12919).
- **One word for each class.** Each swap uses one replacement word. A class of words would be a stronger test than " red" for adjectives or " pounds" for units.
- **Direct paths.** The split is exact, but it gives each writer's direct part only. Indirect paths are left to the ablation.
- **A fixed norm scale.** The split fixes each layer norm's scale at its value on the prompt. A change to one part would also change the scale, which the split does not show.
- **Mean ablation at one position.** The ablation replaces a writer's output at one position with its corpus mean. That mean comes from ordinary text, not from this template.
- **One small model.** Pythia-70m has six layers. A larger model may build the query from other parts.

## Conclusion

Pythia-70m's copy heads attend to the first clause's unit because their query marks the current token as a count word, and their key marks the unit as a word that follows a count word. MLPs at the answer position write the query, and their ablation pulls the heads away from the unit. A previous-token head and the unit's own token write the key. The match is on a class of words, not on one token, and nothing in it reads the second subject, which is why the copied unit wins.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).
- Ferrando, J., Obeso, O., Rajamanoharan, S., & Nanda, N. (2025). *Do I know this entity? Knowledge awareness and hallucinations in language models*. Preprint. [arXiv:2411.14257](https://arxiv.org/abs/2411.14257).
- Lindsey, J., Gurnee, W., Ameisen, E., Chen, B., Pearce, A., Turner, N. L., Citro, C., Abrahams, D., Carter, S., Hosmer, B., Marcus, J., Sklar, M., Templeton, A., Bricken, T., McDougall, C., Cunningham, H., Henighan, T., Jermyn, A., Jones, A., . . . Batson, J. (2025). *On the biology of a large language model*. Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2025/attribution-graphs/biology.html).
- McGrath, T., Rahtz, M., Kramár, J., Mikulik, V., & Legg, S. (2023). *The Hydra effect: Emergent self-repair in language model computations*. Preprint. [arXiv:2307.15771](https://arxiv.org/abs/2307.15771).
- McDougall, C., Conmy, A., Rushing, C., McGrath, T., & Nanda, N. (2023). *Copy suppression: Comprehensively understanding an attention head*. Preprint. [arXiv:2310.04625](https://arxiv.org/abs/2310.04625).
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Johnston, S., Jones, A., Kernion, J., Lovitt, L., . . . Olah, C. (2022). *In-context learning and induction heads*. Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html).
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2022). *Interpretability in the wild: A circuit for indirect object identification in GPT-2 small*. Preprint. [arXiv:2211.00593](https://arxiv.org/abs/2211.00593).
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). *Efficient streaming language models with attention sinks*. ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453).

## Appendices

### Reproduce

```bash
uv run python scripts/copy_head_qk.py --out papers/copy-head-attention/results.jsonl
uv run python scripts/paper_figures.py
```

The script reads EleutherAI/pythia-70m once, with eager attention, and runs in about 30 seconds on a CPU. The writers' means come from 200 windows of 64 tokens of the last 200 documents of `corpus.jsonl`. The random writers come from seed 0, and `results.jsonl` lists them with each prompt's parts, swaps and ablations. Claude Opus 5.5 wrote the script and the text.
