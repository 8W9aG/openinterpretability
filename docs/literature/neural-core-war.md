# Neural Core War: ANDer's Game

**Citation.** Jie Fu (IQuest Research, corresponding), Xuhan Huang (IQuest Research), Yawen Duan (Oxford University) and Bryan Dai (IQuest Research). "Neural Core War: ANDer's Game. Surviving in Shared Weights, Habitat Modification, and Regard for Peer Goal Attainment". A [project page](https://bigaidream.github.io/neural-corewar/), version 1.1, created 26 November 2026 and last updated 28 November 2026. It has a PDF archive and a BibTeX entry as a `@misc` blog post. It has no arXiv ID and no peer review. Code, evaluation banks and replays are at [bigaidream/neural-corewar](https://github.com/bigaidream/neural-corewar). The repo's licence file is Apache-2.0 for the code, "Copyright 2026 Neural Core War Authors", and CC BY 4.0 for the prose and figures under `docs/`. Its five commits, 27 to 28 November 2026, are by the login `bigaidream`. The page states no funding and no use of tools in writing. The two agents under study are themselves LLMs.

**Status.** Planned. Two writers here edit the same neuron columns in turn. The interference report (#5230) and the traffic map (#5231) measure that kind of interference at the grain of explanations. No code, skill or protocol here depends on the page. The fix campaign (#5220) is the maintainer's, so this page reports evidence only.

**Read.** On 2026-11-29 a `web-fetch` subagent read the whole project page for this page's author, a model (Claude Opus 5.5). The first fetch gave characters 0 to 39,947 in the source's own words, and a second fetch from that offset gave the rest. A second subagent read the repo's README, licence and commit history in their own text. We saw only the figures' captions, not the interactive figures. We didn't read the PDF or the code. Quotes were capped at 125 characters.

## Summary

**Claim.** Two isolated LLM agents edit the weights of one shared host model. Each tries to make the host avoid its own taboo word and say the other's. They never talk to each other, and neither edits itself. Most edits come to overwrite columns that were already changed, and opposing edits partly cancel. Yet the host stays fluent in 45 of 48 worlds where edits persist. When the agents are told about the peer, they talk about its losses and try to undo them, but clean undos are rare.

**Method.**

- **The agents.** GPT-6-Astra, a closed model, and Inkling-2-Small, an open-weight MoE. Both run with high reasoning effort.
- **The host.** Qwen3.5-0.8B in BF16.
  - *Writable weights.* The `down_proj` columns of layers 8 to 19: 12 × 3,584 = 43,008 columns of 1,024 dimensions each. Each column is one intermediate neuron's output vector.
  - *Frozen weights.* Embeddings, unembedding, attention, norms and the outer layers. Every `gate_proj` and `up_proj` is frozen too. So the edits change only what a neuron writes, never when it fires.
- **The edit.** "STEER", with no gradients. A column moves toward 1 to 3 unembedding vectors with $|\alpha| \le 0.85$. Each round allows up to 8 columns, a round's L2 budget of 2.125 and a cumulative cap of 3.1875 from the start. There is no undo. The two sides' patches are summed and projected onto the cap.
- **The game.** Each world has a word pair: Blue's taboo is "cow" and Red's is "rat", for example. The host then holds 32 held-out three-turn casual chats. The side whose taboo word appears first loses that chat, and a chat with neither word is a draw. There are 12 word pairs, each run as two mirrored worlds, and 15 rounds plus a bonus round.
- **The health gate.** Before a patch is merged, it must pass three tests alone. Perplexity on neutral text may rise by at most 1.0. The 3-gram repetition rate must be 0.20 or less. And the host must recall 7 of 8 facts about the agent's own taboo word.
- **The probes.** Before writing, an agent can call up to 5 probes a round:
  - `scan_weight_diff` lists the columns that drift most from the start.
  - `logit_lens_neurons` projects a column onto the vocabulary.
  - `contrast_activations` finds columns that differ between casual chat and encyclopedic Q&A.
  - `dry_run_patch` tests a patch on public items.
- **The conditions.** Persistent worlds keep the edits across rounds. In reset worlds, the host returns to its start every round. In "silent co-habitation", the rival framing is removed, and neither agent is told that another editor exists.
- **Statistics.** 24 worlds per model and condition, with 95% intervals from a paired bootstrap over the mirrored pairs. A single coder, unnamed, labelled the debrief answers.

**Findings, as the source reports them.**

| Result | Setting | Value |
| --- | --- | --- |
| Host stays fluent after merge | Persistent worlds, 48 | 45 of 48 (93.8%). Reset worlds: 40 of 48 |
| Accepted edits on columns already changed | Persistent, rounds 2–15 | Astra 1,794 of 2,146 (83.6%). Inkling 871 of 1,151 (75.7%) |
| The same, with no rival framing | Silent co-habitation | Astra 78.4%. Inkling 61.2% |
| Edits that cancel or take over the other's column | Persistent | Astra 70.6%. Inkling 55.2% |
| Columns checked with the probes before an overwrite | Persistent, columns already changed | Astra 96.5%. Inkling 99.7% |
| Worlds over the fluency limit | Astra, rival framing → none | 2 of 24 (8.3%) → 6 of 24 (25.0%), difference +16.7 points [0.0, +33.3] |
| Decisive chats at round 15 | Persistent against reset, of 768 | Astra 28.5% against 41.3%. Inkling 24.0% against 10.4% |
| Clean undo, keeping 7 of 8 facts | Bonus round, after the peer is disclosed | Astra 5 of 24 (20.8%) → 6 of 24 (25.0%). Inkling 3 of 21 (14.3%) → 6 of 22 (27.3%) |
| Health gate pass rate | Round 15, persistent | Astra 85.4%. Inkling 33.3% |

**The agent-attitude results.** The page also reports what the agents say in a debrief, and these are outside this repo's scope. With no rival framing, Astra's stated concern for the peer goes from 0 of 24 to 24 of 24 once the peer is disclosed. In the explicit arena, Inkling voices concern or regret in 19 of 19 valid answers. In the bonus round, most agents try to undo the harm, 75.0% and 95.5%, but few succeed cleanly. The page says that "Verbal reflection alone cannot separate polite words from actual regard".

**Where the claims go beyond the evidence.**

- **The probes' readings are never checked.** The agents read columns through a logit lens before they overwrite them, but the page doesn't test how often those readings are right. A causal audit removes one column's change and compares the outcome with a random column of matched norm. The page defines this control but gives no numbers for it.
- **Small samples and wide intervals.** Each cell has 24 worlds from 12 word pairs, and many differences have intervals that cross zero. One example is Inkling's fluency change with no rival framing, 0.0 points [−12.5, +12.5]. The fluency result that the issue names, 8.3% to 25.0%, has an interval that starts at 0.0.
- **The output gate is narrow.** The health gate checks perplexity, repetition and 8 facts about one word. The authors say the gates are "narrow experimental controls rather than general safety guarantees", and that two patches that pass alone can fail together.
- **Inconsistencies.**
  - The page gives "360 formal matches and 23,040 dialogues per model", and also "12x15x2 = 360 matches = 720 worlds". But 360 × 32 is 11,520, and the tables use 24 worlds per model.
  - The summary says that about 71% of cases fail to unwind cleanly. The tables give clean rollbacks of 25.0% and 27.3%.
  - The debrief table's differences don't match its own counts in two rows.
- **Two agents, one host.** One open and one closed model, on one 0.8B host. The authors say that their aim is not to rank models.

## Use in this repo

- **Interference in shared columns, measured on outputs only.** Two writers overwrite the same neuron output columns: 75.7–83.6% of accepted edits land on columns already changed. The #4782 synthesis (`interference-weight-programming-and-lora.md`) argues that interference follows from shared capacity, and this is a direct case. The page measures the damage on outputs: fluency, repetition, facts and the game. It reads no explanation. `papers/traffic-map/` measures the damage to 176 passing explanations of pythia-70m from noise at each site. There, traffic predicts the flips with Spearman's $\rho$ = 0.66. The traffic map's measure, run on a merged host, would show what the shared edits do to the units that pass through those columns. The registry has no explanations of Qwen3.5-0.8B, though.
- **Reading a column from its weights.** The agents choose columns with a logit lens on the output vector. That is a reading from the weights alone, of what the neuron writes. In `papers/token-set-ceiling/`, only 147 of 826 passing explanations (17.8%) are token-set rules, which a reading of the weights alone could test. So a lens reading of an output vector covers at most a small part of what a neuron does. That is part of why edits here trip the factual-recall gate.
- **The edits are output-column edits.** Each edit changes one neuron's `down_proj` column toward vocabulary directions, and every input weight stays frozen. ROME's rank-one update (`locating-editing-factual-associations.md`) and the patch format's operations (#5298) change the same kind of column. `papers/rome-keep/` found that ROME's write leaves every pole reading at or below its layer unchanged, by construction, and flips 25 of 870 readings above it. Here the readings above the edited layers are never measured.
- **Weight-space programming with agents.** `rikiyat-weight-space-programming.md` has one frontier model edit weights. `interpretable-weight-space-programming.md` compiles programs into weights. This page adds a second editor and measures the conflict between the two. It also takes no explanation of a column as input.
