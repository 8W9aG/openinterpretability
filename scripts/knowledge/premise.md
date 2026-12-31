# Can a city state carry a new premise?

The earlier [benchmark](counterfact.md) tested a final residual edit. Here
we intervene before the model reads what to retrieve. We never change weights.

## Protocol

Run `python -m scripts.knowledge.premise` on Apple silicon with the two
pinned checkpoints. Use SDPA, half precision, no BOS and no sampling.
[Source and panel](premise.py) fix the prompts, revisions and pairing.
Each row of PAIRS gives two countries, each with a capital, a development
city and a validation city. Swap countries both ways. The split tests
new cities within the same 12 country pairs. Some names are ambiguous.
Treat these as 24 probes per wording. Both wordings use the same cities.
The 8B checkpoint stalled during device transfer, so we switched to
Llama 3.2 1B before scoring.

* Ask for country and capital separately. Also ask for the capital
  given each country alone. A strict case requires all four natural
  hits including both country-to-capital links. A joint hit requires
  both replacement answers. Each space-prefixed label takes one token
  under both tokenizers. Count exact vocabulary winners.
* Give the truthful or swapped city premise without the capital. For
  internal transfer, run only through the repeated city name and copy
  its last token's block output into the bare prompt at the same city.
  Keep every other position intact at that block. A truthful donor
  controls for repeating the city and adding context. The Zurich donor
  names the replacement country for another city.
* Sweep all Llama blocks on development wording one. Minimize the count
  of lost correct answers across all three truthful patch tasks and the
  swapped patch spelling task. Break ties by largest mean gain in the
  replacement minus original capital logit over the truthful patch,
  then earliest block. A final-block transplant cannot affect later
  positions and provides a null option.
* Freeze that block for both validation wordings. For Qwen, round the
  selected fraction of completed blocks to the nearest block. Reverse
  the intervention by inserting a truthful state into a swapped context.
  This leaves other context tokens visible. Restore a bare state into
  the bare run and separately repeat inference after removing all hooks.

## Development

Llama answered 22/24 country-to-capital probes, 23/24 direct city
questions and 1/24 composed questions correctly. No case passed all
four checks. Truthful context raised composition to 13/24. The swapped
prompt got 17 replacement countries, 15 capitals and 11 joint hits.
It raised the mean capital margin by 5.644 logits over truthful context.
The [full sweep](run/premise-curve.json) got zero replacement countries
and zero replacement capitals at every block. Block 15 of 16 won with
zero control losses and a gain of 0.033. Block 16 gave exactly zero gain.

## Held-out results

Each row covers 24 cities. Natural and truthful columns count original
country / capital answers. Prompt columns count replacement answers
when given the swapped premise. The strict column counts prompted
joint hits among naturally competent cases. Qwen got 24/24 standalone
country-to-capital questions right. Its patch used block 34 of 36.

| Model, wording | Natural | Truthful | Prompt country / capital | Country only | Joint | Strict |
|---|---|---|---|---|---|---|
| Llama, label | 24 / 1 | 24 / 15 | 14 / 11 | 4 | 10 | 1/1 |
| Llama, sentence | 23 / 23 | 24 / 24 | 8 / 18 | 1 | 7 | 6/20 |
| Qwen, label | 24 / 1 | 24 / 24 | 24 / 10 | 14 | 10 | 1/1 |
| Qwen, sentence | 24 / 17 | 23 / 24 | 6 / 19 | 1 | 5 | 4/17 |

Every swapped patch got **0/24** replacement countries and **0/24**
replacement capitals. This includes all prompt-responsive cases.
Neither direction succeeded in any pair. Inserting a truthful state
into the swapped prompt changed no country or capital winner either.

Mean paired capital margin gains over matched truthful donors follow.
Intervals use 10,000 bootstrap samples of the 12 reciprocal pairs
(seed 16378, central 95%, descriptive only).

| Model, wording | Prompt gain | Patch gain |
|---|---|---|
| Llama, label | 5.571 [4.781, 6.416] | 0.008 [-0.006, 0.021] |
| Llama, sentence | 7.335 [6.099, 8.713] | 0.000 [-0.020, 0.019] |
| Qwen, label | 9.592 [8.136, 11.151] | 0.019 [0.014, 0.023] |
| Qwen, sentence | 11.635 [9.894, 13.552] | 0.019 [0.012, 0.025] |

No bare recipient lost a correct answer. On label prompts, swapped
states changed five wrong capital winners on Llama and one on Qwen.
Zurich changed one each. All bare spelling probes failed, so preserving
accuracy there tells us little. Swapped prompts changed 24, 18, 11 and
24 spelling winners in table order. Swapped patches changed none.
Reinserting independently collected bare states preserved geography
winners but changed one Qwen sentence spelling winner. Scores differed
at finite precision. Removing hooks restored every recorded field exactly.

## Decision

Keep production edits disabled for this method. Wording matters, and
even the stronger sentence baseline gave no transfer. A single late
city state was insufficient here. The development sweep used the weaker
label wording, so it cannot rule out earlier sites on sentence prompts,
distributed interventions or other models. These probes cannot establish
broad protection against interference.

[Raw Llama results](run/premise-Llama-3.2-1B.json) and
[raw Qwen results](run/premise-Qwen2.5-3B.json) follow panel order.
Triples contain country, capital and first letter. Each record gives
the decoded winner, original and replacement hit flags and corresponding
logits a and b. Blocks in the files are zero-based.
