# Audits of Qwen2.5-0.5B transcoder latents that read VERIFIED poles: layers 1 to 4

Run on 2026-12-23 for issue #8580 (group 1 of 5), with `scripts/latent_audits.py`. The rows are in `latent-audits-qwen-layers-1-4.jsonl`, one per latent. Reported, not gated.

The question: `neuron-features-qwen.md` lists the transcoder latents that a VERIFIED pole fits (a score of at least 0.7, or a latent whose best pole disagrees). Does each latent hold up when it is audited with its own explanation? Is that explanation the pole's, or a wider one? For a latent that disagrees with its pole, which other neurons does it read?

## Method

- **Latents.** The audit covers the 8 latents of layers 1, 3 and 4 in `pole-features-qwen.jsonl` that the listing keeps. Layer 2 has none. The other layers are in #15466 to #15469.
- **Audit.** `open-interpretability audit --dictionary qwen2.5-0.5b-transcoders` on CPU, with a 512-token window. The proposer was `claude-opus-5-6`, the reviewer `claude-sonnet-5-5` and the judges `claude-haiku-5-5`, all as Claude Code subagents. Each record is in `wiki/experiments/Qwen--Qwen2.5-0.5B/L<layer>/qwen2.5-0.5b-transcoders/F<latent>/`.
- **Other poles.** `neuron_mixes.batched` fits each latent with the best 1, 2 and 3 neurons, as in `neuron-mixes-qwen.md`. A fit is a score, as in the listing.
- **Not done.** The mock-reviewer round (step 3 of `choose-next-experiment`) was skipped for cost. The Jev disagreement check did not run, because `TYPESAFE_API_KEY` is not set.

## Result

7 of the 8 latents are VERIFIED with their own explanation. L3 F4826 is NEEDS_REVISION: 5 of its 20 hard negatives fired, and the gate allows 4. So its code-syntax explanation is too broad.

| Latent | Verdict | Confidence | Listed pole (score) | Agrees | Fit with 1 / 2 / 3 poles |
|---|---|---|---|---|---|
| L1 F12874 | VERIFIED | 0.97 | N1675- (0.735) | yes | 0.735 / 0.784 / 0.805 |
| L1 F10585 | VERIFIED | 0.90 | N4408+ (0.718) | yes | 0.718 / 0.738 / 0.743 |
| L1 F2798 | VERIFIED | 0.90 | N3350+ (0.731) | no | 0.731 / 0.739 / 0.746 |
| L1 F13628 | VERIFIED | not recorded | N3324+ (0.662) | no | 0.662 / 0.671 / 0.679 |
| L3 F16338 | VERIFIED | 0.95 | N4450+ (0.738) | yes | 0.738 / 0.748 / 0.755 |
| L3 F4826 | NEEDS_REVISION | 0.88 | N3573- (0.747) | yes | 0.747 / 0.760 / 0.768 |
| L4 F927 | VERIFIED | 0.95 | N3019+ (0.803) | no | 0.803 / 0.811 / 0.814 |
| L4 F7796 | VERIFIED | 0.95 | N52- (0.616) | no | 0.616 / 0.653 / 0.672 |

The second and third poles add 0.01 to 0.07 to the fit. The listed pole carries most of the fit in every case.

## Is the explanation the pole's?

- **Same concept (4 latents).** L1 F12874 is a function word in a Title-Case title, and N1675- fires on the lowercase function-word slots of Title-Case spans. L1 F10585 is a bare W or short W-piece, and N4408+ is a letter-w detector. L3 F16338 is the concept "use", and N4450+ is the cross-lingual USE lemma. L4 F927 marks female words, and N3019+ is feminine gender.
- **Narrower than the pole (1 latent).** L3 F4826 is a code feature at `return`, `=>`, `->` and `:`. N3573- fires on all structural punctuation in curly-brace code. The latent is the narrower one, yet it still fails on specificity.
- **Different concept (3 latents).** L1 F2798 fires on civic office-holders and political bodies (president, governor, Senate, European Union). N3350+ fires on a place name earlier in the text plus a civic word. The latent reads the word, the pole reads the context. L1 F13628 fires on the token after a time or succession word ("the future of", "today's", "latest version"). N3324+ fires on a token that completes a frequent local chunk. L4 F7796 is a comma that closes an inserted phrase. N52- is a comma in a clause-level comma run, and its own record is NEEDS_REVISION.

The three latents with a different concept have a low score (0.616 to 0.731). Two of their poles are broad detectors, and one is NEEDS_REVISION. L4 F927 disagrees by the listing, yet its explanation matches its pole's.

## What the disagreeing latents read

The other poles that a latent reads add little to the fit. They are:

- L1 F2798: N4709- and N2871-.
- L1 F13628: N14- and N319+.
- L4 F927: N4042+ and N4754+.
- L4 F7796: N736+ and N526-.

No pole adds more than 0.04. So no latent here is a clean mix of 2 or 3 neurons. The neurons of the layer span each one only in part.

## Limits

- One reviewer round for each latent, with no mock-reviewer round.
- L1 F13628 has no confidence in its record.
- The fit is a cone fit over at most 3 poles, so it is a lower bound on what the neurons hold.
