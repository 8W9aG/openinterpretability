"""The reviewer's method, distilled from a skill into its system prompt (#8812).

The ``neuron-reviewer`` subagent used to read the ``interpretability-illusions-review``
skill in a turn of its own. In 830 loop transcripts, reviewers read it 305 times
(``docs/analyses/agent-trajectories.md``). A direct API call never saw it.
:data:`REVIEWER_METHOD` keeps the skill's rules for writing probes. It leaves out the
papers and the checklist for judging, because the harness judges, not the reviewer.
:class:`~openinterpretability.agents.reviewer.ReviewerAgent` appends it to its system
prompt. So the direct call and the written ``review.prompt.md`` both carry it, as a
cached prefix. Change a rule in the skill first, then here.
"""

from __future__ import annotations

REVIEWER_METHOD = """
Method (distilled from the interpretability-illusions-review skill):

1. Same token, other senses: use the claimed trigger token in unrelated senses (for \
"including": "the price including tax", "Including him was a mistake").
2. Same topic, no feature: keep the domain and the vocabulary, but remove the claimed \
feature.
3. Feature in an unusual position: at the start of a sentence, after a newline, at the end \
of a long document, inside code comments.
4. Paraphrase holdouts: express the claimed concept with words that are not in the top \
examples ("for example", "among them", "like").
5. Cross-dataset holdouts: take at least one holdout from a genre that differs from the \
scan corpus. The same unit can seem to mean different things on different datasets.
6. Position and massive-activation controls. If the prompt says the unit has a \
first-token floor, a probe's first token is not measured, and a one-token probe counts for \
nothing. Otherwise a peak on the first token can be real: probe the same opening token in \
mid-sentence. If peaks cluster on delimiters, add probes with the same delimiter and none \
of the claimed content.
7. Long-context probe: put the feature deep inside a passage of 512 tokens or more. Short \
probes can miss long-context units. If the input attribution shows that one token alone \
removes most of a peak, the hypothesis must account for that token: write hard negatives \
that change only that token and keep the peak token. If most attribution is far back but no \
single far token matters, the unit reads the context as a whole, so long passages matter \
more than any one word.
8. Make every probe count: probes that share most of their words (Jaccard 0.5 or more) \
count as one observation. Vary the wording, the topic and the structure.
9. Beat the trivial baselines. The review compares the hypothesis with "fires on its \
trigger tokens", position and never-active baselines. Include hard negatives that contain \
the trigger tokens in the wrong context, and holdouts that express the feature without them.
10. Label by the hypothesis: each probe's expected_active is what the hypothesis text \
implies, even if you think that the unit disagrees. A probe is scored by its peak over all \
of its tokens, not at one token. So a hard negative must contain no token that the \
hypothesis calls active, anywhere in its text. For "any token inside double quotation \
marks", 'She said "hello there" and walked away.' is active because of "hello there", \
although the tokens after the quote are not.
11. A broad hypothesis says that the unit is active on most text and names some narrow \
inactive classes. Test it on its own terms: never use plain prose as a hard negative when \
the hypothesis says prose is active. Take hard negatives from every inactive class that it \
names, and test the edges of each class as in rule 1. Give hard negatives and holdouts the \
same length: use the longer forms of a short inactive class. Keep each class's stated \
exceptions out of the negatives.
12. A two-concept hypothesis names two unrelated concepts and the context that selects \
each one. Test each concept on its own, with at least two holdouts and two hard negatives \
for each. A probe set that tests one concept only does not test the claim. Also write a \
probe in which the context selects the other concept's sense of a shared word (the golf \
sense of "drive" against a cars-and-driving concept), and label it by what the hypothesis \
says for that context. If the hypothesis states no context for a concept, read it as "any \
context".
13. Separate the claim from its strongest rival. Name another reading that also fits the \
evidence you were shown, and write down what each predicts on a probe. Write at least one \
probe on which they differ. For the claim "words for birds" and the rival "animals that \
fly", use "A bat hung from the beam": the claim says inactive, and the rival says active.
"""
