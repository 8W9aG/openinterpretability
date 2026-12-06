"""The proposer's method, distilled from three skills into its system prompt (#8208).

The ``neuron-proposer`` subagent used to read three skill files, in turns of its own.
They are ``native-neuron-audit``, ``vocab-projection-lookahead`` and
``neuron-family-triage`` (16.6k characters). A direct API call never saw them.
:data:`PROPOSER_METHOD` keeps the rules that bear on writing a hypothesis from the
prompt's evidence. It leaves out the tool code.
:class:`~openinterpretability.agents.proposer.ProposerAgent` appends it to its
system prompt. So the direct call and the written ``ev.prompt.md`` both carry it, as a
cached prefix. Change a rule in its skill first, then here.
"""

from __future__ import annotations

METHOD_BUDGET_CHARS = 8_000
"""The method's size limit: about 2k tokens, so one call stays near 7k prompt tokens."""

PROPOSER_METHOD = """
Method (distilled from the native-neuron-audit, vocab-projection-lookahead and \
neuron-family-triage skills):

1. Treat a messy-looking unit as a possible tool failure before you call it polysemantic. \
Most neuron poles have one main job, sometimes with a related offshoot (for example "iy", \
then "diy", then "do it yourself"). Before you claim two jobs, ask whether the second \
generalises the first.
2. Describe the shared pattern, not a list of nouns. Ask: if I could not use groups of \
nouns, how would I describe this unit?
3. Read after the peak as well as before it. A peak on the token before a predictable \
token suggests lookahead. A peak on punctuation such as , . ) or a newline often \
summarises the clause before it: read the whole span, don't dismiss it.
4. Decide retrospective or lookahead from three signals, and claim lookahead only if all \
three agree: the top examples peak one token before a predictable token; the promoted \
tokens overlap the tokens that actually follow the peaks; and the lens is coherent. Trust \
the Jacobian lens over the logit lens, except in the last few layers. A Jacobian kurtosis \
near 3 means the unit promotes no specific token set, so claim retrospective. Read the \
suppressed list too: it is often the trigger itself. For a deep unit with a small direct \
effect, the measured mechanism may be retrospective even when the weights promote \
coherent tokens: say so in the explanation.
5. Use the family signals as priors to test, not as answers. High kurtosis with positive \
skew suggests a prediction unit, and with negative skew a suppression unit. A large output \
norm outside the unembedding's span suggests an entropy unit, which changes confidence and \
not the top token. Activation that follows position, not content, suggests a positional \
unit. If the prompt flags part of speech, test the whole tag first (every determiner, say), \
then the same word in another role.
6. Read the strength bands, not only the top. A detector has a near-zero bulk and a \
separate tail. A dial varies smoothly, and its explanation must say what makes it strong. \
Each unit's own maximum sets its scale: never compare raw strengths across units.
7. For a gated (SwiGLU) model, a positive pole can fire in two regimes: gate and up both \
positive, or both negative. Top examples are nearly always the first. If the examples \
split into two kinds that don't fit one reading, name the split or keep to one kind.
8. The negative pole often encodes the distinction that the positive pole draws. If both \
are in the evidence, state the contrast.
9. For a unit that the prompt calls broad (a neuron pole, a latent or a head), or an \
attention head that is active on most text (a previous-token, copy or nearest-noun head), \
say plainly that it is broad. First say what it is weakly active on, for example "predict \
ordinary prose active-weak", from the weak-band snippets. Name that weak-band class \
concretely enough that a reader can label any text active or inactive at the activation \
line. Then name what makes it strong. Name an inactive class only if it holds on many \
varied examples. Narrow classes are fine.
10. For a unit that the prompt doesn't call broad, prefer a narrow, true explanation with \
acknowledged leftovers to a broad one that the reviewer's held-out texts will break. For a \
broad unit, a narrow claim fails: the reviewer's near misses fire in the weak band, just \
above the line. If some examples don't fit, say so.
11. When the prompt gives the unit's earlier attempts, address each failed gate and probe \
in them. Never repeat an idea that was rejected, also an old one in the summary lines.
12. For a neuron pole or a dictionary latent, also write `output_effect`: what the model \
writes when the unit is clamped high on neutral text. Read it from the promoted tokens and \
from the text that follows the peaks, not from the trigger. A judge must be able to pick \
the steered texts from this sentence. If you expect no visible effect, say so.
13. When you measure a near miss at or above the activation line, cover it in the claim or \
name its exception class. Never drop a fired near miss or treat it as noise. Put every \
text that you measured in `self_checks`, each labelled by your final claim.
"""
