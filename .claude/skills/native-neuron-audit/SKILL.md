---
name: native-neuron-audit
description: Methodology for auditing a native MLP neuron pole without misreading it, following Goodfire's "Neural Networks Are Already Clean" (Cammarata, 2026). Use before writing any hypothesis for `open-interpretability audit`, when a neuron looks polysemantic, noisy or dead, or when choosing scan corpus, context length and activation range.
---

# Native neuron audit

The source is Nick Cammarata / Goodfire, *Neural Networks Are Already Clean* (15 Oct 2026, <https://already-clean.goodfire.com/>). It is a working-hypothesis essay. Its technical companion is Tigges et al., *Neurons as an Interpretable Basis* (Goodfire, 10 Nov 2026), reviewed in `docs/literature/neurons-as-an-interpretable-basis.md`. In a preliminary Qwen3-32B audit, about 90% of neuron poles had one main job. About 7% had two related jobs, and 2–4% were not yet understood. The essay's central claim is that most *apparent* polysemanticity came from fixable tooling problems rather than superposition. Treat a messy-looking neuron as a possible tool failure before concluding that it is polysemantic.

A clean pole says nothing about how the model stores similar facts. Pearce and Batson (2026, `docs/literature/birthday-neurons.md`) start from facts that a 550B model knows. One neuron can restore the birth year of 54% of very famous people, but of 0.7% of obscure people. Half of the obscure people need about 150 neurons, and each of those pushes towards many years. So don't generalise from a pole that you chose because it was clean. In an explanation, claim what this pole does, not that it is where the fact is stored.

## Checklist before writing a hypothesis

1. **Long context and broad data.** Short inputs make long-context neurons look polysemantic, and narrow datasets hide what a neuron actually tracks. One "noise" neuron matched health SEO spam once the data was broad enough. Scan windows of ≥ 512 tokens over a mixed corpus (web, code, math, dialogue, non-English). The 64-token windows used in the first `L11/N4255` run are too short to rule this out.
2. **Look forward as well as back.** One tool missed a neuron predicting that "boat" comes next because it only showed preceding context. Always print tokens *after* the peak and run the `vocab-projection-lookahead` skill.
3. **Check the punctuation "summary motif".** Language neurons often fire on punctuation that summarises the preceding clause. A peak on `,` `.` `)` or `\n` is a reason to read the whole preceding span, not a reason to dismiss the neuron.
4. **Look for offshoots, not unrelated meanings.** Neurons grow related offshoots over training (e.g. "iy" → "diy" → "do it yourself"). Before claiming two jobs, ask whether the second is a generalisation of the first. If the model publishes intermediate checkpoints (e.g. Pythia), compare them. If the two jobs are still unrelated after that check, you can claim both (#3216). An example is cars and driving, and music. For each concept, state the context that selects it and the tokens it fires on. Also say what a probe in which the context selects the other concept should do. Such claims pass as often as one-concept claims (`docs/analyses/two-concept-census.md`). Unnamed second concepts seldom cause failures. So don't add a second concept to cover a few misfires: first look for one broader concept.
5. **Describe the shared pattern, not a list of nouns.** Ask the essay's question: *if I couldn't use groups of nouns at all, how would I describe this neuron?*
6. **Audit both poles.** The negative pole gets gradient whenever the neuron is active. It often encodes the distinction the positive pole draws (the essay's V-neuron's negative pole is an O). Scan `--pole negative` too, and mention the contrast in the explanation.
7. **Don't standardise activation scales across neurons.** Use each neuron's own range. `openinterpretability` already does this: the "active" threshold is a fraction of the neuron's own `max_activation`.
8. **Dial or detector?** Check the shape of the histogram. A detector has a near-zero bulk and a separate tail. A dial varies smoothly. Percentiles hide the difference, so read the raw histogram. Results also depend on how far into weak activations you look, so report examples from several strength bands (see the `explanation-simulation-scoring` skill).
9. **Leftovers point at tool problems.** If a consistent subset of examples doesn't fit, suspect the tool first. For SwiGLU models (Qwen, Llama, Mistral), run the regime decomposition below.
10. **Say so when you don't know.** A narrow, true explanation with acknowledged leftovers beats a broad one that the reviewer's holdouts will break. This holds for a unit active on a small share of text.
11. **Describe a broad unit's weak band first.** A narrow claim fails on a broad unit (#8946). The reviewer's near misses fire in the weak band, just above the activation line, so the claim fails specificity. VERIFIED falls as the unit's active share rises: 34% of neurons below 1%, and 10% at 10% or more. The proposer prompt gives the active share at the line and calls a unit broad from `BROAD_SHARE` (`openinterpretability/agents/proposer_line.py`). It also shows snippets from the weak band: from the top examples' windows, and from windows that the scan samples across the corpus (#9072). Two more lists hold corpus windows that read like the top examples (#9208): *near but inactive* and *near and weakly active*. The unit's boundary is between them, so check that the claim labels each window correctly. For a broad unit, the claim first says what the unit is weakly active on, then what makes it strong. Name what it is weakly active on concretely enough that a reader can label a text active or inactive at the line (#9205). This is the rule for broad attention heads (`attention-head-audit`), applied to every unit.
12. **Account for every measured near miss above the line.** When you measure a near miss at or above the activation line, cover it in the claim or name its exception class (#9205). Do not drop it or ignore it. Put the texts you measured in `self_checks`, each labelled by the final claim.

## SwiGLU sign-regime decomposition

Gated MLPs compute `a = silu(g) * u`. Because `silu(g)` is slightly negative for `g < 0` (minimum ≈ −0.28), a positive `a` can come from two regimes: the usual `g > 0, u > 0`, or `g < 0, u < 0` (both factors negative). The essay reports finding a "SwiGLU double-negative regime" by chasing unexplained leftovers. The decomposition below is our own check for it. The essay does not give its exact definition.

```python
import torch
from openinterpretability.harness.hooks import NeuronHookRunner


def swiglu_regimes(runner: NeuronHookRunner, text: str, layer: int, idx: int):
    mlp = runner.layers[layer].mlp  # Qwen2/Llama: gate_proj, up_proj, down_proj
    cache = {}
    hooks = [
        mlp.gate_proj.register_forward_hook(lambda m, i, o: cache.__setitem__("g", o[0, :, idx])),
        mlp.up_proj.register_forward_hook(lambda m, i, o: cache.__setitem__("u", o[0, :, idx])),
    ]
    try:
        with torch.no_grad():
            runner.forward(runner.encode(text))
    finally:
        for h in hooks:
            h.remove()
    g, u = cache["g"], cache["u"]
    a = torch.nn.functional.silu(g) * u
    regime = [("g+" if gi > 0 else "g-") + ("u+" if ui > 0 else "u-") for gi, ui in zip(g, u)]
    return a, regime  # positive-pole peaks in "g-u-" belong to the double-negative regime
```

If the top positive-pole examples split across `g+u+` and `g-u-`, they are probably different mechanisms. Audit them as separate hypotheses, or state the split in the explanation.

The regime is common but rarely on top. On Qwen3.6-35B-A3B, `g-u-` gives 35–36% of all firings, but only 1–8% of the top 100 (Tigges et al., 2026). Ablating it cut reasoning length by nine tenths. So a scan's top examples nearly always show `g+u+`. Before you claim that a positive pole has one role, check its weaker firings for `g-u-` too.

## Fit with the protocol

- To check a reading against the whole scan (every occurrence of a token, everything above a strength), use `open-interpretability activations` with the audit's corpus options. It replays the layer's cached scan instead of running the model again.
- Scan long documents with `open-interpretability audit --window-tokens 512` (stride defaults to half a window). Provenance records the window length and stride (`snippet_tokens`, `snippet_stride`). Reviewers will discount short-context scans. The exception is GPT-2 small, scanned in 128-token windows (`[tool.openinterpretability.window_tokens]`). Its transcoders' latents fit no longer contexts, and this lets its neuron poles compare like for like with them.
- Use the "Too little room" and "offshoot" points when arguing that a two-job neuron is really one job. The reviewer's positive holdouts should then include the offshoot.
- Steering ("what the model writes when the neuron is turned up") is one of the essay's main checks. See the `neuron-steering-tests` skill.
