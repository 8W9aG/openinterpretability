# Neuron Atlas: Library of Deeply Investigated Neuron Poles

**Citation.** Goodfire. "Neuron Atlas: Library of Deeply Investigated Neuron Poles". An interactive web resource at [goodfire.com/research/public_neuron_atlas](https://www.goodfire.com/research/public_neuron_atlas), with a map of all labels at [/all_labels](https://www.goodfire.com/research/public_neuron_atlas/all_labels). The pages show no byline, date or version. Their data folder is dated 2026-11-09, and comments in the viewer's code name "Curt" as the person who decided its changes. The companion post, *Neurons as an Interpretable Basis* (Tigges, Kowal, McGrath, Lewis and Cammarata, 10 November 2026), presents the atlas. It is a company resource, with no venue and no peer review. The pages give no licence, no bulk download and no code. They state no funding. The data files name the model that wrote each description: Claude Opus for 5,377 poles and GLM for 100.

**Status.** Planned. #13333 adds the atlas's random-sample shares to `papers/native-neurons-clean/`. The atlas covers one model, Qwen3.6-35B-A3B, which the registry doesn't audit. So its labels can't serve as a blind proposer baseline, as Neuronpedia's do.

**Read.** On 2026-12-14, a model (Claude) read the atlas. The pages render by script, so a page fetch returned only the title. The model then read the viewer's HTML and its data files on `static.goodfire.ai`. It has these in the source's own text: the lede, the text of each category and score, and the prose of the map page. It counted the categories and scores from the data files itself. It did not see the rendered figures, the circuit view or the map's points. It read one pole's full page data. It did not read the companion post again, which `neurons-as-an-interpretable-basis.md` reviews.

## Summary

**Claim.** The atlas shows what single neurons of a large language model respond to. It "shows 3,000 randomly selected neuron poles from the expert layers of Qwen3.6-35B-A3B". Each comes "with examples of text that cause them to fire".

**Method.**

- **Model and units.** Qwen3.6-35B-A3B. "The model has 40 layers, each with 256 experts", "and each expert has 512 neurons: 5,242,880 neurons in all". Each neuron has a positive and a negative pole, read apart.
- **Two levels of reading.** Every pole has a "low-effort label". "A language model read each neuron's strongest firings in a large text sample, proposed a description, tested it on new text, and refined it." The labels are "written automatically and not checked by hand", and "are best read as hypotheses".
- **The in-depth sample.** "A random sample of 3,000 poles was also studied in depth". The study gives "modes, the effect of switching the neuron off, and controlled experiments by an AI research agent". The viewer draws the sample with a fixed seeded shuffle. It leaves out one whole expert (layer 14, expert 78) and two hand-added neurons, because they are "not part of the random neuron sample".
- **Categories.** Each sampled pole has one of four:

  | Category | The source's definition |
  | --- | --- |
  | Single mode | "Everything this pole fires on fits one specific meaning." |
  | One dominant mode | "This pole has more than one mode, but the main one accounts for at least 90% of the damage when the neuron is switched off." |
  | Multiple modes | "This pole fires on two or more different, unrelated things." |
  | Uninterpretable | "No clear pattern was found in what this pole fires on." |

  A pole with a subcircuit reading takes its category and description from its modes. Otherwise it keeps the category from an earlier reading, which the code calls *islands*.
- **Simulatability.** A simulator predicts the neuron's activations from the description, on held-out text. The score is the share "of its effect on the model's predictions" that the simulation recovers. The viewer measures the effect as KL. A score below zero means that the simulation "changes the model's predictions more than switching the neuron off does".
- **Each pole's page.** It "shows how strongly the pole fires, which mode each firing belongs to". It also shows the change in the model's predictions when the neuron is off. A circuit view "shows which earlier neurons turn this one on", and which later neurons it boosts or suppresses.

**Findings, as the source reports them.** The pages state few numbers of their own:

| Setting | Result |
| --- | --- |
| Labels | "10.5 million low-effort labels", two for each of the 5,242,880 neurons |
| In-depth sample | 3,000 randomly selected poles from the expert layers |
| Layer copies | "Layers 20–31 began training as copies of layers 8–19, so the same expert number in a layer and 12 layers later often has related neurons." |

**From the atlas's data files.** This review counted these from the published files. The pages do not state them. The 3,000 poles come from 2,202 neurons in layers 4, 9, 14, 19, 24, 30, 36 and 39.

| Count over the 3,000-pole sample | Poles | Share |
| --- | --- | --- |
| Single mode | 1,169 | 39.0% |
| One dominant mode | 922 | 30.7% |
| Multiple modes | 892 | 29.7% |
| Uninterpretable, or no category | 17 | 0.6% |
| Single mode by the earlier *islands* reading | 2,043 | 68.1% |
| Scored for simulatability | 334 | 11.1% |

The median simulatability of the 334 scored poles is 0.62, and 5 score below zero.

## Where the claims go beyond the evidence

- **No measure of the labels' accuracy.** The 10.5 million labels are unchecked, and the atlas says so itself. It gives no detection or simulation score for them, so a reader can't tell how often a label is right.
- **The two readings disagree.** Of the 2,035 sampled poles that the islands reading calls single mode and that have a subcircuit reading, only 1,070 stay single mode. Another 273 become multiple modes. The atlas shows the newer reading and doesn't report the disagreement.
- **The category depends on the method.** "One dominant mode" rests on a fixed line, 90% of the KL damage. Single mode and one dominant mode together are 69.7% of the sample, and single mode alone is 39.0%. The companion post makes the same point about its mode counts.
- **Few poles have a score.** Simulatability is scored for 334 of the 3,000 poles. The atlas doesn't say how those 334 were chosen.
- **One model, and the same model family writes and groups.** Every reading is of one MoE model. Claude Opus writes most descriptions, and the companion post says that Claude Opus also groups the modes. No human checks either.
- **No released data or code.** The atlas offers no download, licence or code. Its data files are public only as the viewer's inputs, so their format can change without notice.

The atlas marks its labels as hypotheses and its sample as random, which a reader should credit.

## Use in this repo

- **It can't be a second Neuronpedia baseline.** `docs/analyses/neuronpedia-baseline.md` scores another source's explanations on the registry's own held-out windows. That needs the same units of the same model. The atlas covers only Qwen3.6-35B-A3B. The registry explores Pythia-70m, GPT-2 small, Qwen2.5-0.5B and Qwen2.5-1.5B (`pyproject.toml`, `[tool.openinterpretability] models`). A 35-billion-parameter MoE doesn't fit the registry's machines.
- **Its random sample is a reference share for the paper on clean neurons.** `papers/native-neurons-clean/` sets its 23.9% of random poles that pass review against Cammarata's 90% for Qwen3-32B. That 90% comes from preliminary audits. The atlas gives a share on a random sample with a stated rule: 39.0% single mode, 69.7% with one main mode. The paper's comparison could add it, with the caveat that the rule is not an adversarial review. #13333 holds that change.
- **Its two readings bear on the registry's reliability question.** Two readings of the same pole agree on single mode for about half of the islands' single-mode poles. `papers/verdict-reliability/` measures the agreement between two reviews of one explanation in the registry. The atlas's disagreement is a reminder that a share of "clean" poles moves with the reading method. It changes nothing in the registry.
- **Its simulatability score differs from ours.** The atlas scores the share of a neuron's KL effect that a simulation from the description recovers. The registry's simulation scoring, in the `explanation-simulation-scoring` skill, correlates simulated and real activations. A KL-based score would measure what the description makes the model do, not only where the neuron fires. Gao's reply argues for the same kind of score (`not-already-clean.md`). This review opens no issue for it.
