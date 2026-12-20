# Neuron papers: the gallery of *Neural Networks Are Already Clean*

**Citation.** Goodfire. "Neuron papers". A web gallery at [already-clean.goodfire.com/neuron-scientist/papers/](https://already-clean.goodfire.com/neuron-scientist/papers/), which comes with Nick Cammarata's essay *Neural Networks Are Already Clean* (15 October 2026). The essay embeds a copy of the gallery as its figure "Neuron papers". The gallery page shows no byline. Its data file was built on 14 October 2026, and each paper has its own date, from 2 September to 14 October 2026. It is a company resource, with no venue and no peer review. The pages give no licence, no bulk download and no code. The pages name the models that wrote each paper: Claude Opus 5.5 and Claude Sonnet 5.5. Secondary coverage gives 1,500 neurons. The essay and the gallery give 1,000. The essay also names 500 papers on GPT-2 XL, which are not in the gallery.

**Status.** Planned. #13333 adds Goodfire's shares to `papers/native-neurons-clean/`, and the gallery's blind test is a second reference for it. The gallery covers Qwen3-32B and Qwen3.6-35B-A3B, which the registry doesn't audit. So its descriptions can't serve as a baseline on the registry's units.

**Read.** On 2026-12-16, a model (Claude) read the gallery through a subagent, with `curl`. Nothing came back as a summary. It has the essay's Markdown version and the gallery's HTML and scripts in the source's own text. It also has both gallery data files and the full data of two papers. The review counted the papers and scores from the data files itself. It did not see the rendered figures, the PDF, the other 998 papers or the data of the essay's 200-neuron test. Some paper pages returned 403.

## Summary

**Claim.** The essay says: "Here are 1000 neuron papers, detailed investigations into individual neurons, chosen randomly." The gallery's lede says: "One paper per neuron, each written and tested by the same pipeline". A judge scores each paper "for how interesting and how clean it is".

**Method.**

- **Models and units.** 500 papers are about neurons of Qwen3-32B, a dense model. 500 are about routed-expert neurons of Qwen3.6-35B-A3B, an MoE model. Each paper is about one whole neuron, and discusses both of its poles.
- **The pipeline.** Each paper names its sources. "Exemplars and quantiles: 100M-token reasoning-mix harvest". "Search texts: written by Claude Opus 5.5 and Claude Sonnet 5.5 per region, scored on the live model". "Explanation, tests, and criticism: Claude Opus 5.5 rounds over this store." A paper's data also has rival explanations, blind tests, ablation against random neurons and circuit edges. The Qwen3-32B edges come from "Curt Tigges' Qwen3-32B atlas", not from the public Neuron Atlas.
- **The judge.** A judge gives each paper two scores from 1 to 10: interesting and clean. Each paper's review also puts the neuron in one group: one idea, one idea branching, one idea plus residual, two related jobs, mixture or unresolved. The review box says: "Written by Claude Opus 5.5 from this paper's evidence, with the rubric used for every paper in the gallery." It adds: "The scores are its judgment, not measurements."
- **The rubric's scope.** "Each pole is judged on its own strong firings (within about half of that pole's maximum)." "SwiGLU double negatives and closed-gate leaks are set aside. The overall group is the messier of the two poles."
- **The essay's blind test.** The essay took "200 random neurons from our gallery". For each, an agent read only the explanation. It wrote "five new examples that should drive it and five near misses that shouldn't". It did this "before we measured any of them". The figure's caption gives the line: "a strong response is 30% or more" of the neuron's strongest example in the corpus.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Gallery | 1,000 papers, from Qwen3-32B and Qwen3.6-35B-A3B |
| Blind test, 183 of 200 random gallery neurons whose explanations describe the positive side | New examples fired strongly 76% of the time, near misses 11% |
| Same test, per neuron | "The explanation won for 164, tied for 15 and lost for 4." |
| GPT-2 XL, 500 papers "with almost no iteration" (not in the gallery) | "Now about 70% look like roughly one thing". "Pristine" ones are about 5%. |

**From the gallery's data files.** This review counted these from the published files. The pages don't state them.

| Count | Qwen3-32B | Qwen3.6-35B-A3B |
| --- | --- | --- |
| Papers | 500 | 500 |
| Layers with a paper | 64 of 64 | 40 of 40 |
| Mean judge score, interesting | 6.48 | 5.07 |
| Mean judge score, clean | 6.58 | 6.31 |
| Clean score 6 or more | 408 (81.6%) | 398 (79.6%) |
| Clean score 8 or more | 161 (32.2%) | 139 (27.8%) |

All 1,000 papers have the status "tested". None of the 500 Qwen3.6 neurons is in the Neuron Atlas's data (`goodfire-neuron-atlas.md`).

## Where the claims go beyond the evidence

- **The essay's 1,000 are not all random.** The essay's copy of the gallery replaces 30 papers of the original gallery with 30 older "notes" papers. 8 of those 30 are on a list that the viewer's code calls "Nick's favourites". The other 970 papers are the same in both copies. So up to 3% of the essay's sample is hand-picked.
- **The same model family describes, tests and judges.** Claude Opus 5.5 writes each explanation, its tests and its criticism, and also judges the paper. The blind test's agent isn't named. No human checks a paper, and no second model family judges one.
- **The clean score is an opinion.** The gallery says so itself: the scores are "judgment, not measurements". The page gives no agreement between two judges, and no score for a random or shuffled explanation.
- **The blind test has no stated null.** A near miss that fires 11% of the time is a baseline of a kind. But "won" is not defined, and the test gives no interval. The examples are written to support the explanation, not to break it.
- **The rubric leaves out weak firings.** It reads each pole only above about half of its maximum, and it sets aside the SwiGLU double-negative regime. The companion paper finds a third of all firings in that regime (`neurons-as-an-interpretable-basis.md`).
- **The count in the secondary coverage is wrong.** The gallery has 1,000 papers, not 1,500.

The essay marks the gallery's clean score as a judgment, and states the blind test before it gives a number, which a reader should credit.

## Use in this repo

- **It can't be a baseline on our units.** `docs/analyses/neuronpedia-baseline.md` scores another source's explanations on the registry's own held-out windows. That needs the same units of the same model. The gallery covers Qwen3-32B and Qwen3.6-35B-A3B. The registry explores Pythia-70m, GPT-2 small, Qwen2.5-0.5B and Qwen2.5-1.5B (`pyproject.toml`, `[tool.openinterpretability] models`).
- **Its blind test is the nearest thing to our review.** Our reviewer also reads only the explanation and writes prompts before any measurement. Its line is close to the gallery's: active at 25% of the scan maximum (`docs/PROTOCOL.md` §1), against the gallery's 30%. Three things differ. Our reviewer writes 10 to 30 prompts to break the claim, not 5 to support it. A different model family reviews. And fixed gates decide the verdict.
- **The numbers differ by the explainer, not only by the review.** The explanation won for 164 of 183 neurons in the blind test, about 90%. `papers/native-neurons-clean/` finds 23.9% of random poles pass review on the first reading. But Claude Opus 5.5, the gallery's explainer, passed 73.3% (66 of 90) of Qwen2.5-0.5B's poles. So the paper's comparison with Cammarata should name the explaining model. #13333 holds the change to that paper, and a comment there adds the blind test.
- **The judge's clean score does not count what our review counts.** About 80% of gallery neurons have a clean score of 6 or more. The score rates how clean a reading is, from strong firings only. Our review tests whether an explanation predicts activity on held-out prompts. So the two shares are not one measure. This review opens no issue for the clean score.
