# CS 221M: Mechanistic Interpretability

**Citation.** Thomas Icard (instructor, Stanford University), with the contributors Atticus Geiger, Amir Zur, Jing Huang, Junyi Tao, Taka Yamakoshi and Rhea Kapur. The course manager is Siri Vatsavaya. "CS 221M: Mechanistic Interpretability", Stanford University, spring 2026. The lectures ran from 30 March to 29 April 2026, and guest lectures and projects followed. [Course site](https://cs221m.github.io/), with slides and notebooks for each lecture. [Source repository](https://github.com/rkapur102/cs221m-course), read at commit `7411dc5` of 17 December 2026. The notebooks use the [`causalab`](https://github.com/goodfire-ai/causalab) library. The site says that Goodfire sponsors the course.

**Mismatch.** The repository and the syllabus link to `cs221m.stanford.edu`, and the site is at `cs221m.github.io`. The slides of lecture 6 call themselves "Week 3, Lecture 5", and those of lecture 7 "Week 4, Lecture 8". This page uses the site's numbers. The repository has no licence file, and we found no licence statement. So this page links to the slides, and copies no code or figure.

**Status.** Planned. #3229 would use the course's rules for choosing prompt pairs and its reference scores. #15122 uses its third criterion for corrupted prompts.

**Read.** On 2026-12-20 this page's author, a model (Claude Opus 5.5), read a clone of the repository. It read the text of the slides of lectures 3 to 7 and 9, extracted from the PDFs. The text of lecture 3 stops in its section on integrated gradients. It read the prose and the stored text outputs of the notebooks of lectures 6 to 10, and part of the notebook of lecture 4. It did not read lectures 1 and 2, the notebook of lecture 3, or the extra notebooks. It did not run any notebook. The figures, heatmaps and animations were not seen, so no value here comes from a plot. It did not read the assigned papers for this page.

## Summary

**Claim.** The course teaches interpretability as causal analysis. An explanation is a causal model, an algorithm with named variables. It is right about a network to the degree that interventions on the network match interventions on the algorithm.

**Method.** The lectures go from observation to intervention, and then to abstraction.

- **Observation (lectures 3 and 4).** Minimal pairs and input attribution come first, then probes. Lecture 4 warns that "probes are likely to pick up on correlations instead of causal directions!"
- **Steering and erasure (lecture 6).** Zeroing a unit does "much more than erasing information". The course prefers an *interchange intervention*: run the network on a base input, and set some units to their values on a source input.
- **Mediation (lecture 7).** The change in the logit difference under an interchange is the indirect effect through those units.
- **Abstraction (lecture 8).** An alignment maps each variable of the algorithm to a set of units. *Interchange intervention accuracy* (IIA) is the share of base and source pairs where the network and the algorithm give the same output after matching interventions.
- **Choice of pairs (lecture 9).** A pair tests a variable V against a rival W. It must meet three criteria:
  1. V has different values in the base and the source.
  2. An interchange on V changes the algorithm's output.
  3. That output differs from the output of an interchange on W.
- **Search (lecture 10).** Distributed alignment search (DAS) learns a rotation, so a variable can be a subspace and not a set of neurons. The RAVEL scores are *Cause*, where the target attribute changes, and *Isolate*, where the other attributes stay.

**Findings, as the source reports them.** These are teaching examples, and most are small.

| Setting | Result |
| --- | --- |
| Toy network for max(x, y), zeroed neurons (lecture 6) | The output becomes 0, stays the same, or becomes the sum or the minimum, by which neurons are zeroed |
| Same network, interchange with base (1, 3) and source (7, 2) (lecture 6) | Swapping the last two neurons gives 2. The notebook reads them as the content, and the first two as the comparison. |
| Handmade network for hierarchical equality, right alignment (lecture 8) | IIA 1.000 for both variables |
| Same network, one neuron swapped in the alignment (lecture 8) | IIA 0.850 and 0.826 |
| Hierarchical equality, pairs that separate the two variables (lecture 9) | 43.8% of random pairs, 45.3% of pairs that meet criteria 1 and 2, 100% of pairs that meet all three |
| Multiple choice, position against letter: pairs that separate them (lecture 9) | 93.8% with criteria 1 and 2, 100% with all three |
| Entity binding in GPT-2: pairs left after dropping prompts the model gets wrong (lecture 9) | 13 of 64, 24 of 64, and 20 of 128 random pairs |
| Trained network for hierarchical equality, DAS (lecture 10) | Test IIA 0.9994, with 8 of 16 dimensions for each variable |

Lecture 7 gives one more example, on "Eiffel Tower is in the country of". It patches two sources, one at layers 24 to 27 and one at layers 0 to 5. The model answers "Tokyo", which is the answer to neither source.

## Where the claims go beyond the evidence

- **Single prompt pairs.** The mediation examples of lecture 7 use one pair each. The slides state part of this limit. The method needs suitable minimal pairs, and it shows "Only a sufficiency condition".
- **No reference for IIA on a trained network.** Lecture 8 shows that a wrong alignment scores 0.85, which is why a score needs one. Lecture 10 then reports a DAS score with no random rotation or wrong variable beside it.
- **A large subspace.** DAS uses half of the network's dimensions for each variable. The notebook says that this is large.
- **Few pairs survive.** The entity-binding heatmaps rest on 13 to 24 pairs. The notebook's printed outputs give no interval and no seeds for them.
- **Lecture 9 argues for its criteria and does not test them.** It shows that the pairs separate the variables in the algorithm. We found no printed count of wrong conclusions from pairs that fail criterion 3.
- **A read-only notebook.** The RAVEL part of lecture 10 says its figures come from "training scripts that are not yet public". Its "definitive evidence of disentanglement" can't be checked yet.
- **Text and code disagree.** The multiple-choice text of lecture 9 describes four options, A to D. Its prompts have two options with random letters.

## Use in this repo

- **Our patching follows the course's main choice.** `causal_metrics` patches between minimal pairs (`harness/patching/causal.py`), and answer experiments patch a route from corrupted prompts (`openinterpretability/answer_review.py`). Both are interchange interventions.
- **Our neuron scores avoid ablation, and our answer scores do not.** Both neuron scores are interchanges, ranked against units that change as much (`harness/patching/causal.py`). Answer experiments set units to their corpus mean. Lecture 6 argues against zero, and we think its argument reaches the mean too: any fixed value assumes something about the units. The random sets of an answer experiment get the same ablation, which limits the risk but does not remove it.
- **The corrupted prompts of answers lacked criterion 3.** The reviewer had to change the sources "so that the answer should change". That is close to criteria 1 and 2. Nothing asked for a prompt that separates the claimed route from a rival. Since #15122, the reviewer names a rival and writes such a prompt.
- **The " ball" record shows the gap.** The route of Qwen2.5-0.5B is claimed to copy the noun after " red", from "Mary has a red ball and John has a blue kite. Mary has a red". Its four corrupted prompts only change " ball" to another noun. A route that copies the first noun predicts the same answers. The claim itself says that "the first-listed object dominates". "Mary has a blue ball and John has a red kite. Mary has a red" would separate the two. #15122 measured it: the model answers " ball" there, so the prompt does not rule out the first noun ([`separating-rivals.md`](../analyses/separating-rivals.md)).
- **This does not overturn the record.** Its behavioural probes do reorder the objects, and the claim describes the weak binding. Only the patching leaves the rival open.
- **Hard negatives already do part of this.** The `interpretability-illusions-review` checklist asks for the trigger token in other senses, and for probes that beat trivial baselines. Those are rivals fixed in advance. It does not ask the reviewer to name the strongest rival of this one hypothesis. Criterion 3 adds that step: write down what each reading predicts, and drop a probe on which they agree.
- **Our condition control is close to *Isolate*.** `papers/patching-condition-null` patches a route from prompts where the answer is kept, and finds at most 0.41 of the corrupted change. #14921 goes on with it. *Isolate* asks whether another attribute stays, and criterion 3 asks whether a rival explains the change. A route can pass one and fail the other.
- **The plan of #3229 gains four rules.** It compares a pole with a one-dimensional DAS direction.
  1. Name a rival variable, and use only pairs that meet all three criteria.
  2. Report the IIA of a wrong variable and of a random direction beside each score, because 0.85 can be a wrong alignment.
  3. Report an *Isolate* score too.
  4. Keep only the prompts that the model gets right, and report how many are left.

  The issue stays small. The newer theory in #6788 can change what a good score means, so read that paper first.
- **The steering skill needs no change from this course.** `neuron-steering-tests` clamps a pole at 1, 2 and 4 times its maximum, with the prediction written first. The steering example of lecture 4 has no random direction beside it, in the text that we read. So the course gives no control to copy.
- **Readings with their own issues.** DAS (#15115), RAVEL (#15116), MIB (#15117), the theory of causal abstraction (#15118), lookbacks (#15119), mixing mechanisms (#15120) and the survey of mediators (#15121). Other readings on the list have pages already, such as [`ioi-circuit.md`](ioi-circuit.md), [`reft-representation-finetuning.md`](reft-representation-finetuning.md) and [`axbench.md`](axbench.md). We opened no issue for Vig et al. (2020) and Geiger et al. (2021), because the survey and the theory paper cover their methods. Nor did we for Boundless DAS, which scales up DAS.
- **A question for the maintainer.** Should an answer claim name a rival route, and must the patching separate the two before a verdict of VERIFIED? That changes the rule for answers, so it needs an `ANSWER_PROTOCOL_VERSION` bump. #15122 only records the number.
