# Interpretability Team Priorities Update (Lindsey, Anthropic, 2026)

**Citation.** Jack Lindsey, for the Anthropic interpretability team. "Interpretability team priorities update". Transformer Circuits Thread, published 3 December 2026. [Post](https://transformer-circuits.pub/2026/priorities-update/index.html). The post thanks Joshua Batson, Chris Olah, Kelley Rivoire, Sam Zimmerman "and many others on the interpretability team". It links no code and no data, and states no licence. The venue is the Transformer Circuits Thread, an Anthropic web publication without peer review. It is a statement of plans, not a paper, and it reports no experiment of its own. One link has a mismatch: the text cites the system card of "Claude Mythos 5.2", but the link's address names "claude-fable-5-2-mythos-5-2".

**Status.** Used. The post argues for this repo's method: AI agents explain and test native neurons and attention heads (`docs/research-questions.md`, questions 0 and 3). Its Jacobian lens is in `openinterpretability/harness/jlens.py`. The post changes no code here. It does raise a question for the maintainer about the north star, which *Use in this repo* records.

**Read.** On 2026-12-03, for this page's author, a model (Claude Opus 5.5). A `web-fetch` subagent read the page first. We then downloaded the HTML, removed the markup and read all of the post's text in the source's own words. The post is about 1,700 words, with no figures, no footnotes and no section headings. We did not read the pages that it links. They include the interference-weights post, the attention-head post, the natural language autoencoder post and the system card.

## Summary

**Claim.** Anthropic's interpretability team used to aim at a full understanding of models, by decomposing them into interpretable components. Over the past year it has moved to work that can help AI safety now or "in the medium term (6 to 18 months)". It has also moved to research on model cognition "at different levels of abstraction".

**Method.** The post reports no new experiment. It gives seven reasons for the change, and then six research directions.

**Reasons, as the source gives them.**

| Reason | What the post says |
| --- | --- |
| Present-day safety work | Interpretability is needed to understand misaligned behaviour, catch it in training and deployment, and anticipate how training shapes alignment |
| Monitorability | Black-box monitoring may degrade, "because more of the model's thinking takes place internally without being verbalized". It cites Claude Mythos 5.2's system card (§6.6.4.10) and an OpenAI report on GPT-6 Astra |
| Alignment investigations | Incidents such as cyber exploits need "forensic investigation, root-cause analysis", which often hinge on what a model was "thinking" |
| Generalization of alignment training | "alignment training often generalizes poorly", and character interventions often change behaviour "only in narrow contexts" |
| Activation decoding is tractable | Natural language autoencoders (NLAs), the Jacobian lens, the template lens and the oracle lens run in production monitoring. They are "not yet reliable enough to serve as a primary line of defense" |
| Global mechanistic understanding is difficult | Obstacles: "interference weights", "the difficulty of attributing behaviors of interest to specific sampled tokens", and "the multiplicity of mechanisms involved in most behaviors". Also, most behaviours "route through sampling many tokens" |
| Behaviour-specific localization is tractable | With AI research agents, the team has "preliminary success" in localizing some alignment-related behaviours to model components. Behavioural mitigations give "a measurable check on whether our mechanistic understanding is correct" |

**Research directions, as the source gives them.**

- **White-box monitoring.** Detect unverbalized misaligned reasoning, and stress-test the methods with "model organisms of covert misalignment".
- **Root-causing problematic behaviours.** Find the factors in the context or in training that drove a behaviour. Today this uses mostly black-box methods, such as edits to the context and resampling.
- **Mechanistic localization.** Find the components involved in specific behaviours. Here the team mostly studies "the model's native components, such as neurons and attention heads", not sparse autoencoders and transcoders. "with the aid of AI models as interpretability assistants, the benefit of working with the sparsest possible decomposition is significantly reduced". Native components let the team "test hypotheses directly on the original model". And "many neurons in modern models are more interpretable than was previously appreciated".
- **Generalization science.** Understand how training affects behaviour. So far this is mostly "empirical studies of the effects of finetuning".
- **Metamodel development.** Improve models that interpret other models' activations, such as NLAs and the oracle lens, by "hill-climbing" against "a diverse set of evaluations".
- **Basic science of LLM cognition.** Keep work such as the "global workspace", which "has inspired" the Jacobian, template and oracle lenses.

## Where the claims go beyond the evidence

**No evidence is in the post.** The post states its findings as the team's experience: decomposition "has proven difficult", localization is "proving tractable", neurons are "more interpretable than was previously appreciated". It gives no number, no example and no comparison for any of these. A reader must follow the links, which this page did not read.

**Native components are preferred, but not compared.** The post says that AI assistants "significantly" reduce the benefit of the sparsest decomposition. It shows no comparison at equal effort between native units and replacement models.

**A behavioural check is not the same as a correct mechanism.** The post calls a behavioural mitigation "a measurable check" on the mechanism. A mitigation can work through a different route from the one claimed, so it checks sufficiency of the edit, not the explanation. The post doesn't name a random or null control for such checks.

**Monitoring is reliable only in part, and the authors say so.** The authors give credit to their own limit: the white-box methods are "not yet reliable enough to serve as a primary line of defense".

**Closed models.** Every model the post names is closed, so a reader can't repeat any of the team's results.

## Use in this repo

**The repo's method is the one the post now prefers.** The repo audits native neuron poles and attention heads with a proposer agent and an adversarial reviewer agent (`docs/PROTOCOL.md` §1 and §2). Dictionary latents are only the baseline. On GPT-2 small, 37 of 40 random transcoder latents verified, against 20 of 40 positive poles, at equal effort per audit. Counting dead draws, that gap is no longer significant (`papers/native-vs-learned/`). That is the comparison the post does not show, on a far smaller model. The post gives three sources for interpretable neurons. The repo has reviewed two of them: [Neurons as an Interpretable Basis](neurons-as-an-interpretable-basis.md) and [Returning to the Neuron Basis, Part 1](neuron-basis-objections.md). The third is [Language Model Circuits Are Sparse in the Neuron Basis](neuron-basis-circuits.md). The post's link for attention heads has no page here, and #8896 reviews it.

**The post's obstacles apply to question 0, the north star.** Question 0 asks for one number per model: the share of each MLP layer's loss effect that VERIFIED poles keep. On 2026-11-13 that share was 0.60% on GPT-2, 0.42% on Qwen2.5-0.5B and 0.01% on Qwen2.5-1.5B (`docs/analyses/registry-coverage.md`). Each of the post's obstacles bears on it:

- **Interference weights.** The registry explains units one at a time and measures coverage by ablation. Small weights that carry interference are part of what coverage leaves out. The repo has not read the post's interference-weights source. #8895 reviews it.
- **Many mechanisms per behaviour.** The registry already sees this. The VERIFIED copy route of pythia-70m has 32 units, and none of them alone tells a right copy from a wrong one (`docs/analyses/copy-route-separation.md`). The [Hydra effect](hydra-effect.md) is a second form: one layer takes over when another is ablated.
- **Behaviour across sampled tokens.** An answer experiment explains one next token on one prompt (`docs/PROTOCOL.md` §4, *Answer experiments*). It never follows computation through sampling. So the repo has no method for the obstacle that the post calls hardest.

**Behaviour-specific localization is the answer experiment.** `explain` finds the units that carry one answer, and an answer experiment tests the route with necessity, sufficiency and patching gates against random sets of units. So far 9 answer records exist, 6 of them VERIFIED. `papers/coverage-planner/` plans the experiments to explain an answer: a greedy plan reaches the whole answer in 35 to 73 experiments. The repo's gates add what the post doesn't name: a random-set null (`beats_null`, `patching_null`).

**A mitigation is a check the repo already plans.** The campaign of #5220 edits weights where an explanation points, and tests whether the edits generalise. The post's "measurable check" is that same idea. This page adds no issue for it. The post's example of broad generalization, emergent misalignment, has no page here, and #8898 reviews it.

**The lenses.** The repo uses the Jacobian lens for a pole's output (`openinterpretability/harness/jlens.py`, [Verbalizable Representations Form a Global Workspace](verbalizable-global-workspace.md)). The template and oracle lenses are appendices of the same paper, which our page did not read. Natural language autoencoders have no page. #8897 reviews the two lenses, and #8894 reviews NLAs.

**Monitorability is out of the repo's scope, but has a review queued.** The repo studies small open models, not chain-of-thought monitoring. The literature issue #8853 reviews a monitorability paper.

**A question for the maintainer.** The post says that the largest interpretability team found a global decomposition difficult, and moved to behaviour-specific work. Question 0 keeps total interpretability, one coverage number per model, as the north star. The post gives no evidence that this goal fails on small models, so it does not by itself argue for a change. But it is a reason to ask whether the answer experiments, per behaviour, should weigh more beside global coverage. That choice is the maintainer's. This page records it and does not change the plan.
