# Theta: A Foundation Model of Neural Networks

**Citation.** Boris Knyazev, Urban Lutz, Damian Falk and David Jin (equal contribution). Also Aron Asefaw, Léo Meynent, Moritz Grävinghoff, Tobias Ettling, Konstantinos Tzevelekakis, Rico Städeli and Damian Borth. Affiliations: Weight Space Labs and the University of St. Gallen. "Theta: A Foundation Model of Neural Networks". [Weight Space Labs blog](https://weightspacelabs.ai/theta/), 8 December 2026. The page's own heading is "Introducing Theta. The first foundation model of neural networks". Venue: a company blog. We found no separate paper.

- **Code and weights.** The code is at [github.com/weightspacelabs/theta](https://github.com/weightspacelabs/theta) (MIT). The [200M, 1B and 3B checkpoints](https://huggingface.co/collections/weightspacelabs/theta) are on Hugging Face, with a table of embeddings of the 50,000 training models.
- **Funding and tools.** SPRIND funds the company through its Next Frontier AI Challenge. Lyceum, DCAI and Nebius gave compute. Claude Opus 5.5, run in Claude Code, is the agent in the comparison with weight-space programming.

**Status.** Not applicable. Theta reads and writes whole networks, and the post analyses no single neuron. Its one language model loses much of its function in the round trip. The post repairs no network, so it gives #5220 no method to use today.

**Read.** On 2026-12-09, by this page's author, a model (Claude Opus 5.5). A `web-fetch` subagent read the post, the README, the collection page and the 3B model card. The author then read the text of the post's HTML in full, and checked the numbers on this page against it or against the README.

- **Chart data.** The page builds some charts and paragraphs from two data files, `blog_data.js` and `population_data.js`. A plain fetch of the page does not show those numbers. We took them from the files, and the table below marks them "chart data".
- **Code.** We read `src/theta/tokenizer.py` at commit `4c77ccf`. We ran nothing.
- **Not seen.** We did not look at the figures as images. We did not read the notebooks, the 200M and 1B cards, the evaluation networks or the cited papers.

## Summary

**Claim.** One autoencoder, trained on the weights of 50,000 public models, gives a latent space for neural networks in general. The authors say that this space places related models together, and decodes back to working networks. They also say that gradient descent in it trains a network in fewer steps.

**Method.**

- **Data.** The pool is 3.2 million Hugging Face models, as of 11 November 2026. Of these, 934,000 have safetensors weights and a parameter count. A quality score keeps the top 50,000: 20,000 text, 15,000 vision, 5,000 vision-language and 10,000 other models. The median has 282M parameters, and the limit is about 3B.
- **Tokens.** Theta cuts each weight matrix row by row into tokens of 256 weights. The post calls this "neuron by neuron". Each token carries its row and column, and a text embedding of the tensor's name and shape.
- **Model.** A transformer encoder maps each token of 256 weights to 128 latent numbers, and a decoder maps them back. Both attend over windows of 2,048 tokens, or 524,000 weights. The three sizes have about 200M, 1B and 3B parameters.
- **Training.** The loss is the squared weight error, standardised per batch, plus a KL term. Each size trains for 80,000 steps, about one pass over the data. No term measures what the decoded network does.
- **Symmetry.** A hidden layer's neurons can change order without a change in function. Theta has no built-in treatment of this, and the authors let it "learn the symmetries implicitly".
- **Refinement.** Adam moves the latents of one network until the decoded weights are closer to the original weights. The default is 10 steps. This needs the original network, but no data.
- **Latent optimisation.** Adam trains a new network on its task loss, but moves the latents and not the weights. The network starts from its usual random initialisation.
- **Baselines.** Adam on the weights, and NiNo, a learned method that predicts later weights from a training run. Also a frozen random linear map in place of the decoder, the mean of the raw weight tokens, and one LLM agent that writes weights.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Six vision networks, mean top-1 accuracy, originals 77.7% | Decoded: 37.9% (200M), 47.7% (1B), 55.0% (3B). After 10 refinement steps: 44.6%, 55.1%, 65.3% |
| Three CIFAR networks that are not in the training set, Theta-3B, after 10 steps | 84.4% (original 86.3%), 65.4% (69.6%) and 81.8% (85.1%) |
| Three ImageNet networks, Theta-3B, after 10 steps | ResNet-18 62.4% (original 69.7%), ResNet-50 67.4% (76.3%), ViT-S 30.6% (79.4%) |
| ImageNet ViT-S, Theta-3B, decoded with no refinement | 0.8% |
| GPT-2-style model (6 layers, width 128, 7.75M parameters), next-token loss on LM1B, original 4.75, uniform guess 10.8 | Decoded: 7.69 (200M), 7.55 (1B), 6.49 (3B). After 10 steps: 6.28, 6.21, 5.75 |
| Same model, Theta-3B, after 200 refinement steps (chart data) | 5.19 |
| Weight R² over the 50,000 training models, Theta-3B | Median 0.87, and 80% of models between 0.68 and 0.95. 682 models are below zero |
| Nearest neighbour has the same domain, chance about 40% (chart data) | Theta-3B 94.3%, raw weight tokens 89.5% |
| Nearest neighbour has the same model family, chance below 1% (chart data) | Theta-3B 90.9%, raw weight tokens 86.0% |
| Steps to 66% test accuracy, CIFAR-10 CNN with 14,666 weights, median of 10 seeds | Adam at the published rate 7,934, Adam at a tuned rate 5,804, NiNo 3,542. Theta-200M 3,534, or 2,822 with an added norm constraint. Theta-1B 5,037, Theta-3B 3,766 |
| Same, random linear map in place of the decoder (chart data) | 5,656 |
| Steps on a tiny ViT, median of 10 seeds | Tuned Adam 3,060, Theta-200M 2,860, Theta-1B 3,150, Theta-3B 2,540 |
| Steps on a Higgs MLP, median of 10 seeds | Tuned Adam 1,730, Theta-200M 1,780, Theta-1B 1,430, Theta-3B 1,400 |
| Speedup in steps, geometric mean of the three tasks, no norm constraint | 1.33× (200M), 1.23× (1B), 1.46× (3B) |
| Cost of one latent step against one Adam step | 4–6× (200M), 10–15× (1B), about 40× (3B) |
| The same CNN, written by an LLM agent with no gradients, one session | 31.8% test accuracy, about 38,500 generated tokens |

## Where the claims go beyond the evidence

- **"Networks it never saw" has the wrong example.** The opening summary says that Theta "reconstructs networks it never saw", and gives the ImageNet ResNet-50 as the example. Section 5.2 says that the ImageNet networks "may well be in the training collection". The three CIFAR networks are the unseen ones.
- **No one checked membership.** The authors argue that one pass over the data leaves no room to memorise a model. They compare no seen network with a similar unseen one. The seen and unseen networks here differ in dataset, so the table can't settle it. The released embeddings give each model a row number and no name, so a reader can't check from them either.
- **A close match of weights is not a match of function.** The median R² is 0.87, but the decoded ImageNet ViT-S scores 0.8%. Networks with BatchNorm also need new statistics from unlabelled images. The post says that without them accuracy "collapses to chance, even when the weights themselves are reconstructed closely". To their credit, the authors say this plainly.
- **The language result is weak and small.** "Theta generalizes to other domains, too" rests on one 7.75M-parameter model that the authors trained. After 10 steps with Theta-3B, its loss is still 1.00 above the original. The original itself is weak, at 4.75. The post decodes no public language model and tests what it does, although text models are the largest group in training.
- **The headline speedup uses a slower baseline.** 2.8× is for the smallest Theta, on one CNN, with a constraint that no other task uses. It compares with Adam at a published learning rate. Against the tuned Adam in the same section, it is 2.1× (5,804 to 2,822). With tuned Adam on all three tasks, we compute geometric means of 1.20×, 1.11× and 1.32×, not 1.33×, 1.23× and 1.46×.
- **Fewer steps, but more compute.** The post says "Steps, not time". Its own notes put the CNN at about 2 × 10¹⁴ FLOPs through Theta-200M, and about 2 × 10¹³ with Adam on the weights. So the faster run costs about ten times more. The phrase "hundreds of times less compute" compares Theta only with the LLM agent.
- **The comparison with weight-space programming is not like for like.** The agent used no gradients, 5,000 practice images and one session. Latent optimisation used gradients on the training set, and 10 seeds. The FLOPs for the agent assume about 10¹² active parameters, and the authors call this an assumption. Plain Adam also beats the agent, so the gap measures gradients and not Theta.
- **Raw weights already do most of the grouping.** The opening panel gives 94% for the nearest neighbour, with no baseline. The mean of the raw weight tokens gives 89.5%. The authors explain why in the text: fine-tunes of one base model sit together in any space. They don't remove such families from the test.
- **No intervals.** Reconstruction is a single run on six networks. The steps are medians of 10 seeds with no spread. On the ViT and Higgs tasks, the gaps between methods are a few hundred steps.
- **Generation is not shown.** The summary says that sampling "may make training of neural networks practically obsolete". The post samples no network from the prior.

The random-decoder baseline is good practice. It is level with tuned Adam on the CNN and slower on the other two tasks, so the trained decoder does add something.

## Use in this repo

- **It says nothing about single neurons.** The post names no neuron, probe or explanation of a unit. Its embedding is one mean over all the tokens of a model. The registry's question is what one pole does, and a mean over tokens removes that.
- **Its tokens are not always neurons.** This is our reading of the code, not a claim of the post. The tokeniser takes the first dimension of each tensor as the row, and never transposes.
  - In Pythia and Qwen2.5, a row of the MLP's input matrix is one neuron's input weights, as the post says.
  - Hugging Face's GPT-2 stores its `Conv1D` weights as inputs by outputs (`openinterpretability/harness/hooks.py` handles this). There, a row of the MLP's input matrix is one residual dimension across many neurons.
  - In Pythia and Qwen2.5, a row of the MLP's output matrix is also one residual dimension. So no token holds one neuron's output weights.
  - Anyone who reads a latent as a neuron must check the layout first.
- **What weights alone can tell us.** Theta reads weights with no text and no forward pass of the network. The repo's evidence limits what that can give for a unit:
  - Only 147 of 826 VERIFIED explanations are token-set rules, 17.8% (15.3–20.6%). That is the ceiling for a weight-only check ([`token-set-ceiling`](../../papers/token-set-ceiling/README.md), #5144).
  - The weight-kurtosis signals suggested by ROTATE (#3446) don't predict VERIFIED. The AUCs are 0.51 (0.45–0.57) and 0.54 (0.48–0.60) on 518 test poles ([`weight-kurtosis.md`](../analyses/weight-kurtosis.md)).
  - Theta adds a learned summary of the weights, but the post does not test it on any property of a unit.
- **Its round trip supports our use of behaviour as the test.** A decoded network can match its weights well and fail at its task. The keep tests run each explanation's own test prompts on the changed model, and do not score the weight change. A random change of the same size as instruction tuning shows why. On Qwen2.5-0.5B it breaks as many explanations, and on Qwen2.5-1.5B far fewer ([`random-change-keep`](../../papers/random-change-keep/README.md)). So the size of a change alone does not say what breaks.
- **It does not help a targeted repair today (#5220).** The post says that one can "potentially edit" networks in the latent space, and shows no edit. The repair that it describes, of a car-driving policy, is from the weight-space programming work that it cites. A repair must also leave the rest of the model alone. Theta's round trip changes every weight, and costs the small language model 1.00 in loss after refinement. The form w = w₀ + dec(z) − dec(z₀) avoids that cost, because it starts exactly at the original. But one latent step moves a whole window of up to 524,000 weights, and the post measures no side effects.
- **Beside the other pages on written weights.** [`hypernetworks.md`](hypernetworks.md) and [`text-to-lora.md`](text-to-lora.md) train a network to write weights for a task. Theta trains only to copy weights, and uses the decoder for tasks later. In [`rikiyat-weight-space-programming.md`](rikiyat-weight-space-programming.md), an LLM reads and edits weights, and needs activations for the harder diagnosis. None of these pages gives a weight-only check of an explanation.
- **No follow-up issue.** We considered a keep test on a model that Theta has decoded. The probable result is that most explanations break, because the language model itself breaks. That would measure Theta and not our explanations. A later version that decodes a public language model with little loss would change this view.
