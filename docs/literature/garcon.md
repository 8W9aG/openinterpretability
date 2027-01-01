# Garçon

**Citation.** Nelson Elhage (core contributor), Neel Nanda, Catherine Olsson, Tom Henighan. Also Nicholas Joseph, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Nova DasSarma, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Andy Jones. Also Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish and Chris Olah. All are at Anthropic. "Garçon". Web page, 22 December 2021. It came out with [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html). Preprint, no venue given. Link: [transformer-circuits.pub/2021/garcon](https://transformer-circuits.pub/2021/garcon/index.html). The page has no licence and no citation block. A video covers the same content. The code is not released.

**Status.** Planned in part. The model worker (#8210) already applies the main idea, a persistent server that keeps models loaded. Issue #8492 holds the one design point that it leaves out, a registry of named hook points.

**Read.** On 2026-12-03 a `web-fetch` subagent (a model) read the whole page for this page's author. It returned only short quotes and paraphrase, because of a limit on quoting. The quotes below are verbatim. Everything else is the subagent's paraphrase. The subagent could not see figures, and this page uses none.

## Summary

**Claim.** Garçon is Anthropic's internal tool for interpretability work. A long-running server holds a model, and researchers in notebooks connect to it. Any model that Anthropic trains is then available at once, including models too big for one GPU.

**Method.**

- **Server.** `python -m garcon.launch --snapshot PATH-TO-MODEL --name my-garcon` starts it. `garcon.connect("my-garcon")` reconnects. `garcon.launch_and_connect('path-to-model')` starts one from a notebook, and that one shuts down after an hour idle.
- **Probe points.** A model exposes named points, such as `layers.4.mlp.post_activation` and `layers.{layer}.mlp.pre_activation`. The set "may vary with model architecture and size". A probe function gets a save context and the tensor, and may return a replacement, like a PyTorch hook. This covers reading, ablation (`tensor[:, :, unit] = 0`), backward passes and reading parameters (`get_parameter('layers.4.mlp.up_proj')`).
- **Server-side state.** A hook can keep state across calls, so a reduction runs where the model runs. The page's example is the top 10 activations of each MLP neuron over millions of examples.
- **Multi-GPU.** One process per GPU. Rank 0 takes the socket requests. Code travels by cloudpickle.
- **Opt-in probes.** Probes capture data only when asked, because capturing all of it is too much.

**Findings, as the source reports them.** The page has no experiments. It gives these facts only:

| Setting | Statement |
| --- | --- |
| Size | "around 1,000 lines of code" |
| Idle server from a notebook | shuts down after 1h of inactivity |
| Data per experiment | "tens of gigabytes" |
| Neuron analysis | top 10 activations per MLP neuron, over millions of examples |

## Where the claims go beyond the evidence

- **No measurements.** The page gives no latency, memory or throughput figure. The claim that server-side reduction is much faster than returning all activations is an argument, not a result.
- **No code.** The authors say the code depends on their own model code and infrastructure. Nobody outside can check the design.
- **Threat model absent.** Cloudpickle sends arbitrary Python to the server. That is fine inside one team, and the page doesn't discuss it.
- **A workflow claim.** The main value is that every new model is ready for study with no hand-off. That is a statement about one organisation.

## Use in this repo

- **The worker has the central idea.** `openinterpretability/model_worker.py` keeps models loaded across `audit`, `verify`, `review`, `score` and `activations`, and stops after 60 minutes idle, as Garçon's notebook server does after one hour. Differences: our worker runs each request in its own process and takes a command line, not Python code. It listens on a Unix socket for the user alone (#8318). Garçon sends code with cloudpickle. Our design is safer for agents. Garçon's is more flexible. We don't plan to copy cloudpickle.
- **The scan already reduces where the model runs.** `harness/scanning/scan.py` keeps a top-example structure while the model runs and doesn't return every activation. So Garçon's top-k-per-neuron reduction is what our scan does. Our reading: its design gives no cheaper scan. The cost left is the forward pass over the corpus.
- **Named probe points could help new architectures.** `NeuronHookRunner` (`harness/hooks.py`) finds the MLP down-projection input per architecture with path lookups. A registry of named points, as Garçon has, would give attention heads the same footing. This bears on the `attention-head-audit` skill. Issue #8492 records it.
- **Splitting a larger model across machines.** Garçon's lockstep design needs a fast link between GPUs. The CUDA machine and the Mac have none. Our reading: it is out of reach. `harness/runtime/memory.py` already streams layers from disk for models that don't fit.
- **No question for the maintainer.**
