# Running experiments

The README's [Run an experiment](../README.md#run-an-experiment) is the shortest path to a first experiment. This page has the details. It covers which LLMs can propose and review, the scan corpus and caches, and running many experiments at once. It also covers the other unit types and how to contribute a result. How verdicts are decided is in [PROTOCOL.md](PROTOCOL.md).

## What you need

| Tool | What it is for | Needed |
| --- | --- | --- |
| [Git](https://git-scm.com/) and a GitHub account | Fork the repo, and push your experiment as a pull request | Always |
| [Python](https://www.python.org/) 3.11+ | Runs `open-interpretability` and the model | Always |
| [uv](https://docs.astral.sh/uv/) | Installs the dependencies into `.venv` and runs the commands (`uv run …`) | Always |
| [GitHub CLI](https://cli.github.com/) (`gh`) | Opens the draft PR that claims a neuron. The planner also reads open PRs with it, to skip neurons that others have claimed | To contribute. Without it, the planner can't see claims, and you open the PR on github.com |
| [Claude Code](https://claude.com/claude-code) | Drives the experiment, and its subagents answer as proposer, reviewer and judge | To run the loop, or to run the steps yourself with no API keys |
| An LLM API key (any [LiteLLM](https://docs.litellm.ai/) provider) | Proposer and reviewer through an API instead of Claude Code | Only to run it through an API |

No step needs Node.js. Claude Code's native installer doesn't need it either, only its npm install does. [Vale](https://vale.sh) is needed only for `make lint` and `make vale` when you change code.

To use a free GPU instead, see [colab.md](colab.md). A laptop CPU is enough. The default models are small: Qwen2.5-0.5B is about 1 GB, downloaded on first use. An 8 GB machine runs GPT-2 and Qwen2.5-0.5B, and Qwen2.5-1.5B needs 16 GB ([Memory](#memory)). The first scan also downloads about 1.5 GB of labelling models. A scan takes about 10–15 minutes on CPU.

## Choosing the LLMs

Any LLM can write the proposals and reviews. `--agent-model` takes either:

- a [LiteLLM](https://docs.litellm.ai/) model string, with that provider's API key set, e.g. `export ANTHROPIC_API_KEY=...` for `anthropic/claude-opus-5-5` (the default).
- `external/<name>` (e.g. `external/claude-opus-5-5`), which needs no keys. The command writes `exchange/<Agent>.prompt.md`, including the JSON schema of the answer, and waits for `exchange/<Agent>.response.json`. A coding agent, a chat window or a person can write the answer. Name the model that actually answered, because that name is recorded.
- answer files, which need no keys and no waiting process. `audit --evidence-out` and `review --emit-prompt` write the prompt and exit. `audit --evidence … --hypothesis …` and `review --probes …` take the answer as JSON. In Claude Code, the `neuron-proposer` and `neuron-reviewer` subagents (`.claude/agents/`) write those answers:

  ```bash
  uv run open-interpretability audit --model Qwen/Qwen2.5-0.5B --random --corpus corpus.jsonl --evidence-out exchange/ev.json
  # neuron-proposer answers exchange/ev.prompt.md -> exchange/ev.hypothesis.json
  uv run open-interpretability audit --evidence exchange/ev.json --hypothesis exchange/ev.hypothesis.json \
    --agent-model external/claude-opus-5-5 --out submissions/ev.json
  uv run open-interpretability review --audit-file submissions/ev.json --emit-prompt exchange/review.prompt.md
  # neuron-reviewer answers exchange/review.prompt.md -> exchange/review.probes.json
  uv run open-interpretability score --audit-file submissions/ev.json --corpus corpus.jsonl --emit-task exchange/score.task.json
  # one explanation-judge answers exchange/score.detection.prompt.md, another exchange/score.fuzzing.prompt.md
  uv run open-interpretability score --task exchange/score.task.json --judge-model external/claude-haiku-5-5
  uv run open-interpretability review --audit-file submissions/ev.json --probes exchange/review.probes.json \
    --agent-model external/claude-sonnet-5-5 --explanation-scores exchange/score.scores.json
  ```

  Every review also records explanation scores. `open-interpretability score` scores the explanation on held-out text the proposer never saw: Delphi's detection, fuzzing and embedding scores, with the `explanation-judge` subagent answering its prompts. `review --explanation-scores` records the result, and `review` refuses `--probes` without it. A one-step review (no `--probes`) scores the explanation itself on `--corpus`. The scores are reported, not gated (docs/PROTOCOL.md §4).

  To record what each subagent cost, run `uv run open-interpretability usage <agent ID> --answer <its answer file>` after it finishes, before the command that reads the answer. It reads the subagent's Claude Code transcript and writes `<answer>.usage.json` next to the answer. `audit`, `review` and `score` then record its tokens and list-price cost (`openinterpretability/core/pricing.py`) instead of only the prompt's length. `open-interpretability costs --wiki-dir wiki` reports cost per experiment by role and model.

  Before it answers, the proposer subagent tests its draft on its own texts with `uv run open-interpretability measure exchange/ev.json --text "…" --text "…"` (#8945). For each text, the command prints the peak strength as a fraction of the unit's recorded max. It also prints the peak token, and if the text is active at the protocol's line (`ReviewPolicy.activation_threshold`). It skips the first token of a unit with a first-token floor. `--file` reads one text on each line, and `--json` prints one object. It runs on the CPU unless you give `--device`. A loop session allows it, because it denies `uv run python` (#3258) but allows `uv run open-interpretability`. These texts never go to the reviewer.

  The reviewer subagent has no tool that runs the model, so it can't see probe activations before its probe set is final. The two subagents run on different models (Opus and Sonnet), so the review counts as independent. Pass each one's reported model ID to `--agent-model`.

The record notes whether the reviewer was a different model from the proposer (`independent_review`). A different model is better, but it isn't required.

The default agent model is `$OPENINTERPRETABILITY_AGENT_MODEL`, falling back to `anthropic/claude-opus-5-5`, and `review` is an alias for `verify`. If the agents answering prompt files sit behind a proxy that hides the real model (e.g. Claude Code routed through LiteLLM to Grok), set `OPENINTERPRETABILITY_MODEL_ALIASES` so records name the model that answered: `claude-haiku-5-5=grok-4-fast,claude-opus-5-5=grok-4`, or one bare name for every `external/` model.

## The scan corpus

`audit` scans `./corpus.jsonl` unless given `--corpus`, and stops if it isn't there. Almost every record in the registry scanned `corpus.jsonl`, the first 500 documents of [pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k), each cut to 3,000 characters (SHA-256 `ded48cfc…`, git-ignored). Rebuild it byte for byte, so your scans are comparable with the registry's:

```bash
uv run open-interpretability corpus --dataset pile-10k --first --ascii --revision 127bfedcd5047750df5ccf3a12979a47bfa0bafa --out corpus.jsonl
```

Its sidecar, `corpus.source.json`, is committed, and `open-interpretability build` uses it to show the source of records that scanned this corpus before the sidecar existed, marked as inferred. `corpus-sources.json` is a table of the other corpora that records scanned without recording a source. `open-interpretability build` and `open-interpretability corpus --same-as` read both files. The dataset card gives the licence as `bigscience-bloom-rail-1.0`, a model licence, and each Pile component keeps its own terms, so the corpus itself isn't published. For another corpus, `open-interpretability corpus` samples documents from a Hugging Face dataset, reading only the Parquet row groups it needs. Without `--dataset` it samples 500 documents in about a minute from `mixed`, a versioned blend of presets, so statistics over random neurons aren't tied to one domain. The blend is 69 each from FineWeb-Edu, C4 and the uncopyrighted Pile, and 52 of GitHub code. It adds 52 Wikipedia articles in ten languages and 51 FineWeb-2 web pages in 22 languages besides English. It also adds 35 WikiText articles, 35 of OpenWebMath, 34 UltraChat conversations and 34 scientific papers from peS2o, half abstracts and half full texts (`BLENDS` in `openinterpretability/blends.py`). Qwen2.5's chat template writes the conversations, so they suit instruct models, and every model scans the same text. Each document records its preset as `source`, which the scan reports as a label set, as it does languages. Code documents also record their programming language, and a scan parses them into syntax labels (`openinterpretability/syntax.py`). From `mixed-v7`, a part without exact labels gets detected ones: its documents' language (fastText `lid.176`) and programming language (Magika). A blend is never changed once released, so `mixed` names its latest version (today `mixed-v7`) and the sidecar records which:

```bash
uv run open-interpretability corpus --out mixed.jsonl             # --dataset fineweb-edu, pile-10k, pile-uncopyrighted, c4, wikitext, tinystories, github-code, wikipedia-multilingual, fineweb-2, open-web-math, gsm8k, ultrachat, pes2o or pg19 for one dataset (--chat-template MODEL writes ultrachat with that model's template), --seed N for another sample, --detect-lang to label each document's language, --detect-code to label each document's programming language
```

It also writes `<name>.source.json` (here `mixed.source.json`), which pins the dataset commit, files, seed and licence. For a blend it holds each preset's own source. `open-interpretability corpus --dataset <preset>`, with that preset's share of `--docs` and the same seed, rebuilds each one byte for byte. `open-interpretability audit --corpus mixed.jsonl` records the sidecar in the submission, and warns about a corpus without one, and experiment pages show the licence next to the excerpts. `audit` scans a seeded sample of up to 200,000 tokens of the corpus, the same documents every time, and records the sample in provenance. Set it with `--max-tokens` and `--sample-seed`. `--max-tokens 0` scans all of it. Any Hugging Face Parquet dataset works: `--dataset <org/name> --files '<glob>'`. For long documents, raise `--max-chars` and scan them as overlapping windows with `open-interpretability audit --window-tokens 512`, which are recorded in provenance. A book is too long for either. So `pg19` gives passages of up to 3,000 characters from each book's body, without its first 10% and last 5% (`--layout book_passages`). The front and back matter, such as the title page, contents and index, fall in those parts.

**Scan labels.** A scan labels personal data, toxic text, hate speech, postal addresses and people's names in its corpus. These labels measure how much of a unit's activation they explain. The first scan downloads spaCy's name model (about 460 MB) and two text classifiers (about 500 MB each) once. It also takes about 7 minutes longer per 500 documents. Later scans of the corpus read the results from disk.

`open-interpretability concepts` writes human annotations for labelled text rather than a scan corpus. It writes them as the character spans `open-interpretability probe-compare` reads. The annotations are CoNLL-2003 entities, Universal Dependencies parts of speech and relations, 20-language identification and AG News topics. Run it without `--label` to list a dataset's labels.

## Caches

Builds keep what they read on disk by dataset commit, up to 5 GB, so a repeated build reads far less from the Hub. `open-interpretability corpus-cache` shows or clears it, and `OPENINTERPRETABILITY_CORPUS_CACHE=off` turns it off.

A scan's forward pass captures the whole layer, so `audit` caches every neuron's activations in that layer in `~/.cache/openinterpretability/scans`. `$OPENINTERPRETABILITY_SCAN_CACHE` moves it, and `off` disables it. A later audit of any neuron in the layer replays the cache instead of running the model, and gets the same numbers. It needs the same model, corpus options and dtype. The cache is capped at 40 GB (`$OPENINTERPRETABILITY_SCAN_CACHE_GB`). A 200,000-token Qwen2.5-0.5B layer in float32 takes about 4 GB, and the least recently used layers go first. `open-interpretability scan-cache` lists or clears it. A scan on the ANE has its own entries, because its activations are fp16. For a neuron's per-token activations over the scan, e.g. every occurrence of one token, use `open-interpretability activations --model … --layer … --neuron … --corpus corpus.jsonl` (`--token`, `--min-strength`, `--top 0` for all, `--format jsonl`) rather than writing a scan loop.

## Devices

`--device auto`, the default, uses a GPU only when it is free. On a Mac that GPU is Apple's (MPS, `openinterpretability/harness/devices.py`). Two things make the GPU busy:

- **Another `open-interpretability` job.** A process that runs a model on MPS keeps a lease, an empty file named for its process id in `~/.cache/openinterpretability/devices/mps/`. `$OPENINTERPRETABILITY_DEVICE_LEASES` moves the folder, and `off` turns leases off. A lease of a process that has stopped doesn't count.
- **Other programs.** If no other job has a lease, the planner reads the GPU's utilization from `ioreg`. It takes the mean of 5 readings over about 2 s, because one reading can change from 0% to 50% in a second. Above 50% the GPU is busy (`$OPENINTERPRETABILITY_GPU_BUSY_PERCENT`). An idle GPU reads about 1%, and one job 93–97% (`docs/analyses/device-contention.md`).

When the GPU is busy, the order is MPS, then Apple's Neural Engine (ANE), then the CPU. The job says which it chose, and why:

- **The ANE, if it is free.** It needs an Apple-silicon Mac (where coremltools installs), and a model that passed `scripts/ane_qualify.py`. A model that streams (`--memory stream`) can scan on the ANE too. But its scan on the CPU reads each layer once for the whole corpus, which is faster than the ANE when the CPU is free. So a streamed model's scans use the planned ANE only if the CPU's 1-minute load average is at least half its cores (`$OPENINTERPRETABILITY_CPU_BUSY_PERCENT`). `--device ane` always uses the ANE. On a 50,000-token Qwen2.5-0.5B scan with the cache ready, the ANE found the same top examples as the CPU, with the same values. Its scan took 225 s, against 139 s on a free CPU. The qualified models are GPT-2, Qwen2.5-0.5B, and Qwen2.5-1.5B to layer 20 (`openinterpretability/harness/ane/qualified.py`, `docs/analyses/ane-qualification.md`). Another model scans on torch. Then the scan's forward pass runs on the ANE through Core ML (`openinterpretability/harness/ane/`). Everything else runs on the CPU. The ANE computes in fp16, so the scan measures each pole's strongest candidates again on the CPU. That is the top 60, and any within 6% of the 20th, at most 120 (`openinterpretability/harness/scan_backend.py`). So the top examples and the scale that `open-interpretability reproduce` checks are the CPU's numbers. The histogram, partners and confounds keep the ANE's values, which correlate with fp32 at r ≥ 0.9998. A job on the ANE keeps a lease in `~/.cache/openinterpretability/devices/ane/`, and the record's `environment.scan_backend` is `coreml-ane`.
- **Else the CPU,** for everything.

**CPU threads.** Several loops on one machine each start torch's default thread count, so their threads compete. So when the 1-minute load average is above 1.5 times the cores, a CPU run takes a share of the threads. The share is `default // ceil(load / default)`, and at least 2 (`openinterpretability/harness/cpu_speed.py`). `$OPENINTERPRETABILITY_CPU_THREADS` sets the count by hand. The sums move with the count, by up to 1.5e-5 of the max, so each record keeps it in `environment.cpu_threads`.

The CPU is 4–10× slower than a free GPU, and the ANE is 1.5–1.7× slower (`docs/analyses/ane-feasibility.md`). But two jobs on one GPU slow down each other, and once a training run that shared the GPU with `make test` gave wrong results. Take an audit of GPT-2 L5 with 128-token windows over `corpus.jsonl`. It took 77 s on the CPU and 30 s on a free GPU. With the scan on the ANE and the rest on the CPU, it took 55 s. The top examples were the same each time.

`--device mps` uses the GPU even when it is busy. `--device ane` runs the scans on the ANE, and the rest on the GPU if it is free, else the CPU. A process plans once, and each model it loads uses the same device.

**CUDA.** On a machine with CUDA GPUs, `--device auto` uses the first GPU that is free (`openinterpretability/harness/cuda_devices.py`). As on a Mac, a GPU is busy when another job has a lease on it (`~/.cache/openinterpretability/devices/cuda0/`, `cuda1/`, …). It is also busy when `nvidia-smi` reads it as more than 50% busy, the mean of 5 readings. When every GPU is busy, the job runs on the CPU. A machine with one GPU uses `cuda`, and a machine with more uses `cuda:<index>`. `--device cuda` or `--device cuda:1` uses that GPU even when it is busy. These checks are tested with simulated `nvidia-smi` output, not yet on a CUDA machine.

Each record says where it ran, for its scan (`submission.provenance.environment`) and for its review (`verdict.environment`):

- `device`, e.g. `mps:0`, `cuda:0` or `cpu`, and `scan_backend` (`coreml-ane`) with `coremltools_version` for a scan on the ANE.
- `device_name`, the hardware: a CUDA GPU's name, else the chip or CPU's name, e.g. `Apple M1 Max`.
- `os`, e.g. `macOS-15.6` or `Linux-6.8.0-x86_64-with-glibc2.39`.
- `device_choice`, how the device was chosen. Examples are `--device cpu`, `auto: mps, because the GPU is free`, `auto: cpu, because another openinterpretability job uses the GPU (process 41)`, and `cpu: a retry after the GPU failed`.

These fields hold no hostname or user name. Records from before version 0.0.19 have only `device`. `open-interpretability reproduce` warns when the device or its name differs from the record's.

Before a scan runs on the ANE, its model is converted to Core ML and compiled, once per layer and input shape. That takes 5–50 s, and the ANE's own compile when it first loads the model takes 10–35 s more. A scan waits at most 20 minutes for both (`$OPENINTERPRETABILITY_ANE_PREPARE_MINUTES`), and then runs on torch. A model can have more than 1.6 GB of fp16 weights up to the scanned layer. Then it is converted as a chain of chunks of layers, each its own Core ML model. The ANE is less precise on one model of more than about 2 GB (`docs/analyses/ane-qualification.md`). The chunks are converted one at a time, from the checkpoint files if the model streams. So a conversion needs about 4.5 times the fp32 weights of its largest chunk, and one that wouldn't fit in free memory is not tried. Each chunk is cached once, for every layer after it. So converted models stay in `~/.cache/openinterpretability/coreml` (`$OPENINTERPRETABILITY_COREML_CACHE`, `off` to disable), capped at 20 GB (`$OPENINTERPRETABILITY_COREML_CACHE_GB`), least recently used first. An entry is keyed by the model, its revision, the layer and the shape. It is also keyed by a hash of the conversion code, the coremltools and torch versions, and the macOS version and chip. So a model update, a change to the conversion code or a macOS update builds new entries. A new entry is loaded once at its final path, because macOS keeps the ANE's compile by path. Then it is checked against fp32 on a test batch, and an entry more than 3% off is removed and not used. The weights of one chunk are the same file for every shape. The causal mask and the position tables are inputs, and the scales come from one sample of random tokens. So the cache keeps each weight file once, in `.blobs/`, and each shape's entry links to it. A GPT-2 layer is about 150–250 MB for all its shapes. Qwen2.5-1.5B's three chunks for layers 8 and 20 are 3.4 GB. Entries of an older cache format are removed at the next eviction.

Before a process first uses the GPU, it runs one small operation on it, and waits at most 120 s (`$OPENINTERPRETABILITY_MPS_START_SECONDS`). Processes that start on MPS at the same moment can stop for good in Metal's compiler (`docs/analyses/device-contention.md`). If the operation doesn't end in time, or fails, the process uses the CPU, and the ANE for scans. A normal first operation takes less than a second.

The GPU can fail during a command, for example when it is out of memory or has no kernel for an operation. Then the command runs again from the start on the CPU. It says why, and it runs in a new process, so none of the GPU's state stays. A command runs again only once (`$OPENINTERPRETABILITY_DEVICE_FORCE` marks the retry), and files that the first run wrote are written again.

**One heavy job at a time, when you ask for it.** The planner moves a job off a busy GPU, but loops in several checkouts can still overlap on the CPU, or with the test suite. With `OPENINTERPRETABILITY_HEAVY_LOCK=1`, every model load and `make test` first takes an exclusive lock on one file, `~/.cache/openinterpretability/heavy.lock` (`$OPENINTERPRETABILITY_HEAVY_LOCK_FILE`). So they queue, and a waiting job prints which process it waits for. A process holds the lock until it exits, because its model stays in memory until then. Its child processes don't wait for it. `scripts/experiment-loop.sh --one-heavy-job` and `open-interpretability loop --one-heavy-job` turn it on for a loop. `open-interpretability loop` keeps its model loaded, so it holds the lock for the whole loop. The lock is off by default, because it makes parallel loops run one after the other (`openinterpretability/core/heavy_lock.py`).

## Memory

The weights set the floor, and what a scan or a review adds on top of them is small. These are peak memory footprints, measured with macOS `/usr/bin/time -l` on CPU in float32. The scan is the default 200,000-token `audit` scan, and the review is `open-interpretability reproduce` of one record.

| Model | Weights (float32) | Scan | Review | Machine |
| --- | --- | --- | --- | --- |
| GPT-2 small | 0.5 GB | 3.1 GB | 1.3 GB | 8 GB |
| Qwen2.5-0.5B | 2.0 GB | 5.4 GB | 3.0 GB | 8 GB |
| Qwen2.5-1.5B | 6.2 GB | 9.2 GB | 7.4 GB | 16 GB |

The joint ablation's KL in blocks of 64 positions lowered the reviews. On one day, a Qwen2.5-1.5B review peaked at 7.9 GB before that change and 7.4 GB after. An earlier measurement on a quieter machine was 6.9 GB. The last column is the smallest common machine with room for the operating system as well. Resident memory (RSS) reads 1–4 GB higher, because it also counts the weight files that the loader maps from disk. The system can drop those pages when it needs the memory.

Until November 2026, a Qwen2.5-0.5B review took 19.4 GB and its scan 7.0 GB. Most of it was logits: an array of batch × sequence × vocabulary, 1.2 GB for 2,048 tokens at Qwen2.5's 151,936 tokens. Strength reads, the scan and the lenses computed logits and dropped them, and one check padded every probe to the longest. Tests in `tests/test_agents.py` now fail if a scan or the lens computes logits, or if a review computes them over padding.

`scripts/memory_benchmark.py` measures the peak resident memory of a scan and a review of GPT-2 and Qwen2.5-0.5B. It compares them with `scripts/memory_baseline.json` and fails if one is more than 25% higher. The `release` skill runs it. Every record now holds its memory. Each stage in `provenance.costs.stages` has `peak_rss_mb`, the process's peak resident memory when the stage ended. On CUDA, `peak_cuda_mb` holds the stage's own peak. Experiment pages show the largest peak.

To use less:

- **bfloat16 on Apple's GPU.** `--device mps --dtype bfloat16` halves the weights, and on MPS it is about as fast as float32. On a 20,000-token Qwen2.5-0.5B scan it took 85 s and 5.2 GB, against 74 s and 6.7 GB in float32. On CPU, bfloat16 is far slower: the same scan had not finished after 47 minutes, against 3.3 in float32. A record pins its dtype, so a bfloat16 record reproduces only in bfloat16, and its numbers differ a little from float32's.
- **CPU on a small Mac, for a tight fit.** On Apple silicon the GPU shares the machine's memory, and MPS needs more of it than the CPU does. A 20,000-token Qwen2.5-0.5B audit peaked at 4.9 GB on MPS in float32 and 3.4 GB on CPU. For Qwen2.5-1.5B it was 11.3–13.5 GB on MPS, varying between identical runs, against 8.2 GB on CPU. Each stage gives back PyTorch's MPS cache as it ends (`costs.add_stage`). Before that, the 1.5B audit took 15.4 GB on MPS. The rest is how the MPS allocator places tensors, not memory that openinterpretability holds. It carves medium tensors out of large shared heaps and frees a heap only when every tensor in it is gone. So the 1.84 GB of Qwen2.5-0.5B's weights took 2.63 GB of Metal memory after loading. Emptying the cache after every pass didn't lower the peak. `PYTORCH_MPS_LOW_WATERMARK_RATIO` lowered it by 0.1–0.6 GB in some runs and not in others, and made some 1.5B runs slower. Packing the weights into one buffer per dtype removed the 0.8 GB at load. But each pass then copied its views, and the audit peaked at 7.4 GB. So none of them is used.
- **One session at a time.** Each session holds its own copy of the model.

The scan cache doesn't add to this. A scan writes each batch to the cache file as it goes, and a replay maps the file from disk. CUDA is not measured yet, so Colab's figures may differ. Quantised (8- or 4-bit) loading isn't supported, because it changes the activations, and records don't pin it.

### Models larger than memory

`--memory stream` runs a model that doesn't fit in RAM, slowly. The decoder layers stay in the checkpoint's safetensors files on disk. Each forward pass reads a layer's weights when it reaches it, and frees them after (`openinterpretability/harness/memory.py`). The embeddings, the final norm and the output head stay in memory. So the peak is about one layer, those modules and one batch's activations. The layers are read in place, so streaming needs no more disk than the download. A mixture-of-experts checkpoint that stores each expert apart is the exception (below).

It is not the default. With `--memory auto`, the default, a command streams only when it has to. That is when the weights at the chosen dtype, plus 3 GB, are more than the free memory: the GPU's with `--device cuda`, else RAM and swap. It then prints why. `--memory normal` never streams, and `$OPENINTERPRETABILITY_MEMORY_GB` plans for that much memory in place of what is free.

With `--device cuda` a streamed model runs on the GPU. The embeddings, the final norm and the head stay there, and each layer is copied there when a pass reaches it. Each tensor is sent in the checkpoint's dtype and converted on the GPU. On an RTX 4070 Ti, a float32 pass of Qwen2.5-0.5B took 0.66 s that way, and 2.8 s converted on the CPU first. A 5,000-token Qwen2.5-0.5B audit took 44 s streamed onto the GPU and 27 s loaded whole on it. Qwen2.5-3B in float32 needs about 14.5 GB, and the GPU had 9.1 GB free. With `--memory auto` its 5,000-token audit streamed onto the GPU and took 167 s. Its unit's activations matched the model loaded whole on the CPU within 2.4e-6 of their peak, and its logits within 3.3e-5. The same audit on the CPU didn't finish in 30 minutes. Other runs shared that GPU and CPU, so these times are rough. `tests/test_cuda_streaming.py` checks that a model streamed onto a GPU measures what one loaded whole there does. It runs only where CUDA is, which CI's runners are not. With `--device mps` a streamed model runs on the CPU, since `from_pretrained` with a device map on MPS ends in a segmentation fault.

The numbers don't change, so a streamed record reproduces in normal mode. A streamed 20,000-token Qwen2.5-0.5B scan matched a normal one in every field but two, which differ by 0.00001. Tests in `tests/test_memory.py` check this, and that each direct read of a weight gets the real one.

Every pass reads its layers again, and that is the cost. On a machine whose file cache holds the checkpoint it is small. `accelerate` opened the checkpoint file again for each tensor, which was 5.6 s of a 5.9 s pass over 16 tokens on Qwen2.5-0.5B. So the streamed model keeps each file open, and that pass now takes 0.2 s, against 0.14 s whole. With `OPENINTERPRETABILITY_MEMORY_GB=1`, a streamed 5,000-token Qwen2.5-0.5B audit took 144 s and peaked at 1.5 GB. A normal one took 125 s and peaked at 3.1 GB. Before the files stayed open, the streamed audit took 11 minutes. Its float32 weights are 2.0 GB. A streamed review of one record peaked at 2.0 GB. A streamed 5,000-token Qwen2.5-1.5B audit, whose float32 weights are 6.2 GB, peaked at 2.4 GB. It took 12–17 minutes beside other runs. Before the files stayed open, it didn't finish in 50 minutes. Its embedding and output head are one 0.9 GB matrix that stays in memory. So that is the least a streamed 1.5B run can take.

With less memory than the checkpoint, each pass reads from the disk itself. A streamed scan uses batches as large as half the planned memory allows, so it reads each layer a few times. A streamed model therefore runs more rows per pass where rows are independent (`memory.stream_rows`). That covers patching, the joint ablation's clean and ablated runs, integrated gradients and the lens. As many rows as a quarter of the planned memory holds go into each pass, so only float rounding changes. Two passes that read one layer now stop there, and patching reads each target once. The review also runs the items of its loops at once, layer-major (`harness/layer_major.py`). That covers probes, counterfactual pairs, the causal pairs, the joint ablation's prompts and `reproduce`'s top examples. Each item runs in its own thread with the model's own forward, so each pass computes what it would alone. A scheduler loads one layer at a time for every pass that waits at it. The streamed Qwen2.5-0.5B review now reads 31 GB from the checkpoint, against 147 GB, and the audit 24 GB, against 47.5 GB. Those figures had the checkpoint in the file cache. To measure without it, cap the command's memory below the checkpoint's size, so the file cache can't hold it. On Linux, `systemd-run --user --scope -p MemoryMax=3G open-interpretability audit …` does that without root. A streamed 2,000-token Qwen2.5-3B audit on an RTX 4070 Ti, whose checkpoint is 5.8 GB, then read 18.5 GB from the disk. It took 172 s, against 135 s with the checkpoint cached, and its evidence was the same. That disk read 0.6 GB/s, with other runs sharing it. Asking for the next layer while one runs (`posix_fadvise`) took 179 s, so it isn't used. On a GPU a layer computes in far less time than it takes to read, so there is little for the read to overlap. Under the 1 GB budget the review's peak rose from 1.7 GB to 2.0 GB. For a model of about 120B a pass reads about 240 GB, and then the number of passes sets the time (TODO, Performance). Gradients through streamed layers would keep every layer's weights for the backward pass. So attribution recomputes the layers below the unit in that pass, and reads them from disk again. The weights are also frozen at load, since the harness takes gradients only for inputs and activations. A weight that required a gradient made that audit peak at 5.2 GB, not 2.4 GB. A large model also needs bfloat16, because float32 doubles its size, and bfloat16 on CPU is about 10 times slower than float32 (above).

A record says that its run streamed (`environment.streamed`), and it reproduces in either mode. A mixture-of-experts model runs its experts with openinterpretability's own forward (`harness/moe.py`, `docs/moe.md`). Streamed, that forward reads only the slices of the experts that a pass's tokens are routed to. Granite 3.0 1B-A400M has 32 experts per layer and 8 per token. A streamed one-token pass read 1.41 GB, against 4.78 GB with each layer's experts read whole. A 13-token pass read 4.15 GB, since its tokens reach most experts. In Mistral Large 4 the same choice is between about 113 MB and 14.5 GB of experts in memory at once. Granite stores its experts stacked, so they are read in place. A checkpoint that stores each expert apart (Mixtral, OLMoE) is stacked by transformers as it loads. Streaming then writes the stacks at the chosen dtype to the offload folder (`$XDG_CACHE_HOME/openinterpretability/offload`), and reads its slices from there.

## Explaining one answer

`open-interpretability explain "<prompt>"` explains the model's answer to one prompt as fully as the registry allows (`openinterpretability/explain.py`). It takes the logit of the answer, the model's top token unless you pass `--token`, at the last position unless you pass `--position`.

`explain` says each stage as it starts, as `[3/6] Attributing the answer…`, and shows a progress bar for each long loop. Off a terminal, the bar is a line at intervals, so logs and agents see it too. `--quiet` turns both off, and `--json` implies it (#5830). Before it calls an LLM (`--run`, `--complete`, or `--level long|paragraph`), it says what will run and estimates the tokens and the cost. The estimate is the mean of the model's newest experiments that record their LLM calls. Then it asks. `-y`/`--yes` skips the question. With no terminal and no `--yes`, it refuses, so it never waits for an answer.

The means come from the registry's scan corpus, unless you pass `--corpus` (`openinterpretability/explain_corpus.py`, #5829). Every explanation of a model needs the same corpus, or an earlier explanation can't be reused. `explain` uses `./corpus.jsonl` if its SHA-256 is `ded48cfc…`. Otherwise it builds the corpus from pile-10k once, into the rebuilt-corpora cache that `reproduce` uses, and later runs reuse it. `$OPENINTERPRETABILITY_REBUILT_CORPORA` moves the cache.

- **Attribute.** Each neuron's contribution at each position is (a − mean) · ∂logit/∂a. A contribution goes to the pole that the sign of `a` names. Each attention head's contribution is (z − mean) · ∂logit/∂z, summed over its slice of the attention output's input. A head has no pole. The means are over the first `--mean-tokens` tokens of `--corpus`, cached in `~/.cache/openinterpretability/means/` (`$OPENINTERPRETABILITY_MEANS`). The first token is left out, because it is an attention sink.
- **Explain.** The top `--top` units, poles and heads together, are listed with their share of the total |attribution|. Each also shows its peak on the prompt against its record's `max_activation`, and its registry status. Only a VERIFIED unit's explanation is shown. Other units show their status (*unstudied*, *stopped*, or the newest verdict) and no label.
- **Superpositions and circuits.** It lists the model's superpositions (`data/superpositions/`) and circuits (`data/circuits/`) with the most |attribution|, with their status and a check. A superposition's attribution is the neuron offset along its direction, times the gradient along it, where the direction is positive. A circuit's attribution is the sum over its members, with both poles of each neuron. The check removes the direction, or mean-ablates every member. These overlap with the units, so they don't add to the total. Hubs are not listed.
- **Gaps.** It reports the share of the total |attribution| that explained units hold. A unit is explained when it is VERIFIED, or when a VERIFIED superposition or circuit has it. The rest is unexplained. On Qwen2.5-0.5B in November 2026 that share is about 0.1%.
- **Check.** It mean-ablates each of the top 10 units alone, and reports the change in the answer's logit. That should be about minus the attribution. It then mean-ablates the VERIFIED units among the top together, and says whether the answer changes.
- **Paths.** For each of the top `--edges` units, it holds ∂logit/∂unit constant and attributes the unit's contribution to the other top units, by the same rule. These are first-order edges between the native units, as in attribution graphs (Ameisen et al., 2025), but with no replacement model. The output lists the three strongest edges into each unit.

- **Prompt coverage.** The registry's model coverage measures how much of a layer's loss rise the VERIFIED poles bring back. Prompt coverage applies the same form to one answer (`openinterpretability/explain_coverage.py`). Mean-ablate every neuron and head except the explained units, and measure the answer's log-probability. Coverage is (kept − ablated) / (clean − ablated), against the same number of random units. It is causal, not first-order, so the long tail of small attributions doesn't inflate it.
- **Plan.** It lists the experiments that a complete explanation needs (`openinterpretability/explain_plan.py`). It walks the poles and heads in order of |attribution|, and skips the explained ones. It stops when the explained share plus the planned share reaches `--target` (default 1, a complete explanation).
  - An unstudied unit gets an audit with `--selection attribution`, plus `--window-tokens` when the model has a configured window. The answer chose the unit, so its result stays out of the random-selection statistics.
  - A studied unit that isn't VERIFIED gets the planner's heaviest follow-up on its record.
  - A stopped unit, or one with no follow-up, adds to a *blocked* share.
  - Each superposition and circuit that carries the answer, and isn't VERIFIED, gets its experiment too. A circuit gets a task hypothesis on the prompt, whose task file must be written first.
  - Each of the top 40 unit experiments gets a measured gain, and so does each group's experiment. A gain is the prompt coverage that the experiment would add, if its units were explained too. The experiments are listed highest gain first. A gain starts from the fully ablated model, so one unit alone adds little. The order still says which experiments matter most for this answer.
  - The output gives how many experiments reach 50%, 80%, 90% and 99% of the attribution. Then it lists the next `--experiments` (default 10) with their commands. `--json` gives the same list and the counts.
  - The attribution spreads thinly over most units: on a GPT-2 prompt, 4,628 experiments reach 50% and 26,861 reach 90%.
  - A share is of this prompt's first-order attribution. A VERIFIED explanation describes its unit on the scan corpus, so it may not cover the prompt.

- **Levels.** `--level mechanism` (the default) prints the evidence above. `--level long` adds a narrative and `--level paragraph` prints only its one-paragraph summary. Both come from a narrator agent (`openinterpretability/agents/narrator.py`), which reads the evidence and nothing else (`openinterpretability/explain_narrate.py`).
  - The evidence holds the shares, prompt coverage, the units and groups with their status and ablation checks, the paths and the next experiments. A unit's explanation goes in only when it is VERIFIED, fenced as data.
  - The narrator must cite a unit for each claim, present only VERIFIED explanations as fact, and state the unexplained share. It must not fill gaps with general knowledge about language models.
  - The output warns about any cited unit that the evidence doesn't hold. `--json` keeps the evidence, the narrative, the narrator model and its costs, so a reader can check each sentence.
  - `--narrator-model` takes a LiteLLM model, or `external/<name>` for an answer through `exchange/`. The `explanation-narrator` subagent answers that prompt from Claude Code.

- **Run the plan.** `--run N` runs the top N unit experiments of the plan, by coverage gain, until each unit is VERIFIED (`openinterpretability/explanation_targets.py`). They go through the experiment loop, as `open-interpretability loop` runs draws. Each run is a normal experiment: claimed, audited, reviewed, verified and opened as a PR.
  - **Landing doesn't wait for CI** (#5826). The PR is marked ready, and the run goes on at once. `auto-merge.yml` merges it once CI passes. That is the maintainer's PR, or one that only adds records that CI reproduces. A contributor's PR waits for a maintainer to approve CI.
  - **With no LiteLLM model, Claude Code runs the experiments** (#5831). Give no `--proposer`, `--reviewer` or `--provider`, and have `claude` on `PATH` (or `$CLAUDE_BIN`). Then each experiment runs in its own headless `claude -p` session, whose subagents propose, review and judge. The run still chooses each draw and measures the coverage itself. `scripts/experiment-loop.sh` starts its sessions the same way (`open-interpretability claude-session`). Without `claude`, the run says what to do instead. Inside a Claude Code session, the `explain` skill runs the whole explanation in that session, and the narrator is a subagent by default.
  - **`--local` runs with no PR at all** (#5827). Add it to `--run` or `--complete`. The run works in your own checkout and calls GitHub for nothing: no claim, branch, push or PR. Each experiment writes the same record, with the same inputs, into your `wiki/`, and the coverage counts it at once. The explanation record goes there too, and lists those experiments under `run.local`. Its page says how many are local, not in the registry. To share the run, `open-interpretability explain-share <record>` opens one PR with the record and its experiments. Like any landing, it doesn't wait for CI. A local run claims nothing, so the PR names any unit that gained a record on main since.
  - **The run counts its own open PRs.** The records that each PR added are put back while the next unit is chosen and while the coverage is measured. So a unit that an open PR made VERIFIED is not run again, and the coverage after the run includes it. The record lists those experiments under `run.pending`.
  - Each draw reloads the registry. An unstudied unit gets its attribution audit. A unit that ends NEEDS_REVISION or REJECTED gets the planner's next follow-up on a later draw. That is a revision, a new hypothesis or an independent review, so one unit can take several runs.
  - A unit leaves the list when it is VERIFIED, when a scan stops on it, or after `--max-attempts` runs (default 5). A unit that an open PR claims waits.
  - **`--parallel N` runs N experiments at once** (#6060, #7389). It works with `--run` for both Claude Code sessions and LiteLLM models (`--proposer`, `--reviewer`, `--provider`). The command starts N slots, each a process in its own worktree: `<repo>-loop`, then `<repo>-loop-2` and up. The loop removes extra worktrees (`2..N`) when the run finishes. The slots share `logs/explain-run-<time>/` to coordinate active units, `--max-attempts`, `--run M`, and `--target`. No two slots run one unit. Once a measure reaches `--target`, no slot starts new work (at most N−1 in-flight runs overshoot). A slot waits while other slots hold every unit left. Workers share one GPU, so keep `--parallel 1` for large models. Each slot writes output to `slot-<k>.out` and `slot-<k>.err`, and progress lines start with `loop[<k>]:`. Run `--record` afterwards as one process.
  - `--proposer`, `--reviewer` and `--provider` work as for `loop`, and an `external/` model is refused. The run ends with each unit's outcome.
  - **A family of prompts runs as one plan** (#7819). `open-interpretability explain-family --prompts <file> --run` reads one prompt from each line of the file. It analyses each prompt as `explain` does. Then it plans their experiments together (`openinterpretability/explain_joint.py`, #7061), so a unit that helps several prompts comes first. The run stops when every prompt reaches `--target`, and its progress lines give each prompt's coverage. `--max-attempts` and `--parallel` work as for `explain`. Then `explain-family --record` writes each prompt's own record, one after the other.

- **Record it.** `--record` writes the explanation to `wiki/explanations/<model>/<prompt id>/<UTC>.json` (`openinterpretability/core/explanation_records.py`). The record holds the prompt, the answer, the shares and prompt coverage, and the mechanism with each unit's status at the time. With `--level long` or `paragraph`, it also holds the narration. A prompt keeps its history, and the site shows each prompt's newest record under *Explanations*, linked from Research. A page is marked stale when a unit that it cites has a different status now.

`--json` prints the result as JSON, with every edge, the prompt coverage and the next planned experiments.

## Letting an agent run it (Claude Code)

The repo's skills load automatically, and `choose-next-experiment` defines the workflow. The agent:

1. picks an experiment with `open-interpretability next`, which is randomised so contributors don't collide
2. claims it with a draft PR
3. reads the neuron's history in `wiki/`
4. runs the audit and the independent review
5. posts the result.

Besides neuron poles and heads, the planner draws superpositions. A `superposition` draw audits one definition in `data/superpositions/` that has no experiment yet. Its steps write the definition with `open-interpretability superpositions show`, then scan it with `audit --superposition`.

The planner also draws explanations (`openinterpretability/planner_explanations.py`). An `explanation` draw explains a model's answer to a prompt from `data/explanation-prompts.jsonl`, narrates it and records it (`explain --level long --record`). It also re-explains an answer whose explanation is stale. Each unstudied pole or head that a recorded explanation cites gets an `explore` draw, audited with `--selection attribution`. So the loop drives an explained answer's units toward VERIFIED, one normal experiment at a time.

The other skills (`native-neuron-audit`, `vocab-projection-lookahead`, `interpretability-illusions-review`, …) supply the methodology.

`land-experiment` merges a green PR only when it changes `wiki/` alone and you have write access. From a fork, it leaves each PR for a maintainer and goes on to the next experiment. For one experiment and no merge, start `claude` and ask: "Run the next experiment and open a PR with the result." Review the PR before marking it ready. To use API-key models instead of the subagents, name them in the request, e.g. "Use openai/gpt-5 as the reviewer model", with that provider's key set in the same shell.

**In a loop.** `scripts/experiment-loop.sh` runs experiments back to back, each in a fresh headless Claude Code session (`claude -p`). It stops when it reaches `--max` or `claude` exits with an error (for example at the usage limit). Claude drives the workflow, and you choose the LLMs that propose and review:

```bash
scripts/experiment-loop.sh --proposer anthropic/claude-opus-5-5 --reviewer openai/gpt-5 --max 10
make loop LOOP_ARGS="--reviewer openai/gpt-5"   # the same, via make
```

It works in a separate worktree (`../<repo>-loop`) reset to `origin/main` before each experiment, so your checkout is untouched, and writes one log per experiment to `logs/loop/`. Each session follows `land-experiment`. Each new scan builds a fresh `mixed` corpus from its draw's seed (pass `--corpus` to use one corpus instead). A review of an existing record rebuilds that record's corpus with `open-interpretability corpus --same-as`. It posts the PR, waits for CI to go green and merges it if the PR only touches `wiki/` and your `gh` account has write access. Otherwise it leaves the PR open for review and moves on. `--driver` picks the Claude model that drives the session, and `--provider` drives it with another provider's model, such as DeepSeek, Z.ai GLM, Muse Spark, Gemini or Grok (`docs/providers.md`). The default is Haiku, which landed every experiment in two pilots at about a tenth of Sonnet's cost (`docs/analyses/driver-model-pilot.md`). `--epsilon` sets how often `open-interpretability next` explores new neurons, and a proposer or reviewer of `external/<name>` makes the driving session answer that role itself. The session can edit files and run `uv run`, `make`, `git`, `gh pr`, `gh run` and `gh repo view` without asking. See `ALLOWED_TOOLS` in the script. After each experiment it prints what that experiment cost and a running total. The total covers wall time per `open-interpretability` command and stage, LLM tokens and cost, and the driving session's turns, tokens and cost. Every `open-interpretability` command appends its measurements to the ledger in `$OPENINTERPRETABILITY_COSTS_LOG` when that is set, and `open-interpretability costs <ledger> [--session <claude json>]` summarises one. Records store their own experiment's costs in `provenance.costs`. Run `scripts/experiment-loop.sh --help` for every option.

**Judge and reviewer.** Whenever a TypeSafe key is found, the loop scores explanations with Jev (`typesafe/jev-latest`) in one command, in place of the two judge subagents (#8425). The key is `TYPESAFE_API_KEY` in the environment or in `.env`. #8212 measured Jev against Haiku on 163 stored tasks: as good on detection, better on fuzzing, about 165× faster and far cheaper (`docs/analyses/experiment-throughput.md`). `--judge none` keeps the subagents, and `--judge <model>` names another judge. `--reviewer-provider <name>` has another provider review in its own Claude Code session (`docs/providers.md`).

**The priority list.** `open-interpretability next` draws from `priorities/` before any random draw (#8491). Each file there is one unit, `priorities/<model slug>/L<layer>/<unit>.json`, with a rank. `next` takes the unit with the lowest rank that no open PR claims and that isn't VERIFIED or stopped. An unstudied unit gets an audit chosen by attribution. A studied one gets its heaviest follow-up, such as a revision. The unit stays on the list until it is VERIFIED or a scan stops on it. The landing step runs `open-interpretability priorities prune`, so the PR that finishes a unit also removes its file. `explain-family --write-priorities <issue>` writes a joint plan's poles and heads in the plan's order, with ranks 10, 20, 30 and so on. It never removes a file, and a gap between two ranks leaves room to add a unit by hand. `open-interpretability priorities list` prints the list. Every loop draws the same first unit, so `next --steps` also locks the unit it draws, with a branch `claim/draw/<key>` (#8703). Git makes a branch only once, so a second draw at the same time takes the next unit. The claim step removes the lock after the PR is open. A lock older than two hours belongs to a draw that stopped, and the next draw replaces it.

**Stopping one loop.** Press Ctrl+C once: the running session finishes, then the loop stops. Press it again to stop the session at once. Each session runs in its own process group, so the first Ctrl+C reaches only the loop script (#8433). From another terminal, `scripts/experiment-loop.sh --stop` (or `scripts/issue-loop.sh --stop`) asks the loop on that worktree to stop once its current session ends. The loop prints the exact command when it starts, with its worktree when that is not the first one. The stop file above stops every loop on the machine.

**Watching a session.** The loop prints each step of the running session as it happens (#8420). It shows the model's text, each tool call with its main argument, and each subagent's calls, indented. Every event also goes to `logs/loop/<stamp>-<i>.events.jsonl`, for a full read later. `open-interpretability claude-session --no-watch` runs a session quietly.

**Issues in a loop.** `scripts/issue-loop.sh` is the same script with `--skill next-issue` (#8393). Each session works one issue through `next-issue`, in `../<repo>-issue-loop`, with Opus 5.5 as the default driver (#8511). `--driver`, `--provider` or `--harness` chooses another model. An issue session merges PRs, comments on issues and runs the repository's scripts, so it may use Bash in general. It still gets no `gh secret`, `gh auth`, `gh repo edit`, git configuration, forced push, or push that removes a branch (`ISSUE_DENIED_TOOLS` in `openinterpretability/claude_sessions.py`). Both kinds of session compact their context at 200,000 tokens (`$CLAUDE_CODE_AUTO_COMPACT_WINDOW`), and both print their tokens after each session. `uv run open-interpretability loop-tokens logs/loop` sums them per landed experiment and per merged issue.

**In a loop without Claude Code.** `open-interpretability loop` runs the same workflow from the CLI, with no Claude session driving it. It needs LiteLLM models for both roles, and refuses `external/<name>`, because nobody would answer the prompt files:

```bash
uv run open-interpretability loop --proposer anthropic/claude-opus-5-5 --reviewer openai/gpt-5 --max 10
```

Each iteration resets the worktree (`../<repo>-loop` by default) to a detached `origin/main` and draws with `open-interpretability next`. It claims the draw with a branch, an empty commit and a draft PR. It runs the commands that `open-interpretability next --steps` prints for API models, in the same process, so a model loads once for the whole loop. Then it runs `open-interpretability wiki` and `open-interpretability check`, commits `wiki/` and marks the PR ready. Then it hands the PR over without waiting for CI (#5826). `auto-merge.yml` merges the PR once CI passes, if the PR qualifies: the maintainer's PR, or one that only adds records that CI reproduces. Otherwise the loop comments on the PR why it waits for a maintainer. For example, CI needs a maintainer's approval when the token can't write to the repository. A failed experiment closes its PR with the reason.

- **Revisions.** A revise draw's proposer sees the record it supersedes: the old hypothesis, its verdict, its failed gates and the probes it got wrong (`openinterpretability/revision.py`). `open-interpretability audit --supersedes` gives the same brief.
- **Reused scans.** A revise or new-hypothesis draw scans with `--reuse-scan <record>`. The audit then compares the record with its own scan: the unit, the model revision, the corpus and the scan options. If they are the same, it takes the record's evidence and doesn't scan again (#7392). Otherwise it prints what differs and scans. It reuses only evidence that the registry has verified (#7729). The record must name its corpus sample, and an allowed signer must have signed it, as `origin/main`'s `.github/allowed_signers` lists them.
- **Independent reviews.** A review draw of the `--reviewer` model's own record is drawn again once.
- **When it stops.** It stops after `--max` experiments (0 runs until stopped), and after `--max-failures` failures in a row (default 3). On a provider's rate or usage limit it waits 1, 5 and 15 minutes, then stops.
- **Pause and logs.** It honours a pause (`open-interpretability pause --status`) and the stop file, as the script does. It writes one log per experiment to `logs/loop/` and prints a `RESULT:` line for each.
- **Code version.** The loop runs the code of the checkout you start it from, on the worktree's registry. Update that checkout to change the code it runs.

It has no `--budget` yet. Use `scripts/experiment-loop.sh` for spending caps and for subagent (`external/`) runs.

**Several sessions at once.** Give every session that runs experiments its own working directory, whether it's a loop or an interactive one. Git keeps one current branch per directory, so sessions that share a checkout switch branches under each other. One session's commits end up on another's claim branch and PR. A `git worktree` per session is enough. Worktrees share the git objects and the Hugging Face model cache, but `corpus.jsonl` is untracked, so copy it in (its sidecar is tracked):

```bash
git worktree add --detach ../openinterpretability-2 origin/main
cp corpus.jsonl ../openinterpretability-2/
cd ../openinterpretability-2 && uv sync && claude
```

Two `experiment-loop.sh` runs never share a worktree (#8433). Each loop locks its worktree while it runs. One started without `--worktree` takes the first free one of `../<repo>-loop`, `../<repo>-loop-2`, `-3` and so on, and prints it. A worktree counts as free when it has no lock, or when its lock names a dead process. A loop given a `--worktree` that a live loop holds refuses to start. A branch can be checked out in only one worktree, which is why the workflow starts each experiment from a detached `origin/main`. Each session holds its own copy of the model, up to 9.2 GB for a Qwen2.5-1.5B scan (see *Memory*). So memory, not checkouts, limits how many sessions run in parallel.

**Pausing new experiments.** A measurement such as a benchmark needs a machine with no other jobs. `open-interpretability pause --reason "…" --for 60` stops new experiments on this machine for 60 minutes (default 120). While it lasts, `open-interpretability next` draws nothing and exits 75, the skill tells a session to stop with `RESULT: none paused`, and `experiment-loop.sh` waits before each new session. Experiments that already run go on to the end. `open-interpretability pause --status` shows the pause, and `open-interpretability resume` ends it. While a pause stands, a bare `open-interpretability pause` only shows it and exits 75 too. Give `--for` or `--reason` to replace it (#6839). A check should still use `--status`, because a bare `pause` sets a pause when none stands. The pause file's `by` names the user, the process, the working directory and, when `$OPENINTERPRETABILITY_AGENT` is set, the agent. The pause is a file, `~/.cache/openinterpretability/pause` (`$OPENINTERPRETABILITY_PAUSE_FILE`), so it covers every checkout and worktree on the machine. It ends by itself, so a pause that nobody ends can't stop the loops for ever.

**Spend caps and the kill switch.** `--budget 20` stops a loop once it has spent $20 or more. `--daily-budget 50` stops it once all loops together have spent $50 or more today, in UTC, going by the logs in `logs/loop/`. The loop counts what `open-interpretability costs --usd` reports: priced LLM calls and each session's own cost. It checks between experiments, so the experiment that crosses a cap still finishes and posts. Calls with no price are not counted, and the loop warns about them. To stop every loop on the machine after its current experiment, create the stop file: `touch ~/.cache/openinterpretability/stop` (`$OPENINTERPRETABILITY_STOP_FILE`). A paused loop also stops when the file appears. Unlike a pause, the stop file never expires. Remove it before you start a loop again.

## Running it yourself

```bash
uv run open-interpretability next                    # what to do next, e.g. "explore" a random neuron
                                          #   (--steps prints every step as exact commands)
uv run open-interpretability audit --model Qwen/Qwen2.5-0.5B --random --corpus corpus.jsonl
#   → scans the neuron (~5–10 min on CPU), asks the proposer for a hypothesis,
#     writes submissions/<model>/L<layer>/N<idx>-<pole>.json
uv run open-interpretability verify --audit-file submissions/<…>.json --agent-model openai/gpt-5
#   → probes, measured on the model; writes a new experiment (record + page) under wiki/experiments/
uv run open-interpretability show wiki/experiments/<model>/L<layer>/N<idx>-<pole>   # compact summary
```

For follow-ups that `next` suggests (revise, re-review, opposite pole), run the commands it prints. Add `--corpus corpus.jsonl` to any `audit`.

**Attention heads** go through the same commands: `--layer 5 --head 1` audits one head (`--unit head --random` samples one), and every later step reads the head from the submission. `open-interpretability next` gives a share of its explore draws to random heads (`[tool.openinterpretability] head_share`, default 0.1, `openinterpretability/planner_heads.py`). A head's strength at a token is the distance between its write to the residual stream and its mean write over the scan, `|W_O (z − z̄)|` ([PROTOCOL.md](PROTOCOL.md) §1).

**Dictionary latents.** Latents of published sparse dictionaries are the learned-basis baseline: `open-interpretability audit --dictionary gpt2-small-transcoders --random --window-tokens 128` audits a random latent of Dunefsky et al.'s GPT-2 small transcoders under the same protocol. The dictionary names its model, and its weights are pinned in the submission. These transcoders fit only the first 128 positions of a context. So their scans, and the GPT-2 neuron scans they are compared with, use 128-token windows. Feature verdicts are reported apart from native units, so the two shares VERIFIED can be compared. The home page compares them per dictionary, over randomly selected units only (`openinterpretability/builder/learned_baseline.py`). Presets are in `openinterpretability/harness/dictionaries.py`. Besides the GPT-2 transcoders, there are Gemma Scope's transcoders and MLP-output SAEs for Gemma 2 2B (`gemma-scope-2b-transcoders`, `gemma-scope-2b-mlp-saes`). There are circuit-tracer's transcoders for Llama 3.2 1B and Qwen3 0.6B (`llama-3.2-1b-transcoders`, `qwen3-0.6b-transcoders`). There are also Gemma Scope's residual-stream SAEs (`gemma-scope-2b-res-saes`), and Llama Scope's residual-stream SAEs, MLP-output SAEs and transcoders for Llama-3.1-8B (`llama-scope-8b-res-saes`, `llama-scope-8b-mlp-saes`, `llama-scope-8b-transcoders`). Scan them with `--dtype bfloat16`, since 8B weights in float32 take 32 GB. No public dictionary covers Qwen2.5-0.5B, so `qwen2.5-0.5b-transcoders` was trained here with `scripts/train_transcoders.py`. Its card is in `hf_models/`. [dictionaries.md](dictionaries.md) explains what each preset adds. A residual-stream latent reads and writes the residual stream after its layer. So comparing it with that layer's MLP neurons changes the site as well as the basis. They fit through position 1024, so their scans need `--window-tokens 1024` or less. Each preset's input site was checked by how much of the MLP output it reconstructs. The comment above each preset gives the numbers.

## Contributing a result

The planner reads open PRs to avoid duplicate work, so claim the neuron early. The branch and PR title use the neuron's slug with `/` replaced by `-`, e.g. `Qwen--Qwen2.5-0.5B-L11-N4255-positive`:

```bash
git switch -c experiment/Qwen--Qwen2.5-0.5B-L11-N4255-positive
gh pr create --draft --title "experiment: Qwen--Qwen2.5-0.5B-L11-N4255-positive (explore)"
# …run the experiment, then:
make check                                # lint and tests too (make check lint test) if you change code
git add wiki && git commit -m "Experiment: L11/N4255+ (NEEDS_REVISION)"
gh pr ready                               # before the push, so the push runs the full CI (#6179)
git push
```

To be credited, set `OPENINTERPRETABILITY_CONTRIBUTOR` to a public handle such as your GitHub username (never an email), or pass `--contributor` to `audit` and `verify`. It is recorded beside the agent model, as the proposer's contributor on the submission and the reviewer's on the verdict. The site's Users page gives each person a page with their experiments and reviews, and the Agents page ranks them. Nothing is recorded without it: git config is never read. A record without a contributor is credited on the site to the GitHub user who opened the pull request that merged it. That handle is never written to the record. The loop script's sessions inherit the variable.

Commit `wiki/`. Each experiment adds its own record (`<id>.json`) and page (`<id>.md`) and never edits another's. So any number of experiments on one neuron can be in flight at once. Never edit generated pages except their **Discussion** section. The indexes (`wiki/README.md` and each neuron's `README.md`) are rebuilt locally by `open-interpretability wiki` and are gitignored, so experiment PRs never conflict over them. CI rejects a PR whose record and page don't match, and once merged the deploy publishes the result within a minute or so. What CI checks is in [development.md](development.md#pull-requests).

**The experiment wiki.** Every completed experiment gets a Markdown page and an archived copy of its full record (`<id>.json`) in [`wiki/`](../wiki/), whatever its verdict. `open-interpretability verify` and `open-interpretability reevaluate` write it automatically, and `open-interpretability wiki` backfills pages for existing records. Each page records the hypothesis, top examples, gate results, probes, counterfactuals and next steps based on the gates that failed. A page is written once and never regenerated, so its Discussion section is safe to edit. Each neuron also gets a history page (`README.md` in its folder), and `wiki/README.md` indexes every experiment. Both are generated by `open-interpretability wiki` and not committed, so run it after pulling to browse them locally. The site shows the same history.

## Claude Code skills

`.claude/skills/` holds research skills that Claude Code loads automatically in this repo. Each one condenses a set of papers into a procedure that uses the `open-interpretability` harness:

| Skill | Use it to | Based on |
| --- | --- | --- |
| `choose-next-experiment` | Pick the next experiment with `open-interpretability next`: randomised, explore vs exploit, herd-resistant | ε-greedy and Boltzmann sampling over follow-ups |
| `write-paper` | Write a paper in `papers/` with checked references, and figures and animations tied to its results | |
| `explain` | Explain a prompt's answer from start to finish in Claude Code, with no API key. It runs the plan's experiments through the subagents, then narrates and records | — |
| `land-experiment` | Run experiments end to end and merge them: `choose-next-experiment`, then build, wait for green CI and merge (with write access), else move on. `explain --run` doesn't wait: `auto-merge.yml` merges its PRs | — |
| `native-neuron-audit` | Avoid misreading a neuron (context, data, poles, SwiGLU regimes) | Goodfire, *Already Clean* (2026) |
| `vocab-projection-lookahead` | Decide retrospective vs lookahead | Gurnee et al. 2026 (Jacobian lens), Geva et al. 2021/2022, logit lens, Voita et al. 2023 |
| `neuron-family-triage` | Pre-classify neurons from weight statistics | Gurnee et al. 2024, Stolfo et al. 2024, Voita et al. 2023 |
| `explanation-simulation-scoring` | Score explanations by predicted activations | Bills et al. 2023, Huang et al. 2023 |
| `activation-patching-practice` | Choose causal metrics and corruptions, and handle self-repair | Meng et al. 2022, Zhang & Nanda 2023, Heimersheim & Nanda 2024, McGrath et al. 2023, Rushing & Nanda 2024, AtP* |
| `neuron-steering-tests` | Test a hypothesis by clamping the neuron and generating | Turner et al. 2023, Goodfire 2026 |
| `sparse-probing-search` | Find neurons for a labelled concept | Gurnee et al. 2023, Bolukbasi et al. 2021 |
| `interpretability-illusions-review` | Write probes as the reviewer and spot illusions | Bolukbasi et al. 2021, Huang et al. 2023, Makelov et al. 2023, Sun et al. 2024 |
| `attention-head-audit` | Extend the registry to attention heads and transcoder baselines | Olsson et al. 2022, Wang et al. 2022, Conmy et al. 2023, Dunefsky et al. 2024, Paulo et al. 2025 |
| `single-source-of-truth` | Define each constant, threshold or list once, and pin copies that must exist with a test | — |
| `commenting` | Write comments and docstrings that say why, in ASD-STE100 Simplified Technical English | ASD-STE100 |

## Definitions

- **Neuron activation:** the input to the MLP's down/output projection. For gated MLPs this is `act(gate(x)) * up(x)`.
- **Pole:** the positive pole is `clamp(a, min=0)` and the negative pole is `clamp(a, max=0)`. Pole *strength* is always reported as a non-negative magnitude.
- **Attention head:** one head's slice of the attention output projection's input. Its strength is `|W_O (z − z̄)|`, with z̄ its mean output over the scan.
- **Counterfactual Δ:** `(peak strength on base − peak strength on counterfactual) / max activation`.

## Models

The models `open-interpretability next` explores (`[tool.openinterpretability] models` in `pyproject.toml`). What a pole means depends on the MLP's activation. Each model's terms are in `[tool.openinterpretability.licenses]`, and its site page shows them. To add a model, follow [`adding-a-model.md`](adding-a-model.md) and its `open-interpretability model-check`.

| Model | MLP | Negative pole | Scan |
| --- | --- | --- | --- |
| `Qwen/Qwen2.5-0.5B` | SwiGLU, `silu(gate(x)) * up(x)` | Unbounded: `up(x)` carries the sign | Whole documents |
| `Qwen/Qwen2.5-1.5B` | SwiGLU, as Qwen2.5-0.5B: 28 layers × 8,960 neurons | Unbounded: `up(x)` carries the sign (about half of all values are negative in every layer) | Whole documents |
| `openai-community/gpt2` | GELU, `gelu_new(c_fc(x))` | GELU's dip, at most 0.170 in every layer and reached at a pre-activation of about −0.75. 73–88% of tokens are below zero, and a strongly negative input reads as inactive | 128-token windows (`[tool.openinterpretability.window_tokens]`), matching its transcoders. GPT-2 itself reads 1,024 positions |
| `EleutherAI/pythia-70m` | GELU, exact `gelu(dense_h_to_4h(x))`: 6 layers × 2,048 neurons | GELU's dip, as GPT-2's: at most about 0.17 | Whole documents. Pythia reads 2,048 positions |

Qwen2.5-1.5B's final norm is `model.norm` (RMSNorm) and its unembedding is tied to the input embedding, as in 0.5B. GPT-2's final norm is `transformer.ln_f` and its MLP norm `ln_2`, which the transcoders' `mlp_in_normalized` site standardises. Pythia-70M's final norm is `gpt_neox.final_layer_norm`, and its unembedding `embed_out` is not tied. Its blocks use a parallel residual: attention and the MLP read the same input. So a layer's MLP doesn't read that layer's heads, and the wiring leaves them out (`openinterpretability/harness/wiring.py`, `parallel_residual`). Its fused `query_key_value` interleaves q, k and v by head.

**Signed-only models.** `meta-llama/Llama-3.1-8B-Instruct` (SwiGLU, 32 layers × 14,336 neurons, grouped-query attention) is listed in `[tool.openinterpretability] signed_models`. CI's runners can't hold it, so CI never runs it, and `open-interpretability next` doesn't explore it. Audit it by hand, on a machine with about 32 GB free: `open-interpretability audit --model meta-llama/Llama-3.1-8B-Instruct …`. Its weights are gated, so your Hugging Face token must have accepted Meta's terms. Then sign each record (`open-interpretability sign`, `docs/development.md`). CI skips a signed record and fails an unsigned one. Its licence asks that published work show "Built with Llama".
