# Running on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/8W9aG/openinterpretability/blob/main/notebooks/colab.ipynb)

A free Colab runtime gives you a GPU for a few hours, which is faster than a laptop CPU for scans. [`notebooks/colab.ipynb`](../notebooks/colab.ipynb) runs the steps on this page in order. This page explains each step and what to choose. [experiments.md](experiments.md) has the full details of every command.

Colab is good for single experiments and for explaining answers. For a long run of experiments, use the loop on your own machine ([README](../README.md#run-an-experiment)). A Colab runtime stops after a time limit, and the loop needs Claude Code and the GitHub CLI.

## 1. Choose a GPU runtime

Open **Runtime → Change runtime type**, and choose a GPU, for example a T4 on the free tier. Then check it:

```python
!nvidia-smi
```

Pass `--device cuda` to each command. `--device auto` also finds a free CUDA GPU, but its checks are tested only with simulated `nvidia-smi` output ([Devices](experiments.md#devices)).

## 2. Install from git

Clone the repository, then install it in editable mode:

```python
!git clone --filter=blob:none https://github.com/8W9aG/openinterpretability.git
%cd openinterpretability
!pip install -q -e .
```

- **Keep Colab's torch.** Colab comes with a CUDA build of torch. The package asks only for `torch>=2.2`, so pip keeps that build. Don't add `--extra-index-url https://download.pytorch.org/whl/cpu`, which is for CPU-only machines.
- **Why a clone.** Some commands read the registry in `wiki/`, so they need a clone ([Running outside a clone](development.md#running-outside-a-clone)). The flag `--filter=blob:none` downloads each file only when a command reads it, because the full history is about 1 GB.
- **Without a clone.** `pip install open-interpretability` installs the package from PyPI. Then only the commands that read no repository file work.

Check that torch sees the GPU:

```python
import torch

print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

## 3. Store keys in Colab secrets

Open the key icon in the left bar, and add each key as a secret. Give the notebook access to it. Never type a key into a cell, because the notebook keeps what a cell shows.

- **`HF_TOKEN`** is optional. Without it, model downloads from Hugging Face are anonymous and have a lower rate limit.
- **An LLM key** is needed only to propose and review through an API, for example `ANTHROPIC_API_KEY` ([Choosing the LLMs](experiments.md#choosing-the-llms)).

```python
import contextlib
import os

from google.colab import userdata

for name in ("HF_TOKEN", "ANTHROPIC_API_KEY"):
    with contextlib.suppress(userdata.SecretNotFoundError):
        os.environ[name] = userdata.get(name)
```

**With no LLM key,** use answer files. `audit --evidence-out` writes the proposer's prompt and stops. Paste that prompt into any chat model, and save its JSON answer as a file. Then `audit --evidence … --hypothesis …` reads the file. The review works the same way, with `review --emit-prompt` and `review --probes`. Pass the name of the model that wrote each answer, as `--agent-model external/<name>`, because the record keeps it.

## 4. Build the scan corpus

Almost every record in the registry scanned the same corpus. Build it byte for byte, so that your scans compare with the registry's ([The scan corpus](experiments.md#the-scan-corpus)):

```python
!open-interpretability corpus --dataset pile-10k --first --ascii --revision 127bfedcd5047750df5ccf3a12979a47bfa0bafa --out corpus.jsonl
```

## 5. Choose a model and a dtype

The configured models are GPT-2 small, Pythia-70m, Qwen2.5-0.5B and Qwen2.5-1.5B. In float32, Qwen2.5-1.5B's weights take 6.2 GB, and the others take less. So each one fits the 16 GB of a T4 ([Memory](experiments.md#memory)). Those figures were measured on a CPU. CUDA isn't measured yet, so Colab's figures may differ. A free runtime also has about 12 GB of system memory, which a Qwen2.5-1.5B scan comes close to.

- **float32 for registry records.** A record pins its dtype, and `reproduce` checks it in the same dtype. Most records are float32, which is the default.
- **float16 only to save memory.** `--dtype float16` halves the weights. Its numbers differ a little from float32's, so use it to explore, not for a record that you contribute.
- **Not bfloat16 on a T4.** A T4 has no fast bfloat16 arithmetic. An A100 or L4 has it.

## 6. Run something

Explain the model's answer to one prompt. This calls no LLM:

```python
!open-interpretability explain "The sun rises in the" --device cuda
```

Scan a random neuron, and write the proposer's prompt, with no LLM:

```python
!open-interpretability audit --model Qwen/Qwen2.5-0.5B --random --corpus corpus.jsonl --device cuda --evidence-out exchange/ev.json
```

With an LLM key, `audit` without `--evidence-out` also asks the proposer, and `verify` runs the review ([Running it yourself](experiments.md#running-it-yourself)).

## 7. Save the results before the runtime resets

A Colab runtime deletes its files when it stops. Each record goes to `wiki/`, and each submission to `submissions/`. Save them before you close the tab, in one of two ways:

- **Copy them to Google Drive:**

  ```python
  from google.colab import drive
  drive.mount("/content/drive")
  !mkdir -p /content/drive/MyDrive/openinterpretability
  # only the files written since the clone: wiki/ also holds the whole registry
  !find wiki submissions exchange -type f -newer pyproject.toml -exec cp --parents {} /content/drive/MyDrive/openinterpretability/ \;
  ```

  Then copy them into a clone on your own machine, and open a pull request from there ([Contributing a result](experiments.md#contributing-a-result)).

- **Download them:** `!find wiki submissions exchange -type f -newer pyproject.toml | zip results.zip -@`, then download `results.zip` from the file panel.

A record is written once and never changed. The commands copy each new record with its page, and CI checks that the two match.
