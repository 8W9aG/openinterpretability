"""Measure the data of the fix post's figures that the fix record doesn't keep.

The post (posts/fix/) follows one wrong answer of EleutherAI/pythia-70m: "A week has seven
days and a year has twelve" → " days". This script reads the top next tokens of each of the
post's prompts, on the base model and with the fix's patch applied.

Run it with ``uv run python scripts/fix_post_data.py``. It writes posts/fix/media/data.json.
It takes less than a minute on a laptop CPU.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
OUT = ROOT / "posts/fix/media/data.json"
MODEL = "EleutherAI/pythia-70m"
PATCH = "2b3d2b4ce12440b5b7461f523eec02356657ea1f0d6a0d8424122b8a8de07769"
TOP = 4  # the number of next tokens to keep for each prompt
PROMPTS = (
    "A week has seven days and a year has twelve",
    "A week has seven colours and a year has twelve",
    "A year has twelve",
    "The sun rises in the",
    "A spider has eight legs and a byte has eight",
)


def measure(model, tokenizer) -> dict[str, list]:
    """The top next tokens of each prompt, with their probabilities.

    Args:
        model: The language model.
        tokenizer: The tokenizer of the model.
    """
    import torch

    found = {}
    for prompt in PROMPTS:
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            probs = model(input_ids=ids).logits[0, -1].float().softmax(-1)
        top = probs.topk(TOP)
        found[prompt] = [
            [tokenizer.decode([int(i)]), round(float(p), 4)]
            for i, p in zip(top.indices, top.values, strict=True)
        ]
    return found


def main() -> int:
    """Measure the prompts on both models, and write the data file."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from openinterpretability.patches.export import load_patched

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    before = measure(base, tokenizer)
    with load_patched(PATCH, MODEL) as model:
        after = measure(model, tokenizer)
    data = {"model": MODEL, "patch": PATCH, "before": before, "after": after}
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
