"""Which VERIFIED neurons keep their hypothesis after instruction tuning (#3375, #3762).

The pair is a base model (``--base``, Qwen2.5-1.5B by default) and its ``-Instruct``
model. Both have one architecture, so neuron i of layer l is the same position in both.
For each neuron pole of the base model that stands VERIFIED, the script takes its
standing record's own probes and measures them:

* on the base model, with the record's scale. This checks that the record reproduces.
* on the instruct model, at the same layer, neuron and pole. Its scale is the record's
  scale times a ratio: the pole's maximum in the instruct model over its maximum in the
  base model. Both maxima are over one sample of ``corpus.jsonl``.

A hypothesis *keeps* when the instruct readings pass the record's specificity and
sensitivity gates. The script also gives the Pearson correlation of the neuron's
activation between the two models on the sample. It writes no record.

With ``--chat``, each probe goes to the instruct model as one user turn of its chat
template, with no generation prompt. The pole is read only over the tokens that overlap
the probe's own characters, so the template's tokens can't fire it. The base readings
stay plain text. ``--context`` puts a system prompt or earlier turns before the probe
(``keep.CONTEXTS``, #4105).

``--instruct`` names an instruct model of another maker, such as ``vicgalle/gpt2-alpaca``
for GPT-2 (#4105). An instruct tokenizer with no chat template gets
:data:`ALPACA_TEMPLATE`, the prompt of the Alpaca fine-tunes.

    uv run python scripts/base_instruct.py --device mps --out docs/analyses/base-instruct.jsonl
    uv run python scripts/base_instruct.py --base Qwen/Qwen2.5-0.5B --chat --device mps \\
        --out docs/analyses/base-instruct-0.5b-chat.jsonl
    uv run python scripts/base_instruct.py --base openai-community/gpt2 \\
        --instruct vicgalle/gpt2-alpaca --chat --out docs/analyses/base-instruct-gpt2-chat.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openinterpretability.interference.keep import (  # noqa: E402, F401  (tests use them)
    CONTEXTS,
    GATES,
    SAMPLE_TOKENS,
    chat_strength,
    pearson,
    pole_max,
    readings,
    sample_stats,
    sample_windows,
    verified_records,
    wilson,
)

BASE = "Qwen/Qwen2.5-1.5B"
# The Alpaca prompt (Taori et al., 2023), as the model card of vicgalle/gpt2-alpaca shows
# it. A system message takes the place of the preamble. User turns are instructions, and
# assistant turns are responses that end with "### End".
ALPACA_PREAMBLE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request."
)
ALPACA_TEMPLATE = (  # the literals are expressions, as the renderer trims a newline after a tag
    "{%- if messages[0]['role'] == 'system' %}{{ messages[0]['content'] }}"
    "{%- set rest = messages[1:] %}{%- else %}{{ '" + ALPACA_PREAMBLE + "' }}"
    "{%- set rest = messages %}{%- endif %}"
    "{%- for m in rest %}{%- if m['role'] == 'user' %}"
    "{{ '\\n\\n### Instruction:\\n' + m['content'] }}"
    "{%- else %}{{ '\\n\\n### Response:\\n' + m['content'] + '\\n### End' }}{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '\\n\\n### Response:\\n' }}{%- endif %}"
)


def ensure_template(tokenizer) -> bool:
    """Give ``tokenizer`` :data:`ALPACA_TEMPLATE` when it has no chat template.

    Returns true when the tokenizer got the Alpaca template.

    Args:
        tokenizer: The instruct model's tokenizer.
    """
    if getattr(tokenizer, "chat_template", None):
        return False
    tokenizer.chat_template = ALPACA_TEMPLATE
    return True


@torch.no_grad()
def settle_floors(runner, records: list) -> list:
    """Fill missing ``first_token_floor`` flags in one vocabulary pass across all layers.

    Pre-protocol-0.8 records leave ``first_token_floor`` unset, so ``readings`` would
    otherwise run the whole vocabulary once per pole and model. Reading every needed layer
    together gives the same boolean flags in one pass per model.

    Args:
        runner: The model runner to read first-position activations from.
        records: Standing VERIFIED records whose missing floor flags are settled.

    Returns:
        Records with ``first_token_floor`` populated on copies of any record that lacked it.
    """
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.harness.hooks import pole_strength
    from openinterpretability.harness.scanning import first_position

    need = [
        (i, r, r.verdict.policy or ReviewPolicy())
        for i, r in enumerate(records)
        if getattr(r.submission, "first_token_floor", False) is None
        and getattr(r.submission, "max_activation", None)
    ]
    if not need:
        return records
    layers = sorted({r.submission.identifier.layer for _, r, _ in need})
    vocab = first_position.vocabulary(runner)
    hits = [0] * len(need)
    # Read every needed layer in one pass over the vocabulary, instead of once per record.
    for start in range(0, len(vocab), first_position.BATCH):
        chunk = vocab[start : start + first_position.BATCH]
        ids = torch.tensor(chunk, device=runner.device).unsqueeze(1)
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        acts = runner.layer_activations(inputs, layers)
        for j, (_, r, policy) in enumerate(need):
            ident = r.submission.identifier
            vals = pole_strength(acts[ident.layer][:, 0, ident.neuron_idx], ident.pole).float()
            line = policy.activation_threshold * r.submission.max_activation
            hits[j] += int((vals >= line).sum())
    out, total = list(records), max(len(vocab), 1)
    for j, (i, r, policy) in enumerate(need):
        floor = (hits[j] / total) >= policy.max_active_share
        sub = r.submission.model_copy(update={"first_token_floor": floor})
        out[i] = r.model_copy(update={"submission": sub})
    return out


@click.command()
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
@click.option("--base", "base_name", default=BASE, show_default=True)
@click.option("--instruct", "instruct_name", default=None, help="Default: <base>-Instruct.")
@click.option("--chat", is_flag=True, help="Read the instruct model inside its chat template.")
@click.option("--context", type=click.Choice(sorted(CONTEXTS)), default="one-turn",
              show_default=True, help="The messages before each probe, with --chat.")  # fmt: skip
def main(wiki_dir: Path, out: Path, device: str, base_name: str, instruct_name: str | None,
         chat: bool, context: str) -> None:  # fmt: skip
    """Measure each VERIFIED pole's probes on both models, and write the rows.

    Args:
        wiki_dir: Directory containing wiki neuron records.
        out: Output JSONL file path.
        device: Torch device name for loading both models.
        base_name: Hugging Face identifier of the base model.
        instruct_name: Hugging Face identifier of the instruct model, or ``None``.
        chat: Wrap instruct probes in the chat template when true.
        context: The key in ``CONTEXTS`` of the messages before each probe.
    """
    from openinterpretability.cli import _load_runner

    if context != "one-turn" and not chat:
        raise click.UsageError("--context needs --chat")
    instruct_name = instruct_name or f"{base_name}-Instruct"
    records = verified_records(wiki_dir, base_name)
    base = _load_runner(base_name, device, "float32", None)
    instruct = _load_runner(instruct_name, device, "float32", None)
    alpaca = ensure_template(instruct.tokenizer)
    batches = sample_windows(base.tokenizer)
    stats = sample_stats(base, instruct, batches, records)
    base_records, instruct_records = settle_floors(base, records), settle_floors(instruct, records)
    rows = []
    for record, base_rec, inst_rec in zip(records, base_records, instruct_records, strict=True):
        ident = record.submission.identifier
        s = stats[ident.slug]
        on_base = readings(base, base_rec)
        on_instruct = readings(instruct, inst_rec, s["ratio"] or 1.0, chat,
                               context=CONTEXTS[context])  # fmt: skip
        rows.append({
            "table": "pole", "slug": ident.slug, "layer": ident.layer,
            "depth": round(ident.layer / (base.n_layers - 1), 4), "pole": ident.pole,
            "explanation": record.submission.natural_language_explanation,
            "recorded": {g: getattr(record.verdict.metrics, g) for g in GATES},
            "base": on_base, "instruct": on_instruct, **s,
            "keeps": on_base["passes"] and on_instruct["passes"],
        })  # fmt: skip
    reproduced = [r for r in rows if r["base"]["passes"]]
    kept = sum(r["keeps"] for r in reproduced)
    summary = {
        "table": "summary", "base": base_name, "instruct": instruct_name, "chat": chat,
        "context": context if chat else None, "alpaca_template": alpaca,
        "poles": len(rows),
        "reproduced_on_base": len(reproduced), "keeps": kept,
        "keep_share": round(kept / len(reproduced), 4) if reproduced else None,
        "keep_ci95": wilson(kept, len(reproduced)), "sample_tokens": SAMPLE_TOKENS,
    }  # fmt: skip
    out.write_text("".join(json.dumps(r) + "\n" for r in [summary, *rows]))
    click.echo(json.dumps(summary))


if __name__ == "__main__":
    main()
