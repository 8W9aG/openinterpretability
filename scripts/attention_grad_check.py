"""Find which models and records SDPA's fused CUDA gradients affect (issue #8777).

#8774 found that SDPA's fused CUDA kernels give wrong gradients for pythia-70m. Their
forward values are correct. Version 0.6.6 fixed it. This script has three commands:

- ``kernels`` finds out which models have the problem. For each model and each batch of
  texts, it computes the gradient of the summed next-token loss at each layer's output.
  It computes it two times on the same device. The first time uses SDPA's default kernel
  choice, and the second uses SDPA's math kernel only (``exact_attention_grads``). It prints
  the relative difference ``‖g_default − g_math‖ / ‖g_math‖`` for each layer. On the CPU
  the two runs use the same kernel, so the difference is zero.
- ``records`` lists the stored experiment records of one model with a field that came
  from gradients on CUDA before 0.6.6. The two fields are ``submission.input_attribution``
  (integrated gradients) and ``verdict.wiring`` (activation wiring). No verdict status or
  gate uses either field.
- ``recompute`` measures ``input_attribution`` again on the CPU for the records it is
  given, and prints the stored and the new summary numbers.
- ``rewrite`` recomputes the listed fields of each record in
  ``docs/analyses/cuda-attention-gradients-records.jsonl`` and writes them into the
  record. It signs each record that had a signature again (#8790). It appends each
  record it rewrote to ``--done``, so a stopped run can resume.

Run ``kernels`` on a CUDA machine:

    uv run python scripts/attention_grad_check.py kernels --device cuda --json out.json
    uv run python scripts/attention_grad_check.py records EleutherAI/pythia-70m --out a.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from openinterpretability.harness.attention_kernels import (  # noqa: E402  (repo root)
    exact_attention_grads,
)

MODELS = (
    "EleutherAI/pythia-70m",
    "openai-community/gpt2",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
)
FIXED_IN = (0, 6, 6)  # the first version that runs gradient passes in the math kernel

# Each batch is one call. The second batch has texts of different lengths, so it has
# padding and an attention mask. The fused kernels for a masked batch differ from the
# ones for a batch with no mask.
BATCHES = (
    ("The capital of France is Paris, and the capital of Italy is",),
    (
        "def add(a, b):\n    return a + b\n\nprint(add(2, 3))",
        "She opened the door, looked at the rain, and decided to stay home for the rest "
        "of the afternoon with a book and a cup of tea.",
        "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12",
    ),
)


def layer_gradients(model, encoded: dict, exact: bool) -> list[torch.Tensor]:
    """Return the gradient of the summed next-token loss at each layer's output.

    Args:
        model: A causal language model.
        encoded: The tokenizer's output: ``input_ids`` and ``attention_mask``.
        exact: Run the pass under ``exact_attention_grads`` (the math kernel on CUDA).

    Returns:
        One gradient for each hidden state that the model returns (the embeddings, then
        each layer), with the padding positions set to zero.
    """
    ids, mask = encoded["input_ids"], encoded["attention_mask"]
    block = exact_attention_grads(ids.device) if exact else nullcontext()
    with torch.enable_grad(), block:
        # The weights take no gradients, so the graph starts at the input embeddings.
        embeds = model.get_input_embeddings()(ids).detach().requires_grad_(True)
        out = model(inputs_embeds=embeds, attention_mask=mask, output_hidden_states=True)
        for state in out.hidden_states:
            state.retain_grad()
        target = ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
        loss = torch.nn.functional.cross_entropy(
            out.logits[:, :-1].flatten(0, 1).float(),
            target.flatten(),
            ignore_index=-100,
            reduction="sum",
        )
        loss.backward()
    keep = mask.unsqueeze(-1).to(out.hidden_states[0].dtype)
    return [(state.grad * keep).detach().float() for state in out.hidden_states]


def relative_gap(default: torch.Tensor, math: torch.Tensor) -> float:
    """Return ``‖default − math‖ / ‖math‖``.

    When ``math`` is zero, the gap is 0.0 if ``default`` is zero too, and ``inf`` if not.

    Args:
        default: The gradient from SDPA's default kernel choice.
        math: The gradient from SDPA's math kernel, the reference.
    """
    norm = math.norm().item()
    diff = (default - math).norm().item()
    if norm > 0:
        return diff / norm
    return 0.0 if diff == 0 else float("inf")


def relative_gaps(model, encoded: dict) -> list[float]:
    """Return the relative gap between the default and the math kernel at each layer.

    Args:
        model: A causal language model.
        encoded: The tokenizer's output: ``input_ids`` and ``attention_mask``.
    """
    default = layer_gradients(model, encoded, exact=False)
    math = layer_gradients(model, encoded, exact=True)
    return [relative_gap(d, m) for d, m in zip(default, math, strict=True)]


def check_model(model, tokenizer, device: torch.device) -> list[dict]:
    """Return the gaps of each batch of ``BATCHES`` for a model already on ``device``.

    Args:
        model: A causal language model on ``device``.
        tokenizer: The model's tokenizer. It is set to pad on the right.
        device: The device that the model is on.
    """
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    batches = []
    for texts in BATCHES:
        encoded = tokenizer(list(texts), return_tensors="pt", padding=True).to(device)
        gaps = relative_gaps(model, dict(encoded))
        batches.append({"texts": len(texts), "gaps": [round(g, 6) for g in gaps]})
    return batches


def _load(name: str, device: torch.device):
    """Load ``name`` in float32 with SDPA attention, with no weight gradients.

    Args:
        name: The model's Hugging Face name.
        device: The device to put the model on.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float32, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    return model, AutoTokenizer.from_pretrained(name)


def kernels(models: list[str], device: torch.device, json_path: Path | None) -> list[dict]:
    """Check each model, print a line for each batch, and write the results if asked.

    Args:
        models: The Hugging Face names of the models.
        device: The device to run them on. Use CUDA to find the problem.
        json_path: Write the results to this file. ``None``: don't write them.
    """
    results = []
    for name in models:
        model, tokenizer = _load(name, device)
        batches = check_model(model, tokenizer, device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        results.append({"model": name, "device": str(device), "batches": batches})
        for i, batch in enumerate(batches):
            row = " ".join(f"{g:.2e}" for g in batch["gaps"])
            print(f"{name} batch {i} ({batch['texts']} texts) max {max(batch['gaps']):.2e}: {row}")
    if json_path:
        json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def _version(text: str | None) -> tuple[int, ...]:
    """``"0.6.5"`` as ``(0, 6, 5)``. An unknown version is ``()``, older than any.

    Args:
        text: The version as a record stores it, or ``None``.
    """
    try:
        return tuple(int(part) for part in (text or "").split("."))
    except ValueError:
        return ()


def _before_fix_on_cuda(environment: dict | None) -> bool:
    """True when the environment ran on CUDA with a version before ``FIXED_IN``.

    Args:
        environment: A record's environment as a dict, or ``None``.
    """
    environment = environment or {}
    on_cuda = str(environment.get("device") or "").startswith("cuda")
    return on_cuda and _version(environment.get("openinterp_version")) < FIXED_IN


def affected_fields(record: dict) -> list[str]:
    """Return the fields of an experiment record that came from fused CUDA gradients.

    Args:
        record: An experiment record as a dict.
    """
    fields = []
    submission = record.get("submission") or {}
    provenance = submission.get("provenance") or {}
    if submission.get("input_attribution") and _before_fix_on_cuda(provenance.get("environment")):
        fields.append("submission.input_attribution")
    verdict = record.get("verdict") or {}
    if verdict.get("wiring") and _before_fix_on_cuda(verdict.get("environment")):
        fields.append("verdict.wiring")
    return fields


def affected_records(wiki: Path, model: str) -> Iterator[dict]:
    """Yield ``{"record": path, "fields": [...]}`` for each affected record of ``model``.

    Args:
        wiki: The wiki folder. The paths are relative to its parent.
        model: The model's Hugging Face name.
    """
    folder = wiki / "experiments" / model.replace("/", "--")
    for path in sorted(folder.rglob("*.json")):
        fields = affected_fields(json.loads(path.read_text(encoding="utf-8")))
        if fields:
            yield {"record": str(path.relative_to(wiki.parent)), "fields": fields}


def records(wiki: Path, model: str, out: Path | None) -> list[dict]:
    """List the affected records of ``model``, print a count of each field, and save them.

    Args:
        wiki: The wiki folder.
        model: The model's Hugging Face name.
        out: Write one JSON line per record to this file. ``None``: don't write them.
    """
    rows = list(affected_records(wiki, model))
    for field in ("submission.input_attribution", "verdict.wiring"):
        print(f"{field}: {sum(field in row['fields'] for row in rows)}")
    print(f"records: {len(rows)}")
    if out:
        out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return rows


def summary(attribution) -> dict:
    """The numbers of an ``InputAttribution`` that the comparison prints.

    Args:
        attribution: An ``InputAttribution``.
    """
    return {
        "mean_distance": attribution.mean_distance,
        "agreement": attribution.ablation_agreement,
        "converged": sum(bool(e.converged) for e in attribution.examples),
        "top_offsets": [e.top[0].offset if e.top else None for e in attribution.examples],
    }


def recompute(paths: list[Path], device: str = "cpu") -> list[dict]:
    """Measure ``input_attribution`` again for each record, and print stored and new.

    Args:
        paths: The experiment records.
        device: The device to measure on.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.harness.input_attribution import input_attribution

    runners: dict[tuple, object] = {}  # load each model, revision and dtype one time only
    rows = []
    for path in paths:
        submission = AuditRecord.model_validate_json(path.read_text(encoding="utf-8")).submission
        env = submission.provenance.environment
        model = submission.identifier.model_name
        key = (model, env.model_revision, env.dtype)
        if key not in runners:
            runners[key] = _load_runner(model, device, env.dtype or "float32", env.model_revision)
        unit = submission.identifier
        new = input_attribution(
            runners[key],
            submission.top_examples,
            unit.layer,
            unit.neuron_idx,
            unit.pole,
            skip_first=bool(submission.first_token_floor),
        )
        row = {
            "record": str(path),
            "stored": summary(submission.input_attribution),
            "new": summary(new),
        }
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def rewrite(device: str, done: Path) -> list[str]:
    """Recompute the listed fields of each listed record, and sign the signed ones again.

    Args:
        device: The device to measure on.
        done: A file with one rewritten record per line. It is read first and appended to.
    """
    from openinterpretability.checking.gradient_rewrite import LIST, parse_list, rewrite_all
    from openinterpretability.checking.signing import (
        ALLOWED_SIGNERS,
        sign_record,
        signing_key,
        verify_record,
    )
    from openinterpretability.cli import _load_runner

    signers = ALLOWED_SIGNERS.read_text(encoding="utf-8")

    def sign(path: Path) -> None:
        """Sign ``path`` with the signing key, and check that the signature verifies.

        Args:
            path: The record file.
        """
        sign_record(path, signing_key())
        verify_record(path, signers)  # raises if the key is not a trusted signer

    def load(key: tuple):
        """Load the model of a runner key on ``device``.

        Args:
            key: The model name, revision, dtype and attention implementation.
        """
        model, revision, dtype, attention = key
        return _load_runner(model, device, dtype, revision, attention)

    finished = set(done.read_text(encoding="utf-8").split()) if done.exists() else set()
    listed = parse_list((ROOT / LIST).read_text(encoding="utf-8"))
    return rewrite_all(listed, load, sign, finished, lambda s: print(s, flush=True), done)


def main(argv: list[str] | None = None) -> int:
    """Run one command: ``kernels``, ``records`` or ``recompute``.

    Args:
        argv: The command-line arguments. ``None``: read them from ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    k = commands.add_parser("kernels", help="Compare the kernels' gradients per model.")
    k.add_argument("--device", default="cuda")
    k.add_argument("--model", action="append", dest="models", help="(repeatable)")
    k.add_argument("--json", type=Path, help="Write the results to this file.")
    r = commands.add_parser("records", help="List the affected records of one model.")
    r.add_argument("model")
    r.add_argument("--wiki", type=Path, default=ROOT / "wiki")
    r.add_argument("--out", type=Path, help="Write one JSON line per record to this file.")
    c = commands.add_parser("recompute", help="Measure input_attribution again.")
    c.add_argument("records", nargs="+", type=Path)
    c.add_argument("--device", default="cpu")
    w = commands.add_parser("rewrite", help="Recompute the listed fields in the records.")
    w.add_argument("--device", default="cpu")
    w.add_argument("--done", type=Path, required=True, help="Log of rewritten records.")
    args = parser.parse_args(argv)
    # The parsers above give each command its arguments. Send them on.
    if args.command == "kernels":
        kernels(args.models or list(MODELS), torch.device(args.device), args.json)
    elif args.command == "records":
        records(args.wiki, args.model, args.out)
    elif args.command == "recompute":
        recompute(args.records, args.device)
    else:
        rewrite(args.device, args.done)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
