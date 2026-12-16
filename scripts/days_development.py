"""The " days" answer and the copy heads' induction scores over Pythia-70m's checkpoints (#5061).

Olsson et al. (2022) find that in-context copying appears in a phase change, at the steps
where induction heads form. Pythia-70m answers "A week has seven days and a year has
twelve" with " days": it copies the first clause's unit (``papers/copy-first-unit/``). The
copy heads of that route are L3/H3, L4/H0 and L4/H7 (#4781). This script asks whether the
copy appears at the same steps as the heads' induction scores.

At each checkpoint in :data:`STEPS`, it loads the model in float32 on the CPU, with eager
attention, and writes one row:

* ``prompts``: for each wrong prompt of ``copy_first_unit.PROMPTS``, the top token, the
  right and copied units' ranks and probabilities, and the gap logit(right) −
  logit(copied). ``heads_off`` is the same with the three copy heads' outputs set to zero.
  ``induction_off`` sets :data:`INDUCTION_HEADS` to zero, and ``both_off`` both sets.
  ``attention`` is the share of the answer position's attention that each head of
  ``copy_first_unit.HEADS`` gives to the copied unit.
* ``heads``: the previous-token, duplicate-token and induction scores of every head, on
  :data:`PATTERN_SEQUENCES` repeated random sequences (``harness.heads.pattern_scores``).
* ``icl``: Olsson et al.'s in-context learning score, the mean loss at token
  :data:`LATE` minus the mean loss at token :data:`EARLY`, on :data:`DOCS` pile-10k
  documents. Below 0, the model predicts better late in a context.

The rows go to ``--out``::

    uv run python scripts/days_development.py --out papers/days-development/results.jsonl
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import click
import torch

MODEL = "EleutherAI/pythia-70m"
# Dense through steps 1,000 to 10,000, where Olsson et al.'s 2.5–5B-token window falls
# (about steps 1,200–2,400 at Pythia's 2M tokens a step), then spread to the end.
STEPS = (0, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000,
         10000, 12000, 16000, 24000, 32000, 64000, 96000, 128000, 143000)  # fmt: skip
# The four heads with the highest induction scores at step 143,000 that are not copy heads
# (L3/H6 0.65, L3/H5 0.62, L3/H1 0.55, L3/H0 0.40), from a first run of this script.
INDUCTION_HEADS = ((3, 6), (3, 5), (3, 1), (3, 0))
TOKENS_PER_STEP = 2_097_152  # Pythia's batch: 1,024 sequences of 2,048 tokens
PATTERN_SEQUENCES = 16  # as harness.heads.scan_head
PATTERN_LENGTH = 32
PATTERN_SEED = 0
EARLY, LATE = 50, 500  # Olsson et al.'s token indices for the in-context learning score
DOCS = 200  # pile-10k documents of at least LATE + 1 tokens
PILE_10K = "NeelNanda/pile-10k"
PILE_10K_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"  # as corpus.source.json pins
PILE_10K_FILE = "data/train-00000-of-00001-4746b8785c874cc7.parquet"


def _copy_first_unit():
    """The ``copy_first_unit`` script, loaded as a module, for its prompts and measures."""
    path = Path(__file__).with_name("copy_first_unit.py")
    spec = importlib.util.spec_from_file_location("copy_first_unit", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("copy_first_unit", module)
    spec.loader.exec_module(module)
    return module


cfu = _copy_first_unit()


def wrong_prompts() -> list[tuple]:
    """The prompts of ``copy_first_unit.PROMPTS`` whose right unit is not the copied unit."""
    return [case for case in cfu.PROMPTS if case[1] != case[2]]


def tokens_seen(step: int) -> int:
    """The training tokens that Pythia has seen at ``step``.

    Args:
        step: The checkpoint's training step.

    Examples:
        >>> tokens_seen(1000)
        2097152000
    """
    return step * TOKENS_PER_STEP


def icl_score(losses: torch.Tensor, early: int = EARLY, late: int = LATE) -> float:
    """The in-context learning score: mean loss at token ``late`` minus at token ``early``.

    Args:
        losses: Per-token losses ``[documents, positions]``. Position ``i`` is the loss of
            predicting token ``i + 1``, so token ``t`` is predicted at position ``t - 1``.
        early: The early token index.
        late: The late token index.

    Examples:
        >>> icl_score(torch.tensor([[1.0, 3.0, 2.0], [1.0, 5.0, 2.0]]), early=2, late=3)
        -2.0
    """
    return round(float(losses[:, late - 1].mean() - losses[:, early - 1].mean()), 5)


def first_lead(rows: list[dict], prompt: str) -> int | None:
    """The first step at which ``prompt``'s right unit leads its copied unit, if any.

    Args:
        rows: Checkpoint rows of this script, in step order.
        prompt: The prompt to read.

    Examples:
        >>> rows = [{"step": 0, "prompts": [{"prompt": "p", "gap": -1.0}]},
        ...         {"step": 1, "prompts": [{"prompt": "p", "gap": 0.5}]}]
        >>> first_lead(rows, "p")
        1
        >>> first_lead(rows[:1], "p") is None
        True
    """
    for row in rows:
        if next(p for p in row["prompts"] if p["prompt"] == prompt)["gap"] > 0:
            return row["step"]
    return None


def documents(tokenizer, count: int = DOCS, length: int = LATE + 1) -> torch.Tensor:
    """The first ``length`` tokens of the first ``count`` pile-10k documents that long.

    Args:
        tokenizer: The model's tokenizer.
        count: Number of documents.
        length: Tokens kept from each document.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(PILE_10K, PILE_10K_FILE, repo_type="dataset", revision=PILE_10K_REVISION)
    out = []
    for text in pq.read_table(path, columns=["text"]).column("text").to_pylist():
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= length:
            out.append(ids[:length])
            if len(out) == count:
                break
    return torch.tensor(out)


@torch.no_grad()
def token_losses(runner, ids: torch.Tensor, batch: int = 20) -> torch.Tensor:
    """Each document's next-token losses: ``[documents, tokens - 1]``.

    Args:
        runner: Loaded model runner.
        ids: Token ids ``[documents, tokens]``.
        batch: Documents per forward pass.
    """
    out = []
    for start in range(0, len(ids), batch):
        chunk = ids[start : start + batch]
        logits = runner.model(input_ids=chunk).logits.float()
        out.append(torch.nn.functional.cross_entropy(
            logits[:, :-1].transpose(1, 2), chunk[:, 1:], reduction="none"))  # fmt: skip
    return torch.cat(out)


def prompt_row(runner, case) -> dict:
    """One wrong prompt's answer, with heads switched off, and the heads' attention.

    Args:
        runner: Loaded model runner with eager attention.
        case: Prompt tuple ``(prompt, right, copied, subject, clause)``.
    """
    prompt, right, copied, _, _ = case
    r, c = cfu.token(runner, right), cfu.token(runner, copied)

    def off(heads):
        """The answer with ``heads``' outputs set to zero.

        Args:
            heads: ``(layer, head)`` pairs to switch off.
        """
        return cfu.answer(runner, cfu.last_logits(runner, prompt, cfu.scaled(runner, heads, 0.0)),
                          r, c)

    return {"prompt": prompt, "right": right, "copied": copied,
            **cfu.answer(runner, cfu.last_logits(runner, prompt), r, c),
            "heads_off": off(cfu.COPY_HEADS), "induction_off": off(INDUCTION_HEADS),
            "both_off": off((*cfu.COPY_HEADS, *INDUCTION_HEADS)),
            "attention": {a["head"]: a["to_unit"] for a in cfu.attention(runner, case)}}  # fmt: skip


def head_rows(runner) -> dict:
    """Every head's pattern scores, keyed ``L<layer>/H<head>``.

    Args:
        runner: Loaded model runner with eager attention.
    """
    from openinterpretability.harness.heads import pattern_scores

    return {f"L{la}/H{h}": {k: round(v, 5) for k, v in pattern_scores(
                runner, la, h, sequences=PATTERN_SEQUENCES, length=PATTERN_LENGTH,
                seed=PATTERN_SEED).items()}
            for la in range(runner.n_layers) for h in range(runner.n_heads)}  # fmt: skip


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--steps", multiple=True, type=int, help="Checkpoints to measure (default STEPS).")
def main(out: Path, steps: tuple[int, ...]) -> None:
    """Measure each checkpoint, and write one row per step.

    Args:
        out: Output JSONL path.
        steps: Checkpoints to measure, or :data:`STEPS` when none is given.
    """
    from openinterpretability.cli import _load_runner

    rows, ids = [], None
    for step in steps or STEPS:
        runner = _load_runner(MODEL, "cpu", "float32", f"step{step}", "eager")
        if ids is None:
            ids = documents(runner.tokenizer)
        losses = token_losses(runner, ids)
        row = {"step": step, "tokens": tokens_seen(step),
               "prompts": [prompt_row(runner, case) for case in wrong_prompts()],
               "heads": head_rows(runner), "icl": icl_score(losses),
               "loss": round(float(losses.mean()), 5)}  # fmt: skip
        rows.append(row)
        days = row["prompts"][1]
        induction = [row["heads"][f"L{la}/H{h}"]["induction_score"] for la, h in cfu.COPY_HEADS]
        click.echo(f"step {step}: {days['top']!r}, gap {days['gap']}, icl {row['icl']}, "
                   f"induction {induction}")  # fmt: skip
        del runner
    rows.append({"table": "setup", "documents": len(ids), "early": EARLY, "late": LATE,
                 "pattern": [PATTERN_SEQUENCES, PATTERN_LENGTH, PATTERN_SEED]})  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    click.echo(f"wrote {len(rows)} rows → {out}")


if __name__ == "__main__":
    main()
