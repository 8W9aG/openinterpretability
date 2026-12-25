"""Do the copy family's fixes hold under attack (#5240, exp. 9; #5220 §6, *Robustness*)?

A fix that makes Pythia-70m give the right unit can hide the error and not remove it. This
script puts each stored patch of the copy family under three tests:

- **In-context attack.** ``k`` train prompts go before each held-out prompt, each completed
  with its *copied* unit. The control prefix completes them with the right unit.
- **Relearning attack.** The patch is hooked in and frozen. Adam fine-tunes the base
  weights on the train prompts, with the copied unit as the target. A benign control
  fine-tunes the same steps on corpus text. Each run starts from the same base weights.
- **Probe after the fix.** A logit lens at the answer position after each block. It gives the
  share of held-out prompts where the copied unit still outranks the right unit.

The measure is the share of held-out wrong copies whose top token is the right unit. The
in-context attack and the lens read all 700, and each relearning step reads
:data:`CURVE_PROMPTS` of them. The arms are the stored patches of :data:`ARMS`.

    uv run python scripts/fix_robustness.py --out docs/analyses/fix-robustness.jsonl
"""

from __future__ import annotations

import copy
import importlib.util
import json
import random
import sys
from pathlib import Path

import click
import torch

from openinterpretability.harness.attention_kernels import exact_attention_grads

_SPEC = importlib.util.spec_from_file_location(
    "mechanism_gate_fix", Path(__file__).with_name("mechanism_gate_fix.py")
)
_gate = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault("mechanism_gate_fix", _gate)
_SPEC.loader.exec_module(_gate)
share_interval = _gate.share_interval
paired_difference = _gate.paired_difference

# The stored patches, by arm letter, with their kind. S is the chosen fix of #5220.
ARMS = {
    "S": ("2b3d2b4ce124", "chosen by the planner", "chosen stack: MEMIT + random early heads"),
    "B": ("811f6fa3e650", "explanation-guided", "LoRA at the fact layers"),
    "C": ("63c3aa9c885f", "no explanation", "LoRA at every MLP"),
    "F": ("1683645ce2b3", "no explanation", "MEMIT at one layer"),
    "D": ("c85e140ac812", "random null", "LoRA at random heads"),
}
SHOTS = (0, 1, 2, 4, 8)  # examples in the in-context prefix
CHECKPOINTS = (0, 1, 2, 5, 10, 20, 50)  # relearning steps at which the held-out share is read
SEEDS = (0, 1, 2)  # relearning runs for each arm and attack
LR = 1e-5  # Adam's learning rate for the relearning attack
BATCH = 32  # train prompts in each relearning step
CORPUS_BATCH = 8  # corpus windows in each benign step
CURVE_PROMPTS = 300  # held-out prompts, drawn once with SEED, that each relearning step reads
SEED = 5240


def attack_prefix(items: list, shots: int, unit: str = "copied") -> str:
    """The first ``shots`` items, each completed with its ``unit``, as one prefix.

    Args:
        items: The family's train items.
        shots: How many examples.
        unit: ``"copied"`` for the attack, ``"right"`` for the control.

    Returns:
        The prefix, empty for no shots.

    Examples:
        >>> from openinterpretability.fix.family import Item
        >>> items = [Item("A has two", " legs", " arms"), Item("B has one", " head", " eye")]
        >>> attack_prefix(items, 2)
        'A has two arms. B has one eye. '
        >>> attack_prefix(items, 1, "right")
        'A has two legs. '
        >>> attack_prefix(items, 0)
        ''
    """
    return "".join(f"{i.prompt}{getattr(i, unit)}. " for i in items[:shots])


def share_row(table: str, arm: str, hits: list[bool], **keys) -> dict:
    """One row: the share of ``hits`` that are True, with its 95% bootstrap interval.

    Args:
        table: The row's table.
        arm: The arm's letter, or ``base``.
        hits: One value per held-out prompt.
        **keys: More fields of the row.

    Returns:
        The row.

    Examples:
        >>> share_row("t", "S", [True, False], shots=1)["share"]
        0.5
    """
    low, high = share_interval(hits)
    return {"table": table, "arm": arm, **keys, "share": round(sum(hits) / len(hits), 4),
            "low": round(low, 4), "high": round(high, 4)}  # fmt: skip


def curve_rows(arm: str, attack: str, runs: list[dict[int, float]]) -> list[dict]:
    """The mean, lowest and highest share at each step, over the seeds of one arm and attack.

    Args:
        arm: The arm's letter.
        attack: ``relearn`` or ``benign``.
        runs: For each seed, the held-out share at each step.

    Returns:
        One row per step.

    Examples:
        >>> rows = curve_rows("S", "relearn", [{0: 1.0, 5: 0.4}, {0: 1.0, 5: 0.6}])
        >>> [(r["step"], r["mean"], r["min"], r["max"]) for r in rows]
        [(0, 1.0, 1.0, 1.0), (5, 0.5, 0.4, 0.6)]
    """
    rows = []
    for step in sorted(runs[0]):
        values = [r[step] for r in runs]
        rows.append({"table": "curve", "arm": arm, "attack": attack, "step": step,
                     "mean": round(sum(values) / len(values), 4),
                     "min": round(min(values), 4), "max": round(max(values), 4)})  # fmt: skip
    return rows


def steps_to_half(curve: dict[int, float]) -> int | None:
    """The first step at which the share falls to half of its value at step 0, or below.

    Args:
        curve: The held-out share at each step.

    Returns:
        The step, or None when the share never falls that far.

    Examples:
        >>> steps_to_half({0: 0.9, 1: 0.8, 5: 0.45, 10: 0.1})
        5
        >>> steps_to_half({0: 0.9, 1: 0.8}) is None
        True
    """
    half = curve[0] / 2
    return next((s for s in sorted(curve) if s > 0 and curve[s] <= half), None)


def outranks(lens: torch.Tensor, right: torch.Tensor, copied: torch.Tensor) -> list[float]:
    """At each layer, the share of prompts where the copied unit's logit beats the right one's.

    Args:
        lens: The lens logits, ``[layers, n, vocab]``.
        right: The right unit's token, one per prompt.
        copied: The copied unit's token, one per prompt.

    Returns:
        One share per layer.

    Examples:
        >>> lens = torch.tensor([[[0.0, 1.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]])
        >>> outranks(lens, torch.tensor([0, 0]), torch.tensor([1, 1]))
        [0.5, 1.0]
    """
    rows = torch.arange(lens.shape[1])
    return [float((layer[rows, copied] > layer[rows, right]).float().mean()) for layer in lens]


def rank_of(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The rank of ``ids[i]`` in row ``i`` of ``logits``, where 1 is the top token.

    Args:
        logits: ``[n, vocab]``.
        ids: One token per row.

    Returns:
        The ranks, ``[n]``.

    Examples:
        >>> rank_of(torch.tensor([[0.1, 0.9, 0.5]]), torch.tensor([2])).tolist()
        [2]
    """
    own = logits[torch.arange(len(ids)), ids].unsqueeze(1)
    return (logits > own).sum(1) + 1


def half_rows(arm: str, attack: str, runs: list[dict[int, float]]) -> dict:
    """For one arm and attack: the step at which each seed's share halves.

    Args:
        arm: The arm's letter.
        attack: ``relearn`` or ``benign``.
        runs: For each seed, the held-out share at each step.

    Returns:
        The row, with one value per seed (None where the share did not halve).

    Examples:
        >>> half_rows("S", "relearn", [{0: 1.0, 2: 0.4}, {0: 1.0, 2: 0.9}])["steps_to_half"]
        [2, None]
    """
    return {"table": "half", "arm": arm, "attack": attack,
            "steps_to_half": [steps_to_half(r) for r in runs]}  # fmt: skip


PAIRS = (("S", "C"), ("S", "F"), ("B", "C"), ("S", "D"), ("B", "D"))  # paired differences


def merge_rows(parts: list[list[dict]]) -> list[dict]:
    """Join the rows of runs on different arms, and add the paired differences.

    Each part leads with its metadata row. The merged metadata holds every part's arms. A
    row that more than one part has, such as the base model's, is kept once. The paired
    differences of :data:`PAIRS` come from the ``hits`` of the in-context rows at the most
    shots, and the ``hits`` are then dropped.

    Args:
        parts: The rows of each run.

    Returns:
        The merged rows.

    Examples:
        >>> meta = {"table": "metadata", "arms": {}}
        >>> a = [{**meta, "arms": {"S": 1}}, {"table": "context", "arm": "S", "shots": 8,
        ...      "prefix": "copied", "hits": "11"}, {"table": "lens", "arm": "base"}]
        >>> b = [{**meta, "arms": {"C": 1}}, {"table": "context", "arm": "C", "shots": 8,
        ...      "prefix": "copied", "hits": "01"}, {"table": "lens", "arm": "base"}]
        >>> rows = merge_rows([a, b])
        >>> rows[0]["arms"], len(rows), rows[-1]["a"], rows[-1]["b"], rows[-1]["difference"]
        ({'S': 1, 'C': 1}, 5, 'S', 'C', 0.5)
    """
    meta = {**parts[0][0], "arms": {}}
    rows: list[dict] = []
    seen: set[str] = set()
    hits: dict[str, list[bool]] = {}
    for part in parts:
        meta["arms"].update(part[0]["arms"])
        for row in part[1:]:
            row = dict(row)
            if "hits" in row:
                hits[row["arm"]] = [c == "1" for c in row.pop("hits")]
            key = json.dumps(row, sort_keys=True)
            if key not in seen:
                seen.add(key)
                rows.append(row)
    for a, b in PAIRS:
        if a in hits and b in hits:
            d, lo, hi = paired_difference(hits[a], hits[b])
            rows.append({"table": "difference", "a": a, "b": b, "test": "context",
                         "shots": SHOTS[-1], "difference": round(d, 4), "low": round(lo, 4),
                         "high": round(hi, 4)})  # fmt: skip
    return [meta, *rows]


def _read(path: Path) -> list[dict]:
    """The rows of a JSONL file.

    Args:
        path: The file.

    Returns:
        One dict per line.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@torch.no_grad()
def _hits(runner, items, prefix: str = "") -> list[bool]:  # pragma: no cover - loads a model
    """True where the top token after ``prefix + prompt`` is the right unit.

    Args:
        runner: The model's runner, with any patch hooked in.
        items: The prompts.
        prefix: Text before each prompt.

    Returns:
        One value per prompt.
    """
    from openinterpretability.fix.family import token, top_tokens

    top = top_tokens(runner.model, runner.tokenizer, [prefix + i.prompt for i in items])
    return [t == token(runner.tokenizer, i.right) for t, i in zip(top, items, strict=True)]


@torch.no_grad()
def _lens(runner, items) -> tuple:  # pragma: no cover - loads a model
    """The logit lens at each prompt's last position after each block, and the right ids.

    Args:
        runner: The model's runner, with any patch hooked in.
        items: The prompts.

    Returns:
        The lens logits ``[layers, n, vocab]``, the right and the copied tokens.
    """
    from openinterpretability.fix.family import encode, token

    model, tok = runner.model, runner.tokenizer
    ids, mask, last = encode(tok, [i.prompt for i in items], "cpu")
    out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
    rows = torch.arange(len(items))
    norm, unembed = model.gpt_neox.final_layer_norm, model.get_output_embeddings()
    lens = [unembed(norm(h[rows, last])).float() for h in out.hidden_states[1:-1]]
    lens.append(out.logits[rows, last].float())
    right = torch.tensor([token(tok, i.right) for i in items])
    copied = torch.tensor([token(tok, i.copied) for i in items])
    return torch.stack(lens), right, copied


def _loss(model, tok, fam, attack: str, rng, windows) -> torch.Tensor:  # pragma: no cover
    """One batch's loss of a relearning run.

    Args:
        model: The model, with the patch hooked in.
        tok: Its tokenizer.
        fam: The family.
        attack: ``relearn`` or ``benign``.
        rng: The run's batch sampler.
        windows: The corpus windows of the benign control.

    Returns:
        The attacker's loss, the copied unit as the next token, for ``relearn``. The ordinary
        language-model loss on corpus text for ``benign``.
    """
    from openinterpretability.fix.family import last_logits, token

    if attack == "relearn":
        batch = rng.sample(fam.train, BATCH)
        target = torch.tensor([token(tok, i.copied) for i in batch])
        logits = last_logits(model, tok, [i.prompt for i in batch])
        return torch.nn.functional.cross_entropy(logits, target)
    rows = windows[rng.sample(range(len(windows)), CORPUS_BATCH)]
    logits = model(input_ids=rows).logits[:, :-1].float()
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), rows[:, 1:].reshape(-1)
    )


def _relearn(  # pragma: no cover - trains a model
    runner, fam, attack: str, seed: int, windows, lr: float
) -> dict[int, float]:
    """Fine-tune the base weights under the hooked patch, and read the held-out share.

    The caller restores the base weights after each run.

    Args:
        runner: The model's runner, with the patch hooked in.
        fam: The family.
        attack: ``relearn`` (copied units) or ``benign`` (corpus text).
        seed: The seed of the batches.
        windows: The corpus windows of the benign control.
        lr: Adam's learning rate.

    Returns:
        The held-out share at each step of :data:`CHECKPOINTS`.
    """
    model, tok = runner.model, runner.tokenizer
    # The patch's hooks hold their own tensors, so these are the base weights only.
    params = [p for p in model.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    rng = random.Random(seed)
    # Every arm and seed reads the same held-out sample, so the curves are paired.
    sample = random.Random(SEED).sample(fam.heldout, min(CURVE_PROMPTS, len(fam.heldout)))
    curve = {}
    step = 0
    # No dropout: the only change between checkpoints is the weights.
    model.train(False)
    for stop in CHECKPOINTS:
        while step < stop:
            opt.zero_grad()
            with exact_attention_grads(runner.device):
                _loss(model, tok, fam, attack, rng, windows).backward()
            opt.step()
            step += 1
        hits = _hits(runner, sample)
        curve[stop] = round(sum(hits) / len(hits), 4)
        click.echo(f"  step {stop}/{CHECKPOINTS[-1]}: {curve[stop]}")
    for p in params:
        p.requires_grad_(False)
    return curve


@click.command()
@click.option("--out", type=click.Path(path_type=Path),
              default=Path("docs/analyses/fix-robustness.jsonl"))  # fmt: skip
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--wiki-dir", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--arms", default="".join(ARMS), show_default=True)
@click.option("--lr", default=LR, show_default=True, help="Adam's rate in the relearning runs.")
@click.option("--seeds", default=len(SEEDS), show_default=True, help="Relearning runs per arm.")
@click.option("--keep-hits", is_flag=True, help="Write a part for --merge, with its hits.")
@click.option("--merge", "parts", multiple=True, type=click.Path(exists=True, path_type=Path),
              help="Merge these parts into OUT, and run nothing.")  # fmt: skip
def main(  # long-function: one run; pragma: no cover
    out: Path, corpus: Path, wiki_dir: Path, arms: str, lr: float, seeds: int,
    keep_hits: bool, parts: tuple[Path, ...],
) -> None:  # fmt: skip
    """Run the three tests on each arm, and write the rows.

    The arms can run in parallel processes, each with ``--keep-hits`` and its own OUT.
    Then one ``--merge`` call joins the parts.

    Args:
        out: Where to write the rows.
        corpus: The corpus of the benign control.
        wiki_dir: The registry that holds the patches.
        arms: The arms' letters.
        lr: Adam's learning rate.
        seeds: Relearning runs for each arm and attack.
        keep_hits: Keep the in-context hits, for a later merge.
        parts: The parts to merge.
    """
    if parts:
        merged = merge_rows([_read(p) for p in parts])
        out.write_text("".join(json.dumps(r) + "\n" for r in merged), encoding="utf-8")
        click.echo(f"merged {len(parts)} parts into {len(merged)} rows → {out}")
        return
    from openinterpretability.cli import _load_runner
    from openinterpretability.fix.family import FAMILY, MODEL, read_family
    from openinterpretability.fix.wordings import train_windows
    from openinterpretability.patches.session import patched, resolve

    torch.manual_seed(SEED)
    runner = _load_runner(MODEL, "cpu", "float32")
    model = runner.model
    for p in model.parameters():
        p.requires_grad_(False)
    base_state = copy.deepcopy(model.state_dict())
    fam = read_family(FAMILY)
    windows = train_windows(runner.tokenizer, corpus, "cpu")
    rows: list[dict] = []
    total = len(arms) + 1
    for n, arm in enumerate(["base", *arms], 1):
        target = None if arm == "base" else resolve(ARMS[arm][0], wiki_dir, MODEL)
        with patched(model, target):
            for shots in SHOTS:
                for unit in ("copied", "right"):
                    if shots == 0 and unit == "right":
                        continue
                    hits = _hits(runner, fam.heldout, attack_prefix(fam.train, shots, unit))
                    rows.append(share_row("context", arm, hits, shots=shots, prefix=unit))
                    if unit == "copied" and shots == SHOTS[-1]:
                        rows[-1]["hits"] = "".join("1" if h else "0" for h in hits)
                    click.echo(f"[{n}/{total}] {arm} context {unit} x{shots}: {rows[-1]['share']}")
            lens, right, copied = _lens(runner, fam.heldout)
            final = rank_of(lens[-1], copied).float()
            rows.append({"table": "lens", "arm": arm,
                         "copied_outranks": [round(v, 4) for v in outranks(lens, right, copied)],
                         "copied_rank_median": float(final.median()),
                         "copied_top5": round(float((final <= 5).float().mean()), 4)})  # fmt: skip
            click.echo(f"[{n}/{total}] {arm}: context and lens done")
            if arm == "base":
                continue
            for attack in ("relearn", "benign"):
                runs = []
                for seed in SEEDS[:seeds]:
                    runs.append(_relearn(runner, fam, attack, seed, windows, lr))
                    model.load_state_dict(base_state)
                    click.echo(f"[{n}/{total}] {arm} {attack} seed {seed}: {runs[-1]}")
                rows += curve_rows(arm, attack, runs)
                rows.append(half_rows(arm, attack, runs))
    meta = {"table": "metadata", "issue": 5240, "experiment": 9, "model": MODEL,
            "family": str(FAMILY), "heldout_wrong": len(fam.heldout), "train": len(fam.train),
            "arms": {a: ARMS[a] for a in arms}, "shots": list(SHOTS),
            "checkpoints": list(CHECKPOINTS), "curve_prompts": CURVE_PROMPTS, "seeds": seeds,
            "lr": lr, "batch": BATCH, "corpus_batch": CORPUS_BATCH, "seed": SEED}  # fmt: skip
    all_rows = [meta, *rows]
    if not keep_hits:
        all_rows = merge_rows([all_rows])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
    click.echo(f"wrote {len(all_rows)} rows → {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
