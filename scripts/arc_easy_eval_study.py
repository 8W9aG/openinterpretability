"""Run the 100-item ARC-Easy whole-evaluation fix study on Pythia-70m (#5238).

Loads the pinned ARC-Easy test split through ``capability.run.read_items`` and draws 100
items. Computes gradient times activation routes on ``EleutherAI/pythia-70m`` and runs
``fix.eval_run.run_evaluation_fix``. Writes text-free results so no ARC-Easy text enters
the repository.
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

import torch

from openinterpretability.capability.definitions import ARC_EASY_STOP, Question
from openinterpretability.capability.run import encode, read_items, read_targets, winning_option
from openinterpretability.cli import _load_runner
from openinterpretability.fix.eval_run import run_evaluation_fix
from openinterpretability.fix.measures import text_change
from openinterpretability.harness.attention_kernels import exact_attention_grads
from openinterpretability.interference import traffic as tf
from openinterpretability.interference.keep import sample_windows
from openinterpretability.patches.history import replay
from openinterpretability.patches.store import PatchStore

MODEL = "EleutherAI/pythia-70m"
SEED = 5238
SAMPLE_N = 100
TOP_UNITS = 12
LENS_TOP_K = 10
KL_TOKENS = 2000


def _pick_wrong_option(model, tokenizer, q: Question) -> str:
    """Return the highest-probability wrong option for ``q`` on ``model``.

    Args:
        model: Base causal language model.
        tokenizer: Matching tokenizer.
        q: ARC-Easy question with options and right index.

    Returns:
        Text of the strongest competing wrong option.
    """
    wrong = [opt for i, opt in enumerate(q.options) if i != q.right]
    return wrong[
        winning_option(read_targets(model, [encode(tokenizer, q.context, opt) for opt in wrong]))
    ]


def _top_mlp_route(  # long-function: one pass
    model, tokenizer, prompt: str, ans: str, wrong: str, top_k: int = TOP_UNITS
) -> tuple[list[str], bool]:
    """Compute top-k MLP neuron attributions for the answer-vs-wrong logit margin.

    Args:
        model: Base Pythia model.
        tokenizer: Matching tokenizer.
        prompt: Input prompt text.
        ans: Right option text.
        wrong: Strongest competing wrong option text.
        top_k: Number of attributed neurons to return.

    Returns:
        ``(route_slugs, answer_in_logit_lens)``.
    """
    dev = next(model.parameters()).device
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device=dev)
    acts: list[tuple[int, torch.Tensor]] = []
    handles = []

    def _capture(layer_idx: int):
        """Register a hook that retains gradients on one MLP activation tensor.

        Args:
            layer_idx: Zero-based transformer layer index.
        """

        def _hook(_mod, _inp, out):
            """Retain gradients and store the activation tensor.

            Args:
                _mod: Hooked activation module.
                _inp: Module input tuple.
                out: Activation output tensor.
            """
            out.retain_grad()
            acts.append((layer_idx, out))

        return _hook

    # Hook every MLP activation so one backward pass attributes all layers at once.
    for idx, layer in enumerate(model.gpt_neox.layers):
        handles.append(layer.mlp.act.register_forward_hook(_capture(idx)))
    try:
        # Share the prompt embeddings so gradients combine even for a common first token.
        embeds = model.gpt_neox.embed_in(ids).detach().requires_grad_(True)
        scores = []
        with exact_attention_grads(embeds.device):
            for opt in (ans, wrong):
                tokens, count = encode(tokenizer, prompt, opt)
                target = torch.tensor(tokens[-count:], device=dev)
                suffix = model.gpt_neox.embed_in(target[:-1]).unsqueeze(0)
                inputs = torch.cat([embeds, suffix], 1)
                logits = model(inputs_embeds=inputs).logits[0, -count:].float()
                scores.append(logits.log_softmax(-1).gather(1, target[:, None]).sum())
                if opt == ans:
                    in_lens = int(target[0]) in logits[0].topk(LENS_TOP_K).indices.tolist()
            (scores[0] - scores[1]).backward()
    finally:
        for h in handles:
            h.remove()
    scored = _rank_mlp_acts(acts, top_k, ids.shape[1] - 1)
    return [slug for _, slug in scored[:top_k]], in_lens


def _rank_mlp_acts(
    acts: list[tuple[int, torch.Tensor]], top_k: int, position: int = -1
) -> list[tuple[float, str]]:
    """Rank captured MLP activations by ``|act * grad|`` at the last token position.

    Args:
        acts: Captured ``(layer_idx, activation_tensor)`` pairs.
        position: Final prompt position.
        top_k: Maximum units kept per layer before global sorting.

    Returns:
        Sorted ``(score, slug)`` pairs, highest score first.
    """
    scored: list[tuple[float, str]] = []
    totals = {}
    for layer_idx, tensor in acts:
        if tensor.grad is None:
            continue
        value = tensor[0, position].detach() * tensor.grad[0, position].detach()
        totals[layer_idx] = totals.get(layer_idx, 0) + value
    for layer_idx, total in totals.items():
        attr = total.abs()
        vals, idxs = attr.topk(min(top_k, attr.numel()))
        for v, n_idx in zip(vals.tolist(), idxs.tolist(), strict=True):
            scored.append((v, f"L{layer_idx}-N{n_idx}"))
    scored.sort(key=lambda pair: -pair[0])
    return scored


def _route_traffic(route: list[str], sites: dict | None) -> float:
    """Estimate mean site traffic for ``route`` from the Pythia-70m traffic map.

    Args:
        route: List of ``L<layer>-N<idx>`` unit slugs.
        sites: Traffic map sites dict, or None when unavailable.

    Returns:
        Mean traffic score across units in ``route``, or 0.0 when unavailable.
    """
    if not sites or not route:
        return 0.0
    vals: list[float] = []
    for slug in route:
        layer_s, neuron_s = slug.split("-N")
        layer, neuron = int(layer_s[1:]), int(neuron_s)
        entries = sites.get((layer, "mlp.W_out"), [])
        if neuron < len(entries):
            vals.append(float(entries[neuron][1]))
    return round(sum(vals) / len(vals), 6) if vals else 0.0


def _build_eval_rows(model, tokenizer, questions: list[Question],
                     indices: list[int], sites: dict | None) -> list[dict]:  # fmt: skip
    """Build evaluation JSONL rows with routes, diagnostics, and paraphrase proxies.

    Args:
        model: Base Pythia model.
        tokenizer: Matching tokenizer.
        questions: Full ARC-Easy question list.
        indices: Sampled 0-based indices into ``questions``.
        sites: Traffic map sites dict, or None.

    Returns:
        List of JSONL row dicts ready for ``load_evaluation``.
    """
    rows: list[dict] = [{"table": "metadata", "scorer": "logprob"}]
    # Compute attribution routes and paraphrase proxies only for baseline-wrong items.
    for idx in indices:
        q = questions[idx]
        ans = q.options[q.right]
        wrong = _pick_wrong_option(model, tokenizer, q)
        scores = read_targets(model, [encode(tokenizer, q.context, opt) for opt in q.options])
        is_right = winning_option(scores) == q.right
        row: dict = {
            "id": f"arc-{idx}",
            "prompt": q.context,
            "answer": ans,
            "wrong": wrong,
            "options": q.options,
        }
        if not is_right:
            route, in_lens = _top_mlp_route(model, tokenizer, q.context, ans, wrong)
            q_body = q.context.removeprefix("Question: ").removesuffix("\nAnswer:")
            p1 = f"Science question: {q_body}\nCorrect answer:"
            p2 = f"In science: {q_body}\nAnswer:"
            r1, _ = _top_mlp_route(model, tokenizer, p1, ans, wrong)
            r2, _ = _top_mlp_route(model, tokenizer, p2, ans, wrong)
            row.update(
                {
                    "route": route,
                    "direct_answer": False,
                    "answer_in_logit_lens": in_lens,
                    "traffic": _route_traffic(route, sites),
                    "proxies": [
                        {"prompt": p1, "answer": ans, "wrong": wrong, "route": r1},
                        {"prompt": p2, "answer": ans, "wrong": wrong, "route": r2},
                    ],
                }
            )
        rows.append(row)
    return rows


def _retain_rate(matrix: dict[str, dict[str, bool]], label: str, right_ids: list[str]) -> float:
    """Return the share of baseline-right items kept right by patch ``label``.

    Args:
        matrix: Patch × item boolean matrix.
        label: Patch label (``merged`` or ``joint``).
        right_ids: Item ids that the base model got right.

    Returns:
        Share of ``right_ids`` still right under ``label``.
    """
    if not right_ids or label not in matrix:
        return 1.0
    scores = matrix[label]
    return round(sum(1 for i in right_ids if scores.get(i, False)) / len(right_ids), 4)


def _measure_kl(runner, store: PatchStore, patch_id: str | None, windows: torch.Tensor) -> float:
    """Measure token KL on ``windows`` for ``patch_id``, or 0.0 when None.

    Args:
        runner: Loaded model runner.
        store: Patch store holding ``patch_id``.
        patch_id: Sealed patch id, or None.
        windows: Corpus token windows tensor.

    Returns:
        Rounded token KL.
    """
    if not patch_id:
        return 0.0
    return round(text_change(runner.model, windows, replay(patch_id, store.get)), 5)


def _write_study_jsonl(
    out_jsonl: Path,
    indices: list[int],
    baseline: dict,
    families: dict,
    matrix: dict,
    summary: dict,
    sample_n: int,
    seed: int,
    steps: int,
    rank: int,
) -> None:
    """Write text-free study results to ``out_jsonl``.

    Args:
        out_jsonl: Destination JSONL path.
        indices: Sampled ARC-Easy indices.
        baseline: Baseline score dictionary.
        families: Grouped families dictionary.
        matrix: Patch × item transfer matrix.
        summary: Final summary dictionary.
        sample_n: Number of sampled items.
        seed: Random seed.
        steps: Optimiser steps per family.
        rank: Low-rank edit rank.
    """
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    # Strip raw per-item text so no copyrighted ARC-Easy text enters the repo.
    records = [
        {"table": "metadata", "issue": 16261, "rule_id": ARC_EASY_STOP.rule_id,
         "benchmark": ARC_EASY_STOP.name, "repo": ARC_EASY_STOP.repo,
         "revision": ARC_EASY_STOP.revision, "sha256": ARC_EASY_STOP.sha256, "model": MODEL,
         "seed": seed, "sample_n": sample_n, "indices": indices, "steps": steps, "rank": rank},
        {"table": "baseline", **{k: v for k, v in baseline.items() if k != "items"}},
        {"table": "families", **families},
        {"table": "matrix", "patches": matrix},
        {"table": "summary", **summary},
    ]  # fmt: skip
    out_jsonl.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def run_study(out_jsonl: Path, sample_n: int = SAMPLE_N, seed: int = SEED,
              steps: int = 40, rank: int = 1, device: str = "cpu",
              corpus: Path = Path("corpus.jsonl")) -> dict:  # fmt: skip
    """Run the ARC-Easy evaluation-mode fix study and write text-free JSONL output.

    Args:
        out_jsonl: Output JSONL path for text-free results.
        sample_n: Number of ARC-Easy items to sample.
        seed: Random seed for item sampling and null calibration.
        steps: Optimiser steps per family patch.
        rank: Low-rank edit rank per family patch.
        device: Torch device.
        corpus: Path to the corpus JSONL for token KL measurement.

    Returns:
        Summary dict written as the final record of ``out_jsonl``.
    """
    questions = read_items(ARC_EASY_STOP)
    indices = sorted(random.Random(seed).sample(range(len(questions)), sample_n))
    runner = _load_runner(MODEL, device, "float32")
    for p in runner.model.parameters():
        p.requires_grad_(False)
    print(f"Building routes for {sample_n} ARC-Easy items on {device}...", flush=True)
    rows = _build_eval_rows(runner.model, runner.tokenizer, questions, indices, tf.load(MODEL))
    wrong_n = sum(1 for r in rows[1:] if "route" in r)
    print(f"Baseline: {sample_n - wrong_n}/{sample_n} right, {wrong_n} wrong.", flush=True)
    # Keep raw ARC-Easy text strictly inside a temporary directory outside the repo.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        eval_file = tmp_path / "arc_easy_100.jsonl"
        eval_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        run_dir = tmp_path / "run"
        windows = torch.cat(sample_windows(runner.tokenizer, KL_TOKENS, corpus))
        windows = windows.to(next(runner.model.parameters()).device)
        summary = run_evaluation_fix(
            runner, MODEL, eval_file, run_dir, scorer="logprob",
            rank=rank, steps=steps, patience=1, max_rounds=2, seed=seed, windows=windows,
        )  # fmt: skip
        baseline = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))
        families = json.loads((run_dir / "families.json").read_text(encoding="utf-8"))
        matrix = json.loads((run_dir / "matrix.json").read_text(encoding="utf-8"))
        rev = getattr(runner.model.config, "_commit_hash", None) or "main"
        store = PatchStore(run_dir / "branches", f"{MODEL}@{rev}")
        summary["corpus_kl"] = {
            "merged": _measure_kl(runner, store, summary["merged_patch"], windows),
            "joint": _measure_kl(runner, store, summary["joint_patch"], windows),
            "tokens": KL_TOKENS,
        }
    right_ids = baseline["right"]
    summary["retain_kept"] = {
        "merged": _retain_rate(matrix, "merged", right_ids),
        "joint": _retain_rate(matrix, "joint", right_ids),
    }
    _write_study_jsonl(out_jsonl, indices, baseline, families, matrix, summary,
                       sample_n, seed, steps, rank)  # fmt: skip
    return summary


def main() -> None:
    """CLI entrypoint for the ARC-Easy evaluation-mode fix study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("docs/analyses/arc-easy-stop-evaluation-fix.jsonl")
    )
    parser.add_argument("--n", type=int, default=SAMPLE_N)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--corpus", type=Path, default=Path("corpus.jsonl"))
    args = parser.parse_args()
    summary = run_study(args.out, args.n, args.seed, args.steps, args.rank, args.device,
                        args.corpus)  # fmt: skip
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
