"""Export explanations, unpack programs and measure program-simulated coverage (#15129)."""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from openinterpretability import __version__
from openinterpretability.builder.compiler import load_records
from openinterpretability.builder.registry.tree import build_tree
from openinterpretability.cli import _load_runner
from openinterpretability.cli.auditing.cli_evidence import read_corpus
from openinterpretability.core.errata import load_errata
from openinterpretability.coverage import (
    fit_rows,
    keep_poles,
    mean_loss,
    pole_means,
    random_poles,
    recovered,
    resample_poles,
)
from openinterpretability.coverage import (
    windows as draw_windows,
)
from openinterpretability.coverage_programs import (
    assemble_layer,
    program_scores,
    random_token_set_layer,
    run_program,
    shuffle_within_windows,
)
from openinterpretability.coverage_simulation import pole_name, simulated_layer, with_simulated


def export_explanations(model_name: str, wiki_dir: Path, out_dir: Path) -> None:
    """Write explanation-only per-layer JSON batches and a separate manifest.

    Args:
        model_name: Hugging Face model ID.
        wiki_dir: Registry wiki directory.
        out_dir: Destination folder for explanation batches and ``manifest.json``.
    """
    records = load_records(wiki_dir / "experiments" / model_name.replace("/", "--"))
    exps = {
        (lay.layer, n.idx, side): (
            st.lead.record.submission.natural_language_explanation,
            st.lead.record.submission.max_activation,
        )
        for m in build_tree(records, load_errata(wiki_dir))
        if m.name == model_name
        for lay in m.layers
        for n in lay.neurons
        for side, st in n.standings.items()
        if st.verified
    }
    # Keep max_activation out of per-layer files so program writers never see activation scale.
    out_dir.mkdir(parents=True, exist_ok=True)
    by_layer: dict[int, list[dict]] = {}
    manifest = {}
    for (layer, idx, pole), (text, peak) in sorted(exps.items()):
        name = pole_name(layer, idx, pole)
        by_layer.setdefault(layer, []).append(
            {"name": name, "layer": layer, "idx": idx, "pole": pole, "explanation": text}
        )
        manifest[name] = {"layer": layer, "idx": idx, "pole": pole, "max_activation": peak}
    for layer, rows in sorted(by_layer.items()):
        (out_dir / f"L{layer}.json").write_text(json.dumps(rows, indent=2))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported {len(exps)} VERIFIED poles across {len(by_layer)} layers to {out_dir}")


POLE_NAME_RE = re.compile(r"^L\d+-N\d+-(?:positive|negative)$")


def unpack_batches(batches_dir: Path, out_dir: Path) -> None:
    """Unpack subagent JSON program maps and smoke-test each in the sandbox.

    Args:
        batches_dir: Folder holding ``L*.json`` files mapping pole name to source code.
        out_dir: Folder where individual ``L<layer>-N<idx>-<pole>.py`` files are written.

    Raises:
        ValueError: When a pole key does not match ``L<layer>-N<idx>-<pole>``.
    """
    # Keep max_activation out of per-layer files so program writers never see activation scale.
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke = [["The", " cat", " sat", " on", " the", " mat", "."]]
    count = 0
    for batch_path in sorted(batches_dir.glob("L*.json")):
        mapping = json.loads(batch_path.read_text())
        for name, source in sorted(mapping.items()):
            if not POLE_NAME_RE.fullmatch(name):
                raise ValueError(f"invalid pole name: {name!r}")
            run_program(source, smoke, timeout=5.0)
            payload = {"source": source.rstrip() + "\n"}
            (out_dir / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
            count += 1
    print(f"Validated and unpacked {count} programs into {out_dir}")


@dataclass(frozen=True)
class LayerCtx:
    """Shared model, window and sampling inputs for evaluating one layer."""

    runner: object
    fit: object
    test: object
    test_tokens: list[list[str]]
    clean: float
    batch: int
    seed: int
    draws: int


def _mean_valid(values: list[float | None]) -> float | None:
    """Return the mean of non-None values, or None when empty.

    Args:
        values: Optional float values to average.

    Returns:
        Arithmetic mean of non-None entries, or ``None``.
    """
    valid = [x for x in values if x is not None]
    return sum(valid) / len(valid) if valid else None


def _eval_draws(ctx: LayerCtx, layer: int, ablate, verified, width: int, ablated: float, tensors):
    """Evaluate simulated tensors and return their recovered shares.

    Args:
        ctx: Shared layer context.
        layer: Zero-based MLP layer index.
        ablate: Layer ablation factory.
        verified: Kept poles set.
        width: MLP neuron count.
        ablated: Fully ablated loss.
        tensors: Simulated activation tensors.

    Returns:
        Recovered shares, one per tensor.
    """
    return [
        recovered(
            ctx.clean,
            ablated,
            mean_loss(
                ctx.runner,
                ctx.test,
                ctx.batch,
                {layer: with_simulated(ablate(verified), t, verified, width)},
            ),
        )
        for t in tensors
    ]


def _parallel_layer_scores(programs_dir: Path, layer: int, exps: dict, test_tokens) -> dict:
    """Run all VERIFIED pole programs for one layer in parallel threads.

    Args:
        programs_dir: Directory holding ``L<layer>-N<idx>-<pole>.json`` files.
        layer: Zero-based MLP layer index.
        exps: Mapping ``{(layer, idx, pole): (explanation, max_activation)}``.
        test_tokens: Decoded token strings per test window.

    Returns:
        Mapping ``{(idx, pole): (scores, max_activation)}``.
    """
    items = [
        (idx, pole, peak, programs_dir / f"{pole_name(lay, idx, pole)}.json")
        for (lay, idx, pole), (_, peak) in sorted(exps.items())
        if lay == layer
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(
            pool.map(
                lambda x: (
                    (x[0], x[1]),
                    (run_program(json.loads(x[3].read_text())["source"], test_tokens), float(x[2])),
                ),
                items,
            )
        )


def _eval_program_and_nulls(
    ctx: LayerCtx, layer: int, exps: dict, programs_dir: Path, ablate, verified, width: int,
    ablated: float, precomputed=None,
):  # fmt: skip
    """Measure program-simulated coverage plus shuffled and random-token-set nulls.

    Args:
        ctx: Shared layer evaluation context.
        layer: Zero-based MLP layer index.
        exps: Mapping ``{(layer, idx, pole): (explanation, max_activation)}``.
        programs_dir: Directory holding program JSON files.
        ablate: Ablation factory for the layer.
        verified: Kept poles set for the layer.
        width: MLP neuron count.
        ablated: Fully ablated mean next-token loss.
        precomputed: Optional cached layer program scores.

    Returns:
        Dictionary of program and null recovery metrics.
    """
    shape = (*ctx.test.shape, width)
    scores = (
        {k: precomputed[k] for k in sorted(verified)}
        if precomputed is not None
        else program_scores(programs_dir, layer, exps, ctx.test_tokens)
    )
    prog_tensor = assemble_layer(scores, shape)
    prog_loss = mean_loss(
        ctx.runner,
        ctx.test,
        ctx.batch,
        {layer: with_simulated(ablate(verified), prog_tensor, verified, width)},
    )
    # Evaluate both nulls on the same ablate draws so losses differ only in token alignment.
    shuf_tensors = [
        shuffle_within_windows(scores, shape, ctx.seed + 2000 * layer + d) for d in range(ctx.draws)
    ]
    shuf_shares = _eval_draws(ctx, layer, ablate, verified, width, ablated, shuf_tensors)
    rts_tensors = [
        random_token_set_layer(scores, ctx.fit, ctx.test, width, ctx.seed + 3000 * layer + d)
        for d in range(ctx.draws)
    ]
    rts_shares = _eval_draws(ctx, layer, ablate, verified, width, ablated, rts_tensors)
    rates = [float((s > 0).float().mean().item()) for s, _ in scores.values()]
    return {
        "loss_kept_program": prog_loss,
        "recovered_program": recovered(ctx.clean, ablated, prog_loss),
        "recovered_shuffled": _mean_valid(shuf_shares),
        "recovered_shuffled_draws": shuf_shares,
        "recovered_random_token_set": _mean_valid(rts_shares),
        "recovered_random_token_set_draws": rts_shares,
        "program_mean_firing_rate": sum(rates) / len(rates),
    }


def _eval_layer(
    ctx: LayerCtx, layer: int, exps: dict, programs_dir: Path, judge_dir: Path | None,
    ablation: str, precomputed=None,
):  # fmt: skip
    """Measure real, judge, program, shuffled, random-token-set and random-pole shares.

    Args:
        ctx: Shared layer evaluation context.
        layer: Zero-based MLP layer index.
        exps: Mapping ``{(layer, idx, pole): (explanation, max_activation)}``.
        programs_dir: Directory holding program JSON files.
        judge_dir: Optional directory holding saved judge JSON answers.
        ablation: Either ``"mean"`` or ``"resample"``.
        precomputed: Optional cached layer program scores.

    Returns:
        Layer result dictionary.
    """
    width = ctx.runner.mlp_width(layer)
    verified = {(i, p) for (lay, i, p) in exps if lay == layer}
    base = (
        pole_means(ctx.runner, ctx.fit, layer, ctx.batch)
        if ablation == "mean"
        else fit_rows(ctx.runner, ctx.fit, layer, ctx.batch)
    )
    ablate = (
        (lambda keep: keep_poles(base, keep, width))
        if ablation == "mean"
        else (lambda keep: resample_poles(base, keep, width, ctx.seed + layer))
    )
    ablated = mean_loss(ctx.runner, ctx.test, ctx.batch, {layer: ablate(set())})
    row = {
        "layer": layer, "width": width, "verified_poles": len(verified),
        "ablation": ablation, "loss_clean": ctx.clean, "loss_ablated": ablated,
    }  # fmt: skip
    if not verified:
        return row
    kept = mean_loss(ctx.runner, ctx.test, ctx.batch, {layer: ablate(verified)})
    rpoles = [random_poles(verified, width, ctx.seed + 1000 * layer + d) for d in range(ctx.draws)]
    rand_losses = [mean_loss(ctx.runner, ctx.test, ctx.batch, {layer: ablate(p)}) for p in rpoles]
    row |= {
        "loss_kept_verified": kept,
        "recovered": recovered(ctx.clean, ablated, kept),
        "recovered_random": _mean_valid([recovered(ctx.clean, ablated, x) for x in rand_losses]),
    }
    row |= _eval_program_and_nulls(
        ctx, layer, exps, programs_dir, ablate, verified, width, ablated, precomputed=precomputed
    )
    if judge_dir is not None:
        jt = simulated_layer(judge_dir, layer, exps, (*ctx.test.shape, width))
        hook = with_simulated(ablate(verified), jt, verified, width)
        jl = mean_loss(ctx.runner, ctx.test, ctx.batch, {layer: hook})
        row |= {"loss_kept_judge": jl, "recovered_judge": recovered(ctx.clean, ablated, jl)}
    return row


def _weighted_share(rows: list[dict], key: str) -> float | None:
    """Compute rise-weighted recovered share over ``rows`` for metric ``key``.

    Args:
        rows: Layer result dictionaries.
        key: Metric field name to aggregate.

    Returns:
        Weighted recovered share, or ``None`` when no layer has positive rise.
    """
    num = den = 0.0
    for row in rows:
        rise = row["loss_ablated"] - row["loss_clean"]
        val = row.get(key)
        if rise > 0 and val is not None:
            num += rise * val
            den += rise
    return num / den if den > 0 else None


def summarize(rows: list[dict]) -> None:
    """Print rise-weighted summary tables for all layers, L0 and L1-L11.

    Args:
        rows: All evaluated layer result rows.
    """
    groups = sorted({(r["pole_set"], r["windows"], r["ablation"]) for r in rows})
    keys = [
        ("Real", "recovered"),
        ("Judge", "recovered_judge"),
        ("Program", "recovered_program"),
        ("Shuffled", "recovered_shuffled"),
        ("RandTok", "recovered_random_token_set"),
        ("RandPole", "recovered_random"),
    ]
    # Report L0 apart from L1-L11 because L0 carries most of GPT-2's MLP loss rise.
    for pole_set, n_win, abl in groups:
        sub = [
            r
            for r in rows
            if (r["pole_set"], r["windows"], r["ablation"]) == (pole_set, n_win, abl)
        ]
        print(f"\n=== {pole_set} | windows={n_win} | {abl} ===")
        for label, filt in [
            ("All", lambda _r: True),
            ("L0", lambda r: r["layer"] == 0),
            ("L1-L11", lambda r: r["layer"] >= 1),
        ]:
            part = [r for r in sub if filt(r)]
            cols = []
            for name, key in keys:
                val = _weighted_share(part, key)
                cols.append(f"{name}={'—' if val is None else f'{val * 100:.2f}%'}")
            print(f"  {label:6s}: " + "  ".join(cols))


def _run_suite(
    runner, window_tuple, meta, exps, programs_dir, judge_dir, out_path, args, score_cache,
):  # fmt: skip
    """Evaluate all layers for one ``(pole_set, windows, ablation)`` suite.

    Args:
        runner: Model hook runner.
        window_tuple: Cached ``(fit, test, test_tokens, clean)`` tuple.
        meta: Shared row metadata dictionary.
        exps: VERIFIED poles for this suite.
        programs_dir: Directory holding program JSON files.
        judge_dir: Optional directory holding saved judge JSON answers.
        out_path: Output JSONL path.
        args: Parsed CLI arguments.
        score_cache: Cached per-layer program scores.

    Returns:
        List of evaluated layer rows for the suite.
    """
    fit, test, test_tokens, clean = window_tuple
    ctx = LayerCtx(runner, fit, test, test_tokens, clean, args.batch, args.seed, args.draws)
    rows = []
    for layer in range(runner.n_layers):
        row = meta | _eval_layer(
            ctx, layer, exps, programs_dir, judge_dir, meta["ablation"],
            precomputed=score_cache.get(layer),
        )  # fmt: skip
        rows.append(row)
        with out_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            f"  L{layer:2d}: real={row.get('recovered')} prog={row.get('recovered_program')} "
            f"shuf={row.get('recovered_shuffled')} rts={row.get('recovered_random_token_set')}",
            flush=True,
        )
    return rows


def _suite_runs(manifest_path: Path, judge_dir: Path):
    """Build the ordered list of GPT-2 evaluation suites from manifest and judge dir.

    Args:
        manifest_path: Path to ``manifest.json`` with VERIFIED poles and peaks.
        judge_dir: Directory holding saved 251-pole judge JSON answers.

    Returns:
        Pair ``(all_exps, runs)`` of all VERIFIED poles and suite tuples.
    """
    manifest = json.loads(manifest_path.read_text())
    all_exps = {
        (v["layer"], v["idx"], v["pole"]): ("", v["max_activation"]) for v in manifest.values()
    }
    judge_stems = {p.stem for p in judge_dir.glob("*.json")}
    matched = {k: v for k, v in all_exps.items() if pole_name(*k) in judge_stems}
    return all_exps, [
        ("matched_251", 16, "resample", matched, judge_dir),
        ("matched_251", 16, "mean", matched, judge_dir),
        ("matched_251", 64, "resample", matched, None),
        ("all_verified", 16, "resample", all_exps, None),
        ("all_verified", 64, "resample", all_exps, None),
    ]


def evaluate(args: argparse.Namespace) -> None:
    """Run GPT-2 coverage evaluations for matched-251 and all-VERIFIED pole sets.

    Args:
        args: Parsed CLI arguments.
    """
    all_exps, runs = _suite_runs(Path(args.manifest), Path(args.judge_dir))
    runner = _load_runner(args.model, args.device, args.dtype)
    texts, corpus_name, corpus_sha, _ = read_corpus(Path(args.corpus))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("")
    all_rows, cache, scores_by_win = [], {}, {}
    for pole_set, n_win, abl, exps, jdir in runs:
        if n_win not in cache:
            fit, test = draw_windows(runner, texts, n_win, args.window_tokens, args.seed)
            toks = [[runner.tokenizer.decode([int(i)]) for i in row] for row in test]
            cache[n_win] = (fit, test, toks, mean_loss(runner, test, args.batch))
            print(f"Precomputing {len(all_exps)} program scores for windows={n_win}...", flush=True)
            scores_by_win[n_win] = {
                lay: _parallel_layer_scores(Path(args.programs_dir), lay, all_exps, toks)
                for lay in range(runner.n_layers)
            }
        meta = {
            "model": args.model, "pole_set": pole_set, "ablation": abl, "corpus": corpus_name,
            "corpus_sha256": corpus_sha, "windows": n_win, "window_tokens": args.window_tokens,
            "seed": args.seed, "dtype": args.dtype, "openinterpretability": __version__,
            "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        }  # fmt: skip
        print(
            f"\n--- {pole_set} windows={n_win} ablation={abl} ({len(exps)} poles) ---", flush=True
        )
        all_rows.extend(_run_suite(
            runner, cache[n_win], meta, exps, Path(args.programs_dir), jdir,
            out_path, args, scores_by_win[n_win],
        ))  # fmt: skip
    summarize(all_rows)


def main() -> None:
    """CLI entrypoint for explanation export, program unpacking and evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    # Separate export, unpack and evaluate so program-writing agents never see activations.
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export-explanations")
    p_exp.add_argument("--model", default="openai-community/gpt2")
    p_exp.add_argument("--wiki-dir", type=Path, default=Path("wiki"))
    p_exp.add_argument("--out-dir", type=Path, required=True)

    p_unp = sub.add_parser("unpack-batches")
    p_unp.add_argument("--batches-dir", type=Path, required=True)
    p_unp.add_argument("--out-dir", type=Path, required=True)

    p_eval = sub.add_parser("evaluate")
    for flag in ("--corpus", "--programs-dir", "--judge-dir", "--manifest", "--out"):
        p_eval.add_argument(flag, required=True)
    for flag, typ, default in (
        ("--model", str, "openai-community/gpt2"),
        ("--window-tokens", int, 128),
        ("--batch", int, 4),
        ("--seed", int, 0),
        ("--draws", int, 5),
        ("--device", str, "auto"),
        ("--dtype", str, "float32"),
    ):
        p_eval.add_argument(flag, type=typ, default=default)

    args = parser.parse_args()
    if args.cmd == "export-explanations":
        export_explanations(args.model, args.wiki_dir, args.out_dir)
    elif args.cmd == "unpack-batches":
        unpack_batches(args.batches_dir, args.out_dir)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
