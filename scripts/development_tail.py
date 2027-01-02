"""Measure per-pole tail loss and active share across training checkpoints (issue #16473).

For each reviewed pole, this measures next-token cross-entropy on its firing tokens.
It does so at every checkpoint. It also measures the share of tokens active at 0.25 of
the pole's maximum. It reads the existing checkpoints and windows of
``papers/neuron-development/`` and adds no training.

At position ``t`` the MLP activation predicts token ``t + 1``. The activation at ``t`` is
paired with the loss of token ``t + 1``. A pole with a first-token floor leaves out the
first position. The window peak does the same.

Two token sets are reported for each pole and checkpoint:

* ``final_top`` and ``final_active``: the top 1% of tokens and those at 0.25 of the
  maximum. The final activations choose them once.
* ``own_top`` and ``own_active``: the same masks chosen from each checkpoint's own
  activations.

The script needs no registry on disk for the pole list. ``--selection`` names a results
file from ``papers/neuron-development/``. The newest record before the selection date
gives each pole's ``first_token_floor``.

Examples:
    >>> import numpy as np
    >>> acts = np.array([0.1, 3.0, 0.2, 0.0, 0.0])
    >>> top, active, line = masks_of(acts, frac=0.4, line=0.25)
    >>> top.tolist(), active.tolist(), round(line, 3)
    ([False, True, True, False, False], [False, True, False, False, False], 0.75)
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import click
import numpy as np


def token_indices(length: int, skip_first: bool) -> range:
    """Positions whose activation predicts the next token in a window of ``length`` tokens.

    Args:
        length: Number of tokens in the window.
        skip_first: Whether the pole leaves out the first token.

    Returns:
        The positions, from ``1`` when ``skip_first`` else ``0``, up to ``length - 2``.

    Examples:
        >>> list(token_indices(4, False)), list(token_indices(4, True))
        ([0, 1, 2], [1, 2])
    """
    return range(int(skip_first), max(int(skip_first), length - 1))


def pole_strength_np(raw: np.ndarray, pole: str) -> np.ndarray:
    """Non-negative strength of a pole on a raw activation array.

    Args:
        raw: Raw neuron activations.
        pole: ``"positive"`` or ``"negative"``.

    Returns:
        The pole's non-negative strength.

    Examples:
        >>> pole_strength_np(np.array([-2.0, 3.0]), "positive").tolist()
        [0.0, 3.0]
        >>> pole_strength_np(np.array([-2.0, 3.0]), "negative").tolist()
        [2.0, 0.0]
    """
    return np.maximum(raw, 0.0) if pole == "positive" else np.maximum(-raw, 0.0)


def masks_of(acts: np.ndarray, frac: float = 0.01, line: float = 0.25) -> tuple:
    """The top-``frac`` mask, the active-at-``line`` mask, and that line.

    The line is ``line`` times the maximum activation. If the maximum is zero, no token
    is active. Ties in the top mask go to the earlier token.

    Args:
        acts: Non-negative pole strengths over tokens.
        frac: Share of tokens in the top mask.
        line: Share of the maximum that counts as active.

    Returns:
        ``(top, active, threshold)``, with two boolean arrays and the threshold.

    Examples:
        >>> import numpy as np
        >>> top, active, line = masks_of(np.array([0.0, 0.0]))
        >>> top.tolist(), active.tolist(), line
        ([True, False], [False, False], 0.0)
    """
    acts = np.asarray(acts, dtype=np.float64)
    n = acts.size
    top = np.zeros(n, dtype=bool)
    if n == 0:
        return top, top, 0.0
    k = min(n, max(1, int(round(frac * n))))
    order = np.argsort(-acts, kind="stable")[:k]
    top[order] = True
    top_value = float(acts.max())
    threshold = line * top_value
    active = (acts >= threshold) & (top_value > 0) if threshold > 0 else np.zeros(n, dtype=bool)
    return top, active, threshold


def mean_over(values: np.ndarray, mask: np.ndarray) -> float | None:
    """Mean of ``values`` over ``mask``, or ``None`` when the mask is empty.

    Args:
        values: Per-token values.
        mask: Boolean mask of the same length.

    Returns:
        The mean rounded to five decimals, or ``None``.

    Examples:
        >>> mean_over(np.array([1.0, 2.0, 3.0]), np.array([True, False, True]))
        2.0
    """
    if mask.size == 0 or not bool(mask.any()):
        return None
    return round(float(np.mean(values[mask])), 5)


def tail_row(
    slug: str,
    step: int,
    acts: np.ndarray,
    final_acts: np.ndarray,
    losses: np.ndarray,
    model: str,
    frac: float = 0.01,
    line: float = 0.25,
) -> dict:
    """One pole's tail-loss and sparsity row at one checkpoint.

    Args:
        slug: Pole slug, such as ``EleutherAI--pythia-70m/L5/N655-positive``.
        step: Training step of this checkpoint.
        acts: Pole strengths at this checkpoint, over the paired tokens.
        final_acts: Pole strengths at the final checkpoint, over the same tokens.
        losses: Per-token next-token cross-entropy at this checkpoint.
        model: Hugging Face model name.
        frac: Share of tokens for the top mask.
        line: Share of the maximum for the active mask.

    Returns:
        A JSON-serializable row with table ``tail``.

    Raises:
        ValueError: If the arrays have different lengths.

    Examples:
        >>> import numpy as np
        >>> row = tail_row("m/L0/N0-positive", 10, np.array([0.1, 1.0]),
        ...                np.array([0.1, 1.0]), np.array([1.0, 2.0]), "m")
        >>> row["tail_loss_final_top"], row["active_share"]
        (2.0, 0.5)
    """
    if not (len(acts) == len(final_acts) == len(losses)):
        raise ValueError(f"length mismatch {len(acts)}, {len(final_acts)}, {len(losses)}")
    # Choose the masks from each activation series; an empty mask has no tail loss.
    acts = np.asarray(acts, dtype=np.float64)
    final_acts = np.asarray(final_acts, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    final_top, final_active, final_threshold = masks_of(final_acts, frac, line)
    own_top, own_active, threshold = masks_of(acts, frac, line)
    return {
        "table": "tail",
        "model": model,
        "slug": slug,
        "step": int(step),
        "tokens": int(acts.size),
        "max": round(float(acts.max()), 5) if acts.size else 0.0,
        "threshold": round(threshold, 5),
        "final_threshold": round(final_threshold, 5),
        "active_share": round(float(own_active.mean()), 5) if acts.size else None,
        "n_final_top": int(final_top.sum()),
        "n_final_active": int(final_active.sum()),
        "tail_loss_final_top": mean_over(losses, final_top),
        "tail_loss_final_active": mean_over(losses, final_active),
        "tail_loss_own_top": mean_over(losses, own_top),
        "tail_loss_own_active": mean_over(losses, own_active),
    }


def parse_pole(slug: str) -> tuple[str, int, int, str]:
    """The model slug, layer, neuron index and pole of a pole slug.

    Args:
        slug: Pole slug, such as ``EleutherAI--pythia-70m/L5/N655-positive``.

    Returns:
        ``(model_slug, layer, neuron_idx, pole)``.

    Examples:
        >>> parse_pole("EleutherAI--pythia-70m/L5/N655-positive")
        ('EleutherAI--pythia-70m', 5, 655, 'positive')
    """
    model, layer_part, neuron_part = slug.split("/")
    pole = neuron_part.rsplit("-", 1)[-1]
    return model, int(layer_part[1:]), int(neuron_part[1:].split("-", 1)[0]), pole


def newest_record(wiki_dir: Path, model_slug: str, layer: int, neuron: int, pole: str, date: str):
    """The newest record file of a pole at or before ``date``, else the newest one.

    Args:
        wiki_dir: Root wiki directory.
        model_slug: Slug of the model, from the pole slug.
        layer: Layer index.
        neuron: Neuron index.
        pole: Pole name.
        date: ISO date ``YYYY-MM-DD`` of the selection, or empty for the newest.

    Returns:
        The path, or ``None`` when the pole has no record.
    """
    paths = sorted(
        (wiki_dir / "experiments" / model_slug / f"L{layer}" / f"N{neuron}-{pole}").glob("*.json")
    )
    if not paths:
        return None
    if date:
        cutoff = date.replace("-", "") + "T99"
        before = [p for p in paths if p.name[:13] <= cutoff]
        if before:
            return before[-1]
    return paths[-1]


def selection_poles(selection: Path) -> tuple[list[str], str]:
    """The pole slugs of a results file, in order, and its selection date.

    Args:
        selection: Path to a ``papers/neuron-development/results*.jsonl`` file.

    Returns:
        ``(slugs, date)`` where ``date`` is the ``date`` of the ``selection`` row, or empty.
    """
    slugs, date = [], ""
    for line in selection.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("table") == "pole" and row["slug"] not in slugs:
            slugs.append(row["slug"])
        elif row.get("table") == "selection":
            date = row.get("date") or ""
    return slugs, date


def pole_specs(selection: Path, wiki_dir: Path) -> list[dict]:
    """Pole slugs with the record's first-token-floor flag from ``selection``.

    Args:
        selection: Path to the selection's results file.
        wiki_dir: Root wiki directory holding the records of the selected poles.

    Returns:
        One spec per pole, with ``slug``, ``layer``, ``neuron``, ``pole`` and
        ``first_token_floor``.
    """
    slugs, date = selection_poles(selection)
    specs = []
    for slug in slugs:
        model_slug, layer, neuron, pole = parse_pole(slug)
        path = newest_record(wiki_dir, model_slug, layer, neuron, pole, date)
        floor = False
        if path is not None:
            record = json.loads(path.read_text(encoding="utf-8"))
            floor = bool(record.get("submission", {}).get("first_token_floor"))
        specs.append(
            {
                "slug": slug,
                "layer": layer,
                "neuron": neuron,
                "pole": pole,
                "first_token_floor": floor,
            }
        )
    return specs


def parse_revisions(revisions: tuple[str, ...], steps: tuple[int, ...]) -> list[tuple[int, str]]:
    """Ordered ``(step, revision)`` pairs from ``--step`` or ``--revision``.

    Args:
        revisions: ``STEP=REVISION`` entries.
        steps: Pythia step numbers.

    Returns:
        The pairs sorted by step.

    Raises:
        click.UsageError: If both are given.
        click.BadParameter: If a revision entry is malformed or repeats a step.
    """
    if revisions and steps:
        raise click.UsageError("Pass either --step or --revision, not both.")
    if not revisions:
        return [(s, f"step{s}") for s in sorted(steps)]
    parsed: dict[int, str] = {}
    for entry in revisions:
        if "=" not in entry:
            raise click.BadParameter(f"Expected STEP=REVISION, got {entry!r}.")
        raw, rev = entry.split("=", 1)
        step = int(raw)
        if step in parsed or not rev.strip():
            raise click.BadParameter(f"Bad revision entry {entry!r}.")
        parsed[step] = rev.strip()
    return sorted(parsed.items())


def measure_step(runner, ids: list, specs: list[dict], layers: list[int]) -> tuple[dict, dict]:
    """Per-pole activation series and per-token losses at one checkpoint.

    Args:
        runner: Loaded model runner.
        ids: Token-id tensors of the fixed windows.
        specs: Pole specifications.
        layers: Layers that hold at least one pole.

    Returns:
        ``(acts, losses)`` where ``acts`` maps slug to a 1-D array and ``losses`` maps
        ``"all"`` and ``"skip"`` to the paired token losses.
    """
    by_layer: dict[int, list[dict]] = {}
    for spec in specs:
        by_layer.setdefault(spec["layer"], []).append(spec)
    series: dict[str, list] = {spec["slug"]: [] for spec in specs}
    loss_all, loss_skip = [], []
    # Read logits and the pole activations from one forward pass per window.
    for window in ids:
        token_ids = window.to(runner.device)
        logits, cache = runner.run_with_cache(token_ids, layers)
        log_probs = logits[0, :-1].float().log_softmax(-1)
        targets = token_ids[0, 1:]
        losses = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1).cpu().numpy()
        loss_all.append(losses)
        loss_skip.append(losses[1:])
        for layer, layer_specs in by_layer.items():
            raw = cache[layer][0].float().cpu().numpy()
            for spec in layer_specs:
                strength = pole_strength_np(raw[:, spec["neuron"]], spec["pole"])
                positions = list(token_indices(len(strength), spec["first_token_floor"]))
                series[spec["slug"]].append(strength[positions])
        del logits, cache
    acts: dict[str, np.ndarray] = {}
    for spec in specs:
        slug = spec["slug"]
        pieces = series[slug]
        acts[slug] = np.concatenate(pieces) if pieces else np.array([], dtype=np.float64)
    losses_out = {
        "all": np.concatenate(loss_all) if loss_all else np.array([], dtype=np.float64),
        "skip": np.concatenate(loss_skip) if loss_skip else np.array([], dtype=np.float64),
    }
    return acts, losses_out


@click.command()
@click.option("--model", default="EleutherAI/pythia-70m", show_default=True)
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("wiki"))
@click.option(
    "--selection",
    type=click.Path(dir_okay=False, exists=True, path_type=Path),
    default=Path("papers/neuron-development/results.jsonl"),
    show_default=True,
    help="Results file that names the poles to measure.",
)
@click.option("--corpus", type=click.Path(dir_okay=False, path_type=Path),
              default=Path("corpus.jsonl"), show_default=True)  # fmt: skip
@click.option("--windows", default=300, show_default=True)
@click.option("--window-tokens", default=64, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--step", "steps", multiple=True, type=int)
@click.option("--revision", "revisions", multiple=True,
              help="Explicit STEP=REVISION pairs, as for neuron_development.py.")  # fmt: skip
@click.option(
    "--run", "run_name", default="", help="Run name stored on each row, e.g. pythia-main."
)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(  # long-function: one measurement run over checkpoints
    model, wiki_dir, selection, corpus, windows, window_tokens, device, steps, revisions,
    run_name, out,
):  # fmt: skip
    """Measure per-pole tail loss and active share at each checkpoint.

    Args:
        model: Hugging Face model name.
        wiki_dir: Root wiki directory.
        selection: Results file naming the poles.
        corpus: JSONL corpus used to cut the fixed windows.
        windows: Number of windows.
        window_tokens: Tokens per window.
        device: Torch device.
        steps: Step numbers, mapped to Pythia ``step<N>`` revisions.
        revisions: Explicit ``STEP=REVISION`` pairs.
        run_name: Run name stored on each row.
        out: Output JSONL path.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.explanation_scores import cut_windows

    # Cut the windows once on the final checkpoint and reuse the same token ids.
    checkpoints = parse_revisions(revisions, steps)
    specs = pole_specs(selection, wiki_dir)
    layers = sorted({spec["layer"] for spec in specs})
    docs = [
        json.loads(line)["text"] for line in corpus.read_text(encoding="utf-8").splitlines()[-200:]
    ]
    final_runner = _load_runner(model, device, "float32", checkpoints[-1][1])
    texts = cut_windows(final_runner, docs, window_tokens)[:windows]
    ids = [final_runner.tokenizer(t, return_tensors="pt").input_ids for t in texts]
    del final_runner

    acts_by_step: dict[int, dict] = {}
    losses_by_step: dict[int, dict] = {}
    rows: list[dict] = []
    for step, revision in checkpoints:
        runner = _load_runner(model, device, "float32", revision)
        acts, losses = measure_step(runner, ids, specs, layers)
        acts_by_step[step] = acts
        losses_by_step[step] = losses
        mean_loss = float(losses["all"].mean()) if losses["all"].size else None
        rows.append(
            {
                "table": "loss",
                "run": run_name,
                "model": model,
                "step": step,
                "loss": None if mean_loss is None else round(mean_loss, 5),
                "windows": len(texts),
            }
        )
        click.echo(f"{model} step {step}: loss {mean_loss:.5f} ({len(texts)} windows)")
        del runner
        if __import__("torch").backends.mps.is_available():
            __import__("torch").mps.empty_cache()

    final_step = checkpoints[-1][0]
    final_acts = acts_by_step[final_step]
    selection_row = {
        "table": "selection",
        "run": run_name,
        "model": model,
        "source": str(selection),
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "poles": len(specs),
        "first_token_floor": sorted(s["slug"] for s in specs if s["first_token_floor"]),
        "windows": len(texts),
        "window_tokens": window_tokens,
    }
    out_rows = [selection_row]
    for spec in specs:
        slug_ = spec["slug"]
        for step, _ in checkpoints:
            losses = losses_by_step[step]["skip" if spec["first_token_floor"] else "all"]
            row = tail_row(slug_, step, acts_by_step[step][slug_], final_acts[slug_], losses, model)
            row["run"] = run_name
            out_rows.append(row)
    out_rows += rows
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in out_rows), encoding="utf-8")
    click.echo(f"wrote {len(out_rows)} rows -> {out}")


if __name__ == "__main__":
    main()
