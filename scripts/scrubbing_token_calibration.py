"""Compare window-level and token-level causal scrubbing on #8747 records (#15505).

Each sampled record is scrubbed twice with the same seed and 6 significant digits:
once with the detection judge's label means, and once with a token-level simulator
that predicts 0–10 activations from the explanation alone (``coverage_simulation``).

    uv run python scripts/scrubbing_token_calibration.py run --device mps \\
        --out docs/analyses/scrubbing-token-calibration.jsonl
    uv run python scripts/scrubbing_token_calibration.py summarise \\
        docs/analyses/scrubbing-token-calibration.jsonl \\
        --out docs/analyses/scrubbing-token-calibration.json
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import click
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrubbing_calibration as cal  # noqa: E402 (sibling script)

from openinterpretability.agents.base import LLMAgent  # noqa: E402
from openinterpretability.core import costs  # noqa: E402
from openinterpretability.core.exceptions import AgentError  # noqa: E402
from openinterpretability.core.fence import FENCE_RULE, fence  # noqa: E402
from openinterpretability.coverage_simulation import SCALE, show_window  # noqa: E402

CALIBRATION_ROWS = Path("docs/analyses/scrubbing-calibration.jsonl")
DEFAULT_MODELS = ("openai-community/gpt2", "Qwen/Qwen2.5-0.5B")
DEFAULT_SIMULATOR = "deepseek/deepseek-flash"
DEFAULT_PER_CELL = 50
DEFAULT_SEED = 15505
DEFAULT_WORKERS = 8
CHUNK_WINDOWS = 10  # fallback batch size when a broad pole hits max_tokens

# Lower value means better explanation; AUROC is P(VERIFIED < REJECTED).
TOKEN_MEASURES = (
    "window_simulated_over_different", "token_simulated_over_different", "same_over_different",
    "token_simulated_kl", "window_simulated_kl", "different_kl",
)  # fmt: skip


class TokenActivation(BaseModel):
    """One firing token predicted by the simulator."""

    text: int = Field(ge=0, description="Zero-based text number.")
    token: int = Field(ge=0, description="Zero-based token number in that text.")
    value: int = Field(ge=1, le=SCALE, description="Predicted strength from 1 to 10.")


class SimulationResponse(BaseModel):
    """Sparse list of firing tokens predicted across all windows."""

    activations: list[TokenActivation] = Field(
        default_factory=list,
        description="Tokens where the pole fires. Leave out every token with value 0.",
    )


SimulationResponse.model_rebuild()


class TokenSimulator(LLMAgent):
    """Predicts per-token pole activations from an explanation alone (#15505)."""

    role = "simulator"
    system_prompt = (
        "You simulate one neuron pole in a language model from its explanation alone. "
        "Apply the explanation literally, as written. Never guess beyond the explanation. "
        "Texts are excerpts and may start or end mid-word; line breaks are shown as ⏎. "
        + FENCE_RULE
    )

    @staticmethod
    def build_prompt(explanation: str, pole: str, windows: Sequence[Sequence[str]]) -> str:
        """Format the token-level simulation prompt for one neuron pole.

        Args:
            explanation: The pole's natural-language explanation.
            pole: ``"positive"`` or ``"negative"``.
            windows: Token lists for the held-out detection windows.

        Returns:
            Prompt text with no real activations.
        """
        texts = "\n\n".join(
            f"Text {w}:\n{fence(show_window(list(toks)))}" for w, toks in enumerate(windows)
        )
        return (
            f"Below is an explanation of one {pole} pole of a neuron in a language model.\n"
            "Predict, from the explanation alone, how strongly the pole fires at each token.\n\n"
            f"Explanation:\n{fence(explanation)}\n\n"
            "Each token is shown after its number in brackets, such as `[4] cat`.\n"
            f"Give an integer from 1 (weak) to {SCALE} (peak) to each token where the pole "
            "fires. Leave out every other token (value 0). Most tokens are usually left out.\n\n"
            f"{texts}"
        )

    def simulate(
        self, explanation: str, pole: str, windows: Sequence[Sequence[str]]
    ) -> SimulationResponse:
        """Run the simulator on ``windows``, falling back to chunks on output truncation.

        Args:
            explanation: The pole's natural-language explanation.
            pole: ``"positive"`` or ``"negative"``.
            windows: Token lists for the held-out detection windows.

        Returns:
            Validated :class:`SimulationResponse`.
        """
        try:
            return self.structured(
                SimulationResponse, self.build_prompt(explanation, pole, windows)
            )
        except AgentError:
            if len(windows) <= CHUNK_WINDOWS:
                raise
            # Broad poles can exceed max_tokens on 50 windows; simulate in smaller chunks.
            merged: list[TokenActivation] = []
            for start in range(0, len(windows), CHUNK_WINDOWS):
                chunk = windows[start : start + CHUNK_WINDOWS]
                part = self.structured(
                    SimulationResponse, self.build_prompt(explanation, pole, chunk)
                )
                merged.extend(
                    TokenActivation(text=a.text + start, token=a.token, value=a.value)
                    for a in part.activations
                )
            return SimulationResponse(activations=merged)


def sample_rows(
    rows: Iterable[dict],
    models: Sequence[str] = DEFAULT_MODELS,
    per_cell: int = DEFAULT_PER_CELL,
    seed: int = DEFAULT_SEED,
) -> list[dict]:
    """Draw a stratified sample of scrubbed rows per ``(model, verdict)`` cell.

    Args:
        rows: Rows from ``scrubbing-calibration.jsonl``.
        models: Model names to include.
        per_cell: Maximum rows to draw per ``(model, verdict)`` cell.
        seed: Random seed for reproducible sampling.

    Returns:
        Sampled rows sorted by ``(model, record)`` so each model loads once.
    """
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    allowed = set(models)
    for r in rows:
        if r.get("targets") and r.get("model") in allowed and r.get("verdict") in cal.GROUPS:
            cells[(r["model"], r["verdict"])].append(r)
    rng = random.Random(seed)
    picked: list[dict] = []
    for model in sorted(allowed):
        for verdict in cal.GROUPS:
            pool = sorted(cells[(model, verdict)], key=lambda item: item["record"])
            picked.extend(rng.sample(pool, k=min(per_cell, len(pool))))
    return sorted(picked, key=lambda item: (item["model"], item["record"]))


def predictions_grid(
    response: SimulationResponse, windows: Sequence[Sequence[str]], max_activation: float
) -> tuple[list[list[float]], int]:
    """Convert 1–10 token ratings into a per-window pole strength grid.

    Args:
        response: Simulator output with sparse ``(text, token, value)`` entries.
        windows: Token lists for the detection windows.
        max_activation: Peak activation of the pole from its audit submission.

    Returns:
        ``(grid, nonzero_count)``, where ``grid[w][t]`` is ``value / SCALE * max_activation``.
    """
    grid = [[0.0] * len(toks) for toks in windows]
    seen: set[tuple[int, int]] = set()
    for item in response.activations:
        if 0 <= item.text < len(windows) and 0 <= item.token < len(windows[item.text]):
            grid[item.text][item.token] = item.value / SCALE * max_activation
            seen.add((item.text, item.token))
    return grid, len(seen)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute Pearson correlation between two equal-length sequences.

    Args:
        xs: First numeric sequence.
        ys: Second numeric sequence.

    Returns:
        Pearson r, or ``None`` when fewer than 2 items or either sequence is constant.

    Examples:
        >>> pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
        1.0
        >>> pearson([1.0, 1.0], [2.0, 3.0]) is None
        True
    """
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    if denom == 0.0:
        return None
    return sum(a * b for a, b in zip(dx, dy, strict=True)) / denom


def _load_or_simulate(record_path: str, simulator_model: str, cache_dir: Path) -> dict:
    """Return cached token-level simulation for ``record_path``, calling the LLM if needed.

    Args:
        record_path: Path to the audit record JSON.
        simulator_model: LiteLLM model string for :class:`TokenSimulator`.
        cache_dir: Directory for cached simulator JSON files.

    Returns:
        Dict with ``activations`` list and ``model``.
    """
    cpath = cache_dir / f"{record_path.replace('/', '__').removesuffix('.json')}.json"
    if cpath.exists():
        return json.loads(cpath.read_text(encoding="utf-8"))
    data = json.loads(Path(record_path).read_text(encoding="utf-8"))
    sub = data["submission"]
    windows = [w["tokens"] for w in data["verdict"]["explanation_scores"]["detection_windows"]]
    agent = TokenSimulator(model=simulator_model)
    resp = agent.simulate(sub["natural_language_explanation"], sub["identifier"]["pole"], windows)
    payload = {"model": simulator_model, "activations": [a.model_dump() for a in resp.activations]}
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def token_measure(r: dict, name: str) -> float:
    """Read one comparison measure from a token-calibration row.

    Args:
        r: Row written by ``run``.
        name: Measure name in :data:`TOKEN_MEASURES`.

    Returns:
        Numeric value of the measure.
    """
    if name == "window_simulated_over_different":
        return cal.ratio(r["window_simulated_kl"], r["different_kl"])
    if name == "token_simulated_over_different":
        return cal.ratio(r["token_simulated_kl"], r["different_kl"])
    if name == "same_over_different":
        return cal.ratio(r["same_kl"], r["different_kl"])
    return float(r[name])


def _group_stats(mine: list[dict]) -> dict:
    """Summarise one verdict group (VERIFIED or REJECTED) of token-calibration rows.

    Args:
        mine: Rows belonging to one verdict group.

    Returns:
        Dict with counts, median ratios, site correlation, and share where token KL < window KL.
    """
    corrs = [r["site_corr"] for r in mine if r.get("site_corr") is not None]
    n_below = sum(r["token_simulated_kl"] < r["window_simulated_kl"] for r in mine)
    out: dict = {
        "n": len(mine),
        "poles": len({r["pole"] for r in mine}),
        "token_below_window": round(n_below / len(mine), 3) if mine else None,
        "median_site_corr": round(cal.median(corrs), 4) if corrs else None,
        "site_corr_n": len(corrs),
    }
    for name in TOKEN_MEASURES[:3]:
        vals = [token_measure(r, name) for r in mine]
        out[f"median_{name}"] = round(cal.median(vals), 4) if vals else None
    return out


def token_summary(rows: Iterable[dict], draws: int = cal.BOOTSTRAP_DRAWS) -> list[dict]:
    """Summarise window-level vs token-level scrubbing per model and pooled.

    Args:
        rows: Token-calibration rows from ``run``.
        draws: Bootstrap resamples for each pole-clustered CI.

    Returns:
        List of summary dicts: one per model plus ``"all"``.
    """
    rows = list(rows)
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    out = []
    for model, group in [*sorted(by_model.items()), ("all", rows)]:
        # Only rows with both labellers present enter the paired comparison.
        valid = [r for r in group if r.get("targets")]
        entry: dict = {"model": model, "records": len(group), "scrubbed": len(valid)}
        for status in cal.GROUPS:
            mine = [r for r in valid if r["verdict"] == status]
            for k, v in _group_stats(mine).items():
                entry[f"{status.lower()}_{k}"] = v
        for name in TOKEN_MEASURES:
            val = cal.separation(valid, name, measure_fn=token_measure)
            ci = None
            if val is not None:
                ci = cal.bootstrap_ci(valid, name, draws, measure_fn=token_measure)
            entry[f"auroc_{name}"] = None if val is None else round(val, 3)
            entry[f"ci_{name}"] = None if ci is None else [round(c, 3) for c in ci]
        out.append(entry)
    return out


def _scrub_both(path: Path, runner, sim_payload: dict) -> dict:
    """Scrub one record under both the window-level and token-level labellers.

    Args:
        path: Path to the audit record JSON.
        runner: ``NeuronHookRunner`` for the record's model.
        sim_payload: Cached simulator response dict with ``activations`` and ``model``.

    Returns:
        Paired comparison row dict.
    """
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.harness.patching.scrubbing import causal_scrub, site
    from openinterpretability.harness.units import submission_unit

    record = AuditRecord.model_validate_json(path.read_text(encoding="utf-8"))
    scores = record.verdict.explanation_scores
    unit = submission_unit(record.submission)
    windows = scores.detection_windows
    resp = SimulationResponse.model_validate({"activations": sim_payload["activations"]})
    peak = float(record.submission.max_activation or 1.0)
    grid, nonzero = predictions_grid(resp, [w.tokens for w in windows], peak)
    # Run both labellers with the same seed so same_kl and different_kl match identically.
    win_scrub = causal_scrub(runner, unit, windows, scores.seed)
    tok_scrub = causal_scrub(runner, unit, windows, scores.seed, simulated=grid)
    pairs = [
        (grid[i][at], w.activations[at])
        for i, w in enumerate(windows)
        if w.judged is not None and (at := site(w, unit.skip_first)) is not None
    ]
    corr = pearson([p for p, _ in pairs], [r for _, r in pairs])
    return {
        "record": path.as_posix(), "pole": path.parent.relative_to(cal.EXPERIMENTS).as_posix(),
        "experiment": path.stem, "model": record.submission.identifier.model_name,
        "verdict": record.verdict.status, "simulator": sim_payload["model"],
        "targets": 0 if win_scrub is None else win_scrub.targets,
        "same_kl": None if win_scrub is None else win_scrub.same_kl,
        "different_kl": None if win_scrub is None else win_scrub.different_kl,
        "window_simulated_kl": None if win_scrub is None else win_scrub.simulated_kl,
        "token_simulated_kl": None if tok_scrub is None else tok_scrub.simulated_kl,
        "sim_nonzero_tokens": nonzero, "site_corr": None if corr is None else round(corr, 4),
    }  # fmt: skip


def _simulate_all(
    todo: list[dict], simulator: str, cache_dir: Path, workers: int
) -> dict[str, dict]:
    """Run or load token-level simulations for all ``todo`` rows concurrently.

    Args:
        todo: Sampled rows not yet written to the output JSONL.
        simulator: LiteLLM model string.
        cache_dir: Directory for cached simulator JSON files.
        workers: Maximum concurrent LLM requests.

    Returns:
        Mapping from record path to simulation payload dict.
    """
    sims: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {
            pool.submit(_load_or_simulate, r["record"], simulator, cache_dir): r["record"]
            for r in todo
        }
        for done_n, fut in enumerate(as_completed(futs), start=1):
            rec = futs[fut]
            sims[rec] = fut.result()
            if done_n % 20 == 0 or done_n == len(todo):
                click.echo(f"Simulated {done_n}/{len(todo)} records")
    return sims


def _echo_costs() -> None:
    """Print total simulator LLM usage and USD cost recorded so far."""
    calls = costs.measured().llm_calls
    usd = sum(c.cost_usd or 0.0 for c in calls)
    pt = sum(c.prompt_tokens or 0 for c in calls)
    ct = sum(c.completion_tokens or 0 for c in calls)
    click.echo(f"Simulator calls={len(calls)} prompt={pt} completion={ct} cost_usd={usd:.4f}")


@click.group()
def cli() -> None:
    """Compare window-level and token-level causal scrubbing (#15505)."""


@cli.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--source", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=CALIBRATION_ROWS, show_default=True)  # fmt: skip
@click.option("--cache-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("scratch/scrubbing-token-cache"), show_default=True)  # fmt: skip
@click.option("--simulator", default=DEFAULT_SIMULATOR, show_default=True)
@click.option("--per-cell", default=DEFAULT_PER_CELL, show_default=True)
@click.option("--seed", default=DEFAULT_SEED, show_default=True)
@click.option("--workers", default=DEFAULT_WORKERS, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--dtype", default="float32", show_default=True)
def run(
    out: Path, source: Path, cache_dir: Path, simulator: str,
    per_cell: int, seed: int, workers: int, device: str, dtype: str,
) -> None:  # fmt: skip
    """Sample records, simulate token activations, and scrub under both labellers.

    Args:
        out: Output JSONL path.
        source: Input JSONL from ``scrubbing_calibration.py``.
        cache_dir: Directory caching raw simulator outputs.
        simulator: LiteLLM model string for the token simulator.
        per_cell: Rows per ``(model, verdict)`` cell.
        seed: Sampling seed.
        workers: Concurrent simulator requests.
        device: Torch device for forward passes.
        dtype: Torch dtype for forward passes.
    """
    from openinterpretability.cli import _load_unit_runner
    from openinterpretability.core.schemas import AuditRecord

    out.parent.mkdir(parents=True, exist_ok=True)
    src_lines = source.read_text(encoding="utf-8").splitlines()
    src_rows = [json.loads(line) for line in src_lines if line]
    picked = sample_rows(src_rows, DEFAULT_MODELS, per_cell, seed)
    done = (
        {json.loads(line)["record"] for line in out.read_text(encoding="utf-8").splitlines()}
        if out.exists() else set()
    )  # fmt: skip
    todo = [r for r in picked if r["record"] not in done]
    click.echo(f"{len(todo)} records to run ({len(done)} done already)")
    costs.reset()
    sims = _simulate_all(todo, simulator, cache_dir, workers)
    _echo_costs()
    loaded, runner, start = None, None, time.monotonic()
    for i, item in enumerate(todo, start=1):
        path = Path(item["record"])
        if item["model"] != loaded:
            runner = None
            raw = path.read_text(encoding="utf-8")
            ident = AuditRecord.model_validate_json(raw).submission.identifier
            loaded, runner = item["model"], _load_unit_runner(ident, device, dtype)
        result = _scrub_both(path, runner, sims[item["record"]])
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        eta = (time.monotonic() - start) / i * (len(todo) - i)
        click.echo(
            f"[{i}/{len(todo)}] {result['pole']} {result['verdict']} "
            f"win={result['window_simulated_kl']} tok={result['token_simulated_kl']} "
            f"diff={result['different_kl']} r={result['site_corr']} (ETA {eta / 60:.1f} min)"
        )


@cli.command()
@click.argument("rows_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), default=None)
@click.option("--draws", default=cal.BOOTSTRAP_DRAWS, show_default=True)
def summarise(rows_path: Path, out: Path | None, draws: int) -> None:
    """Summarise window-level vs token-level scrubbing separation.

    Args:
        rows_path: JSONL rows written by ``run``.
        out: Optional JSON path for the summary.
        draws: Bootstrap samples per CI.
    """
    lines = rows_path.read_text(encoding="utf-8").splitlines()
    result = token_summary((json.loads(line) for line in lines if line.strip()), draws)
    text = json.dumps(result, indent=2)
    click.echo(text)
    if out is not None:
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli()
