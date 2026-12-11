"""The four-point contrast of a joint ablation, in logits (#9978, Kadu et al., 2026).

``joint_ablation`` (``openinterpretability/harness/covariance.py``) runs each prompt at four
corners: clean, the pole ablated, the partners ablated, and both. It stores three KLs and
the redundancy ratio, (KL both − KL partners) / KL pole. A KL grows about with the square
of a small logit change. So two changes that only add, and point the same way, also give
a ratio above 1. This script measures at the same corners the contrast

    T = Y(both) − Y(pole) − Y(partners) + Y(clean)

in logits centred over the vocabulary. T is zero when the two effects add.

Each record gives one row, pooled over every token of every prompt:

* ``interaction``: Σ‖T‖ / Σ‖Δpole‖, with Δpole = Y(pole) − Y(clean).
* ``floor``: Σ‖T₄ − T₁‖ / Σ‖Δpole‖. T₄ comes from the four corners in one 4-row batch,
  T₁ from four 1-row batches. Only the batch composition changes, as in the paper.
* ``cosine``: the cosine of Δpole and Δpartners.
* ``additive_ratio``: 1 + 2·aᵀFb / aᵀFa, with a = Δpole, b = Δpartners and F the Fisher
  matrix of the clean softmax. To second order, this is the ratio of two changes that
  only add.
* ``kl_*``: the KLs again, from these runs, to check them against the stored ones.

    uv run python scripts/joint_ablation_contrast.py sample
    uv run python scripts/joint_ablation_contrast.py run
    uv run python scripts/joint_ablation_contrast.py report
"""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import click
import torch

from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir

SAMPLE = Path("docs/analyses/joint-ablation-contrast-sample.jsonl")
ROWS = Path("docs/analyses/joint-ablation-contrast.jsonl")
REPORT = Path("docs/analyses/joint-ablation-contrast.json")
SEED = 9978
MODELS = ("EleutherAI--pythia-70m", "openai-community--gpt2", "Qwen--Qwen2.5-0.5B")
# Each stratum's test on the stored ratio, and its records per model. Fixed before the run.
STRATA = {
    "high": lambda r: r > 1.5,
    "low": lambda r: r < 0.5,
    "near_one": lambda r: abs(r - 1) <= 0.1,
}
PER_STRATUM = 10
FAR_FROM_ONE = 0.5  # |ratio − 1| above this is "far from 1"
NEAR_ZERO = 0.1  # an interaction below this share of the pole's effect is "near zero"
RESOLVED = 3.0  # an interaction at or below this many floors is unresolved


def draw(wiki_dir: Path = DEFAULT_WIKI_DIR, seed: int = SEED) -> list[dict]:
    """Draw :data:`PER_STRATUM` records per stratum and model, by stored ratio.

    Args:
        wiki_dir: The wiki that holds the records.
        seed: Seed of the draw.
    """
    rng = random.Random(seed)
    rows = []
    for model in MODELS:
        pools: dict[str, list[tuple[str, float]]] = {name: [] for name in STRATA}
        for path in sorted(experiments_dir(wiki_dir).glob(f"{model}/L*/N*/*.json")):
            ratio = _stored_ratio(json.loads(path.read_text()))
            for name, test in STRATA.items():
                if ratio is not None and test(ratio):
                    pools[name].append((str(path), ratio))
        for name, pool in pools.items():
            for path, ratio in rng.sample(pool, min(PER_STRATUM, len(pool))):
                rows.append({"record": path, "model": model, "stratum": name, "ratio": ratio})
    return rows


def _stored_ratio(record: dict) -> float | None:
    """The record's stored redundancy ratio, or None when it has none.

    Args:
        record: One audit record, as JSON.
    """
    joint = record["verdict"].get("joint_ablation")
    return None if joint is None else joint.get("redundancy_ratio")


def joint_prompts(record: dict) -> list[str]:
    """The prompts that the review ablated (``review_measurements._joint_ablation``).

    Args:
        record: One audit record, as JSON.
    """
    prompts = [c["base_prompt"] for c in record["submission"]["counterfactuals"]]
    tests = record["verdict"]["adversarial_test_results"]
    return prompts + [t["prompt"] for t in tests if t["expected_active"] is True]


@dataclass
class Sums:
    """Sums over tokens, pooled over every prompt of one record."""

    t_norm: float = 0.0
    pole_norm: float = 0.0
    partners_norm: float = 0.0
    dot: float = 0.0
    pole_sq: float = 0.0
    partners_sq: float = 0.0
    fisher_ab: float = 0.0
    fisher_aa: float = 0.0
    floor: float = 0.0
    kl: dict[str, float] = field(default_factory=lambda: dict.fromkeys(CORNERS[1:], 0.0))
    tokens: int = 0

    def add(self, logp: dict[str, torch.Tensor], other_t: torch.Tensor) -> None:
        """Add one prompt's four corners.

        Args:
            logp: Log-probabilities per corner, positions × vocabulary.
            other_t: The same prompt's contrast from the other batch composition.
        """
        y = {name: centre(v) for name, v in logp.items()}
        a, b = y["single"] - y["clean"], y["partners"] - y["clean"]
        t = contrast(y)
        p = logp["clean"].exp()
        self.t_norm += float(t.norm(dim=-1).sum())
        self.pole_norm += float(a.norm(dim=-1).sum())
        self.partners_norm += float(b.norm(dim=-1).sum())
        self.dot += float((a * b).sum())
        self.pole_sq += float((a * a).sum())
        self.partners_sq += float((b * b).sum())
        self.fisher_ab += float(fisher(p, a, b).sum())
        self.fisher_aa += float(fisher(p, a, a).sum())
        self.floor += float((t - other_t).norm(dim=-1).sum())
        for name in self.kl:
            self.kl[name] += float((p * (logp["clean"] - logp[name])).sum())
        self.tokens += t.shape[0]

    def row(self) -> dict:
        """The record's statistics."""
        share = self.pole_norm or float("nan")
        return {
            "interaction": self.t_norm / share,
            "floor": self.floor / share,
            "partners_effect": self.partners_norm / share,
            "cosine": self.dot / ((self.pole_sq * self.partners_sq) ** 0.5 or float("nan")),
            "additive_ratio": 1 + 2 * self.fisher_ab / (self.fisher_aa or float("nan")),
            **{f"kl_{name}": v / max(self.tokens, 1) for name, v in self.kl.items()},
            "tokens": self.tokens,
        }


CORNERS = ("clean", "single", "partners", "joint")
VARIANTS = (None, *CORNERS[1:])  # ``_variant_log_probs`` names the clean run None


def centre(logits: torch.Tensor) -> torch.Tensor:
    """``logits`` less their mean over the vocabulary, which has no effect on the output.

    Args:
        logits: Positions × vocabulary.
    """
    return logits - logits.mean(-1, keepdim=True)


def contrast(y: dict[str, torch.Tensor]) -> torch.Tensor:
    """T = Y(both) − Y(pole) − Y(partners) + Y(clean), per position.

    Args:
        y: Centred logits per corner, positions × vocabulary.
    """
    return y["joint"] - y["single"] - y["partners"] + y["clean"]


def fisher(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """aᵀF b per position, with F = diag(p) − ppᵀ the Fisher matrix of the softmax.

    Args:
        p: Clean probabilities, positions × vocabulary.
        a: One logit change, positions × vocabulary.
        b: Another logit change, positions × vocabulary.
    """
    return (p * a * b).sum(-1) - (p * a).sum(-1) * (p * b).sum(-1)


def measure(runner, record: dict) -> dict:
    """One record's row: its four corners, in two batch compositions.

    Args:
        runner: Hook runner of the record's model, in float32.
        record: One audit record, as JSON.
    """
    from openinterpretability.harness.covariance import _ablation_hook, _variant_log_probs

    ident = record["submission"]["identifier"]
    layer, idx, pole = ident["layer"], ident["neuron_idx"], ident["pole"]
    partners = record["verdict"]["joint_ablation"]["partners"]
    encoded = [runner.encode([p]) for p in joint_prompts(record)]
    partner_idx = torch.tensor(partners, dtype=torch.long)
    with torch.no_grad():
        # The partners' means over every token of the prompts, as ``joint_ablation`` takes.
        means = torch.cat(
            [runner.layer_activations(e, [layer])[layer][0][:, partner_idx] for e in encoded]
        ).mean(0)
        fns = {
            "single": _ablation_hook(idx, pole, partner_idx, means, True, False),
            "partners": _ablation_hook(idx, pole, partner_idx, means, False, True),
            "joint": _ablation_hook(idx, pole, partner_idx, means, True, True),
        }
        sums = Sums()
        for enc in encoded:
            # The four corners in one 4-row batch, then each in its own 1-row batch. Only
            # the batch composition differs, so the two contrasts differ by float noise.
            four = dict(
                zip(CORNERS, _variant_log_probs(runner, enc, VARIANTS, fns, layer), strict=True)
            )
            one = {
                c: _variant_log_probs(runner, enc, (v,), fns, layer)[0]
                for c, v in zip(CORNERS, VARIANTS, strict=True)
            }
            sums.add(four, contrast({name: centre(v) for name, v in one.items()}))
    stored = record["verdict"]["joint_ablation"]
    return {
        **sums.row(),
        **{f"stored_{k}": stored[k] for k in ("kl_single", "kl_partners", "kl_joint")},
        "stored_ratio": stored["redundancy_ratio"],
        "prompts": len(encoded),
        "partners": partners,
    }


def summarise(rows: list[dict]) -> dict:
    """Per model and overall: how often a ratio far from 1 comes with T near zero.

    Args:
        rows: One row per record, from :func:`measure`.
    """
    groups = {
        m: [r for r in rows if r["model"] == m] for m in dict.fromkeys(r["model"] for r in rows)
    }
    return {name: _summary(group) for name, group in {**groups, "all": rows}.items()}


def _summary(rows: list[dict]) -> dict:
    """The statistics of one group of rows.

    Args:
        rows: Rows of one model, or all of them.
    """
    far = [r for r in rows if abs(r["stored_ratio"] - 1) > FAR_FROM_ONE]
    # The thresholds were fixed before the run; see the module's constants.
    resolved = [r for r in rows if r["interaction"] > RESOLVED * r["floor"]]
    near_zero = [r for r in far if r["interaction"] < NEAR_ZERO]
    errors = [abs(r["additive_ratio"] - r["stored_ratio"]) for r in rows]
    return {
        "records": len(rows),
        "far_from_one": len(far),
        "far_with_t_near_zero": len(near_zero),
        "resolved": len(resolved),
        "median_interaction": _median([r["interaction"] for r in rows]),
        "median_floor": _median([r["floor"] for r in rows]),
        "median_additive_error": _median(errors),
        "additive_within_0_1": sum(e <= 0.1 for e in errors),
        "by_stratum": {
            s: {
                "records": len(g),
                "median_interaction": _median([r["interaction"] for r in g]),
                "median_cosine": _median([r["cosine"] for r in g]),
                "median_additive_ratio": _median([r["additive_ratio"] for r in g]),
                "median_stored_ratio": _median([r["stored_ratio"] for r in g]),
            }
            for s in STRATA
            if (g := [r for r in rows if r["stratum"] == s])
        },
    }


def _median(values: list[float]) -> float | None:
    """The median of ``values``, rounded, or None when there are none.

    Args:
        values: Numbers.
    """
    return round(statistics.median(values), 4) if values else None


def _read(path: Path) -> list[dict]:
    """One dict per non-blank line of ``path``, or none when it doesn't exist.

    Args:
        path: A JSON Lines file.
    """
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@click.group()
def cli() -> None:
    """The four-point contrast of stored joint ablations."""


@cli.command()
def sample() -> None:
    """Write the sample, fixed before any run."""
    rows = draw()
    SAMPLE.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"{len(rows)} records -> {SAMPLE}")


@cli.command()
def run() -> None:
    """Measure each sampled record that has no row yet, and append its row."""
    from openinterpretability.cli import _load_runner

    torch.set_grad_enabled(False)
    done = {r["record"] for r in _read(ROWS)}
    todo = [s for s in _read(SAMPLE) if s["record"] not in done]
    runners: dict[str, object] = {}
    for item in todo:
        record = json.loads(Path(item["record"]).read_text())
        name = record["submission"]["identifier"]["model_name"]
        if name not in runners:
            runners.clear()
            runners[name] = _load_runner(name, "cpu", "float32", None, None)
        row = {**item, **measure(runners[name], record)}
        with ROWS.open("a") as out:
            out.write(json.dumps(row) + "\n")
        click.echo(f"{item['record']}: T/pole {row['interaction']:.3g} floor {row['floor']:.2g}")


@cli.command()
def report() -> None:
    """Write the summary of every row."""
    REPORT.write_text(json.dumps(summarise(_read(ROWS)), indent=2) + "\n")
    click.echo(REPORT.read_text())


if __name__ == "__main__":
    cli()
