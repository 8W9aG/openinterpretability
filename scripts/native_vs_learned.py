"""The numbers of papers/native-vs-learned/README.md, from analyses already in the repo (#3188).

It reads, and computes nothing that needs a model:

* ``docs/analyses/transcoder-baseline.jsonl``. It holds 40 random transcoder latents and
  40 random positive neuron poles of GPT-2 small, with one agent pair and one protocol.
  It also lists the latent draws that never fired.
* the records that those rows name, for the size of each agent's prompt.
* ``docs/analyses/null-calibration-basis.jsonl``. It holds 30 Qwen2.5-0.5B units in the
  native basis, and the same units in a random rotation of it.
* ``docs/analyses/transcoder-baseline-reevaluated.jsonl``. It holds the same GPT-2 records,
  measured again under today's protocol by ``scripts/native_vs_learned_reevaluate.py``.
* ``docs/analyses/transcoder-baseline-coverage.jsonl``. It holds the share of each layer's
  MLP output that those units write, from ``scripts/native_vs_learned_coverage.py``.
* the transcoders' weights, for the number of latents per layer.

    uv run python scripts/native_vs_learned.py --out papers/native-vs-learned/results.jsonl
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import click

from openinterpretability.builder.learned_baseline import fisher_exact

TRANSCODER_ROWS = Path("docs/analyses/transcoder-baseline.jsonl")
BASIS_ROWS = Path("docs/analyses/null-calibration-basis.jsonl")
REEVALUATED_ROWS = Path("docs/analyses/transcoder-baseline-reevaluated.jsonl")
COVERAGE_ROWS = Path("docs/analyses/transcoder-baseline-coverage.jsonl")
NEURONS_PER_LAYER = 3072  # GPT-2 small's MLP width
GPT2_LAYERS = 12
AGENTS = ("proposer", "reviewer")


def wilson(k: int, n: int) -> list[float]:
    """The 95% Wilson interval of ``k`` successes in ``n``.

    Args:
        k: Count of verified successes.
        n: Total number of trials.
    """
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def share_row(arm: str, model: str, verified: int, units: int, note: str = "") -> dict:
    """One arm's share VERIFIED, with its interval.

    Args:
        arm: Experiment arm label for the output row.
        model: Model name for the output row.
        verified: Count of verified units in this arm.
        units: Total number of units evaluated.
        note: Optional explanation attached to the row.
    """
    return {
        "kind": "share", "arm": arm, "model": model, "verified": verified, "units": units,
        "share": round(verified / units, 4), "ci95": wilson(verified, units), "note": note,
    }  # fmt: skip


def transcoder_shares(rows: list[dict]) -> list[dict]:
    """The latents (live, and with dead draws counted) and the positive poles.

    Args:
        rows: Records loaded from ``transcoder-baseline.jsonl``.
    """
    live = [r for r in rows if r["arm"] == "latent" and r["outcome"] == "live"]
    dead = [r for r in rows if r["arm"] == "latent" and r["outcome"] == "dead"]
    poles = [r for r in rows if r["arm"] == "positive_pole"]
    kept = sum(r["verdict"] == "VERIFIED" for r in live)
    return [
        share_row("transcoder latents", "GPT-2 small", kept, len(live), "latents that fired"),
        share_row(
            "transcoder latents, dead draws counted",
            "GPT-2 small",
            kept,
            len(live) + len(dead),
            "a dead draw counts as not VERIFIED",
        ),  # fmt: skip
        share_row(
            "positive neuron poles",
            "GPT-2 small",
            sum(r["verdict"] == "VERIFIED" for r in poles),
            len(poles),
        ),  # fmt: skip
    ]


def reevaluated_shares(rows: list[dict], dead: int) -> list[dict]:
    """The two GPT-2 arms under today's protocol, and the Fisher test between them.

    Args:
        rows: Records loaded from ``transcoder-baseline-reevaluated.jsonl``.
        dead: Number of latent draws that never fired.
    """
    protocol = rows[0]["protocol_after"]
    latents = [r for r in rows if r["arm"] == "latent"]
    poles = [r for r in rows if r["arm"] == "positive_pole"]
    kept = sum(r["verdict_after"] == "VERIFIED" for r in latents)
    poles_kept = sum(r["verdict_after"] == "VERIFIED" for r in poles)
    note = f"protocol {protocol}"
    shares = [
        share_row("transcoder latents", "GPT-2 small", kept, len(latents), note),
        share_row(
            "transcoder latents, dead draws counted", "GPT-2 small", kept, len(latents) + dead, note
        ),  # fmt: skip
        share_row("positive neuron poles", "GPT-2 small", poles_kept, len(poles), note),
    ]
    # Their own kind, so that Figure 1 keeps the arms of the original review only.
    out = [{**row, "kind": "reevaluated_share"} for row in shares]
    moved = [r["unit"] for r in rows if r["verdict_after"] != r["verdict_before"]]
    out.append({
        "kind": "reevaluation", "protocol": protocol, "moved": moved,
        "fisher_p_live": fisher_exact(kept, len(latents), poles_kept, len(poles)),
        "fisher_p_dead_counted": fisher_exact(kept, len(latents) + dead, poles_kept, len(poles)),
    })  # fmt: skip
    return out


def coverage(rows: list[dict], layers: int = GPT2_LAYERS) -> list[dict]:
    """How much of GPT-2's MLP output each arm's 40 audits explain, from the coverage rows.

    A layer's share is additive, so the model's share is the mean of its layers' shares.
    A layer where an arm audited no unit adds 0. ``random_unit_share`` is what one unit
    drawn at random from the arm's basis explains, on average over the measured layers.

    Args:
        rows: Rows of ``transcoder-baseline-coverage.jsonl``.
        layers: The model's MLP layers.
    """
    out = []
    for arm in ("latent", "positive_pole"):
        arm_layers = [r for r in rows if r["kind"] == "layer" and r["arm"] == arm]
        units = [r for r in rows if r["kind"] == "unit" and r["arm"] == arm]
        shares = [r["share"] for r in units if r["verified"]]
        out.append({
            "kind": "coverage", "arm": arm, "model": "GPT-2 small",
            "audited": len(units), "verified": len(shares),
            "model_share_verified": round(sum(r["share_verified"] for r in arm_layers) / layers, 8),
            "model_fve_verified": round(sum(r["fve_verified"] for r in arm_layers) / layers, 8),
            "model_share_audited": round(sum(r["share_audited"] for r in arm_layers) / layers, 8),
            "median_unit_share_verified": statistics.median(shares) if shares else None,
            "random_unit_share": round(statistics.mean(
                r["basis_share"] / r["width"] for r in arm_layers), 10),
        })  # fmt: skip
    return out


def basis_shares(rows: list[dict]) -> list[dict]:
    """The native and rotated arms of the basis null.

    Args:
        rows: Records loaded from ``null-calibration-basis.jsonl``.
    """
    out = []
    for arm, name in (("identity", "native positive poles"), ("rotation", "rotated directions")):
        arm_rows = [r for r in rows if r["arm"] == arm]
        verified = sum(r["outcome"] == "VERIFIED" for r in arm_rows)
        out.append(share_row(name, "Qwen2.5-0.5B", verified, len(arm_rows)))
    return out


def prompt_sizes(rows: list[dict]) -> list[dict]:
    """The median prompt of each agent, in characters, for each arm of the baseline.

    Args:
        rows: Records loaded from ``transcoder-baseline.jsonl``.
    """
    out = []
    for arm in ("latent", "positive_pole"):
        sizes: dict[str, list[int]] = {a: [] for a in AGENTS}
        for row in rows:
            if row["arm"] != arm or "record" not in row:
                continue
            record = json.loads(Path(row["record"]).read_text(encoding="utf-8"))
            costs = (record["submission"].get("provenance") or {}).get("costs") or {}
            for call in costs.get("llm_calls", []):
                if call["agent"] in sizes and call.get("prompt_chars"):
                    sizes[call["agent"]].append(call["prompt_chars"])
        for agent, values in sizes.items():
            out.append({
                "kind": "prompt", "arm": arm, "agent": agent, "calls": len(values),
                "median_chars": statistics.median(values),
            })  # fmt: skip
    return out


def latents_per_layer() -> int:
    """The transcoders' width, read from layer 0's weights at the pinned revision."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    from openinterpretability.harness.dictionaries import DICTIONARIES

    spec = DICTIONARIES["gpt2-small-transcoders"]
    path = hf_hub_download(spec.repo, spec.path.format(layer=0), revision=spec.revision)
    with safe_open(path, "pt") as f:
        return f.get_slice("W_enc").get_shape()[1]


def layer_budget(shares: list[dict], width: int) -> dict:
    """Audits, and VERIFIED units to expect, to audit every unit of one GPT-2 layer once.

    This applies the measured shares to a whole layer. It is an extrapolation, not a run.
    A latent's draw is dead with the measured share. A dead draw costs a scan, not an audit.

    Args:
        shares: Output rows produced by :func:`transcoder_shares`.
        width: Number of transcoder latents in one layer.
    """
    live = next(s for s in shares if s["arm"] == "transcoder latents")
    counted = next(s for s in shares if s["arm"] == "transcoder latents, dead draws counted")
    poles = next(s for s in shares if s["arm"] == "positive neuron poles")
    live_share = live["units"] / counted["units"]
    return {
        "kind": "layer", "latents": width, "neurons": NEURONS_PER_LAYER,
        "latent_live_share": round(live_share, 4),
        "latent_audits": round(width * live_share),
        "latent_verified": round(width * live_share * live["share"]),
        "pole_audits": NEURONS_PER_LAYER,
        "pole_verified": round(NEURONS_PER_LAYER * poles["share"]),
    }  # fmt: skip


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(out: Path) -> None:
    """Gather the numbers, and write them.

    Args:
        out: JSONL path to write the output rows to.
    """
    transcoder = [json.loads(line) for line in TRANSCODER_ROWS.open(encoding="utf-8")]
    basis = [json.loads(line) for line in BASIS_ROWS.open(encoding="utf-8")]
    reevaluated = [json.loads(line) for line in REEVALUATED_ROWS.open(encoding="utf-8")]
    covered = [json.loads(line) for line in COVERAGE_ROWS.open(encoding="utf-8")]
    shares = transcoder_shares(transcoder) + basis_shares(basis)
    dead = sum(r["arm"] == "latent" and r["outcome"] == "dead" for r in transcoder)
    rows = [*shares, *reevaluated_shares(reevaluated, dead), *coverage(covered),
            *prompt_sizes(transcoder), layer_budget(shares, latents_per_layer())]  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for row in rows:
        click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
