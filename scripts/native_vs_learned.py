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
* ``docs/analyses/transcoder-baseline-qwen.jsonl``. It holds the same two arms on
  Qwen2.5-0.5B (#12943). ``transcoder-baseline-qwen-coverage.jsonl`` holds their share of
  the MLP output.
  ``transcoder-baseline-qwen-coverage-unseen.jsonl`` holds that share on the 100 documents
  that the Qwen transcoders were not trained on.
  They had a later protocol, after a mock review that allows one revision. So their rows
  have kinds of their own, and no row compares them with another model's arms.
* the transcoders' weights, for the number of latents per layer.

    uv run python scripts/native_vs_learned.py --out papers/native-vs-learned/results.jsonl
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

import click

from openinterpretability.builder.learned_baseline import fisher_exact
from openinterpretability.core import evidence

TRANSCODER_ROWS = Path("docs/analyses/transcoder-baseline.jsonl")
BASIS_ROWS = Path("docs/analyses/null-calibration-basis.jsonl")
REEVALUATED_ROWS = Path("docs/analyses/transcoder-baseline-reevaluated.jsonl")
COVERAGE_ROWS = Path("docs/analyses/transcoder-baseline-coverage.jsonl")
QWEN_ROWS = Path("docs/analyses/transcoder-baseline-qwen.jsonl")
QWEN_COVERAGE_ROWS = Path("docs/analyses/transcoder-baseline-qwen-coverage.jsonl")
QWEN_UNSEEN_ROWS = Path("docs/analyses/transcoder-baseline-qwen-coverage-unseen.jsonl")
NEURONS_PER_LAYER = 3072  # GPT-2 small's MLP width
GPT2_LAYERS = 12
QWEN = "Qwen2.5-0.5B"
QWEN_LAYERS = 24
ARMS = ("latent", "positive_pole")
AGENTS = ("proposer", "reviewer")
SPENT = ("prompt_tokens", "cost_usd")  # an agent's whole session, where a record keeps it
TESTS = ("detection", "fuzzing")  # the two explanation scores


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


def transcoder_shares(rows: list[dict], model: str = "GPT-2 small") -> list[dict]:
    """The latents (live, and with dead draws counted) and the positive poles.

    Args:
        rows: Records loaded from ``transcoder-baseline.jsonl``, or from another model's log.
        model: Model name for the output rows.
    """
    live = [r for r in rows if r["arm"] == "latent" and r["outcome"] == "live"]
    dead = [r for r in rows if r["arm"] == "latent" and r["outcome"] == "dead"]
    poles = [r for r in rows if r["arm"] == "positive_pole"]
    kept = sum(r["verdict"] == "VERIFIED" for r in live)
    return [
        share_row("transcoder latents", model, kept, len(live), "latents that fired"),
        share_row(
            "transcoder latents, dead draws counted",
            model,
            kept,
            len(live) + len(dead),
            "a dead draw counts as not VERIFIED",
        ),  # fmt: skip
        share_row(
            "positive neuron poles",
            model,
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


def qwen_shares(rows: list[dict]) -> list[dict]:
    """The two Qwen arms' shares VERIFIED, and the Fisher test between them.

    Args:
        rows: Draws loaded from ``transcoder-baseline-qwen.jsonl``.
    """
    shares = transcoder_shares(rows, QWEN)
    live, counted, poles = ((s["verified"], s["units"]) for s in shares)
    return [
        *({**row, "kind": "qwen_share"} for row in shares),
        {
            "kind": "qwen_test",
            "fisher_p_live": fisher_exact(*live, *poles),
            "fisher_p_dead_counted": fisher_exact(*counted, *poles),
        },
    ]


def unit_scores(rows: list[dict], model: str) -> list[dict]:
    """Each audited unit's active held-out windows, and what its explanation scored on them.

    A unit with no active held-out window has nothing to detect. The judge can then score
    1.0 by marking nothing, so such a unit gets no score. The same holds for fuzzing.

    Args:
        rows: Draws with a ``record``, loaded from a draw log.
        model: Model name for the output rows.
    """
    out = []
    for row in rows:
        if "record" not in row:
            continue
        record = json.loads(Path(row["record"]).read_text(encoding="utf-8"))
        # Only the verdict: the submission's evidence is another, larger download.
        verdict = evidence.resolve({"verdict": record["verdict"]})["verdict"]
        scores = verdict["explanation_scores"]
        line = {
            "kind": "unit_score", "arm": row["arm"], "model": model, "unit": row["unit"],
            "verdict": row["verdict"], "active_windows": scores["active_windows"],
        }  # fmt: skip
        for test in TESTS:
            part = scores[test]
            scored = part and part["true_positive_rate"] is not None
            line[test] = part["balanced_accuracy"] if scored else None
        out.append(line)
    return out


def explanation_scores(units: list[dict]) -> list[dict]:
    """How well each arm's explanations pick out the windows where their units fire.

    Args:
        units: The output rows of :func:`unit_scores`.
    """
    out = []
    for arm in ARMS:
        scores = [u for u in units if u["arm"] == arm]
        line = {
            "kind": "explanation_scores", "arm": arm, "model": scores[0]["model"],
            "units": len(scores),
            "silent_units": sum(s["active_windows"] == 0 for s in scores),
            "median_active_windows": statistics.median(s["active_windows"] for s in scores),
        }  # fmt: skip
        for test in TESTS:
            values = [s[test] for s in scores if s[test] is not None]
            line[f"{test}_units"] = len(values)
            line[f"{test}_median"] = round(statistics.median(values), 4) if values else None
            line[f"{test}_at_chance"] = sum(v <= 0.5 for v in values)
        out.append(line)
    return out


def coverage(
    rows: list[dict], layers: int = GPT2_LAYERS, model: str = "GPT-2 small",
    kind: str = "coverage",
) -> list[dict]:  # fmt: skip
    """How much of a model's MLP output each arm's 40 audits explain, from the coverage rows.

    A layer's share is additive, so the model's share is the mean of its layers' shares.
    A layer where an arm audited no unit adds 0. ``random_unit_share`` is what one unit
    drawn at random from the arm's basis explains, on average over the measured layers.

    Args:
        rows: Rows of ``transcoder-baseline-coverage.jsonl``.
        layers: The model's MLP layers.
        model: Model name for the output rows.
        kind: The output rows' kind.
    """
    out = []
    for arm in ARMS:
        arm_layers = [r for r in rows if r["kind"] == "layer" and r["arm"] == arm]
        units = [r for r in rows if r["kind"] == "unit" and r["arm"] == arm]
        shares = [r["share"] for r in units if r["verified"]]
        out.append({
            "kind": kind, "arm": arm, "model": model,
            "audited": len(units), "verified": len(shares),
            "model_share_verified": round(sum(r["share_verified"] for r in arm_layers) / layers, 8),
            "model_fve_verified": round(sum(r["fve_verified"] for r in arm_layers) / layers, 8),
            "model_share_audited": round(sum(r["share_audited"] for r in arm_layers) / layers, 8),
            "median_unit_share_verified": statistics.median(shares) if shares else None,
            "random_unit_share": round(statistics.mean(
                r["basis_share"] / r["width"] for r in arm_layers), 10),
        })  # fmt: skip
    return out


def coverage_ratio(rows: list[dict], model: str, resamples: int = 20_000) -> dict:
    """How many times as much of the output the poles that pass explain as the latents do.

    A few units carry most of an arm's share, so the ratio is rough. Its interval is the
    percentile bootstrap over each arm's audited units. A unit that did not pass adds 0.

    Args:
        rows: Rows of a coverage file, with one ``unit`` row for each audited unit.
        model: Model name for the output row.
        resamples: Bootstrap resamples, with seed 0.
    """
    writes = {
        arm: [r["share"] * r["verified"] for r in rows if r["kind"] == "unit" and r["arm"] == arm]
        for arm in ARMS
    }
    latents, poles = (writes[arm] for arm in ARMS)
    rng = random.Random(0)
    ratios = []
    for _ in range(resamples):
        below = sum(rng.choices(latents, k=len(latents)))
        above = sum(rng.choices(poles, k=len(poles)))
        ratios.append(above / below if below > 0 else math.inf)
    ratios.sort()
    return {
        "kind": "coverage_ratio", "model": model, "ratio": round(sum(poles) / sum(latents), 2),
        "ci95": [round(ratios[int(q * resamples)], 2) for q in (0.025, 0.975)],
        "resamples": resamples,
        "latents_under_1e-6": sum(r["share"] < 1e-6 for r in rows
                                  if r["kind"] == "unit" and r["arm"] == "latent"),
        "poles_under_1e-6": sum(r["share"] < 1e-6 for r in rows
                                if r["kind"] == "unit" and r["arm"] == "positive_pole"),
    }  # fmt: skip


def sharpness(rows: list[dict], model: str) -> list[dict]:
    """Each arm's mean balanced accuracy over the units that passed, and the tests that failed.

    Args:
        rows: Draws with a ``record``, loaded from a draw log.
        model: Model name for the output rows.
    """
    out = []
    for arm in ARMS:
        accuracies, failed = [], Counter()
        for row in rows:
            if row["arm"] != arm or "record" not in row:
                continue
            verdict = json.loads(Path(row["record"]).read_text(encoding="utf-8"))["verdict"]
            metrics = verdict["metrics"]
            if row["verdict"] == "VERIFIED":
                accuracies.append(metrics["balanced_accuracy"])
            failed.update(gate for gate, passed in metrics["gates"].items() if passed is False)
        out.append({
            "kind": "sharpness", "arm": arm, "model": model, "verified": len(accuracies),
            "mean_balanced_accuracy_verified": round(statistics.mean(accuracies), 4),
            "failed_gates": dict(sorted(failed.items())),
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


def prompt_sizes(rows: list[dict], kind: str = "prompt") -> list[dict]:
    """The median prompt of each agent, in characters, for each arm of the baseline.

    A prompt is only an agent's first input. Where the records keep the tokens that an
    agent read over its whole session, and its cost, the row has their medians too.

    Args:
        rows: Records loaded from ``transcoder-baseline.jsonl``, or another model's log.
        kind: The output rows' kind.
    """
    out = []
    for arm in ARMS:
        sizes: dict[str, list[int]] = {a: [] for a in AGENTS}
        spent: dict[str, dict[str, list[float]]] = {a: {k: [] for k in SPENT} for a in AGENTS}
        for row in rows:
            if row["arm"] != arm or "record" not in row:
                continue
            record = json.loads(Path(row["record"]).read_text(encoding="utf-8"))
            costs = (record["submission"].get("provenance") or {}).get("costs") or {}
            for call in costs.get("llm_calls", []):
                if call["agent"] in sizes and call.get("prompt_chars"):
                    sizes[call["agent"]].append(call["prompt_chars"])
                    for key in SPENT:
                        if call.get(key) is not None:
                            spent[call["agent"]][key].append(call[key])
        for agent, values in sizes.items():
            out.append({
                "kind": kind, "arm": arm, "agent": agent, "calls": len(values),
                "median_chars": statistics.median(values),
                **{f"median_{k}": statistics.median(v) for k, v in spent[agent].items() if v},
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


def layer_budget(shares: list[dict], width: int, neurons: int = NEURONS_PER_LAYER,
                 kind: str = "layer") -> dict:  # fmt: skip
    """Audits, and VERIFIED units to expect, to audit every unit of one layer once.

    This applies the measured shares to a whole layer. It is an extrapolation, not a run.
    A latent's draw is dead with the measured share. A dead draw costs a scan, not an audit.

    Args:
        shares: Output rows produced by :func:`transcoder_shares`.
        width: Number of transcoder latents in one layer.
        neurons: Number of neurons in one layer.
        kind: The output row's kind.
    """
    live = next(s for s in shares if s["arm"] == "transcoder latents")
    counted = next(s for s in shares if s["arm"] == "transcoder latents, dead draws counted")
    poles = next(s for s in shares if s["arm"] == "positive neuron poles")
    live_share = live["units"] / counted["units"]
    return {
        "kind": kind, "latents": width, "neurons": neurons,
        "latent_live_share": round(live_share, 4),
        "latent_audits": round(width * live_share),
        "latent_verified": round(width * live_share * live["share"]),
        "pole_audits": neurons,
        "pole_verified": round(neurons * poles["share"]),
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
    qwen = [json.loads(line) for line in QWEN_ROWS.open(encoding="utf-8")]
    qwen_covered = [json.loads(line) for line in QWEN_COVERAGE_ROWS.open(encoding="utf-8")]
    qwen_unseen = [json.loads(line) for line in QWEN_UNSEEN_ROWS.open(encoding="utf-8")]
    widths = {r["arm"]: r["width"] for r in qwen_covered if r["kind"] == "layer"}
    shares = transcoder_shares(transcoder) + basis_shares(basis)
    qwen_units = unit_scores(qwen, QWEN)
    dead = sum(r["arm"] == "latent" and r["outcome"] == "dead" for r in transcoder)
    rows = [*shares, *reevaluated_shares(reevaluated, dead), *coverage(covered),
            *prompt_sizes(transcoder), layer_budget(shares, latents_per_layer()),
            *qwen_shares(qwen), *explanation_scores(qwen_units), *qwen_units,
            *coverage(qwen_covered, QWEN_LAYERS, QWEN, "qwen_coverage"),
            *coverage(qwen_unseen, QWEN_LAYERS, QWEN, "qwen_unseen_coverage"),
            coverage_ratio(covered, "GPT-2 small"), coverage_ratio(qwen_covered, QWEN),
            {**coverage_ratio(qwen_unseen, QWEN), "kind": "unseen_coverage_ratio"},
            *prompt_sizes(qwen, "qwen_prompt"), *sharpness(qwen, QWEN),
            layer_budget(qwen_shares(qwen), widths["latent"], widths["positive_pole"],
                         "qwen_layer")]  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for row in rows:
        click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
