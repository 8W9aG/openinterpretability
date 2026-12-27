"""Audit rows for the transcoder latents that are neuron features of VERIFIED poles (#8580).

``docs/analyses/pole-features-qwen.jsonl`` lists, for each studied pole, the latents that score
as its neuron feature. The audit of a latent in its own right (``open-interpretability audit
--dictionary``) leaves a record in ``wiki/experiments/``. This script joins the two. For each
latent in a group of layers it writes one row:

* the latent's latest audit record: its verdict, confidence and explanation;
* the pole or poles it was listed with, their scores, and whether the latent agreed with the
  pole's probes (#3218);
* the best 1 to 3 poles that fit the latent, from :func:`neuron_mixes.greedy`, with the fit at
  each size. The second and third pole say which other neurons the latent reads.

    uv run python scripts/latent_audits.py --layers 1,3,4 \
        --out docs/analyses/latent-audits-qwen-layers-1-4.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neuron_features import POLES, load_runner, vectors  # noqa: E402
from neuron_mixes import DICTIONARY, batched  # noqa: E402

from openinterpretability.harness.dictionaries import DICTIONARIES, load_spec  # noqa: E402

LINE = 0.7  # a pair at or above this score is aligned (#3218)
WIDEST = 3  # the poles whose fit is reported
MODEL_DIR = "Qwen--Qwen2.5-0.5B"


def listed_latents(rows: list[dict], layers: set[int]) -> dict[tuple[int, int], list[dict]]:
    """The latents to audit, each with the poles that list it.

    A latent is listed when it scores at least :data:`LINE` as a neuron feature of a pole.
    It is also listed when it disagrees with the probes of that pole.

    Args:
        rows: The rows of ``pole-features-qwen.jsonl``.
        layers: The layers to keep.

    Returns:
        ``(layer, latent)`` to its pole entries, in file order.
    """
    out: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        if row["kind"] != "pole":
            continue
        layer = int(row["unit"].split("/")[0][1:])
        if layer not in layers:
            continue
        for entry in row["latents"]:
            agrees = entry["latent"]["agrees"]
            if entry["score"] >= LINE or not agrees:
                out.setdefault((layer, entry["latent"]["index"]), []).append(
                    {"pole": row["unit"], "score": entry["score"], "agrees": agrees}
                )
    return out


def latest_record(root: Path, layer: int, feature: int) -> dict | None:
    """The newest audit record of a latent, or None when it has none.

    Args:
        root: The ``wiki/experiments`` folder.
        layer: The layer.
        feature: The latent's index.
    """
    folder = root / MODEL_DIR / f"L{layer}" / DICTIONARY / f"F{feature}"
    files = sorted(folder.glob("*.json"))
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None


def record_summary(record: dict | None) -> dict:
    """The verdict and explanation of an audit record.

    Args:
        record: A record from :func:`latest_record`, or None.
    """
    if record is None:
        return {"audited": False}
    verdict = record["verdict"]
    return {
        "audited": True,
        "status": verdict["status"],
        "confidence": verdict["confidence_score"],
        "explanation": record["submission"]["natural_language_explanation"],
    }


def pole_name(index: int, width: int) -> str:
    """The name of a pole from its index in :func:`neuron_mixes.pole_atoms`.

    An example is ``N1675-negative``.

    Args:
        index: ``pole * width + neuron``.
        width: The layer's number of neurons.
    """
    return f"N{index % width}-{POLES[index // width]}"


def best_poles(layer: int, features: list[int]) -> dict[int, list[dict]]:
    """For each latent, the greedy best 1 to :data:`WIDEST` poles and the fit at each size.

    Args:
        layer: The layer.
        features: The latents' indices.
    """
    spec = DICTIONARIES[DICTIONARY]
    runner = load_runner(spec.model_name)
    d = load_spec(spec, layer, runner.device)
    with torch.no_grad():
        reads, writes, n_in, n_out = vectors(runner, spec, layer, d)
        width = n_out.shape[0]
        rows = torch.tensor(features)
        fits, picks = batched(reads[rows], writes[rows], n_in, n_out, "cpu")
    return {
        f: [
            {"pole": pole_name(int(picks[i, k]), width), "fit": round(float(fits[i, k]), 4)}
            for k in range(WIDEST)
        ]  # fmt: skip
        for i, f in enumerate(features)
    }


def audit_rows(listed: dict[tuple[int, int], list[dict]], root: Path, fitted: dict) -> list[dict]:
    """One row for each listed latent.

    Args:
        listed: The result of :func:`listed_latents`.
        root: The ``wiki/experiments`` folder.
        fitted: ``(layer, latent)`` to its :func:`best_poles` entry.
    """
    return [
        {"layer": layer, "latent": feature, "listed_with": poles,
         **record_summary(latest_record(root, layer, feature)),
         "best_poles": fitted[(layer, feature)]}
        for (layer, feature), poles in sorted(listed.items())
    ]  # fmt: skip


@click.command()
@click.option("--layers", required=True, help="Comma-separated layers, e.g. 1,3,4.")
@click.option(
    "--features",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("docs/analyses/pole-features-qwen.jsonl"),
    show_default=True,
)
@click.option(
    "--experiments",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("wiki/experiments"),
    show_default=True,
)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(layers: str, features: Path, experiments: Path, out: Path) -> None:
    """Write one row for each listed latent of the layers.

    Args:
        layers: The layers, comma-separated.
        features: The pole-to-latent rows.
        experiments: The folder of experiment records.
        out: The JSON Lines file to write.
    """
    wanted = {int(x) for x in layers.split(",")}
    rows = [json.loads(line) for line in features.read_text(encoding="utf-8").splitlines()]
    listed = listed_latents(rows, wanted)
    fitted: dict = {}
    for layer in sorted(wanted):
        found = [f for (lay, f) in listed if lay == layer]
        if found:
            fitted.update({(layer, f): v for f, v in best_poles(layer, found).items()})
    out.write_text("".join(json.dumps(r) + "\n" for r in audit_rows(listed, experiments, fitted)),
                   encoding="utf-8")  # fmt: skip


if __name__ == "__main__":
    main()
