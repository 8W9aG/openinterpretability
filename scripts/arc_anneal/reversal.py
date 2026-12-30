"""Test direction changes with identical options within each pair."""

import argparse
import json
from pathlib import Path

from openinterpretability.capability.definitions import Question, arc_prompt
from openinterpretability.cli import _load_runner
from scripts.arc_anneal.data import MODEL
from scripts.arc_anneal.score import totals
from scripts.arc_anneal.transfer import capture, empty, features, predict

# Each row specifies a constraint, input, output and direction of association.
LAWS = [
    ("mass", "net force magnitude", "acceleration magnitude", 1),
    ("nonzero net force magnitude", "mass", "acceleration magnitude", -1),
    ("travel time", "distance travelled", "average speed", 1),
    ("nonzero distance travelled", "travel time", "average speed", -1),
    ("volume", "mass", "density", 1),
    ("mass", "volume", "density", -1),
    ("positive voltage", "resistance", "electric current", -1),
    ("resistance", "positive voltage", "electric current", 1),
    ("contact area", "normal force", "mean pressure", 1),
    ("positive normal force", "contact area", "mean pressure", -1),
    ("wave speed", "frequency", "wavelength", -1),
    ("wavelength", "frequency", "wave speed", 1),
]


def pairs():
    """Alternate the direction of the change for each of twelve relationships."""
    rows = []
    for constant, cause, effect, sign in LAWS:
        for direction, verb in [(1, "increases"), (-1, "decreases")]:
            stem = f"At constant {constant}, if {cause} {verb}, what happens to {effect}?"
            rows.append(
                Question(
                    arc_prompt(stem), (" It increases.", " It decreases."), int(direction != sign)
                )
            )
    return rows


def report(runner, weights):
    """Count double successes rather than crediting constant choices.

    Args:
        runner: Base model runner.
        weights: Frozen training coefficients.
    """
    rows = pairs()
    d = capture(runner, rows)
    x, mask = features(d, capture(runner, empty(rows)))
    choices = dict(
        base=totals(d, d["values"]).argmax(1), full=predict(x, mask, x.new_tensor(weights["full"]))
    )
    result = {}
    for name, indices in choices.items():
        hit = (indices == d["right"]).reshape(-1, 2)
        result[name] = dict(
            right=int(hit.sum()), both=int(hit.all(1).sum()), choices=indices.tolist()
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    model = _load_runner(MODEL, args.device, "float32")
    model.model.eval().requires_grad_(False)
    data = report(model, json.loads((args.folder / "weights.json").read_text()))
    (args.folder / "reversal.json").write_text(json.dumps(data) + "\n")
    print(data)
