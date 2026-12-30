"""Separate minimal substitutions from larger wording changes after the main evaluation."""

import argparse
import json
from pathlib import Path

from openinterpretability.cli import _load_runner

from .data import MODEL
from .pivotal import changed_values
from .scale import selected
from .scale_data import SCALE, questions
from .score import load, marks


def strata():
    """Split the added 400 items by the number of changed whitespace-delimited words."""
    groups = {"original": [], "one": [], "other": []}
    for i, (item, new) in enumerate(zip(questions(), SCALE["wordings"], strict=True)):
        old = item.context.removeprefix("Question: ").removesuffix("\nAnswer:")
        a, b = old.split(), new.split()
        one = len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) == 1
        groups["original" if i < 100 else "one" if one else "other"].append(i)
    return groups


def main():
    """Report per-question outcomes without refitting or reselecting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    model = _load_runner(MODEL, args.device, "float32").model.eval().requires_grad_(False)
    data = load(model, args.root, ["scale_word", "scale_target"])
    # Form the wording groups once so the same questions enter each comparison.
    groups = strata()
    for seed in SCALE["fits"]:
        _, p = selected(seed)
        row = dict(seed=seed)
        for key, d in data.items():
            values, _ = changed_values(model, d, p)
            hit, std = marks(d, values)
            row[key] = dict(
                base=d["base"].tolist(),
                standard=d["standard"].tolist(),
                right=hit.tolist(),
                after_standard=std.tolist(),
            )
        print(json.dumps(dict(groups=groups, **row)), flush=True)


if __name__ == "__main__":
    main()
