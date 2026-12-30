"""Check the frozen weights against a real add_neurons hook, without refitting."""

import argparse
import json
from pathlib import Path

from safetensors.torch import load_file

from openinterpretability.capability.definitions import ARC_EASY, ARC_EASY_STOP
from openinterpretability.capability.run import read_items, score_items
from openinterpretability.cli import _load_runner
from openinterpretability.patches.apply import applied
from openinterpretability.patches.schema import Op

from .data import MODEL, PLAN, ROOT
from .score import apply_patch, evaluate, load


def frozen(seed):
    """Read one independent width patch.

    Args:
        seed: Fit identifier.
    """
    weights = load_file(str(ROOT / "final.safetensors"))
    k, b, w = [weights[f"{seed}.{name}"] for name in ("k", "b", "w")]
    return dict(site="width", act="relu", k=k, b=b, w=w)


def actual(model, tok, p):
    """Reread each whole option through the standard benchmark runner.

    Args:
        model: Unchanged model.
        tok: Tokenizer.
        p: Installed width weights.
    """
    params = dict(W_in=p["k"].tolist(), W_out=p["w"].T.tolist(), b_in=p["b"].tolist(), act="relu")
    op = Op(type="add_neurons", op_id="width", targets=["blocks.5.mlp.hook_out"], params=params)
    scores = {}
    with applied(model, [("width", op)]):
        for test in (ARC_EASY_STOP, ARC_EASY):
            items = read_items(test)
            subset = [items[i] for i in PLAN["test"]]
            scores[test.name] = score_items(model, tok, test, subset).count("1")
    return scores


def audit(model, d, p):
    """Measure distinct inputs and changed outcomes per added neuron.

    Args:
        model: Pythia.
        d: Fitted states.
        p: Patch.
    """
    _, opened = apply_patch(d, p, model)
    rows = []
    for j in range(len(p["w"])):
        w = p["w"].clone()
        w[j] = 0
        hit = evaluate(model, d, dict(p, w=w))
        rows.append(
            dict(
                index=j,
                questions=int(d["owner"][opened[:, j]].unique().numel()),
                without=hit["right"],
            )
        )
    return rows


def main():
    """Check every seed on both scoring rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    runner = _load_runner(MODEL, args.device, "float32")
    model = runner.model.eval().requires_grad_(False)
    d = load(model, args.folder, ["target"])["target"]
    for seed in PLAN["fits"]:
        p = frozen(seed)
        print(
            json.dumps(
                dict(seed=seed, hook=actual(model, runner.tokenizer, p), units=audit(model, d, p))
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
