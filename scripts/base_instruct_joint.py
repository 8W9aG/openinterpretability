"""Do the VERIFIED poles of every layer, patched together, carry more of the difference? (#6693).

``base_instruct_patch.py`` patches one layer's poles at a time. This script patches the poles
of every layer at once, in the same two designs and with the same random poles, layer by layer
(``conditions``). The KL is read as there. Nothing is written in ``wiki/``::

    uv run python scripts/base_instruct_joint.py --device cuda \\
        --out papers/instruct-difference/addendum-joint.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from base_instruct_measure import conditions, layer_at_base, partner, patch_poles  # noqa: E402
from base_instruct_patch import (  # noqa: E402  (a script beside this one)
    BASE,
    CONVERSATIONS,
    INSTRUCT,
    _load,
    batched_kl,
    conversation,
    instruct_pass,
    load_prompts,
    verified_by_layer,
)


def joint_into_base(base, conv: dict, poles: dict) -> list:
    """The chosen poles of every layer take the instruct activation in the base model.

    Args:
        base: The base runner.
        conv: The conversation: ``ids``, ``start``, the instruct ``target`` logits, its
            instruct activations ``inst`` and another conversation's, ``other``.
        poles: The VERIFIED ``(neuron, pole)`` pairs of each layer.

    Returns:
        Rows of ``condition`` and ``kl``. ``none`` is the base model alone.
    """
    named = _named(poles, conv["inst"])
    patches = {k: {layer: patch_poles(p, conv["inst"][layer]) for layer, p in v.items()}
               for k, v in named.items()}  # fmt: skip
    patches["other"] = {layer: patch_poles(p, conv["other"][layer]) for layer, p in poles.items()}
    patches["none"] = None
    return _rows("into_base", base, conv, patches)


def joint_into_instruct(instruct, conv: dict, poles: dict) -> list:
    """The instruct model with every layer at its base activation, except the chosen poles.

    Args:
        instruct: The instruct runner.
        conv: The conversation, as for :func:`joint_into_base`, with ``base_acts``.
        poles: The VERIFIED ``(neuron, pole)`` pairs of each layer.

    Returns:
        Rows as for :func:`joint_into_base`. ``base`` is every layer at its base activation,
        the reference.
    """

    def hook(layer: int, chosen: list, source: torch.Tensor):
        """One layer at base, with ``chosen`` kept from ``source``.

        Args:
            layer: The layer.
            chosen: The poles to keep.
            source: The activation to copy them from, ``[seq, width]``.
        """
        fn = patch_poles(chosen, source)
        return lambda act: fn(layer_at_base(act, conv["base_acts"][layer], None))

    named = _named(poles, conv["inst"])
    patches = {k: {layer: hook(layer, p, conv["inst"][layer]) for layer, p in v.items()}
               for k, v in named.items()}  # fmt: skip
    patches["other"] = {layer: hook(layer, p, conv["other"][layer]) for layer, p in poles.items()}
    patches["base"] = {layer: hook(layer, [], conv["inst"][layer]) for layer in poles}
    return _rows("into_instruct", instruct, conv, patches)


def _named(poles: dict, inst: dict) -> dict[str, dict[int, list]]:
    """The poles of every layer, for each of ``verified`` and the random draws.

    Args:
        poles: The VERIFIED ``(neuron, pole)`` pairs of each layer.
        inst: The instruct activations by layer, which give each layer's width.

    Returns:
        For each condition, its poles by layer. The random draws are those of the
        single-layer run, so the two runs compare.
    """
    each = {layer: conditions(p, inst[layer].shape[1], layer) for layer, p in poles.items()}
    return {k: {layer: c[k] for layer, c in each.items()}
            for k in each[min(each)] if k != "all"}  # fmt: skip


def _rows(design: str, runner, conv: dict, patches: dict) -> list:
    """The KL of each condition, from batched passes.

    Args:
        design: ``into_base`` or ``into_instruct``.
        runner: The model that runs downstream.
        conv: The conversation.
        patches: Each condition's patch, a dict from layer to intervention, or None.

    Returns:
        Rows of ``design``, ``condition`` and ``kl``.
    """
    found = batched_kl(runner, conv, list(patches.values()))
    return [{"design": design, "layer": None, "condition": k, "kl": kl}
            for k, kl in zip(patches, found, strict=True)]  # fmt: skip


def run_conversation(instruct, base, convs: list, i: int, poles: dict) -> list:
    """Both designs on conversation ``i``, with the poles of every layer patched at once.

    Args:
        instruct: The instruct runner.
        base: The base runner.
        convs: Each conversation's token ids and the start of its response.
        i: The conversation.
        poles: The VERIFIED ``(neuron, pole)`` pairs of each layer.

    Returns:
        The rows of both designs.
    """
    layers = sorted(poles)
    ids, start = convs[i]
    lengths = [c[0].shape[1] for c in convs]
    other_ids = convs[partner(lengths, i)][0]
    target, inst = instruct_pass(instruct, ids, layers)
    other = {k: v[: ids.shape[1]] for k, v in instruct_pass(instruct, other_ids, layers)[1].items()}
    conv = {"ids": ids, "start": start, "target": target, "inst": inst, "other": other}
    conv["base_acts"] = instruct_pass(base, ids, layers)[1]
    return joint_into_base(base, conv, poles) + joint_into_instruct(instruct, conv, poles)


@click.command()
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("wiki"))
@click.option("--base", "base_name", default=BASE, show_default=True)
@click.option("--instruct", "instruct_name", default=INSTRUCT, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--conversations", default=CONVERSATIONS, show_default=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(wiki_dir, base_name, instruct_name, device, conversations, out):  # pragma: no cover
    """Patch the VERIFIED poles of every layer at once, and read the KL.

    Both models stay on the device, so use it for a pair that fits twice.

    Args:
        wiki_dir: The wiki folder.
        base_name: The base model.
        instruct_name: Its instruct model.
        device: Where the models run.
        conversations: How many conversations.
        out: The JSONL file for the rows.
    """
    poles = verified_by_layer(wiki_dir, base_name.replace("/", "--"))
    instruct, base = _load(instruct_name, device), _load(base_name, device)
    convs = [conversation(instruct, user) for user in load_prompts(conversations)]
    setup = {
        "table": "setup",
        "base": base_name,
        "instruct": instruct_name,
        "joint": True,
        "conversations": len(convs),
        "poles": {str(k): len(v) for k, v in poles.items()},
    }
    rows = [setup]
    for i in range(len(convs)):
        rows += [r | {"table": "kl", "conversation": i}
                 for r in run_conversation(instruct, base, convs, i, poles)]  # fmt: skip
        click.echo(f"conversation {i + 1}", err=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"wrote {len(rows)} rows → {out}")


if __name__ == "__main__":
    main()
