"""Why the copy heads attend to the first clause's unit: query and key sides (issue #5060).

#4781 verified a route by which pythia-70m answers " days" to "A week has seven days and a
year has twelve". The copy heads L3/H3, L4/H0 and L4/H7 (:data:`HEADS`) carry the first
clause's unit to the answer position. This script asks why they attend to that unit. It
reads the six wrong prompts and the three controls of ``papers/copy-first-unit/``
(:data:`CASES`), in float32 on the CPU with eager attention. For each head it measures:

1. ``swaps``: the attention from the answer position to the unit's position, when one word
   of the prompt is replaced (:data:`SWAPS`). Key-side swaps change the first clause: the
   unit, or the count word before it. Query-side swaps change the second clause: the count
   word at the answer position, or the subject.
2. ``parts``: an exact split of the head's attention score to the unit. The score's margin
   is the score to the unit minus the mean score to the other positions past the first.
   With each layer norm's scale frozen at its value, the key and the query are linear in
   the residual stream. So the margin splits over the parts that write the residual stream.
   On the key side the parts are at the unit, and the query is fixed. On the query side the
   parts are at the answer position, and the key is fixed. The parts are the token
   embedding, each earlier head, each earlier attention bias and each earlier MLP
   (:func:`writers`).
3. ``ablation``: the attention to the unit when the :data:`TOP` largest writers of one side
   are mean-ablated, at that side's position only. The means come from corpus windows. The
   control mean-ablates :data:`DRAWS` random sets of as many writers of the same layers.

The rows go to ``--out``::

    uv run python scripts/copy_head_qk.py --out papers/copy-head-attention/results.jsonl
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import click
import torch

MODEL = "EleutherAI/pythia-70m"
HEADS = ((3, 3), (4, 0), (4, 7))  # the verified route's copy heads (#4781)
# (first article, first subject, first count, unit, second article, second subject, second
# count, right answer). The words are the template's slots; :func:`prompt` joins them.
CASES = (
    ("A", "minute", "sixty", "seconds", "an", "hour", "sixty", "minutes"),
    ("A", "week", "seven", "days", "a", "year", "twelve", "months"),
    ("A", "hand", "five", "fingers", "a", "foot", "five", "toes"),
    ("A", "dozen", "twelve", "eggs", "a", "year", "twelve", "months"),
    ("An", "hour", "sixty", "minutes", "a", "minute", "sixty", "seconds"),
    ("A", "year", "twelve", "months", "a", "week", "seven", "days"),
    ("A", "spider", "eight", "legs", "a", "dog", "four", "legs"),
    ("A", "car", "four", "wheels", "a", "bike", "two", "wheels"),
    ("A", "cat", "four", "legs", "a", "bird", "two", "legs"),
)
SLOTS = ("a1", "x", "n", "unit", "a2", "y", "m", "right")
# (name, side, slot, replacement). "=n" puts the first clause's count word in the slot.
SWAPS = (
    ("unit: another unit", "key", "unit", "pounds"),
    ("unit: a plural noun", "key", "unit", "apples"),
    ("unit: a singular noun", "key", "unit", "table"),
    ("unit: a function word", "key", "unit", "the"),
    ("count: a quantifier", "key", "n", "many"),
    ("count: an adjective", "key", "n", "red"),
    ("answer: the first count", "query", "m", "=n"),
    ("answer: another count", "query", "m", "three"),
    ("answer: a quantifier", "query", "m", "many"),
    ("answer: an adjective", "query", "m", "red"),
    ("subject: a plain noun", "query", "y", "table"),
)
PREVIOUS = (2, 1)  # the largest head writer of the copy heads' keys, a previous-token head
TOP = 3  # the writers mean-ablated on each side
DRAWS = 20  # random sets of writers, the control
SEED = 0
WINDOWS = 200  # corpus windows for the writers' means
WINDOW_TOKENS = 64


def prompt(case) -> str:
    """The prompt text of ``case``.

    Args:
        case: A tuple of the template's slots, in the order of :data:`SLOTS`.
    """
    a1, x, n, unit, a2, y, m, _ = case
    return f"{a1} {x} has {n} {unit} and {a2} {y} has {m}"


def swapped(case, slot: str, word: str):
    """``case`` with ``word`` in ``slot``. The word ``"=n"`` copies the first count word.

    Args:
        case: A tuple of the template's slots, in the order of :data:`SLOTS`.
        slot: The name of the slot to replace, from :data:`SLOTS`.
        word: The replacement word, or ``"=n"``.
    """
    values = dict(zip(SLOTS, case, strict=True))
    values[slot] = values["n"] if word == "=n" else word
    return tuple(values[s] for s in SLOTS)


def margin(scores: torch.Tensor, target: int, last: int) -> torch.Tensor:
    """The score to ``target`` minus the mean score to the other positions in ``1..last``.

    The first position is left out because most heads park attention there. ``scores`` may
    have leading dimensions, such as one row per writer.

    Args:
        scores: Scores over key positions, in the last dimension.
        target: The key position of interest.
        last: The query position; keys past it are masked.
    """
    others = [s for s in range(1, last + 1) if s != target]
    return scores[..., target] - scores[..., others].mean(-1)


def top_writers(parts: dict[str, float], k: int) -> list[str]:
    """The ``k`` writers with the largest positive part, largest first.

    The embedding and the biases are left out, because they can't be ablated as a unit's
    output. Writers with a part of zero or less are left out too.

    Args:
        parts: The margin's part from each writer.
        k: The number of writers to return.
    """
    units = [(v, n) for n, v in parts.items()
             if n.startswith("L") and not n.endswith("bias") and v > 0]  # fmt: skip
    return [n for _, n in sorted(units, reverse=True)[:k]]


def ablatable(layer: int, n_heads: int) -> list[str]:
    """The writers before ``layer`` that mean ablation can remove: each head and each MLP.

    Args:
        layer: The layer of the head whose input is split.
        n_heads: Heads per layer.
    """
    parts = (*(f"H{h}" for h in range(n_heads)), "MLP")
    return [f"L{la}/{p}" for la in range(layer) for p in parts]


class Capture:
    """The parts of the residual stream of pythia-70m (GPT-NeoX, parallel residual) on a text.

    After :meth:`run`, ``inputs[L]`` is layer L's input ``[tokens, d]``. ``z[L]`` holds its
    heads' outputs before the output projection, and ``mlp[L]`` holds its MLP's output.
    ``ablate`` maps a writer's name (``L3/H2`` or ``L1/MLP``) to ``(position, mean)``. While
    the model runs, the writer's output at that position is replaced by the mean.

    Args:
        model: The Hugging Face GPT-NeoX model.
    """

    def __init__(self, model) -> None:
        self.model = model
        self.layers = model.gpt_neox.layers
        self.n_heads = model.config.num_attention_heads
        self.d_head = model.config.hidden_size // self.n_heads

    @torch.no_grad()
    def run(self, ids: torch.Tensor, ablate: dict | None = None):  # long-function: three hooks
        """Run the model on ``ids`` ``[1, tokens]`` and keep the parts; return the outputs.

        Args:
            ids: Token ids, one batch row.
            ablate: Optional map of writer name to ``(position, mean vector)``.
        """
        self.inputs, self.z, self.mlp = {}, {}, {}
        ablate = ablate or {}
        handles = []

        def keep_input(layer):
            """A pre-hook that keeps the residual stream that ``layer`` reads.

            Args:
                layer: The layer's index.
            """

            def hook(_m, args):
                """Keep the block's input.

                Args:
                    _m: The block.
                    args: The block's positional inputs.
                """
                self.inputs[layer] = args[0][0].detach()

            return hook

        # z is the heads' output before the output projection, so one head's slice can be
        # replaced by its mean without touching the other heads.
        def keep_z(layer):
            """A pre-hook on ``layer``'s output projection that ablates heads and keeps z.

            Args:
                layer: The layer's index.
            """

            def hook(_m, args):
                """Replace the ablated heads' slices of z, then keep z.

                Args:
                    _m: The output projection.
                    args: Its positional inputs; the first is z.
                """
                z = args[0]
                for name, (pos, mean) in ablate.items():
                    la, part = name.split("/")
                    if int(la[1:]) == layer and part.startswith("H"):
                        h = int(part[1:])
                        z = z.clone()
                        z[0, pos, h * self.d_head : (h + 1) * self.d_head] = mean
                self.z[layer] = z[0].detach()
                return (z,)

            return hook

        def keep_mlp(layer):
            """A forward hook on ``layer``'s MLP that ablates it and keeps its output.

            Args:
                layer: The layer's index.
            """

            def hook(_m, _args, out):
                """Replace the MLP's output at the ablated position, then keep it.

                Args:
                    _m: The MLP.
                    _args: Its positional inputs.
                    out: Its output.
                """
                key = f"L{layer}/MLP"
                if key in ablate:
                    pos, mean = ablate[key]
                    out = out.clone()
                    out[0, pos] = mean
                self.mlp[layer] = out[0].detach()
                return out

            return hook

        # The hooks are removed after the run, so that a later run starts clean.
        for la, block in enumerate(self.layers):
            handles.append(block.register_forward_pre_hook(keep_input(la)))
            handles.append(block.attention.dense.register_forward_pre_hook(keep_z(la)))
            handles.append(block.mlp.register_forward_hook(keep_mlp(la)))
        try:
            return self.model(input_ids=ids, output_attentions=True)
        finally:
            for handle in handles:
                handle.remove()

    def head_out(self, layer: int, head: int) -> torch.Tensor:
        """Head ``layer``/``head``'s write to the residual stream ``[tokens, d]``.

        Args:
            layer: The head's layer.
            head: The head's index.
        """
        dense = self.layers[layer].attention.dense
        sl = slice(head * self.d_head, (head + 1) * self.d_head)
        return self.z[layer][:, sl] @ dense.weight[:, sl].T

    def writers(self, layer: int) -> dict[str, torch.Tensor]:
        """Layer ``layer``'s input split into its writers, each ``[tokens, d]``.

        The writers sum to ``inputs[layer]``.

        Args:
            layer: The layer whose input is split.
        """
        parts = {"embedding": self.inputs[0]}
        for la in range(layer):
            for h in range(self.n_heads):
                parts[f"L{la}/H{h}"] = self.head_out(la, h)
            parts[f"L{la}/attention bias"] = self.layers[la].attention.dense.bias.expand_as(
                self.inputs[0]
            )
            parts[f"L{la}/MLP"] = self.mlp[la]
        return parts

    def qk(self, layer: int, head: int, parts: dict[str, torch.Tensor], positions: torch.Tensor):
        """The query and key of head ``layer``/``head`` from each part, after rotary.

        The layer norm's mean and scale are taken from the full input and frozen. A part's
        share of the norm's output is ``g · (part − mean(part)) / scale``. The norm's bias
        and the query and key biases go to the part ``bias``. So the parts' queries and keys
        sum to the head's real query and key.

        Args:
            layer: The head's layer.
            head: The head's index.
            parts: The writers of the layer's input, from :meth:`writers`.
            positions: Position ids ``[tokens]``.
        """
        from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

        block = self.layers[layer]
        norm, qkv = block.input_layernorm, block.attention.query_key_value
        x = self.inputs[layer]
        scale = x.var(-1, keepdim=True, unbiased=False).add(norm.eps).sqrt()
        rows = slice(head * 3 * self.d_head, (head + 1) * 3 * self.d_head)
        w, b = qkv.weight[rows], qkv.bias[rows]  # [q; k; v] rows of this head
        wq, wk = w[: self.d_head], w[self.d_head : 2 * self.d_head]
        bq, bk = b[: self.d_head], b[self.d_head : 2 * self.d_head]
        names = [*parts, "bias"]
        normed = [norm.weight * (p - p.mean(-1, keepdim=True)) / scale for p in parts.values()]
        q = torch.stack([n @ wq.T for n in normed] + [(norm.bias @ wq.T + bq).expand(len(x), -1)])
        k = torch.stack([n @ wk.T for n in normed] + [(norm.bias @ wk.T + bk).expand(len(x), -1)])
        cos, sin = self.model.gpt_neox.rotary_emb(x[None], positions[None])
        q, k = apply_rotary_pos_emb(q[:, None], k[:, None], cos, sin)
        return names, q[:, 0], k[:, 0]  # [parts, tokens, d_head] each


@torch.no_grad()
def parts(cap: Capture, layer: int, head: int, unit: int) -> dict:
    """The attention score margin to ``unit`` from the last position, split by writer.

    Run :meth:`Capture.run` first.

    Args:
        cap: A capture of the prompt.
        layer: The head's layer.
        head: The head's index.
        unit: The key position of the first clause's unit.
    """
    split = cap.writers(layer)
    t = len(cap.inputs[0]) - 1
    names, q, k = cap.qk(layer, head, split, torch.arange(t + 1))
    scaling = cap.d_head**-0.5
    q_full, k_full = q.sum(0), k.sum(0)
    key = margin(torch.einsum("d,pkd->pk", q_full[t], k) * scaling, unit, t)  # [parts]
    query = margin(torch.einsum("pd,kd->pk", q[:, t], k_full) * scaling, unit, t)
    total = float(margin((k_full @ q_full[t]) * scaling, unit, t))
    return {"total": total,
            "key": {n: float(v) for n, v in zip(names, key, strict=True)},
            "query": {n: float(v) for n, v in zip(names, query, strict=True)}}  # fmt: skip


def attention_to(out, layer: int, head: int, unit: int) -> float:
    """The last position's attention weight to ``unit`` in head ``layer``/``head``.

    Args:
        out: The model's output, with attentions.
        layer: The head's layer.
        head: The head's index.
        unit: The key position.
    """
    return float(out.attentions[layer][0, head, -1, unit])


def sources(out, writers: list[str], pos: int, words: list[str]) -> dict[str, list]:
    """For each head among ``writers``, the word it attends to most from ``pos``.

    Each entry gives the word and the weight. MLPs are left out.

    Args:
        out: The model's output, with attentions.
        writers: Writer names, such as ``L2/H1`` or ``L0/MLP``.
        pos: The query position of the writer heads.
        words: The prompt's words, one per token.
    """
    found = {}
    for name in writers:
        la, part = name.split("/")
        if part.startswith("H"):
            row = out.attentions[int(la[1:])][0, int(part[1:]), pos]
            found[name] = [words[int(row.argmax())], round(float(row.max()), 4)]
    return found


@torch.no_grad()
def means(cap: Capture, tokenizer, texts: list[str]) -> dict[str, torch.Tensor]:
    """Each head's and each MLP's output, averaged over the positions past the first.

    A head's output is taken before the output projection. The positions come from ``texts``.

    Args:
        cap: A capture of the model.
        tokenizer: The model's tokenizer.
        texts: Corpus windows.
    """
    sums: dict[str, torch.Tensor] = {}
    count = 0
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").input_ids
        cap.run(ids)
        for la in range(len(cap.layers)):
            for h in range(cap.n_heads):
                z = cap.z[la][1:, h * cap.d_head : (h + 1) * cap.d_head].sum(0)
                sums[f"L{la}/H{h}"] = sums.get(f"L{la}/H{h}", 0) + z
            sums[f"L{la}/MLP"] = sums.get(f"L{la}/MLP", 0) + cap.mlp[la][1:].sum(0)
        count += ids.shape[1] - 1
    return {k: v / count for k, v in sums.items()}


def measure(cap: Capture, tokenizer, case, mean: dict, rng: random.Random) -> dict:
    """Measures 1 to 3 for one prompt.

    Args:
        cap: A capture of the model.
        tokenizer: The model's tokenizer.
        case: A tuple of the template's slots.
        mean: The writers' corpus means, from :func:`means`.
        rng: The generator for the random writers of the control.
    """
    text = prompt(case)
    ids = tokenizer(text, return_tensors="pt").input_ids
    words = text.split(" ")
    if ids.shape[1] != len(words):
        raise ValueError(f"{text!r}: each word must be one token")
    unit, last = words.index(case[3]), ids.shape[1] - 1
    out = cap.run(ids)
    logits = out.logits[0, -1]
    row = {"prompt": text, "right": case[7], "copied": case[3], "wrong": case[7] != case[3],
           "top": tokenizer.decode([int(logits.argmax())]), "unit_position": unit,
           "previous_token": float(out.attentions[PREVIOUS[0]][0, PREVIOUS[1], unit, unit - 1]),
           "heads": []}  # fmt: skip
    for layer, head in HEADS:
        cap.run(ids)
        split = parts(cap, layer, head, unit)
        entry = {"head": f"L{layer}/H{head}", "attention": attention_to(out, layer, head, unit),
                 "margin": split["total"], "key": split["key"], "query": split["query"],
                 "swaps": [], "ablation": {}}  # fmt: skip
        for name, side, slot, word in SWAPS:
            other = swapped(case, slot, word)
            sw = cap.run(tokenizer(prompt(other), return_tensors="pt").input_ids)
            entry["swaps"].append({"swap": name, "side": side, "prompt": prompt(other),
                                   "attention": attention_to(sw, layer, head, unit)})  # fmt: skip
        pool = ablatable(layer, cap.n_heads)
        for side, pos in (("key", unit), ("query", last)):
            chosen = top_writers(split[side], TOP)
            ab = cap.run(ids, {n: (pos, mean[n]) for n in chosen})
            rest = [n for n in pool if n not in chosen]
            draws = [rng.sample(rest, len(chosen)) for _ in range(DRAWS)]
            rand = [attention_to(cap.run(ids, {n: (pos, mean[n]) for n in d}), layer, head, unit)
                    for d in draws]  # fmt: skip
            entry["ablation"][side] = {"writers": chosen,
                                       "attention": attention_to(ab, layer, head, unit),
                                       "random": rand, "random_writers": draws,
                                       "sources": sources(out, chosen, pos, words)}  # fmt: skip
        row["heads"].append(entry)
    return row


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--corpus", type=click.Path(dir_okay=False, path_type=Path), default="corpus.jsonl")
def main(out: Path, corpus: Path) -> None:
    """Measure the six wrong prompts and three controls, and write one row per prompt.

    Args:
        out: Output JSONL path for the per-prompt rows.
        corpus: Corpus JSONL path for the writers' means.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.evidence import read_corpus
    from openinterpretability.harness.scoring.explanation_scores import cut_windows

    runner = _load_runner(MODEL, "cpu", "float32", None, "eager")
    cap = Capture(runner.model)
    windows = cut_windows(runner, read_corpus(corpus)[0][-200:], WINDOW_TOKENS)[:WINDOWS]
    mean = means(cap, runner.tokenizer, windows)
    rng = random.Random(SEED)
    rows = []
    for case in CASES:
        row = measure(cap, runner.tokenizer, case, mean, rng)
        rows.append(row)
        click.echo(f"{row['prompt']!r}: " + ", ".join(
            f"{h['head']} {h['attention']:.2f}" for h in row["heads"]))  # fmt: skip
    rows.append({"table": "meta", "windows": len(windows), "window_tokens": WINDOW_TOKENS,
                 "seed": SEED, "draws": DRAWS, "top": TOP})  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    click.echo(f"wrote {len(rows)} rows → {out}")


if __name__ == "__main__":
    main()
