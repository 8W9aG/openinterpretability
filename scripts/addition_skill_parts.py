"""The prompts, the core and the patch ops of the compiled addition skill (#13748).

These parts need no model, so the tests run them. ``scripts/addition_skill.py`` fits and
measures the skill with them.
"""

from __future__ import annotations

import math
import re

MODEL = "EleutherAI/pythia-70m"
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen")  # fmt: skip
OPERANDS = 10  # each operand is a single digit
INPUTS = tuple(f"blocks.{i}.hook_resid_post" for i in range(1, 6))  # what the probes read
TARGET = "blocks.5.hook_resid_post"  # the last block's output, before the final layer norm
GATE_LAYERS = (2, 3, 4, 5)  # the gate reads one of these blocks' outputs
SEED = 13748
NULL_SEEDS = 5
SCALES = (1, 2, 4, 8, 16, 32, 64, 128, 256)  # the write scales that the fit tries
PROBE_STEPS, PROBE_LR, PROBE_DECAY = 400, 1e-2, 1e-3
CORPUS_TOKENS = 40_960  # 80 windows: the first half fits the gate, the second half measures
GATE_OPEN_RATE = 0.001  # the gate's open rate on the corpus tokens of its fit
NUMBER_WORDS = re.compile(r"\b(numerals?|digits?|cardinal|count words?|number words?)\b", re.I)
NUMBER_SPAN = 400  # the characters of an explanation that NUMBER_WORDS reads

# (form, template): {A} is the first operand at the start of a sentence, {a} and {b} the
# operands, {s} their sum. The form is "words" or "digits".
TRAIN = (
    ("words", "{A} plus {b} equals"),
    ("words", "{A} plus {b} is"),
    ("words", "What is {a} plus {b}? It is"),
    ("words", "{A} and {b} make"),
    ("words", "If you add {a} and {b}, you get"),
    ("words", "The sum of {a} and {b} is"),
    ("words", "{A} added to {b} gives"),
    ("words", "{A} plus {b} makes"),
    ("digits", "{a} + {b} ="),
    ("digits", "{a}+{b}="),
    ("digits", "Q: What is {a} + {b}? A:"),
    ("digits", "The sum of {a} and {b} is"),
    ("digits", "{a} plus {b} equals"),
    ("digits", "Add {a} and {b}. The result is"),
    ("digits", "Compute {a} + {b}. Answer:"),
    ("digits", "{a} + {b} equals"),
)
HELDOUT = (
    ("words", "Adding {a} and {b} gives"),
    ("words", "{A} more than {b} is"),
    ("words", "What do you get when you add {a} to {b}? You get"),
    ("words", "Take {a}, add {b}, and you have"),
    ("digits", "Calculate: {a} + {b} ="),
    ("digits", "{a} plus {b} is"),
    ("digits", "What is the total of {a} and {b}? The total is"),
    ("digits", "x = {a} + {b}, so x ="),
)
# Hard negatives: addition words, but the next token is not a sum.
HARD_TRAIN = (
    ("words", "{A} plus {b} dogs"),
    ("words", "{A} and {b} are both"),
    ("digits", "{a} + {b} = {s} and"),
    ("words", "She has {a} cats plus {b}"),
    ("digits", "Rooms {a} and {b} are"),
    ("words", "{A} plus {b} more"),
)
HARD_HELDOUT = (
    ("words", "{A} plus {b} people"),
    ("digits", "{a} plus {b} items were"),
    ("words", "Add {a} cups of flour and {b}"),
    ("digits", "Version {a}.{b} is"),
    ("words", "{A} or {b} of them"),
)
SPLITS = {"train": (TRAIN, HARD_TRAIN), "heldout": (HELDOUT, HARD_HELDOUT)}


def fill(form: str, template: str, a: int, b: int) -> str:
    """One phrasing with its operands filled in.

    Args:
        form: ``words`` or ``digits``.
        template: The phrasing, with ``{A}``, ``{a}``, ``{b}`` and ``{s}``.
        a: The first operand.
        b: The second operand.

    Returns:
        The prompt.

    Examples:
        >>> fill("words", "{A} plus {b} equals", 2, 3)
        'Two plus three equals'
        >>> fill("digits", "{a} + {b} = {s} and", 2, 3)
        '2 + 3 = 5 and'
    """
    if form == "words":
        name = {"A": WORDS[a].capitalize(), "a": WORDS[a], "b": WORDS[b], "s": WORDS[a + b]}
    else:
        name = {"A": str(a), "a": str(a), "b": str(b), "s": str(a + b)}
    return template.format(**name)


def prompts(phrasings: tuple) -> list[dict]:
    """Every phrasing with all 100 operand pairs.

    Args:
        phrasings: ``(form, template)`` pairs.

    Returns:
        One row for each prompt: ``phrasing``, ``form``, ``a``, ``b``, ``sum`` and ``prompt``.

    Examples:
        >>> rows = prompts((("digits", "{a}+{b}="),))
        >>> len(rows), rows[23]["prompt"], rows[23]["sum"]
        (100, '2+3=', 5)
    """
    return [{"phrasing": template, "form": form, "a": a, "b": b, "sum": a + b,
             "prompt": fill(form, template, a, b)}
            for form, template in phrasings for a in range(OPERANDS)
            for b in range(OPERANDS)]  # fmt: skip


def answer_ids(tokenizer) -> dict[str, list[int]]:
    """The token of each sum, 0 to 18, in each form, with a space before it.

    Args:
        tokenizer: The model's tokenizer.

    Returns:
        ``{"digits": [...], "words": [...]}``, 19 token ids each.

    Raises:
        ValueError: A sum is more than one token.
    """
    out = {}
    for form, names in (("digits", [str(s) for s in range(len(WORDS))]), ("words", WORDS)):
        ids = [tokenizer.encode(f" {n}", add_special_tokens=False) for n in names]
        if any(len(i) != 1 for i in ids):
            raise ValueError(f"a {form} sum is more than one token")
        out[form] = [i[0] for i in ids]
    return out


def right(rows: list[dict], tops: list[int], answers: dict[str, list[int]]) -> list[bool]:
    """Whether each prompt's top token is its sum, in the prompt's own form.

    Args:
        rows: The prompts' rows.
        tops: The top token of each prompt.
        answers: :func:`answer_ids`.

    Returns:
        One bool for each row.

    Examples:
        >>> rows = [{"form": "digits", "sum": 1}, {"form": "words", "sum": 1}]
        >>> right(rows, [11, 11], {"digits": [10, 11], "words": [20, 21]})
        [True, False]
    """
    return [top == answers[r["form"]][r["sum"]] for r, top in zip(rows, tops, strict=True)]


def key(row: dict) -> tuple[str, str]:
    """A prompt's phrasing: its form and its template.

    Args:
        row: A row of :func:`prompts`.

    Returns:
        ``(form, template)``, as in :data:`TRAIN`.

    Examples:
        >>> key({"form": "digits", "phrasing": "{a}+{b}="})
        ('digits', '{a}+{b}=')
    """
    return row["form"], row["phrasing"]


def addition_table(n: int = OPERANDS):
    """The core: cell ``[a, b]`` holds the class ``a + b``.

    Args:
        n: The number of values of each operand.

    Returns:
        An ``[n, n]`` integer tensor.

    Examples:
        >>> addition_table(3).tolist()
        [[0, 1, 2], [1, 2, 3], [2, 3, 4]]
    """
    import torch

    values = torch.arange(n)
    return values[:, None] + values[None, :]


def fold(w, b, mean, std):
    """A probe on standardised states, as the same probe on raw states.

    Args:
        w: The probe's weights, ``[classes, d]``, on ``(x - mean) / std``.
        b: Its biases, ``[classes]``.
        mean: The states' mean, ``[d]``.
        std: Their standard deviation, ``[d]``.

    Returns:
        ``(w', b')`` with ``x @ w'.T + b'`` equal to the standardised probe's scores.

    Examples:
        >>> import torch
        >>> w, b = torch.tensor([[2.0]]), torch.tensor([1.0])
        >>> wf, bf = fold(w, b, torch.tensor([3.0]), torch.tensor([2.0]))
        >>> (torch.tensor([[5.0]]) @ wf.t() + bf).item()
        3.0
    """
    wf = w / std
    return wf, b - wf @ mean


def interval(k: int, n: int, z: float = 1.96) -> dict:
    """The share ``k / n`` with its 95% Wilson interval.

    Args:
        k: Successes.
        n: Trials.
        z: The normal quantile.

    Returns:
        ``k``, ``n``, ``share``, ``lo`` and ``hi``. The share of no trials is 0.

    Examples:
        >>> {k: round(v, 3) for k, v in interval(5, 10).items()}
        {'k': 5, 'n': 10, 'share': 0.5, 'lo': 0.237, 'hi': 0.763}
        >>> interval(0, 0)["hi"]
        1.0
    """
    if n == 0:
        return {"k": 0, "n": 0, "share": 0.0, "lo": 0.0, "hi": 1.0}
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"k": k, "n": n, "share": p, "lo": mid - half, "hi": mid + half}


def threshold(scores, rate: float) -> float:
    """The gate's threshold: the score that only a share ``rate`` of ``scores`` is above.

    Args:
        scores: The gate's scores on negatives.
        rate: The open rate that the threshold allows.

    Returns:
        The threshold.

    Examples:
        >>> import torch
        >>> threshold(torch.arange(1000.0), 0.01)
        989.0
    """
    import torch

    ranked = torch.sort(scores.flatten(), descending=True).values
    return float(ranked[min(int(rate * len(ranked)), len(ranked) - 1)])


def number_units(explanations: dict) -> list[list]:
    """The VERIFIED poles whose explanation names numerals, digits or count words.

    Args:
        explanations: ``{(layer, neuron, pole): (explanation, max_activation)}``.

    Returns:
        ``[layer, neuron, pole]`` rows, sorted. :data:`NUMBER_WORDS` must match in the
        first :data:`NUMBER_SPAN` characters of the explanation.

    Examples:
        >>> number_units({(3, 1, "positive"): ("Fires on digits", 1.0),
        ...               (2, 7, "negative"): ("Fires on verbs", 1.0)})
        [[3, 1, 'positive']]
    """
    return sorted([layer, idx, pole] for (layer, idx, pole), (text, _) in explanations.items()
                  if NUMBER_WORDS.search(text[:NUMBER_SPAN]))  # fmt: skip


def compiled_op(read: list, write, gate: str | None = None, table=None):
    """The ``compiled`` op of the skill.

    Args:
        read: The two probes, each ``{"W": ..., "b": ...}`` as tensors.
        write: The write vectors, ``[19, d_model]``.
        gate: The op_id of its gate, or None for no gate.
        table: The core, by default :func:`addition_table`.

    Returns:
        The op, with inline tensors.
    """
    from openinterpretability.patches.schema import Op

    table = addition_table() if table is None else table
    params = {"read": [{"W": r["W"].tolist(), "b": r["b"].tolist()} for r in read],
              "table": table.tolist(), "write": write.tolist(), "inputs": list(INPUTS)}  # fmt: skip
    return Op(op_id="add", type="compiled", targets=[TARGET], params=params, gate=gate)


def gate_op(layer: int, w, b: float, cut: float):
    """The skill's gate: a ``linear_probe`` on block ``layer``'s output, hard at ``cut``.

    Args:
        layer: The block whose output the gate reads.
        w: The probe's weights, ``[d_model]``.
        b: Its bias.
        cut: The threshold.

    Returns:
        The gate op, with inline tensors.
    """
    from openinterpretability.patches.schema import Op

    function = {"kind": "linear_probe", "input": f"blocks.{layer}.hook_resid_post",
                "w": w.tolist(), "b": float(b)}  # fmt: skip
    params = {"function": function, "output": "hard", "threshold": cut,
              "meaning": "the answer slot of a single-digit addition prompt"}  # fmt: skip
    return Op(op_id="gate", type="gate", params=params)


def refs(*ops) -> list[tuple]:
    """``ops`` as the ``(ref, op)`` pairs that :func:`~.apply.applied` takes.

    Args:
        *ops: The ops of one in-memory patch.

    Returns:
        ``(f"addition:{op_id}", op)`` pairs.
    """
    return [(f"addition:{op.op_id}", op) for op in ops]


def paper_rows(rows: list[dict]) -> list[dict]:
    """The paper's ``addition`` rows: the share right of each part, on each split.

    The nulls' seeds are pooled: the share is their mean, and ``lo`` and ``hi`` are their
    smallest and largest share. The core has no phrasings, so it is on both splits.

    Args:
        rows: The rows of ``run``.

    Returns:
        One row for each part and split: ``part``, ``split``, ``share``, ``lo``, ``hi``, ``n``.

    Examples:
        >>> rows = [{"table": "core", "k": 100, "n": 100, "share": 1.0, "lo": 0.96, "hi": 1.0},
        ...         {"table": "whole", "split": "train", "arm": "null-table-0", "share": 0.1,
        ...          "lo": 0.0, "hi": 0.2, "n": 10},
        ...         {"table": "whole", "split": "train", "arm": "null-table-1", "share": 0.3,
        ...          "lo": 0.2, "hi": 0.4, "n": 10}]
        >>> for r in paper_rows(rows):
        ...     print(r["part"], r["split"], round(r["share"], 2), r["lo"], r["hi"])
        core train 1.0 0.96 1.0
        core heldout 1.0 0.96 1.0
        null-table train 0.2 0.1 0.3
    """
    out = []

    def add(part: str, split: str, r: dict) -> None:
        """Append one paper row.

        Args:
            part: The part of the skill.
            split: ``train`` or ``heldout``.
            r: A row with ``share``, ``lo``, ``hi`` and ``n``.
        """
        out.append({"table": "addition", "part": part, "split": split, "share": r["share"],
                    "lo": r["lo"], "hi": r["hi"], "n": r["n"]})  # fmt: skip

    for r in rows:
        table = r["table"]
        if table == "core":
            for split in SPLITS:
                add("core", split, r)
        elif table == "write":
            add("write", r["split"], r)
        elif table == "read" and r["arm"] == "probe" and r["operand"] == "both":
            add("read", r["split"], r)
        elif table == "gate" and r["where"] == "answer slot":
            add("gate", r["split"], r)
        elif table == "whole" and not r["arm"].startswith("null-"):
            add(r["arm"], r["split"], r)
    nulls: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["table"] == "whole" and r["arm"].startswith("null-"):
            nulls.setdefault((r["arm"].rsplit("-", 1)[0], r["split"]), []).append(r)
    for (part, split), seeds in nulls.items():
        shares = [r["share"] for r in seeds]
        add(part, split, {"share": sum(shares) / len(shares), "lo": min(shares),
                          "hi": max(shares), "n": seeds[0]["n"]})  # fmt: skip
    return out


def batches(tokenizer, texts: list[str], size: int = 128) -> list:
    """The texts' token ids in batches of texts of one length, so no batch needs padding.

    Args:
        tokenizer: The tokenizer.
        texts: The texts.
        size: The most texts in one batch.

    Returns:
        ``(indices, ids)`` pairs: the texts' places in ``texts`` and their ``[n, len]`` ids.
    """
    import torch

    by_length: dict[int, list[tuple[int, list[int]]]] = {}
    for i, text in enumerate(texts):
        ids = tokenizer.encode(text)
        by_length.setdefault(len(ids), []).append((i, ids))
    out = []
    for group in by_length.values():
        for start in range(0, len(group), size):
            chunk = group[start : start + size]
            out.append(([i for i, _ in chunk], torch.tensor([ids for _, ids in chunk])))
    return out


def fit_probe(x, y, classes: int, seed: int = SEED):
    """A softmax probe of ``y`` on ``x``, standardised, then folded to raw states.

    Args:
        x: The states, ``[n, d]``.
        y: The labels, ``[n]``.
        classes: The number of labels.
        seed: The seed of the probe's start.

    Returns:
        ``{"W": [classes, d], "b": [classes]}`` on raw states.
    """
    import torch

    torch.manual_seed(seed)
    mean, std = x.mean(0), x.std(0) + 1e-5
    z = (x - mean) / std
    lin = torch.nn.Linear(x.shape[1], classes)
    opt = torch.optim.Adam(lin.parameters(), PROBE_LR, weight_decay=PROBE_DECAY)
    weight = None
    if classes == 2:  # the gate: balance its two classes
        weight = len(y) / (2 * torch.bincount(y, minlength=2).float().clamp(min=1))
    for _ in range(PROBE_STEPS):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(z), y, weight=weight).backward()
        opt.step()
    w, b = fold(lin.weight.detach(), lin.bias.detach(), mean, std)
    return {"W": w, "b": b}


def gate_scores(gate, states):
    """The gate's scores on ``states``.

    Args:
        gate: The gate op.
        states: ``[n, d]``.

    Returns:
        ``[n]``.
    """
    import torch

    f = gate.params["function"]
    return states @ torch.tensor(f["w"]) + f["b"]
