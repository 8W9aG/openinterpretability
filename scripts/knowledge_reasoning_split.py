"""Does the knowledge/reasoning split choose the right test and fix (#5240, exp. 4)?

#5238 §4 classifies each failure before it is fixed. A **knowledge** failure is one where
the model does not have the fact. A **reasoning** failure is one where the model has the
fact, but a route outvotes it. **Both** is a failure where the two tests fail. The type then
chooses the fix and the generalisation test:

- knowledge: a fact edit, tested on new uses of the fitted fact;
- reasoning: a procedure fix, tested on new instances of the procedure.

This script types each prompt of the copy family with the base model's own tests, one prompt
at a time (``classify_family`` on one item):

- **fact asked directly:** the lone second clause, in :data:`DIRECT_FORMS`. It passes when
  the right unit is the top token in one of the forms.
- **enrichment at the subject:** the test reads each MLP's output at the subject's last token
  of the lone clause. It passes when one output puts the right unit in the top
  :data:`ENRICH_SHARE` of the vocabulary, through the final norm and the unembedding.
- **logit lens at the answer position:** the right unit is in the top :data:`LENS_TOP` after
  some block.

Then each stored patch of :data:`ARMS` is put on every test prompt. The **typed** fix puts the
arm of :data:`TYPED` on each prompt by the prompt's type. The **untyped** fixes put one arm on
every prompt. The null shuffles the types inside each test set.

    uv run python scripts/knowledge_reasoning_split.py \
        --out docs/analyses/knowledge-reasoning-split.jsonl
"""

from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
import time
from pathlib import Path

import click
import torch


def _load(name: str):
    """Load a sibling script as a module.

    Args:
        name: The script's file name, with no suffix.

    Returns:
        The module.
    """
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return sys.modules[name]


mgf = _load("mechanism_gate_fix")
model_tests = _load("knowledge_split_model")  # the base model's tests, which need a model

WORDINGS = Path("docs/analyses/copy-family-wordings.jsonl")
ARMS = {  # the stored patches, by arm letter: the id, the kind of fix, and what it changes
    "F": ("1683645ce2b3", "fact edit", "MEMIT at the layer-4 MLP"),
    "A": ("a761c2778439", "procedure fix", "LoRA at the copy heads (layers 3 and 4)"),
    "S": ("2b3d2b4ce124", "fact edit + procedure fix", "MEMIT + LoRA at the early heads"),
    "C": ("63c3aa9c885f", "no type", "LoRA at every MLP"),
}
TYPED = {"knowledge": "F", "reasoning": "A", "both": "S"}  # the arm that each type chooses
TYPES = ("knowledge", "reasoning", "both")
DIRECT_FORMS = ("{art} {y} has {m}", "The {y} has {m}")  # the fact asked directly
ENRICH_SHARE = 0.01  # the share of the vocabulary that counts as enriched
LENS_TOP = 5  # the rank at or above which the lens finds the right unit
SHUFFLES = 200  # draws of the shuffled-type null
SEED = 5240
USES = ("train_facts_reworded", "train_facts_direct")  # knowledge's test: uses of the fact
NEW = ("heldout", "new_facts_reworded")  # reasoning's test: new instances of the procedure
SETS = USES + NEW
TAIL = re.compile(r"(?:\b(an?) )?([\w-]+)\s*$")  # the number at the end of a prompt


def article(word: str) -> str:
    """The indefinite article of ``word``, by its first letter.

    Args:
        word: A noun.

    Returns:
        ``"An"`` before a vowel letter, else ``"A"``.

    Examples:
        >>> article("ant"), article("spider")
        ('An', 'A')
    """
    return "An" if word[:1].lower() in "aeiou" else "A"


def number(prompt: str) -> str:
    """The second clause's number, which ends every prompt of every wording.

    Args:
        prompt: A prompt of the family.

    Returns:
        The last word, with ``a`` or ``an`` before it when the prompt has one.

    Raises:
        ValueError: The prompt does not end in a word.

    Examples:
        >>> number("A spider has eight legs and a car has four")
        'four'
        >>> number("A metre has a hundred")
        'a hundred'
        >>> number("Q: What does a car have?\\nA: twenty-four")
        'twenty-four'
    """
    match = TAIL.search(prompt)
    if match is None:
        raise ValueError(f"no number at the end of {prompt!r}")
    art, word = match.groups()
    # "a hundred" is one number; a lone "a" before the number is not part of it otherwise.
    return f"{art} {word}" if art and word in {"hundred", "thousand", "dozen"} else word


def fact_table(rows: list[dict]) -> dict[str, tuple[str, str]]:
    """Each second subject's fact: its number and its right unit.

    Args:
        rows: Prompts of the family, in any wording.

    Returns:
        The second subject → ``(number, right unit)``.

    Raises:
        ValueError: One subject has two facts.

    Examples:
        >>> fact_table([{"prompt": "A spider has eight legs and a car has four",
        ...              "second": "car", "right": " wheels"}])
        {'car': ('four', ' wheels')}
    """
    out: dict[str, tuple[str, str]] = {}
    for r in rows:
        fact = (number(r["prompt"]), r["right"])
        if out.setdefault(r["second"], fact) != fact:
            raise ValueError(f"{r['second']!r} has two facts: {out[r['second']]} and {fact}")
    return out


def direct_prompts(second: str, m: str) -> list[str]:
    """The fact of the second clause, asked directly in each of :data:`DIRECT_FORMS`.

    Args:
        second: The second subject.
        m: Its number.

    Returns:
        One prompt per form.

    Examples:
        >>> direct_prompts("ant", "six")
        ['An ant has six', 'The ant has six']
    """
    return [f.format(art=article(second), y=second, m=m) for f in DIRECT_FORMS]


def item_type(direct: bool, enriched: bool, lens: bool) -> str:
    """The type of one prompt from its three tests, by ``classify_family`` (#5238 §4).

    Args:
        direct: The fact asked directly gives the right unit.
        enriched: Some MLP at the subject writes the right unit near the top.
        lens: The right unit is near the top at the answer position.

    Returns:
        ``knowledge``, ``reasoning`` or ``both``.

    Examples:
        >>> item_type(False, False, False), item_type(True, True, True)
        ('knowledge', 'reasoning')
        >>> item_type(False, False, True), item_type(False, True, False)
        ('both', 'reasoning')
    """
    from openinterpretability.fix.evaluation import EvalItem, classify_family

    one = EvalItem("item", "", "", direct_answer=direct, subject_enriched=enriched,
                   answer_in_logit_lens=lens)  # fmt: skip
    return classify_family([one])


def routed(types: list[str], fixed: dict[str, list[bool]], rule: dict[str, str]) -> list[bool]:
    """Each prompt's outcome under the arm that its type chooses.

    Args:
        types: Each prompt's type.
        fixed: Each arm's outcome, one value per prompt.
        rule: The arm of each type.

    Returns:
        One value per prompt.

    Examples:
        >>> routed(["knowledge", "reasoning"], {"F": [True, False], "A": [False, True]},
        ...        {"knowledge": "F", "reasoning": "A"})
        [True, True]
    """
    return [fixed[rule[t]][i] for i, t in enumerate(types)]


def share(hits: list[bool]) -> float:
    """The share of ``hits`` that are True, or 0 when there are none.

    Args:
        hits: One value per prompt.

    Returns:
        The share.

    Examples:
        >>> share([True, False]), share([])
        (0.5, 0.0)
    """
    return sum(hits) / len(hits) if hits else 0.0


def shuffled_null(types: list[str], fixed: dict[str, list[bool]], rule: dict[str, str],
                  draws: int = SHUFFLES, seed: int = SEED) -> list[float]:  # fmt: skip
    """The typed fix's share when the types are shuffled among the prompts.

    Args:
        types: Each prompt's type.
        fixed: Each arm's outcome, one value per prompt.
        rule: The arm of each type.
        draws: How many shuffles.
        seed: The seed of the shuffles.

    Returns:
        The share under each shuffle, sorted.

    Examples:
        >>> shuffled_null(["knowledge"] * 2, {"F": [True, False]}, {"knowledge": "F"}, 3)
        [0.5, 0.5, 0.5]
    """
    rng, out = random.Random(seed), []
    for _ in range(draws):
        perm = list(types)
        rng.shuffle(perm)
        out.append(share(routed(perm, fixed, rule)))
    return sorted(out)


def percentile(value: float, null: list[float]) -> float:
    """The share of the null at or below ``value``.

    Args:
        value: The measured share.
        null: The null's shares.

    Returns:
        The share, 0 to 1.

    Examples:
        >>> percentile(0.5, [0.1, 0.5, 0.9])
        0.6667
    """
    return round(sum(v <= value for v in null) / len(null), 4)


def cell(hits: list[bool]) -> dict:
    """The share of ``hits`` with its 95% bootstrap interval and its count.

    Args:
        hits: One value per prompt.

    Returns:
        ``n``, ``share``, ``low`` and ``high``; ``None`` shares for no prompts.

    Examples:
        >>> cell([True, True])
        {'n': 2, 'share': 1.0, 'low': 1.0, 'high': 1.0}
        >>> cell([])
        {'n': 0, 'share': None, 'low': None, 'high': None}
    """
    if not hits:
        return {"n": 0, "share": None, "low": None, "high": None}
    lo, hi = mgf.share_interval(hits)
    return {"n": len(hits), "share": round(share(hits), 4), "low": round(lo, 4),
            "high": round(hi, 4)}  # fmt: skip


def type_rows(name: str, types: list[str], fixed: dict[str, list[bool]]) -> list[dict]:
    """One row per arm and type on one test set: the share fixed, with its interval.

    Args:
        name: The test set.
        types: Each prompt's type.
        fixed: Each arm's outcome (including ``typed``), one value per prompt.

    Returns:
        The rows, with ``all`` as the type of the whole set.

    Examples:
        >>> rows = type_rows("s", ["knowledge", "reasoning"], {"F": [True, False]})
        >>> [(r["type"], r["share"]) for r in rows]
        [('all', 0.5), ('knowledge', 1.0), ('reasoning', 0.0), ('both', None)]
    """
    rows = []
    for arm, hits in fixed.items():
        for t in ("all", *TYPES):
            sub = [h for h, k in zip(hits, types, strict=True) if t in ("all", k)]
            rows.append({"table": "fixed", "set": name, "arm": arm, "type": t, **cell(sub)})
    return rows


def verdicts(rows: list[dict]) -> list[dict]:
    """Each arm's score on the test that each type chooses, against one pooled test.

    The pooled test is the new instances alone, the hold-out of #5220. The typed test of a
    knowledge prompt is the uses of its fact, and that of a reasoning prompt is new instances.

    Args:
        rows: The ``fixed`` rows of :func:`type_rows`.

    Returns:
        One row per arm and type, with the mean share over :data:`USES` and over :data:`NEW`.

    Examples:
        >>> rows = [{"table": "fixed", "set": s, "arm": "F", "type": "knowledge", "share": v}
        ...         for s, v in zip(SETS, (0.8, 0.6, 0.1, 0.0))]
        >>> verdicts(rows)[0]["uses"], verdicts(rows)[0]["new"]
        (0.7, 0.05)
    """
    out = []
    keys = sorted({(r["arm"], r["type"]) for r in rows if r["type"] in TYPES},
                  key=lambda k: (k[0], TYPES.index(k[1])))  # fmt: skip
    for arm, t in keys:
        by_set = {r["set"]: r["share"] for r in rows if (r["arm"], r["type"]) == (arm, t)}
        uses = [by_set[s] for s in USES if by_set.get(s) is not None]
        new = [by_set[s] for s in NEW if by_set.get(s) is not None]
        u = round(sum(uses) / len(uses), 4) if uses else None
        n = round(sum(new) / len(new), 4) if new else None
        out.append({"table": "verdict", "arm": arm, "type": t, "uses": u, "new": n,
                    "typed_test": u if t == "knowledge" else n})  # fmt: skip
    return out


def main_rows(sets: dict[str, list[dict]], types: dict[str, list[str]],
              fixed: dict[str, dict[str, list[bool]]]) -> list[dict]:  # fmt: skip
    """The result rows of every test set: shares, typed against untyped, and the null.

    Args:
        sets: The base-wrong prompts of each test set.
        types: Each set's prompt types.
        fixed: Each set's outcome per arm, one value per prompt.

    Returns:
        The ``fixed``, ``difference``, ``null`` and ``verdict`` rows.

    Examples:
        >>> f = {"F": [True, False], "A": [False, True], "S": [False, False],
        ...      "C": [True, True]}
        >>> rows = main_rows({"heldout": [{}, {}]}, {"heldout": ["knowledge", "reasoning"]},
        ...                  {"heldout": f})
        >>> [r for r in rows if r["table"] == "null"][0]["typed"]
        1.0
    """
    rows: list[dict] = []
    for name in sets:
        t, f = types[name], dict(fixed[name])
        f["typed"] = routed(t, f, TYPED)
        rows += type_rows(name, t, f)
        for arm in ARMS:
            d, lo, hi = mgf.paired_difference(f["typed"], f[arm])
            rows.append({"table": "difference", "set": name, "a": "typed", "b": arm,
                         "difference": round(d, 4), "low": round(lo, 4),
                         "high": round(hi, 4)})  # fmt: skip
        null = shuffled_null(t, f, TYPED)
        rows.append({"table": "null", "set": name, "typed": round(share(f["typed"]), 4),
                     "null_median": round(null[len(null) // 2], 4),
                     "null_low": round(null[int(0.025 * len(null))], 4),
                     "null_high": round(null[int(0.975 * len(null)) - 1], 4),
                     "percentile": percentile(share(f["typed"]), null)})  # fmt: skip
    return rows + verdicts([r for r in rows if r["table"] == "fixed"])


@click.command()
@click.option("--out", type=click.Path(path_type=Path),
              default=Path("docs/analyses/knowledge-reasoning-split.jsonl"))  # fmt: skip
@click.option("--wiki-dir", type=click.Path(path_type=Path), default=Path("wiki"))
def main(out: Path, wiki_dir: Path) -> None:  # long-function: one run; pragma: no cover
    """Type every test prompt, put each arm on it, and write the rows.

    Args:
        out: Where to write the rows.
        wiki_dir: The registry that holds the patches.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.fix.family import FAMILY, MODEL, token, top_tokens
    from openinterpretability.fix.wordings import pair, read_wordings, unseen
    from openinterpretability.patches.session import patched, resolve

    torch.manual_seed(SEED)
    runner = _load_runner(MODEL, "cpu", "float32")
    model, tok = runner.model, runner.tokenizer
    for p in model.parameters():
        p.requires_grad_(False)
    words = read_wordings(FAMILY, WORDINGS)
    other = sorted(n for n in words.wrong if n != "original")
    held, _ = unseen(words, ["original"])
    new_rw, _ = unseen(words, other)
    _, right_rows = unseen(words, list(words.wrong))
    train_rw = [r for n in other for r in words.wrong[n] if pair(r) in words.train_pairs]
    facts = fact_table([*words.wrong["original"], *new_rw, *train_rw, *right_rows])
    train_seconds = sorted({r["second"] for r in words.wrong["original"]
                            if pair(r) in words.train_pairs})  # fmt: skip
    direct_rows = [{"prompt": q, "second": y, "right": facts[y][1], "copied": ""}
                   for y in train_seconds for q in direct_prompts(y, facts[y][0])]  # fmt: skip
    candidates = {"train_facts_reworded": train_rw, "train_facts_direct": direct_rows,
                  "heldout": held, "new_facts_reworded": new_rw, "right": right_rows}  # fmt: skip

    # The fact tests of every second subject: asked directly, and enrichment.
    seconds = sorted({r["second"] for rows in candidates.values() for r in rows})
    click.echo(f"fact tests of {len(seconds)} subjects")
    d_prompts = [q for y in seconds for q in direct_prompts(y, facts[y][0])]
    d_tops = top_tokens(model, tok, d_prompts)
    k = len(DIRECT_FORMS)
    direct = {y: any(d_tops[i * k + j] == token(tok, facts[y][1]) for j in range(k))
              for i, y in enumerate(seconds)}  # fmt: skip
    enriched = {
        y: model_tests.enriched(
            runner,
            direct_prompts(y, facts[y][0])[0],
            len(tok.encode(f"{article(y)} {y}", add_special_tokens=False)) - 1,
            token(tok, facts[y][1]),
            ENRICH_SHARE,
        )
        for y in seconds
    }
    click.echo(f"direct right: {sum(direct.values())}/{len(seconds)}, "
               f"enriched: {sum(enriched.values())}/{len(seconds)}")  # fmt: skip

    # The base model's answers and lens, then the base-wrong (or base-right) prompts.
    sets, types, base_n = {}, {}, {}
    started = time.monotonic()
    for n, (name, rows) in enumerate(candidates.items(), 1):
        rights = [token(tok, r["right"]) for r in rows]
        tops, best = model_tests.diagnose(runner, [r["prompt"] for r in rows], rights)
        keep_right = name == "right"
        kept = [(r, b) for r, t, b, g in zip(rows, tops, best, rights, strict=True)
                if (t == g) == keep_right]  # fmt: skip
        base_n[name] = len(rows)
        sets[name] = [r for r, _ in kept]
        types[name] = [item_type(direct[r["second"]], enriched[r["second"]], b <= LENS_TOP)
                       for r, b in kept]  # fmt: skip
        counts = {t: types[name].count(t) for t in TYPES}
        eta = (time.monotonic() - started) / n * (len(candidates) - n)
        click.echo(f"[{n}/{len(candidates)}] {name}: {len(kept)}/{len(rows)} kept, {counts}, "
                   f"ETA {eta / 60:.1f} min")  # fmt: skip

    # Each arm's outcome on every kept prompt.
    fixed: dict[str, dict[str, list[bool]]] = {name: {} for name in sets}
    for n, arm in enumerate(ARMS, 1):
        with patched(model, resolve(ARMS[arm][0], wiki_dir, MODEL)):
            for name, rows in sets.items():
                tops = top_tokens(model, tok, [r["prompt"] for r in rows])
                right = [t == token(tok, r["right"]) for t, r in zip(tops, rows, strict=True)]
                # A right copy is broken when the arm loses its right answer.
                fixed[name][arm] = [not v for v in right] if name == "right" else right
        held_share = share(fixed["heldout"][arm])
        click.echo(f"[{n}/{len(ARMS)}] {arm}: held-out fixed {held_share:.3f}, "
                   f"right copies broken {share(fixed['right'][arm]):.3f}")  # fmt: skip

    rows = main_rows(sets, types, fixed)
    meta = {"table": "metadata", "issue": 5240, "experiment": 4, "model": MODEL,
            "family": str(FAMILY), "wordings": str(WORDINGS), "other_wordings": len(other),
            "arms": ARMS, "typed": TYPED, "direct_forms": list(DIRECT_FORMS),
            "enrich_share": ENRICH_SHARE, "lens_top": LENS_TOP, "shuffles": SHUFFLES,
            "bootstrap": mgf.BOOTSTRAP, "seed": SEED, "subjects": len(seconds),
            "subjects_direct_right": sum(direct.values()),
            "subjects_enriched": sum(enriched.values()),
            "candidates": base_n, "kept": {k: len(v) for k, v in sets.items()},
            "types": {k: {t: v.count(t) for t in TYPES} for k, v in types.items()}}  # fmt: skip
    all_rows = [meta, *rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
    for r in all_rows:
        if r["table"] in ("metadata", "null", "difference", "verdict"):
            click.echo(json.dumps(r))
    click.echo(f"wrote {len(all_rows)} rows → {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
