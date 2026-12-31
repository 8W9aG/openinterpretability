"""Judge and score the push-and-judge pilot (issue #6032, ``scripts/push_judge.py``).

The judge items are blind: an item does not say whether the pushed unit is the VERIFIED
pole or a random partner. The scores compare each pole with its own partners, which got
the same push.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

MATCH_AT = 2  # a match score at or above this counts as a match


BEHAVIOURS = ("none", "language", "topic", "persona", "format", "repetition", "broken", "other")


def beats_partners(pole: float, others: Sequence[float]) -> bool:
    """Return true when the pole's score is strictly above every partner's score.

    Args:
        pole: The pole's score.
        others: The partners' scores.
    """
    return all(pole > o for o in others)


def null_share(pole: float, others: Sequence[float]) -> float:
    """Return the chance that a random one of the units is the strict maximum.

    The units are the pole and its partners. If the labels were exchangeable, this is the
    probability that the unit called "pole" beats every other unit.

    Args:
        pole: The pole's score.
        others: The partners' scores.
    """
    scores = [pole, *others]
    top = max(scores)
    strict = 1 if scores.count(top) == 1 else 0
    return strict / len(scores)


def best(scores: Sequence[float]) -> float:
    """Return the largest score, or 0 when there is none.

    Args:
        scores: The scores.
    """
    return max(scores, default=0.0)


def judge_items(rows: Sequence[dict], prompts: Sequence[str], seed: int) -> list[dict]:
    """Return one blind judge item for each unit and setting, in a seeded order.

    An item has an opaque ``id``, the pole's explanation, the baseline replies and the
    pushed replies. It does not say which unit was pushed.

    Args:
        rows: One row for each unit.
        prompts: The prompts that the replies continue.
        seed: The seed of the order.
    """
    items = []
    for row in rows:
        for key, replies in row["pushed"].items():
            items.append(
                {
                    "key": f"{row['unit_id']}|{key}",
                    "explanation": row["explanation"],
                    "prompts": list(prompts),
                    "baseline": row["baseline"],
                    "pushed": replies,
                }
            )
    random.Random(seed).shuffle(items)
    for n, item in enumerate(items):
        item["id"] = f"item-{n:04d}"
    return items


JUDGE_TASK = """You judge what a language model writes when one of its units is pushed.

Each item below gives an explanation of a unit, the model's replies to {n} prompts with
no push (baseline), and its replies to the same prompts with a unit pushed. The pushed
unit may be the unit that the explanation describes, or it may be another unit. Do not
guess which. Judge only the texts.

For each item, write these fields:

- "effect": 0 to 3. How much the pushed replies change, compared with the baseline, in
  a consistent way. 0: no change, or only small changes in wording. 1: some replies
  change, with no common theme. 2: most replies change, with a common theme. 3: every
  reply changes, with one clear common theme.
- "behaviour": one of {behaviours}. The main kind of change. "repetition" means one word
  or phrase again and again. "broken" means the text has no meaning. "none" goes with
  effect 0.
- "match": 0 to 3. How well the change in the pushed replies agrees with the
  explanation. The explanation says when the unit fires. A match is a change toward the
  words, topic or context that the explanation names, or toward what usually comes after
  them. 0: no agreement, or no change. 3: a clear agreement in most replies.

Read every item. Write a JSON list, one object for each item, in this form, to the path
{answer}:

[{{"id": "item-0000", "effect": 2, "behaviour": "topic", "match": 1}}, ...]

Write only that file. Do not run any program.

Items:

"""


def batch_text(items: Sequence[dict], answer: Path, n_prompts: int) -> str:
    """Return the judge prompt for one batch of items.

    Args:
        items: The judge items of the batch.
        answer: The path where the judge writes its answers.
        n_prompts: How many prompts each item has.
    """
    head = JUDGE_TASK.format(
        n=n_prompts, behaviours=", ".join(f'"{b}"' for b in BEHAVIOURS), answer=answer
    )
    blocks = []
    for item in items:
        lines = [f"## {item['id']}", "", f"Explanation: {item['explanation']}", ""]
        for prompt, base, push in zip(
            item["prompts"], item["baseline"], item["pushed"], strict=True
        ):
            lines += [f"Prompt: {prompt!r}", f"  baseline: {base!r}", f"  pushed:   {push!r}"]
        blocks.append("\n".join(lines))
    return head + "\n\n".join(blocks) + "\n"


def read_answers(batches: Path) -> dict[str, dict]:
    """Return every judge answer in ``batches``, keyed by item id.

    Args:
        batches: The folder that holds the ``answer-*.json`` files.
    """
    out: dict[str, dict] = {}
    for path in sorted(batches.glob("answer-*.json")):
        for answer in json.loads(path.read_text()):
            if answer["behaviour"] not in BEHAVIOURS:
                raise ValueError(f"{path}: unknown behaviour {answer['behaviour']!r}")
            out[answer["id"]] = answer
    return out


def unit_scores(rows: Sequence[dict], key_to_answer: Mapping[str, dict]) -> dict[str, dict]:
    """Return each unit's best effect, best match, drift share and behaviours.

    The best effect and best match are each over the unit's push settings.

    Args:
        rows: One row for each unit.
        key_to_answer: The judge's answer for each ``unit|setting`` key.
    """
    out = {}
    for row in rows:
        answers = [key_to_answer[f"{row['unit_id']}|{key}"] for key in row["pushed"]]
        drifts = [d for per_setting in row["drift"].values() for d in per_setting]
        out[row["unit_id"]] = {
            "effect": best([a["effect"] for a in answers]),
            "match": best([a["match"] for a in answers]),
            "drift": sum(drifts) / len(drifts),
            "behaviours": sorted({a["behaviour"] for a in answers} - {"none"}),
            "match_by_setting": {
                key: a["match"] for key, a in zip(row["pushed"], answers, strict=True)
            },
        }
    return out


def compare(rows: Sequence[dict], scores: Mapping[str, dict]) -> list[dict]:
    """Return one row per VERIFIED pole: its scores and its partners' scores.

    Args:
        rows: One row for each unit.
        scores: Each unit's scores, from :func:`unit_scores`.
    """
    poles = [r for r in rows if r["role"] == "verified"]
    out = []
    for pole in poles:
        mates = [r for r in rows if r["role"] == "random" and r["group"] == pole["group"]]
        mine, theirs = scores[pole["unit_id"]], [scores[m["unit_id"]] for m in mates]
        # Each score is compared with the same group's partners only, because they got
        # the same push. The null is per group, because ties differ from group to group.
        out.append(
            {
                "group": pole["group"],
                "unit_id": pole["unit_id"],
                **mine,
                "partner_effect": [t["effect"] for t in theirs],
                "partner_match": [t["match"] for t in theirs],
                "partner_drift": [t["drift"] for t in theirs],
                "beats": beats_partners(mine["effect"], [t["effect"] for t in theirs]),
                "null": null_share(mine["effect"], [t["effect"] for t in theirs]),
                "drift_beats": beats_partners(mine["drift"], [t["drift"] for t in theirs]),
                "drift_null": null_share(mine["drift"], [t["drift"] for t in theirs]),
                "match_beats": beats_partners(mine["match"], [t["match"] for t in theirs]),
                "match_null": null_share(mine["match"], [t["match"] for t in theirs]),
                "partner_match_by_setting": [t["match_by_setting"] for t in theirs],
            }
        )
    return out


def summary(groups: Sequence[dict]) -> dict:
    """Return the shares, their Wilson intervals and the exchangeable null.

    The match of the poles and of their partners is also compared with Fisher's exact
    test, over all settings and at each setting.

    Args:
        groups: One row for each pole, from :func:`compare`.
    """
    from openinterpretability.builder.pages.learned_baseline import fisher_exact, wilson

    n = len(groups)
    # "matched" counts only poles that beat their partners on effect, as the issue asks.
    # The match shares below count every pole, which is the comparison that has power.
    beat = [g for g in groups if g["beats"]]
    matched = [g for g in beat if g["match"] >= MATCH_AT]
    drift_beat = sum(g["drift_beats"] for g in groups)
    partner_match = [m for g in groups for m in g["partner_match"]]
    pole_hits = sum(g["match"] >= MATCH_AT for g in groups)
    partner_hits = sum(m >= MATCH_AT for m in partner_match)
    match_beat = sum(g["match_beats"] for g in groups)
    return {
        "poles": n,
        "beats": len(beat),
        "beats_interval": wilson(len(beat), n),
        "beats_null": sum(g["null"] for g in groups) / n,
        "matched": len(matched),
        "matched_interval": wilson(len(matched), len(beat)) if beat else None,
        "pole_match": pole_hits,
        "pole_match_share": pole_hits / n,
        "pole_match_interval": wilson(pole_hits, n),
        "partner_match": partner_hits,
        "partner_units": len(partner_match),
        "partner_match_share": partner_hits / len(partner_match),
        "partner_match_interval": wilson(partner_hits, len(partner_match)),
        "match_fisher_p": fisher_exact(pole_hits, n, partner_hits, len(partner_match)),
        "match_beats": match_beat,
        "match_beats_interval": wilson(match_beat, n),
        "match_beats_null": sum(g["match_null"] for g in groups) / n,
        "match_by_setting": match_by_setting(groups),
        "drift_beats": drift_beat,
        "drift_beats_interval": wilson(drift_beat, n),
        "drift_null": sum(g["drift_null"] for g in groups) / n,
    }


def match_by_setting(groups: Sequence[dict]) -> dict:
    """Return, at each push setting, the poles and partners that match, with Fisher's p.

    Args:
        groups: One row for each pole, from :func:`compare`.
    """
    from openinterpretability.builder.pages.learned_baseline import fisher_exact

    n, out = len(groups), {}
    for key in groups[0]["match_by_setting"]:
        mine = sum(g["match_by_setting"][key] >= MATCH_AT for g in groups)
        theirs = [p[key] for g in groups for p in g["partner_match_by_setting"]]
        hits = sum(m >= MATCH_AT for m in theirs)
        out[key] = {
            "pole": [mine, n],
            "partner": [hits, len(theirs)],
            "p": fisher_exact(mine, n, hits, len(theirs)),
        }
    return out


def write_batches(items: Sequence[dict], batches: Path, count: int, n_prompts: int) -> None:
    """Write the item keys and ``count`` judge prompts into ``batches``.

    Args:
        items: The judge items.
        batches: The folder to write into.
        count: How many batch files to write.
        n_prompts: How many prompts each item has.
    """
    batches.mkdir(parents=True, exist_ok=True)
    keys = {item["id"]: item["key"] for item in items}
    (batches / "keys.json").write_text(json.dumps(keys, indent=1) + "\n")
    size = -(-len(items) // count)
    for b in range(count):
        answer = (batches / f"answer-{b}.json").resolve()
        part = items[b * size : (b + 1) * size]
        (batches / f"batch-{b}.prompt.md").write_text(batch_text(part, answer, n_prompts))
