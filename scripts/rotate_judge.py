"""The blind two-way judge of ``rotate_channels.py`` (#5871): its items, keys and answers.

Each item shows an explanation and two token lists, the pole's top channel and its
control's, in a seeded random order. ``items-<n>.json`` holds the items for a judge, and
``key-<n>.json`` holds which list is the pole's. No judge reads a key.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path

SEED = 5871  # the issue number; seeds the controls, the order and the bootstrap
JUDGE_BATCH = 100  # items in one judge file


def judge_items(rows: Sequence[dict], seed: int = SEED) -> list[dict]:
    """The blind two-way items: an explanation and two channels in a seeded random order.

    Each item hides which list is the pole's. Its key keeps that.

    Args:
        rows: The rows of ``rotate_channels.py run``.
        seed: The seed of the order.
    """
    rng = random.Random(seed)
    items = []
    for i, row in enumerate(sorted(rows, key=lambda r: (r["slug"], r["side"]))):
        pole_first = rng.random() < 0.5
        lists = [row["pole_channels"]["skew"][0], row["control_channels"]["skew"][0]]
        a, b = lists if pole_first else lists[::-1]
        items.append({"id": f"{i:04d}", "slug": row["slug"], "side": row["side"],
                      "explanation": row["explanation"], "a": a, "b": b,
                      "pole_is": "a" if pole_first else "b"})  # fmt: skip
    return items


def write_lines(path: Path, items: Sequence) -> None:
    """Write ``items`` as one JSON array, with one item to a line.

    Args:
        path: The file.
        items: The items.
    """
    body = ",\n".join(json.dumps(it, ensure_ascii=False) for it in items)
    path.write_text(f"[\n{body}\n]\n")


def write_judge(rows: Sequence[dict], judge_dir: Path) -> int:
    """Write the blind judge's item files, and a key file for each, from the labelled rows.

    Returns the number of items.

    Args:
        rows: All rows. Only the labelled rows get an item.
        judge_dir: The folder for ``items-<n>.json`` and ``key-<n>.json``.
    """
    items = judge_items([r for r in rows if r["label"] != "unlabelled"])
    judge_dir.mkdir(parents=True, exist_ok=True)
    for b in range(0, len(items), JUDGE_BATCH):
        batch = items[b : b + JUDGE_BATCH]
        n = b // JUDGE_BATCH
        blind = [{k: it[k] for k in ("id", "explanation", "a", "b")} for it in batch]
        key = [{k: it[k] for k in ("id", "slug", "side", "pole_is")} for it in batch]
        write_lines(judge_dir / f"items-{n}.json", blind)
        write_lines(judge_dir / f"key-{n}.json", key)
    return len(items)


def load_answers(judge_dir: Path) -> dict[str, str]:
    """``{"<slug>|<side>": "pole" | "control"}`` from the judge's answer files and the keys.

    Args:
        judge_dir: The folder with ``key-*.json`` and ``answers-*.json``.
    """
    key = {}
    for path in sorted(judge_dir.glob("key-*.json")):
        key |= {row["id"]: row for row in json.loads(path.read_text())}
    out = {}
    for path in sorted(judge_dir.glob("answers-*.json")):
        for row in json.loads(path.read_text()):
            k = key[row["id"]]
            out[f"{k['slug']}|{k['side']}"] = "pole" if row["choice"] == k["pole_is"] else "control"
    return out
