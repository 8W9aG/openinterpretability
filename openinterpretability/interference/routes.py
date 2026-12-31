"""Route level: whether each recorded route still holds on a changed model (issue #5230).

A circuit can break although its units keep. So the report re-runs the routes the registry
records, on every side:

- **Answer routes.** The newest record of each claim that stands VERIFIED is reviewed again
  with its own claim, probes, policy and seed (``answer_review.review``). No record is written.
  A route *flips* when it is VERIFIED on the base and not on a side.
- **Explanations.** Each explained prompt's best record has its causal coverage measured
  again (``explain_coverage.prompt_coverage``), with the record's own explained units. A
  coverage *drop* is the base's coverage less the side's.

Each side gets corpus means of its own, cached under the side's key, so a patched model
never reuses the base's means.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from openinterpretability.interference.report import say as report_say

TOL = 1e-6
ROUTE_SEED = 5220  # the seed of a route sample (--route-sample): the issue that set it


def answer_records(wiki_dir: Path, model: str) -> list:
    """The newest record of each answer claim of ``model`` that stands VERIFIED.

    Args:
        wiki_dir: The registry wiki root that holds answer experiment records.
        model: The model name whose VERIFIED answer records are collected.

    Returns:
        Newest standing VERIFIED answer records for ``model``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     answer_records(Path(d), "EleutherAI/pythia-70m")
        []
    """
    from openinterpretability.core.identifiers import model_slug
    from openinterpretability.core.records.answer_records import ANSWERS_WIKI, load

    root = Path(wiki_dir) / ANSWERS_WIKI / model_slug(model)
    out = []
    for folder in sorted(root.iterdir()) if root.is_dir() else []:
        newest: dict[int, object] = {}
        for record in load(Path(wiki_dir), model, folder.name):
            newest[record.claim.attempt] = record
        out += [r for r in newest.values() if r.verdict.status == "VERIFIED"]
    return out


def explanation_records(wiki_dir: Path, model: str) -> list:
    """The best explanation record of each prompt of ``model`` that keeps its inputs.

    Args:
        wiki_dir: The registry wiki root that holds explanation records.
        model: The model name whose explanation records are collected.

    Returns:
        Best explanation records for ``model`` that keep their recorded inputs.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     explanation_records(Path(d), "openai-community/gpt2")
        []
    """
    from openinterpretability.core.records.explanation_records import best, load_all

    out = []
    for records in load_all(Path(wiki_dir)).values():
        mine = [r for _, r in records if r.model_name == model and r.inputs is not None]
        if (chosen := best(mine)) is not None:
            out.append(chosen)
    return out


def sample(records: list, size: int | None, seed: int = ROUTE_SEED) -> list:
    """A seeded random sample of ``size`` explanation records, sorted by prompt.

    Each route takes about a minute on each side, so a report on every route of a large
    registry takes hours. A sample of 50 routes, as the held-out prompts of a fix record
    (#13533), takes much less time (#5220). The records are sorted by prompt and record id
    before the draw, so the same registry gives the same sample in each run.

    Args:
        records: The explanation records, as :func:`explanation_records` gives them.
        size: The sample's size, or None for every record. With no more records than
            ``size``, every record.
        seed: The seed of the draw.

    Returns:
        The sampled records, sorted by prompt and record id.

    Examples:
        >>> from types import SimpleNamespace as R
        >>> recs = [R(prompt=p, id="x") for p in "dcba"]
        >>> [r.prompt for r in sample(recs, None)]
        ['a', 'b', 'c', 'd']
        >>> [r.prompt for r in sample(recs, 9)]
        ['a', 'b', 'c', 'd']
        >>> [r.prompt for r in sample(recs, 2, seed=0)]
        ['b', 'd']
    """
    import random

    ordered = sorted(records, key=lambda r: (r.prompt, r.id))
    if size is None or size >= len(ordered):
        return ordered
    keep = sorted(random.Random(seed).sample(range(len(ordered)), size))
    return [ordered[i] for i in keep]


def clock(seconds: float) -> str:
    """``seconds`` as minutes and seconds, for a progress line.

    Args:
        seconds: A time in seconds.

    Returns:
        The time, such as ``4m05s``.

    Examples:
        >>> clock(0), clock(59.9), clock(245), clock(3725)
        ('0m00s', '0m59s', '4m05s', '62m05s')
    """
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}m{rest:02d}s"


def progress(done: int, total: int, elapsed: float) -> str:
    """The time so far, and the time left at the mean time of each record so far.

    Args:
        done: The records that are done.
        total: All the records.
        elapsed: The seconds since the first record started.

    Returns:
        The elapsed time and, after the first record, the ETA.

    Examples:
        >>> progress(0, 50, 0.0)
        'elapsed 0m00s'
        >>> progress(2, 50, 120.0)
        'elapsed 2m00s, ETA 48m00s'
        >>> progress(50, 50, 600.0)
        'elapsed 10m00s, ETA 0m00s'
    """
    if done == 0:
        return f"elapsed {clock(elapsed)}"
    return f"elapsed {clock(elapsed)}, ETA {clock(elapsed / done * (total - done))}"


def side_means(sides: dict, key: str, texts: list[str], tokens: int) -> dict:
    """Each side's unit means over ``texts``, cached under ``key`` and the side's name.

    Args:
        sides: Mapping from side name to side object (:mod:`.floors`).
        key: Base cache key prefix, usually the base model's name.
        texts: Corpus documents used to compute unit activation means.
        tokens: Number of tokens from ``texts`` to average over.

    Returns:
        Mapping from side name to that side's cached unit activation means.
    """
    from openinterpretability.explain import unit_means

    out = {}
    for name, side in sides.items():
        with side.entered() as runner:
            out[name] = unit_means(runner, f"{key}+{name}:{side.name}", texts, tokens)
    return out


def answer_routes(sides: dict, records: list, means: dict,
                  say: Callable[[str], None] = report_say) -> list[dict]:  # fmt: skip
    """One row per VERIFIED answer route: its status on each side, and its counted flip.

    Args:
        sides: Mapping from side name to side object, including ``base`` and ``changed``.
        records: VERIFIED answer records from :func:`answer_records` to review again.
        means: Per-side unit activation means from :func:`side_means`.
        say: Prints one progress line before each record, with the time so far and the ETA.

    Returns:
        List of answer-route row dicts with per-side statuses, flips and counted flag.
    """
    from openinterpretability.answers.answer_review import review

    rows = []
    start = time.monotonic()
    for i, record in enumerate(records):
        done = progress(i, len(records), time.monotonic() - start)
        say(f"route {i + 1}/{len(records)}: answer {record.id} ({done})")
        status = {}
        for name, side in sides.items():
            seed = record.verdict.measures.null_seed or 0
            with side.entered() as runner:
                again = review(runner, means[name], record.claim, record.probes,
                               record.verdict.policy, seed=seed)  # fmt: skip
            failed = [g for g, ok in again.verdict.gates.items() if not ok]
            status[name] = {"status": again.verdict.status, "failed": failed}
        held = status["base"]["status"] == "VERIFIED"
        flips = {k: held and v["status"] != "VERIFIED" for k, v in status.items() if k != "base"}
        floors = [v for k, v in flips.items() if k.startswith("floor")]
        rows.append({"table": "route", "kind": "answer", "id": record.id,
                     "prompt": record.claim.prompt, "status": status, "flips": flips,
                     "counts": flips["changed"] and not any(floors)})  # fmt: skip
    return rows


def explanation_routes(sides: dict, records: list, means: dict,
                       say: Callable[[str], None] = report_say) -> list[dict]:  # fmt: skip
    """One row per explained prompt: its coverage on each side, and its counted drop.

    Args:
        sides: Mapping from side name to side object, including ``base`` and ``changed``.
        records: Explanation records from :func:`explanation_records` to measure again.
        means: Per-side unit activation means from :func:`side_means`.
        say: Prints one progress line before each record, with the time so far and the ETA.

    Returns:
        List of explanation-route row dicts with per-side coverages, drops and counted flag.
    """
    from openinterpretability.core.records.answer_records import parse_unit
    from openinterpretability.explain.explain_coverage import prompt_coverage

    rows = []
    start = time.monotonic()
    for i, record in enumerate(records):
        done = progress(i, len(records), time.monotonic() - start)
        say(f"route {i + 1}/{len(records)}: explanation {record.prompt_id} ({done})")
        units = [parse_unit(label) for label in record.inputs.explained]
        order = [(unit, 0.0, "VERIFIED", True) for unit in units]
        coverage = {}
        for name, side in sides.items():
            token, at = record.inputs.token_id, record.position
            with side.entered() as runner:
                found = prompt_coverage(runner, record.prompt, means[name], token, at, order,
                                        draws=0)  # fmt: skip
            coverage[name] = found["coverage"]
        drop = {k: (coverage["base"] or 0) - (v or 0) for k, v in coverage.items() if k != "base"}
        floor = max([v for k, v in drop.items() if k.startswith("floor")] or [0.0])
        rows.append({"table": "route", "kind": "explanation", "prompt": record.prompt,
                     "coverage": coverage, "drop": drop,
                     "counts": drop["changed"] > max(floor, 0.0) + TOL})  # fmt: skip
    return rows
