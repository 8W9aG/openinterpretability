"""Explore draws weighted by a pole's effect on the loss (issue #3486).

On GPT-2, VERIFIED poles bring back no more of a layer's loss than random poles do
(``docs/analyses/registry-coverage.md``). So the registry may favour poles that are easy
to explain over poles that matter. So a share of explore draws (``[tool.openinterpretability]
effect_share``) picks a pole in proportion to its estimated effect. The effects come from
the model's table in ``data/pole-effects/`` (``open-interpretability pole-effects``). These
draws record ``selection: attribution``, so they never count towards the registry
statistics, which use only random draws. A model with no table always draws uniformly.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

EFFECTS_DIR = Path("data") / "pole-effects"
DEFAULT_EFFECT_SHARE = 0.3


def table_path(root: Path, model: str) -> Path:
    """Where ``model``'s table of pole effects is kept, under the repository ``root``.

    Args:
        root: Repository root that holds ``data/pole-effects/``.
        model: The Hugging Face model identifier whose table path to build.

    Returns:
        Path to ``<root>/data/pole-effects/<model-slug>.json``.

    Examples:
        >>> table_path(Path("repo"), "toy/model").as_posix()
        'repo/data/pole-effects/toy--model.json'
    """
    return root / EFFECTS_DIR / f"{model.replace('/', '--')}.json"


def effect_share(pyproject: Path) -> float:
    r"""``[tool.openinterpretability] effect_share``: the share of explore draws by effect.

    Args:
        pyproject: Path to ``pyproject.toml`` holding the planner settings.

    Returns:
        Configured effect-weighted draw share, or :data:`DEFAULT_EFFECT_SHARE`.

    Examples:
        >>> p = getfixture("tmp_path") / "pyproject.toml"
        >>> _ = p.write_text("[tool.openinterpretability]\neffect_share = 0.4\n")
        >>> effect_share(p)
        0.4
    """
    from openinterpretability.planning.planner import _config

    return float(_config(pyproject).get("effect_share", DEFAULT_EFFECT_SHARE))


def unit_slug(model: str, row: dict) -> str:
    """The slug of the pole that a table row names.

    Args:
        model: The Hugging Face model identifier for the pole.
        row: Table entry with ``layer``, ``neuron``, and ``pole`` keys.

    Returns:
        Canonical slug of the pole named by ``row``.

    Examples:
        >>> unit_slug("toy/model", {"layer": 2, "neuron": 5, "pole": "positive"})
        'toy--model/L2/N5-positive'
    """
    from openinterpretability.core.identifiers import NeuronIdentifier

    return NeuronIdentifier(
        model_name=model, layer=row["layer"], neuron_idx=row["neuron"], pole=row["pole"]
    ).slug


def weighted_pole(rng: random.Random, model: str, rows: list[dict], taken: set[str]):
    """A row drawn in proportion to its effect, among untaken poles that raise the loss.

    ``taken`` holds studied slugs and the claim keys of open PRs.

    Args:
        rng: Random generator that draws one pole from the eligible rows.
        model: The Hugging Face model identifier for the rows.
        rows: Pole effect table entries with ``layer``, ``neuron``, ``pole``, and ``effect``.
        taken: Studied slugs and claim keys that must not be drawn again.

    Returns:
        One eligible row from ``rows``, or None when none is free with positive effect.

    Examples:
        >>> rows = [
        ...     {"layer": 0, "neuron": 0, "pole": "positive", "effect": 0.2},
        ...     {"layer": 0, "neuron": 1, "pole": "negative", "effect": 0.5},
        ... ]
        >>> weighted_pole(random.Random(0), "toy/m", rows, {"toy--m/L0/N0-positive"})["neuron"]
        1
    """
    from openinterpretability.planning.planner import claim_key

    slugs = {r_id: unit_slug(model, r) for r_id, r in enumerate(rows)}
    free = [
        r
        for r_id, r in enumerate(rows)
        if r["effect"] > 0 and not {slugs[r_id], claim_key(slugs[r_id])} & taken
    ]
    if not free:
        return None
    return rng.choices(free, weights=[r["effect"] for r in free], k=1)[0]


def effect_draw(rng: random.Random, model: str, pyproject: Path, taken: set[str], window):
    r"""An explore Candidate weighted by effect, or None for a uniform draw.

    It takes one draw from ``rng`` for the share, and one more if it weights.

    Args:
        rng: Random generator used to decide the share and draw a pole.
        model: The Hugging Face model identifier to draw from.
        pyproject: Path to ``pyproject.toml`` used to read ``effect_share`` and the repo root.
        taken: Studied slugs and claim keys to exclude from the draw.
        window: Optional scan window length in tokens, or None for the model default.

    Returns:
        An explore :class:`Candidate` naming the drawn pole, or None.

    Examples:
        >>> root = getfixture("tmp_path")
        >>> p = root / "pyproject.toml"
        >>> _ = p.write_text("[tool.openinterpretability]\neffect_share = 1.0\n")
        >>> t = table_path(root, "toy/m")
        >>> t.parent.mkdir(parents=True)
        >>> _ = t.write_text(
        ...     '{"poles": [{"layer": 0, "neuron": 2, "pole": "positive", "effect": 0.3}]}'
        ... )
        >>> effect_draw(random.Random(0), "toy/m", p, set(), None).slug
        'toy--m/L0/N2-positive'
    """
    from openinterpretability.planning.planner import SKILLS, Candidate, _audit_options

    path = table_path(pyproject.parent, model)
    # Consume the share draw before checking the file so missing tables do not shift RNG state.
    if rng.random() >= effect_share(pyproject) or not path.exists():
        return None
    row = weighted_pole(rng, model, json.loads(path.read_text())["poles"], taken)
    if row is None:
        return None
    audit = (
        f"open-interpretability audit --model {model} --layer {row['layer']} "
        f"--neuron {row['neuron']} --pole {row['pole']} --selection attribution"
    ) + (f" --window-tokens {window}" if window else "")
    return Candidate(
        kind="explore",
        model=model,
        weight=0.0,
        rationale=f"new pole drawn by its estimated loss effect ({row['effect']:.2e}); "
        "selection attribution, so it doesn't count towards registry statistics",
        commands=[audit],
        slug=unit_slug(model, row),
        skills=SKILLS["explore"],
        layer=row["layer"],
        audit=_audit_options([audit]),
    )
