"""``superposition`` draws: audits of the superpositions defined in ``data/superpositions/``.

A superposition is a sparse direction over one layer's MLP neurons (issue #3215).
``open-interpretability superpositions`` writes the definitions, one per line (issue #3686).
:func:`openinterpretability.planning.planner.plan_next` adds a draw for each definition that has no
experiment and no claim (issue #3687).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR, DEFAULT_WIKI_DIR
from openinterpretability.planning.planner import (
    BASE_WEIGHTS,
    SKILLS,
    Candidate,
    claim_key,
    configured_windows,
)
from openinterpretability.planning.planner_claims import claimed

DEFINITIONS_DIR = Path("data/superpositions")
SHOW_COMMAND = "open-interpretability superpositions show"
# A superposition draw has the weight of one sister draw (the full sister weight, not
# LINK_WEIGHT or UNMATCHED_WEIGHT). Both test a ready unit that no experiment has studied yet.
SUPERPOSITION_WEIGHT = BASE_WEIGHTS["sister"]


def load_definitions(path: Path) -> list[dict]:
    r"""Return the definitions in the JSONL file ``path``, one per non-empty line.

    Args:
        path: Path to the JSONL file holding superposition definitions.

    Returns:
        Parsed definition dictionaries in file order.

    Examples:
        >>> p = getfixture("tmp_path") / "defs.jsonl"
        >>> _ = p.write_text('{"model": "toy/m", "layer": 0}\n\n')
        >>> load_definitions(p)
        [{'model': 'toy/m', 'layer': 0}]
    """
    lines = path.read_bytes().decode().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def definition_identifier(definition: dict):
    """Return the :class:`SuperpositionIdentifier` of one definition.

    Args:
        definition: Parsed superposition definition mapping with model, layer, and members.

    Returns:
        Validated :class:`SuperpositionIdentifier` for ``definition``.

    Examples:
        >>> defn = {
        ...     "model": "o/m", "layer": 1, "method": "c", "source": "t",
        ...     "members": [{"neuron_idx": 3, "weight": 2.0}, {"neuron_idx": 7, "weight": -1.0}],
        ... }
        >>> definition_identifier(defn).slug.startswith("o--m/L1/S")
        True
    """
    from openinterpretability.core.identifiers import SuperpositionIdentifier
    from openinterpretability.core.profiles import SuperpositionProfile, superposition_id

    fields = {k: v for k, v in definition.items() if k not in ("model", "layer")}
    profile = SuperpositionProfile.model_validate(fields)
    return SuperpositionIdentifier(
        model_name=definition["model"],
        layer=definition["layer"],
        superposition_id=superposition_id(profile.members, profile.site),
    )


def default_definitions(model: str) -> Path:
    """Return the file that holds ``model``'s definitions, relative to the repo root.

    Args:
        model: The Hugging Face model identifier whose definitions file path to build.

    Returns:
        Relative path ``data/superpositions/<model-slug>.jsonl``.

    Examples:
        >>> default_definitions("toy/model").as_posix()
        'data/superpositions/toy--model.jsonl'
    """
    from openinterpretability.core.identifiers import model_slug

    return DEFINITIONS_DIR / f"{model_slug(model)}.jsonl"


def definition_file(slug: str) -> str:
    """Return the path where a draw of the superposition ``slug`` writes its definition.

    Args:
        slug: The superposition unit slug used to name its exchange folder.

    Returns:
        Exchange file path ``exchange/<claim-key>/superposition.json``.

    Examples:
        >>> Path(definition_file("o--m/L1/Sabc")).parts
        ('exchange', 'o--m-L1-Sabc', 'superposition.json')
    """
    return f"{DEFAULT_EXCHANGE_DIR}/{claim_key(slug)}/superposition.json"


def superposition_candidates(states, claims: Sequence[str], root: Path) -> list[Candidate]:
    r"""Return a ``superposition`` draw for each unstudied definition under ``root``.

    The definitions are in every ``root/data/superpositions/*.jsonl``. A definition is
    left out when ``states`` has an experiment on it, or when an open PR in ``claims``
    claims it. It is also left out when a scan of it stopped (``wiki/stops/``): it is
    dead or default-on, and no audit can follow. A missing folder gives no draws.

    Args:
        states: Registry unit states keyed by slug, used to skip studied units.
        claims: Texts and claim keys of open PRs and claim branches to skip.
        root: Repository root holding the superpositions folder, wiki archive, and config.

    Returns:
        Unclaimed superposition :class:`Candidate` objects under ``root``.

    Examples:
        >>> root = getfixture("tmp_path")
        >>> d = root / DEFINITIONS_DIR
        >>> d.mkdir(parents=True)
        >>> line = json.dumps({
        ...     "model": "o/m", "layer": 1, "method": "c", "source": "t",
        ...     "members": [{"neuron_idx": 3, "weight": 2.0}, {"neuron_idx": 7, "weight": -1.0}],
        ... })
        >>> _ = (d / "o--m.jsonl").write_text(line + "\n")
        >>> [(c.kind, c.model, c.layer) for c in superposition_candidates({}, [], root)]
        [('superposition', 'o/m', 1)]
    """
    stopped = _stopped(root / DEFAULT_WIKI_DIR)
    folder = root / DEFINITIONS_DIR
    files = sorted(folder.glob("*.jsonl"))
    windows = configured_windows(root / "pyproject.toml")
    out = []
    for path in files:
        for definition in load_definitions(path):
            ident = definition_identifier(definition)
            if ident.slug in states or ident.slug in stopped:
                continue
            if claimed(claim_key(ident.slug), claims):
                continue
            source = path.relative_to(root)
            out.append(_candidate(ident, definition, source, windows.get(ident.model_name)))
    return out


def _stopped(wiki_dir: Path) -> set[str]:
    """The slugs of the chosen units whose scans stopped.

    Args:
        wiki_dir: Registry directory that holds ``stops/`` records.
    """
    from openinterpretability.core.analysis.draws import load_stops

    return {s.identifier.slug for s in load_stops(wiki_dir)} if wiki_dir.is_dir() else set()


def _candidate(ident, definition: dict, source: Path, window: int | None) -> Candidate:
    """The draw that audits the superposition ``ident``, defined in the file ``source``.

    Args:
        ident: Validated :class:`SuperpositionIdentifier` for the candidate unit.
        definition: Parsed definition mapping holding ``members``, ``method``, and ``source``.
        source: Path to the source JSONL file, relative to the repository root.
        window: Optional scan window length in tokens, or None for the model default.
    """
    target = definition_file(ident.slug)
    show = f"{SHOW_COMMAND} {ident.superposition_id} --model {ident.model_name} --out {target}"
    # Pass --definitions only when the definition does not live in the model's default file.
    if source != default_definitions(ident.model_name):
        show += f" --definitions {source.as_posix()}"
    audit = f"--superposition {target}"
    if window:
        audit += f" --window-tokens {window}"
    members = len(definition["members"])
    why = (
        f"an unstudied superposition of {members} neurons on layer {ident.layer} "
        f"({definition['method']}, from {definition['source']})"
    )
    verify = "open-interpretability verify --audit-file <new submission> --corpus <scan corpus>"
    return Candidate(
        kind="superposition",
        model=ident.model_name,
        weight=SUPERPOSITION_WEIGHT,
        rationale=why,
        commands=[show, f"open-interpretability audit {audit}", verify],
        slug=ident.slug,
        skills=SKILLS["superposition"],
        layer=ident.layer,
        audit=audit,
    )
