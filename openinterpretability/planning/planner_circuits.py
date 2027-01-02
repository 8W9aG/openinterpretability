"""``circuit`` draws: an experiment on a circuit with none, or on one that has moved (#4286).

A circuit is a cluster of a model's wiring graph. Its id survives as the registry grows
(``data/circuits/<model>.jsonl``, :mod:`openinterpretability.circuit_ids`). An experiment
on it tests a task hypothesis (:mod:`openinterpretability.core.records.circuit_records`). Its
record keeps the circuit's members as they were (``cluster_members``).

- A circuit with **no experiment** gets a draw of weight :data:`CIRCUIT_WEIGHT`.
- A **stale** circuit has members that changed since its newest experiment. Its draw is
  weighted by the share of members that changed, over all of them, old and new.

A circuit whose newest experiment matches its members gets no draw. Neither does a hub,
which has no experiments of its own (``docs/circuits-and-hubs.md``). The agent writes the
task (prompt pairs) and the reviewer writes the probes. ``open-interpretability loop``
can't, because its agents are API calls, so it draws again over a circuit draw.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR, DEFAULT_WIKI_DIR
from openinterpretability.planning.planner import SKILLS, Candidate, claim_key
from openinterpretability.planning.planner_claims import claimed

CIRCUIT_WEIGHT = 1.0  # like an explanation draw: occasional


def newest_record(wiki_dir: Path, model_slug: str, circuit_id: str):
    """The circuit's newest record, or None when it has none.

    Args:
        wiki_dir: The registry directory that holds archived circuit records.
        model_slug: The model's path slug under the circuits archive.
        circuit_id: The stable identifier of the circuit to look up.

    Returns:
        A ``(path, record)`` pair for the newest archived record, or None.

    Examples:
        >>> newest_record(getfixture("tmp_path"), "toy--model", "C0") is None
        True
    """
    from openinterpretability.core.records.circuit_records import CIRCUITS_WIKI, CircuitRecord

    folder = wiki_dir / CIRCUITS_WIKI / model_slug / circuit_id
    newest = max(folder.glob("*.json"), default=None)
    if newest is None:
        return None
    return newest, CircuitRecord.model_validate_json(newest.read_bytes())


def members_of(hrefs) -> frozenset[str]:
    """``L4/N2999``-style members, from unit pages or labels alike.

    Args:
        hrefs: Unit page links or member labels to normalise.

    Returns:
        Frozenset of canonical ``L<layer>/<unit>`` member labels.

    Examples:
        >>> sorted(members_of(["L4/N2999", "models/toy--m/L2/H3.html"]))
        ['L2/H3', 'L4/N2999']
    """
    from openinterpretability.harness.circuit_measures import MEMBER, Member

    return frozenset(str(Member.parse(h)) for h in hrefs if MEMBER.search(h))


def commands(model: str, circuit_id: str, key: str) -> list[str]:
    """The propose and review commands of a circuit draw, with its working files.

    Args:
        model: The Hugging Face model identifier to pass to the CLI.
        circuit_id: The circuit identifier that the draw tests.
        key: The branch-safe claim key used as the exchange subfolder name.

    Returns:
        Two CLI command strings: ``circuits propose`` and ``circuits review``.

    Examples:
        >>> cmds = commands("toy/m", "C1", "toy--m-circuits-C1")
        >>> len(cmds), cmds[0].startswith("open-interpretability circuits propose --model toy/m")
        (2, True)
    """
    out = f"{DEFAULT_EXCHANGE_DIR}/{key}"
    return [
        f"open-interpretability circuits propose --model {model} --circuit {circuit_id} "
        f"--task {out}/task.json --explanation '<what the members compute>' "
        f"--agent-model <proposer model> --out {out}/hypothesis.json",
        f"open-interpretability circuits review --hypothesis {out}/hypothesis.json "
        f"--probes {out}/probes.json",
    ]


def circuit_candidates(claims: Sequence[str], root: Path) -> list[Candidate]:
    r"""A draw for each circuit with no experiment, or whose members moved (module docstring).

    Args:
        claims: Texts and claim keys of open PRs and claim branches to skip.
        root: Repository root that holds the circuits folder and the wiki archive.

    Returns:
        Unclaimed circuit :class:`Candidate` objects sorted by model file and circuit id.

    Examples:
        >>> root = getfixture("tmp_path")
        >>> d = root / "data" / "circuits"
        >>> d.mkdir(parents=True)
        >>> _ = (d / "toy--m.jsonl").write_text(
        ...     '{"date": "2026-11-16", "event": "new", "id": "C0", "members": ["L0/N1"]}\n'
        ... )
        >>> [(c.kind, c.slug) for c in circuit_candidates([], root)]
        [('circuit', 'toy--m/circuits/C0')]
    """
    from openinterpretability import circuit_ids

    folder = root / circuit_ids.CIRCUITS_DIR
    out = []
    for path in sorted(folder.glob("*.jsonl")):
        model_slug = path.stem
        circuits, _ = circuit_ids.load(path)
        for circuit_id, hrefs in sorted(circuits.items()):
            found = _candidate(root, model_slug, circuit_id, members_of(hrefs))
            if found is not None and not claimed(claim_key(found.slug), claims):
                out.append(found)
    return out


def _candidate(root: Path, model_slug: str, circuit_id: str, now: frozenset[str]):
    """The draw for one circuit, or None when its newest experiment is current.

    Args:
        root: Repository root that holds the wiki archive and ``pyproject.toml``.
        model_slug: The model's path slug under the circuits archive.
        circuit_id: The circuit identifier to evaluate.
        now: Current normalised member labels of the circuit.
    """
    newest = newest_record(root / DEFAULT_WIKI_DIR, model_slug, circuit_id)
    if newest is None:
        weight, why, record, model = CIRCUIT_WEIGHT, "a circuit with no experiment", None, None
    else:
        path, rec = newest
        then = members_of(rec.hypothesis.cluster_members)
        changed = now ^ then
        if not changed:
            return None
        share = len(changed) / len(now | then)
        weight = CIRCUIT_WEIGHT * share
        why = (f"stale: {len(changed)} of {len(now | then)} members changed since its newest "
               f"experiment ({rec.verdict.status})")  # fmt: skip
        record, model = path.as_posix(), rec.hypothesis.model_name
    model = model or _model_name(root, model_slug)
    slug = f"{model_slug}/circuits/{circuit_id}"
    return Candidate(
        kind="circuit", model=model, weight=weight, rationale=why,
        commands=commands(model, circuit_id, claim_key(slug)), slug=slug,
        skills=SKILLS["circuit"], record=record,
    )  # fmt: skip


def _model_name(root: Path, model_slug: str) -> str:
    """The configured model whose slug is ``model_slug``, else the slug with ``--`` as ``/``.

    Args:
        root: Repository root whose ``pyproject.toml`` lists configured models.
        model_slug: The model's path slug to resolve back to a model identifier.
    """
    from openinterpretability.core.identifiers import model_slug as slug_of
    from openinterpretability.planning.planner import configured_models

    for model in configured_models(root / "pyproject.toml"):
        if slug_of(model) == model_slug:
            return model
    return model_slug.replace("--", "/")
