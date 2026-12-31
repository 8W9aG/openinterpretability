"""A new explanation record must agree with the registry it was written against (#5173).

``reproduce`` measures an explanation record again with the record's own explained and
blocked unit sets (:mod:`openinterpretability.reproduction.reproduce_explanation`). That keeps an
old record reproducible after the registry changes. But a new record's sets come from the
person who wrote it, so they must also agree with the registry in the checkout:

- each explained unit is VERIFIED, or is a member of a VERIFIED superposition or circuit,
  as :func:`openinterpretability.explain.explain` decides;
- each blocked unit is neither explained nor unstudied, as the experiment plan decides
  (:mod:`openinterpretability.explain.explain_plan`);
- each listed unit's status is the registry's, and its explanation is the registry's
  explanation when the unit is VERIFIED, and none otherwise.

:func:`registry_mismatches` returns each disagreement. ``reproduce`` runs it only on the
records that a change adds, before it loads a model.

The registry can change between the time a record is written and the time CI checks it
(#13678). So a record keeps the git commit that was checked out when it was written
(:func:`registry_commit`). :func:`check` compares the record with the checkout's registry
first. When they disagree, it compares the record with the registry at that commit
(:func:`pinned_mismatches`). The record passes when either comparison finds nothing.

The pin must be a full commit id and an ancestor of the base ref, the branch that the
change merges into. An ancestor of the checked-out commit is not enough. In CI, the
checked-out commit is the PR's merge commit. So a commit on the PR's own branch is its
ancestor too. That commit can hold any registry.
"""

from __future__ import annotations

import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

UNSTUDIED = ("unstudied", None, None)
NO_PIN = "the record pins no registry commit, so registry drift can fail it (#13678)"
FULL_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")  # a SHA-1 or SHA-256 commit id


def registry_commit(root: Path) -> str | None:
    """The commit that is checked out in the git repository at ``root``.

    Args:
        root: A directory in the repository that holds the registry.

    Returns:
        The full commit hash, or None when ``root`` is not in a git repository or git is
        not installed.

    Examples:
        >>> registry_commit(getfixture("tmp_path")) is None
        True
    """
    try:
        found = _git(root, "rev-parse", "--verify", "HEAD^{commit}")
    except FileNotFoundError:  # no git on the PATH
        return None
    return found.stdout.strip() or None


def check(record, wiki_dir: Path, base_ref: str = "HEAD") -> tuple[list[str], list[str]]:
    """``(mismatches, warnings)`` of a new record against the registry.

    The checkout's registry is compared first. When it disagrees and the record has a
    pin, the registry at the pinned commit is compared. The record passes when either
    comparison finds nothing.

    Args:
        record: Explanation record to check.
        wiki_dir: The checkout's registry directory, in a git repository.
        base_ref: The ref that the pin must be an ancestor of: the base branch in CI.

    Returns:
        The mismatches, empty when the record passes, and the warnings.

    Examples:
        >>> from types import SimpleNamespace
        >>> rec = SimpleNamespace(model_name="m", units=[],
        ...     inputs=SimpleNamespace(explained=[], blocked=[], registry_commit=None))
        >>> check(rec, getfixture("tmp_path")) == ([], [NO_PIN])
        True
    """
    pin = record.inputs.registry_commit
    wrong = registry_mismatches(record, wiki_dir)
    if not wrong:
        return [], [] if pin else [NO_PIN]
    if pin is None:
        return [*wrong, NO_PIN], []
    pinned = pinned_mismatches(record, wiki_dir, pin, base_ref)
    if not pinned:
        return [], []
    return [*wrong, *(f"at the pinned registry {pin[:12]}: {w}" for w in pinned)], []


def pinned_mismatches(record, wiki_dir: Path, pin: str, base_ref: str = "HEAD") -> list[str]:
    """Each way that ``record`` disagrees with the registry at the commit ``pin``.

    The pin must be a full commit id and an ancestor of ``base_ref``. ``git archive`` copies the
    registry at the pin into a temporary directory. It copies only the parts that
    :func:`registry_mismatches` reads for the record's model.

    Args:
        record: Explanation record to check.
        wiki_dir: The checkout's registry directory, in a git repository.
        pin: The commit that the record pins.
        base_ref: The ref that the pin must be an ancestor of: the base branch in CI.

    Returns:
        Disagreement strings, or an empty list when the record matches that registry.

    Examples:
        >>> from types import SimpleNamespace
        >>> rec = SimpleNamespace(model_name="m", units=[])
        >>> pinned_mismatches(rec, getfixture("tmp_path") / "wiki", "abc")
        ["its registry pin 'abc' is not a full commit id"]
    """
    from openinterpretability.explain import explain_groups
    from openinterpretability.planning.planner_states import forget_reads

    root = Path(wiki_dir).resolve().parent
    # Only a full commit id: git reads a short or symbolic one as a ref or an option.
    if not FULL_COMMIT.fullmatch(pin):
        return [f"its registry pin {pin!r} is not a full commit id"]
    # A pin outside the base branch's history can name any registry, so it does not count.
    # A commit on the PR's own branch is an example.
    if _git(root, "merge-base", "--is-ancestor", pin, base_ref).returncode:
        return [f"its registry pin {pin} is not a commit in the history of {base_ref}"]
    model = record.model_name
    wiki = Path(Path(wiki_dir).resolve().name)  # the registry, relative to the repository
    paths = _registry_paths(wiki, model)
    # git archive refuses a path that the commit does not have, so list the ones it has.
    listed = _git(root, "ls-tree", "--name-only", pin, *paths).stdout.split()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        if listed:
            archive = out / "registry.tar"  # pragma: no mutate, equivalent: any free name
            _git(root, "archive", f"--output={archive}", pin, *listed)
            with tarfile.open(archive) as tar:
                tar.extractall(out, filter="data")  # pragma: no mutate, equivalent: git's own
        groups = explain_groups.superpositions(model, out / paths[-2]) + explain_groups.circuits(
            model, out / paths[-1]
        )
        pinned_wiki = out / wiki
        try:  # load_states keeps each read in memory; this copy is read once
            return registry_mismatches(record, pinned_wiki, groups=groups)
        finally:
            forget_reads(pinned_wiki)


def _registry_paths(wiki: Path, model: str) -> list[Path]:
    """The paths, relative to the repository, that the registry check reads for ``model``.

    The last two are the superposition and circuit definition directories.

    Args:
        wiki: The registry directory, relative to the repository.
        model: Model name whose experiment and circuit records are read.
    """
    from openinterpretability.circuit_ids import CIRCUITS_DIR
    from openinterpretability.core.errata import errata_path
    from openinterpretability.core.identifiers import model_slug
    from openinterpretability.core.paths import draws_dir, experiments_dir, stops_dir
    from openinterpretability.core.records.circuit_records import CIRCUITS_WIKI
    from openinterpretability.planning.planner_superpositions import DEFINITIONS_DIR

    slug = model_slug(model)
    return [
        experiments_dir(wiki) / slug, wiki / CIRCUITS_WIKI / slug, errata_path(wiki),
        draws_dir(wiki), stops_dir(wiki), DEFINITIONS_DIR, CIRCUITS_DIR,
    ]  # fmt: skip


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    """Run ``git`` in ``root``, and capture its output.

    Args:
        root: Directory to run git in.
        *args: Arguments for ``git``.
    """
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def registry_mismatches(record, wiki_dir: Path, groups=None) -> list[str]:
    """Each way that ``record`` disagrees with the registry under ``wiki_dir``.

    Args:
        record: Explanation record to check against the registry.
        wiki_dir: Registry directory to load unit and circuit labels from.
        groups: Preloaded superposition and circuit definitions, or None to load them.

    Returns:
        Disagreement strings, or an empty list when the record matches the registry.

    Examples:
        >>> from types import SimpleNamespace
        >>> rec = SimpleNamespace(model_name="m", units=[],
        ...     inputs=SimpleNamespace(explained=[], blocked=[]))
        >>> registry_mismatches(rec, getfixture("tmp_path"), groups=[])
        []
    """
    from openinterpretability import explain as ex
    from openinterpretability.explain import explain_groups
    from openinterpretability.planning.planner import load_states

    model = record.model_name
    labels = ex.registry_labels(wiki_dir, model, load_states(wiki_dir, model=model))
    circuit_labels = explain_groups.circuit_labels(wiki_dir, model)
    if groups is None:
        groups = explain_groups.superpositions(model) + explain_groups.circuits(model)

    def group_label(g) -> tuple[str, str | None]:
        """Return the registry status and explanation for group ``g``.

        Args:
            g: Superposition or circuit group definition.
        """
        if g.kind == "superposition":
            return labels.get(g.slug, UNSTUDIED)[:2]
        return circuit_labels.get(g.slug, ("unstudied", None))

    covered = {u for g in groups if group_label(g)[0] == "VERIFIED" for u in g.units}
    out = _sets(record, model, labels, covered)
    by_name = {g.name: g for g in groups}
    for u in record.units:
        if u.kind in ("pole", "head"):
            status, text = _status(model, labels, u.unit)
        elif u.unit in by_name:
            status, text = group_label(by_name[u.unit])
        else:
            out.append(f"{u.unit}: no such {u.kind} in the repository")
            continue
        shown = text if status == "VERIFIED" else None
        if (u.status, u.explanation) != (status, shown):
            out.append(f"{u.unit}: the record says {u.status}, the registry says {status}")
    return out


def _sets(record, model: str, labels: dict, covered: set) -> list[str]:
    """The explained and blocked sets, against the registry.

    Args:
        record: Explanation record whose ``explained`` and ``blocked`` sets to check.
        model: Model name for looking up each unit's registry status.
        labels: Registry labels keyed by unit slug.
        covered: Units that a VERIFIED superposition or circuit covers.
    """
    from openinterpretability.core.records.answer_records import parse_unit

    out = []
    for name, labels_in, allowed in (("explained", record.inputs.explained, True),
                                     ("blocked", record.inputs.blocked, False)):  # fmt: skip
        for label in labels_in:
            try:
                unit = parse_unit(label)
            except ValueError:
                out.append(f"{label}: not a unit label, in the {name} set")
                continue
            status, _ = _status(model, labels, label)
            explained = status == "VERIFIED" or unit in covered
            if explained != allowed or (not allowed and status == "unstudied"):
                out.append(f"{label} is in the {name} set, but the registry has it {status}")
    return out


def _status(model: str, labels: dict, label: str) -> tuple[str, str | None]:
    """A pole's or head's registry status and explanation, from its label.

    Args:
        model: Model name for building the unit's slug.
        labels: Registry labels keyed by unit slug.
        label: Unit label string to parse and look up.
    """
    from openinterpretability import explain as ex
    from openinterpretability.core.records.answer_records import parse_unit

    try:
        unit = parse_unit(label)
    except ValueError:
        return "unknown", None
    return labels.get(ex._slug(model, unit), UNSTUDIED)[:2]
