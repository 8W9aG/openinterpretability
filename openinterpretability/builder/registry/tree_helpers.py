"""Private helpers that populate and link the registry tree built by :mod:`.tree`."""

from __future__ import annotations

from openinterpretability.builder.archive.wiki import experiment_id
from openinterpretability.builder.hrefs import model_href, unit_href
from openinterpretability.builder.registry.experiment import SIDES, Experiment
from openinterpretability.builder.registry.probe_facts import ProbeFacts, reuse_key
from openinterpretability.builder.registry.significance import significance
from openinterpretability.core.schemas import AuditRecord

# MLP width of models whose early records predate ``model_mlp_width``. Records are
# write-once, so the width can't be backfilled into them; a width on any record wins.
KNOWN_MLP_WIDTHS = {
    "Qwen/Qwen2.5-0.5B": 4864,
    "Qwen/Qwen2.5-1.5B": 8960,
}


def _add_experiment(
    models: dict, units: dict, r: AuditRecord, is_latest: bool, widths: dict[str, int],
    claim: str | None = None,
    facts: ProbeFacts | None = None,
) -> Experiment:  # fmt: skip
    """File ``r`` under its unit, creating the model and unit nodes on first sight.

    Args:
        models: Mapping from model name to its ``ModelNode``, updated in place.
        units: Mapping from unit sort key to its ``UnitNode``, updated in place.
        r: Reviewed audit record to file.
        is_latest: Whether ``r`` is the newest reviewed record on its unit slug.
        widths: Known MLP widths by model name, used when creating a model node.
        claim: Precomputed claim hash of ``r``, or None to compute it from ``r``.
        facts: What ``r``'s probe results gave as it loaded, when ``r`` no longer holds them
            (``probe_facts.py``), or None to read them from ``r``.
    """
    from openinterpretability.builder.registry import tree

    ident = r.submission.identifier
    mslug = ident.model_slug
    n_layers = ident.layer + 1
    if r.submission.model_num_layers:
        n_layers = max(n_layers, r.submission.model_num_layers)
    model = models.get(ident.model_name)
    if model is None:
        model = models[ident.model_name] = tree.ModelNode(
            ident.model_name, mslug, n_layers, model_href(mslug), widths.get(ident.model_name)
        )
    else:
        model.n_layers = max(model.n_layers, n_layers)
    dictionary = getattr(ident, "dictionary", None)
    sid = getattr(ident, "superposition_id", None)
    order = list(SIDES).index(ident.kind)
    # Sort units by kind order, then dictionary or superposition id, then numeric index.
    key = (ident.model_name, ident.layer, order, dictionary or sid, ident.index)
    if key not in units:
        units[key] = tree.UnitNode(
            ident.model_name, ident.layer, ident.index, unit_href(ident), ident.kind,
            dictionary=dictionary, superposition_id=sid,
        )  # fmt: skip
    # Resolve ``claim_of`` on the ``tree`` module so tests can patch it.
    experiment = Experiment(
        r, facts.sig if facts else significance(r), experiment_id(r), is_latest,
        claim=claim if claim is not None else tree.claim_of(r),
    )  # fmt: skip
    if facts:
        experiment.reuse_key, experiment.tests = facts.reuse_key, facts.tests
    units[key].experiments.append(experiment)
    return experiment


def _mark_reuse(experiments: list[Experiment]) -> None:
    """Link later experiments on the same side that reuse an earlier probe set.

    Args:
        experiments: Experiments on one unit, updated in place with ``reuses`` links.
    """
    first: dict[tuple, str] = {}
    for e in sorted(experiments, key=lambda e: e.record.verdict.timestamp):
        probes = e.reuse_key if e.reuse_key is not None else reuse_key(e.record)
        key = (e.side, probes)
        if probes and key in first:
            e.reuses = first[key]
        else:
            first.setdefault(key, e.id)


def _link_revisions(experiments: list[Experiment]) -> None:
    """Link each revision experiment to the earlier experiment that it supersedes.

    Args:
        experiments: Experiments on one unit, updated in place with revision links.
    """
    by_key = {(e.side, e.id): e for e in experiments}
    for e in sorted(experiments, key=lambda e: e.record.verdict.timestamp):
        target = by_key.get((e.side, e.record.submission.supersedes))
        if target is not None:
            e.revises = target
            target.revised_by.append(e)
