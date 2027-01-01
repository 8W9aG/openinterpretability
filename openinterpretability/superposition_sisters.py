"""Sister superpositions across models (`open-interpretability superposition-sisters`, #4439).

This takes each studied superposition of a model. Its strength at a token is
``max(0, ŵ · a)`` (``docs/PROTOCOL.md`` §1). It finds the poles of another model whose
activity over the corpus tracks that strength best. :mod:`openinterpretability.sisters`
does the same for poles, with
:func:`~openinterpretability.harness.readouts.sisters.find_sisters`. Rows go to
``docs/analyses/sister-superpositions.jsonl``. There is one row per superposition and
other model.

A superposition is a *sister* of its best match when two things hold. No pole of its own
model tracks that match better. The match also beats the rotated-basis reference. A row is
observational evidence for the same feature. It is reported, not gated.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.profiles import SuperpositionProfile
from openinterpretability.sisters import SisterRow, _pinned, _row

DEFAULT_PATH = Path("docs/analyses/sister-superpositions.jsonl")


class SuperpositionSisterRow(SisterRow):
    """One superposition against one other model.

    Its back partner is a pole of the superposition's own model. A match is mutual when that
    partner correlates with it no better than the superposition does.
    """

    @property
    def mutual(self) -> bool:
        """True when no pole of the model tracks the best match better than this superposition."""
        return self.top is not None and self.top.pearson >= self.top.back_pearson


def load_rows(path: Path | None = DEFAULT_PATH) -> list[SuperpositionSisterRow]:
    """The rows in ``path``, or none if it doesn't exist.

    Args:
        path: The JSONL of rows.

    Returns:
        Every row, in the file's order.

    >>> load_rows(getfixture("tmp_path") / "missing.jsonl")
    []
    """
    if path is None or not Path(path).exists():
        return []
    lines = Path(path).read_text().splitlines()
    return [SuperpositionSisterRow.model_validate_json(line) for line in lines if line.strip()]


def direction(profile: SuperpositionProfile, width: int) -> torch.Tensor:
    """The unit vector ŵ of a superposition over ``width`` MLP hidden units.

    Args:
        profile: The superposition's members and weights.
        width: The layer's MLP width.

    Returns:
        The vector ŵ, in float32.
    """
    w = torch.zeros(width)
    for m in profile.members:
        w[m.neuron_idx] = m.weight
    return w / w.norm()


def studied(records: Sequence, errata: Sequence, model_name: str) -> dict:
    """``{slug: (identifier, profile, verified, revisions)}`` for each superposition of a model.

    Args:
        records: The registry's records.
        errata: Its errata, which decide the standings, as on the site.
        model_name: The model.

    Returns:
        Each studied superposition, whether its standing is VERIFIED, and a count of the
        model revisions its records pin.

    >>> studied([], [], "gpt2")
    {}
    """
    from openinterpretability.builder.tree import build_tree

    revisions: dict[str, Counter] = {}
    for r in records:
        prov = r.submission.provenance
        count = revisions.setdefault(r.submission.identifier.slug, Counter())
        count[prov.model_revision if prov else None] += 1
    out = {}
    for model in build_tree(records, errata):
        for layer in model.layers if model.name == model_name else ():
            for node in layer.units:
                standing = next(iter(node.standings.values()), None)
                if node.is_superposition and standing is not None:
                    ident = standing.lead.record.submission.identifier
                    profile = standing.lead.record.submission.superposition_profile
                    if profile.reads_input:  # no direction over neurons to match (#7022)
                        continue
                    out[ident.slug] = (ident, profile, standing.verified, revisions[ident.slug])
    return out


def superposition_sisters(
    records: Sequence,
    load_runner: Callable[[str, str | None], object],
    out: Path,
    texts: Sequence[str],
    todo: Sequence[tuple[str, str]],
    *,
    corpus: str,
    corpus_sha256: str,
    errata: Sequence,
    k: int = 5,
    echo: Callable[[str], None] = print,
) -> dict[tuple[str, str], int]:
    """Append a row to ``out`` for each studied superposition without one yet, for each pair.

    Args:
        records: The registry's records.
        load_runner: Loads a model: ``load_runner(name, revision)``.
        out: The JSONL of rows. Superpositions with a row there for the pair are skipped.
        texts: The corpus that both models read.
        todo: ``(model, other)`` pairs. The rows of a pair are for ``other``.
        corpus: The corpus's name, for the rows.
        corpus_sha256: Its hash.
        errata: The registry's errata.
        k: Matches kept per superposition.
        echo: Where progress goes.

    Returns:
        How many rows each pair got.
    """
    done = {(r.slug, r.other) for r in load_rows(out)}  # a rerun resumes
    wrote = {pair: 0 for pair in todo}
    for source, other in todo:
        found = studied(records, errata, source)
        found = {s: v for s, v in found.items() if (s, other) not in done}
        if found:
            echo(f"{len(found)} superpositions of {source} against {other}")
            fields = {"other": other, "corpus": corpus, "corpus_sha256": corpus_sha256}
            rows = _pair_rows(found, source, load_runner, texts, k, echo, fields)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("a") as f:
                f.writelines(row.model_dump_json() + "\n" for row in rows)
            wrote[(source, other)] = len(rows)
    return wrote


def _pair_rows(found: dict, source: str, load_runner, texts, k: int, echo, fields: dict) -> list:
    """The rows of one pair: each superposition's matches, back partners and reference.

    Args:
        found: The source model's superpositions to match (:func:`studied`).
        source: The source model.
        load_runner: Loads a model: ``load_runner(name, revision)``.
        texts: The corpus.
        k: Matches kept per superposition.
        echo: Where progress goes.
        fields: ``other``, ``corpus`` and ``corpus_sha256``, which every row shares.

    Returns:
        One :class:`SuperpositionSisterRow` per superposition, by slug.
    """
    from openinterpretability.harness.readouts.sister_passes import _revision
    from openinterpretability.harness.readouts.sisters import find_sisters

    revision = _pinned(sum((v[3] for v in found.values()), Counter()))
    runner, partner = load_runner(source, revision), load_runner(fields["other"], None)
    slugs = sorted(found)
    vectors = [direction(found[s][1], runner.mlp_width(found[s][0].layer)) for s in slugs]
    units = [(found[s][0].layer, j, "positive") for j, s in enumerate(slugs)]
    result, tokens = find_sisters(
        runner, partner, units, texts, other_name=fields["other"], k=k, directions=vectors,
        progress=lambda stage, n: echo(f"{stage}: {n} positions"),
    )  # fmt: skip
    common = fields | {
        "model_revision": _revision(runner) or revision,
        "other_revision": _revision(partner),
        "tokens": tokens,
        "coverage": round(tokens / max(_readable(runner, texts), 1), 4),
        "layers": runner.n_layers,
        "other_layers": partner.n_layers,
    }
    prefix = model_slug(source)
    rows = [
        _row(slug, prefix, result[unit], common) for slug, unit in zip(slugs, units, strict=True)
    ]
    return [SuperpositionSisterRow(**row.model_dump()) for row in rows]


def _readable(runner, texts: Sequence[str]) -> int:
    """The positions of ``texts`` that ``runner`` reads, each text's first token left out.

    Args:
        runner: The model's runner.
        texts: The corpus.
    """
    from openinterpretability.harness.readouts.sisters import tokenize

    return sum(max(len(tokenize(runner, t).ids) - 1, 0) for t in texts)
